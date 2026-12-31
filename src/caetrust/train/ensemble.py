"""Deep-ensemble driver over Transolver members, plus a member predictor and evaluation."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from caetrust.train.airfrans_train import train_member
from caetrust.train.spec import TrainConfig, _clean


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_ensemble(cfg: TrainConfig, members: int = 5, only: list[int] | None = None) -> dict:
    """Train members (seed = cfg.seed*1000 + i) into member_<i>/; write ENSEMBLE.json when all are done."""
    root = Path(cfg.ckpt_dir)
    root.mkdir(parents=True, exist_ok=True)
    idx = list(range(members)) if only is None else sorted(set(only))
    for i in idx:
        if not 0 <= i < members:
            raise ValueError(f"member index {i} outside 0..{members - 1}")
    summaries: dict[int, dict] = {}
    for i in idx:
        mcfg = dataclasses.replace(cfg, seed=cfg.seed * 1000 + i, ckpt_dir=str(root / f"member_{i}"))
        summaries[i] = train_member(mcfg)

    entries = []
    for i in range(members):
        d = root / f"member_{i}"
        sj = d / "SUMMARY.json"
        if not (d / "last.pt").exists() or not sj.exists():
            return {"complete": False, "trained": idx}
        s = json.loads(sj.read_text())
        if s["epochs_done"] < s["epochs_target"]:
            return {"complete": False, "trained": idx}
        entries.append(
            {
                "dir": d.name,
                "seed": cfg.seed * 1000 + i,
                "last_pt_sha256": _sha256(d / "last.pt"),
                "epochs_done": s["epochs_done"],
                "final_train_loss": s["final_train_loss"],
                "git_sha": s.get("git_sha"),
            }
        )
    rec = {"members": entries, "git_sha": entries[0]["git_sha"], "n_members": members}
    (root / "ENSEMBLE.json").write_text(json.dumps(_clean(rec), indent=1) + "\n")
    return {"complete": True, "trained": idx, **rec}


class TransolverEnsemble:
    """Members x N x 4 predictions; inputs are normalised features (N, 7)."""

    def __init__(self, models: list, normalizer, device: str = "cpu") -> None:
        self.models = models
        self.normalizer = normalizer
        self.device = torch.device(device)

    @classmethod
    def from_dir(cls, ckpt_dir, device: str = "cpu") -> TransolverEnsemble:
        from caetrust.data.airfrans_tensors import Normalizer
        from caetrust.models.transolver import Transolver

        dirs = sorted(Path(ckpt_dir).glob("member_*"), key=lambda p: int(p.name.split("_")[1]))
        if not dirs:
            raise FileNotFoundError(f"no member_* directories in {ckpt_dir}")
        models, ref = [], None
        for d in dirs:
            ck = torch.load(d / "last.pt", weights_only=False, map_location="cpu")
            nd = ck["normalizer"]
            if ref is None:
                ref = nd
            elif any(not np.array_equal(np.asarray(nd[k]), np.asarray(ref[k])) for k in ref):
                raise ValueError(f"normaliser of {d.name} differs from member 0")
            c = ck["cfg"]
            m = Transolver(
                in_dim=len(nd["mean_x"]),
                out_dim=len(nd["mean_y"]),
                n_layers=c["n_layers"],
                n_hidden=c["n_hidden"],
                n_heads=c["n_heads"],
                slice_num=c["slice_num"],
                mlp_ratio=c["mlp_ratio"],
            )
            m.load_state_dict(ck["model"])
            models.append(m.to(device).eval())
        return cls(models, Normalizer.from_dict(ref), device)

    def predict_normalised(self, X: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = [m(x)[0].float().cpu().numpy() for m in self.models]
        return np.stack(out, axis=0)

    def predict_physical(self, X: np.ndarray) -> np.ndarray:
        n = self.normalizer
        return (self.predict_normalised(X).astype(np.float64) * n.std_y + n.mean_y).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_physical(X)


def ensemble_eval(ckpt_dir, data_dir, names) -> dict:
    """Metrics for member 0 alone and the ensemble mean, plus per-case member std of C_L and C_D."""
    from caetrust.data.airfrans_tensors import case_arrays
    from caetrust.train.airfrans_eval import evaluate, predicted_forces

    ens = TransolverEnsemble.from_dir(ckpt_dir)
    nrm = ens.normalizer
    names = list(names)
    member0 = evaluate(lambda x: ens.predict_normalised(x)[0], nrm, data_dir, names)
    mean = evaluate(lambda x: ens.predict_normalised(x).mean(axis=0), nrm, data_dir, names)
    members = [
        evaluate(lambda x, k=k: ens.predict_normalised(x)[k], nrm, data_dir, names)
        for k in range(len(ens.models))
    ]
    cl, cd = [], []
    for name in names:
        X, _, _ = case_arrays(Path(data_dir), name)
        phys = ens.predict_physical(nrm.apply_x(X))
        fp = [predicted_forces(data_dir, name, p) for p in phys]
        cl.append([float(f["cl"]) for f in fp])
        cd.append([float(f["cd"]) for f in fp])
    ddof = 1 if len(ens.models) > 1 else 0
    return {
        "member0": member0,
        "ensemble": mean,
        "members": members,
        "cl_std": np.std(np.asarray(cl), axis=1, ddof=ddof).tolist(),
        "cd_std": np.std(np.asarray(cd), axis=1, ddof=ddof).tolist(),
    }
