"""Workstation launcher for one Transolver member (M4A). Dry run by default; never touches a GPU unprompted.

  job --purpose train --member 0                      dry run: prints the job packet, exit 4 if blocked
  job --purpose train --member 0 --execute --approval FILE   real run (GPU needs the owner's approval file)
  job --purpose rehearsal --limit-cases 20 --execute   CPU rehearsal of the exact code path
  cache                                                build and verify the tensor cache (training names)
  evaluate                                             T10: member 0 once on the official 200 cases, on CPU

Approval file (written by the machine owner):
  {"device": "<GPU name substring>", "cuda_index": 0, "job": "m4-train-member-0",
   "start": "2026-12-23T08:00:00+01:00", "end": "2026-12-23T20:00:00+01:00"}

Stopping: `touch <ckpt_dir>/STOP` or SIGTERM/SIGINT ends the run after the current epoch and its checkpoint.
Resuming: run the same command again; identity (seed, epochs, schedule, names, revision) must match JOB.json.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
import signal
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from caetrust.data.airfrans_groups import M5_TRAIN_SHA256

ROOT = Path(__file__).resolve().parents[2]
BUDGET = ROOT / "results" / "transolver-budget.json"
SETUP_S = 900.0  # cache read, normaliser fit and warm-up before the first epoch (planning allowance)
RESERVE_S = 300.0  # final checkpoint and exit margin before the hard stop
CONTINGENCY = 1.10
EXIT_OK, EXIT_USAGE, EXIT_BLOCKED, EXIT_NO_GPU, EXIT_STOPPED, EXIT_GATE = 0, 2, 4, 5, 10, 6
EXPECTED_SPLIT = (800, 200)  # official AirfRANS full task: train, test
FULL_HASHES = (
    "e8330e5dd89461d43d0231286ac41c2085509f68c4474a0e31a5e067872bad75",
    "01e52ceb8f7eeec8bf5290ef3198a9792c7d5427a606ec869317ca227a588900",
)
M5_SIZES = {"train": None, "calib": 200, "test": 200, "shift": 20}
M5_SHIFT_FAMILY, M5_SPLIT_SEED = "naca5", 42
M5_BASE_SEEDS = (1, 2, 3)
M5_TRAIN_HASH = M5_TRAIN_SHA256
CUDA_TORCH = "2.14.1+cu126"
SUBDIR = {"train": "ckpt", "timing": "timing", "rehearsal": "rehearsal"}


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout


def git_state() -> dict:
    return {
        "git_sha": _git("rev-parse", "HEAD").strip(),
        "dirty": bool(_git("status", "--porcelain").strip()),
    }


def mem_available_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def torch_build() -> str | None:
    """Installed torch version without importing it (importing may initialise CUDA)."""
    if importlib.util.find_spec("torch") is None:
        return None
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None


def _load_trainer():
    """Import torch and the trainer; return (train_member, name of the visible CUDA device or None)."""
    import torch

    from caetrust.train.airfrans_train import train_member

    return train_member, (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)


def job_name(purpose: str, member: int, study: str = "m4", base_seed: int = 0) -> str:
    series = f"-seed-{base_seed}" if study == "m5" else ""
    return f"{study}-{purpose}{series}-member-{member}"


def m5_train_names(train: list[str], test: list[str]) -> tuple[list[str], dict]:
    """M5 training cases: whole airfoils that never appear in calibration, test or shift."""
    from caetrust.data.airfrans_groups import assign_groups, audit

    split = assign_groups([*train, *test], M5_SIZES, M5_SPLIT_SEED, M5_SHIFT_FAMILY)
    return split["train"], audit(split)


def _under(path: Path, base: Path) -> bool:
    return path.resolve().is_relative_to(base.resolve())


def _rel(path: Path, hdd: Path) -> str:
    return str(path).replace(str(hdd), "$CAETRUST_HDD")


def compose_config(overrides: list[str], names: list[str]) -> dict:
    import hydra
    from omegaconf import OmegaConf

    from caetrust.config import CONFIG_DIR

    with hydra.initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        raw = hydra.compose("train/airfrans", overrides=[*overrides, "names_train=[x]"])
    d = OmegaConf.to_container(raw, resolve=True)
    d["names_train"] = list(names)
    return d


def default_cache(hdd: Path, limit: int | None, study: str = "m4") -> Path:
    prefix = "m5-" if study == "m5" else ""
    name = f"{prefix}rehearsal-{limit}" if limit else ("m5-train" if study == "m5" else "m4-full-train")
    return hdd / "data" / "airfrans-cache" / name


def build_packet(args, env=None, probes=None) -> tuple[dict, dict]:
    """Return (packet, ctx): packet is recordable (no private paths); ctx holds absolute paths and config."""
    from caetrust.data.airfrans import dataset_dir
    from caetrust.data.airfrans_manifest import official_split
    from caetrust.train import spec

    env = os.environ if env is None else env
    probes = probes or {}
    git = probes.get("git", git_state)()
    ram = probes.get("ram", mem_available_gib)()
    torch_v = probes.get("torch", torch_build)()
    free = probes.get("free", spec.free_gib)
    ssd_pct = probes.get("ssd", spec.ssd_percent)
    budget = json.loads(BUDGET.read_text())
    epochs_ref = int(budget["proposed_epochs"])
    s_epoch = float(budget["s_per_epoch"])

    blockers: list[str] = []
    hdd_s = env.get("CAETRUST_HDD")
    if not hdd_s or not Path(hdd_s).is_dir():
        raise SystemExit("CAETRUST_HDD is unset: run `source scripts/workstation/env.sh` first")
    hdd = Path(hdd_s)
    run_root = Path(args.run_root) if args.run_root else hdd / "runs" / args.study
    data_root = Path(args.data_root) if args.data_root else hdd / "data" / "airfrans"
    cache_dir = Path(args.cache_dir) if args.cache_dir else default_cache(hdd, args.limit_cases, args.study)
    series = f"seed_{args.base_seed}" if args.study == "m5" else ""
    ckpt_dir = run_root / SUBDIR[args.purpose] / series / f"member_{args.member}"
    for label, p in (("run root", run_root), ("data root", data_root), ("cache", cache_dir)):
        if not _under(p, hdd):
            blockers.append(f"{label} is outside the private HDD")

    purpose = args.purpose
    if purpose == "train":
        epochs = args.epochs or epochs_ref
        if epochs != epochs_ref:
            blockers.append(f"train epochs must be {epochs_ref} (reduced schedule), got {epochs}")
    elif purpose == "timing":
        epochs = args.epochs or 3
        if not 1 <= epochs <= 5:
            blockers.append("timing runs 1-5 epochs")
    else:
        epochs = args.epochs or 2
    device = args.device or ("cpu" if purpose == "rehearsal" else "cuda")
    if purpose == "rehearsal" and device != "cpu":
        blockers.append("rehearsal is CPU-only")
    if purpose != "rehearsal" and args.limit_cases:
        blockers.append("--limit-cases is for rehearsal only")
    if purpose != "rehearsal" and device != "cuda":
        blockers.append(f"{purpose} is a GPU job: cpu is refused (no silent fallback)")
    if args.study == "m5":
        if args.base_seed not in M5_BASE_SEEDS:
            blockers.append(f"M5 requires base seed in {M5_BASE_SEEDS}")
    elif purpose != "rehearsal" and args.base_seed != 0:
        blockers.append("M4 requires base seed 0 (member seeds 0..4)")
    seed = spec.member_seed(args.base_seed, args.member)
    job = job_name(purpose, args.member, args.study, args.base_seed)

    names: list[str] = []
    split_audit: dict = {}
    manifest_sha = None
    ddir = dataset_dir(data_root)
    if not (ddir / "manifest.json").exists():
        blockers.append("AirfRANS not on HDD: manifest.json missing (official archive not fetched)")
    else:
        manifest_sha = spec.sha256_file(ddir / "manifest.json")
        names, test = official_split(ddir, "full")
        overlap = sorted(set(names) & set(test))
        split_audit = {"n_train": len(names), "n_test": len(test), "name_overlap": len(overlap)}
        hashes = spec.names_sha256(names), spec.names_sha256(test)
        split_audit.update(train_sha256=hashes[0], test_sha256=hashes[1])
        if overlap or (len(names), len(test)) != EXPECTED_SPLIT:
            blockers.append(f"official split unexpected: {split_audit}")
        elif hashes != FULL_HASHES:
            blockers.append("official full split IDs or order changed")
        elif args.study == "m5":
            names, m5_audit = m5_train_names(names, test)
            split_audit["m5"] = {"n_train": len(names), "audit": m5_audit}
            if not m5_audit["ok"] or spec.names_sha256(names) != M5_TRAIN_HASH:
                blockers.append("M5 training split is not the recorded geometry-disjoint one")
        if args.limit_cases:
            names = names[: args.limit_cases]

    cache_json = cache_dir / "cache.json"
    cache = {"present": cache_json.exists(), "verified": False}
    if names and cache_json.exists():
        cache["cache_json_sha256"] = spec.sha256_file(cache_json)
        want = spec.names_sha256(names)
        if spec.names_sha256(json.loads(cache_json.read_text()).get("names", [])) != want:
            blockers.append("cache.json names differ from the training names")
        else:
            marker = cache_dir / "cache.verified.json"
            mk = json.loads(marker.read_text()) if marker.exists() else {}
            cache["verified"] = (
                mk.get("cache_json_sha256") == cache["cache_json_sha256"] and mk.get("names_sha256") == want
            )
            if not cache["verified"]:
                blockers.append("cache not verified: run `cache` (full read plus raw round trip)")
    elif names:
        blockers.append("tensor cache missing: run `cache`")

    overrides = [
        f"cache_dir={cache_dir}",
        f"ckpt_dir={ckpt_dir}",
        f"seed={seed}",
        f"epochs={epochs}",
        "ckpt_every=1",
        f"device={device}",
    ]
    cfg = compose_config(overrides, names or ["unset"])
    if cfg["batch_size"] != 1 or cfg["ckpt_every"] != 1:
        blockers.append("config must keep batch_size=1 and ckpt_every=1")
    ident = spec.identity(cfg)
    cfg_hash = spec.config_sha256(cfg)

    resume = {"state": "fresh", "epochs_done": 0}
    job_json, last = ckpt_dir / "JOB.json", ckpt_dir / "last.pt"
    if last.exists():
        resume["state"] = "resume"
        prog = ckpt_dir / "PROGRESS.json"
        resume["epochs_done"] = json.loads(prog.read_text())["epochs_done"] if prog.exists() else None
        if not job_json.exists():
            blockers.append("last.pt without JOB.json: provenance of the checkpoint cannot be verified")
        else:
            old = json.loads(job_json.read_text())
            for k, v in ident.items() if names else ():
                if old["identity"].get(k) != v:
                    blockers.append(f"resume mismatch {k}: JOB.json {old['identity'].get(k)!r} != {v!r}")
            if old["git_sha"] != git["git_sha"] or (
                purpose != "rehearsal" and (old["dirty"] or git["dirty"])
            ):
                blockers.append(
                    f"resume revision {old['git_sha'][:12]} (dirty={old['dirty']}) "
                    f"vs HEAD {git['git_sha'][:12]} "
                    f"(dirty={git['dirty']}): check out the recorded clean revision"
                )
        if resume["epochs_done"] == epochs and (ckpt_dir / "SUMMARY.json").exists():
            resume["state"] = "complete"

    env_rec = {"python": sys.version.split()[0], "torch": torch_v}
    if torch_v is None:
        blockers.append("torch is not installed in this interpreter")
    elif device == "cuda" and "+cu" not in torch_v:
        blockers.append(f"torch {torch_v} is not a CUDA build: a GPU job would silently run on CPU")
    elif device == "cuda" and torch_v != CUDA_TORCH:
        blockers.append(f"M4 requires torch {CUDA_TORCH}, found {torch_v}")

    need_ram = 1.1 * 36.4  # L4 timing run peak RSS 36.39 GB (results/transolver-budget.json)
    if purpose != "rehearsal" and ram < need_ram:
        blockers.append(f"available RAM {ram:.0f} GiB below the {need_ram:.0f} GiB the timing run needed")
    free_hdd = free(hdd)
    cache_gib = sum(p.stat().st_size for p in cache_dir.glob("*.npz")) / 2**30 if cache["present"] else 0.0
    if free_hdd < 20:
        blockers.append(f"HDD free {free_hdd:.0f} GiB below the 20 GiB working reserve")
    if ssd_pct(Path.home()) >= 96:
        blockers.append("SSD at or above 96%: hold growth")

    run_h = epochs * s_epoch / 3600
    window_s = (SETUP_S + epochs * s_epoch) * CONTINGENCY + RESERVE_S
    slot = {}
    for h in (2, 4, 8, 12):
        slot[f"{h}h"] = max(0, min(epochs, int((h * 3600 - SETUP_S - RESERVE_S) // s_epoch)))
    approval = {"status": "none supplied; GPU work needs the owner's approval for device, job and window"}
    hard_stop, ctx_gpu = None, None
    if args.approval:
        ap = json.loads(Path(args.approval).read_text())
        hard_stop, errs = spec.check_approval(ap, job, probes.get("now", datetime.now)(UTC), RESERVE_S)
        approval = {"status": "valid" if not errs else "invalid", "errors": errs, "window_end": ap.get("end")}
        ctx_gpu = ap
        if errs and args.execute and device == "cuda":
            blockers.append("approval invalid: " + "; ".join(errs))
    if args.execute and device == "cuda" and git["dirty"]:
        blockers.append("working tree is dirty: commit first so the job records one exact revision")
    py = "$CAETRUST_PY" if device == "cuda" else '"$UV_PROJECT_ENVIRONMENT/bin/python"'
    base = f"{py} scripts/workstation/train_member.py job --purpose {purpose} --member {args.member}"
    if args.limit_cases:
        base += f" --limit-cases {args.limit_cases}"
    if args.study != "m4":
        base += f" --study {args.study}"
    if args.epochs:
        base += f" --epochs {args.epochs}"
    if args.base_seed:
        base += f" --base-seed {args.base_seed}"
    cmds = {
        "dry_run": base,
        "launch_and_resume": base
        + " --execute"
        + (" --approval <APPROVAL_FILE>" if device == "cuda" else ""),
        "stop": f"touch {_rel(ckpt_dir, hdd)}/STOP   # or kill -TERM <pid>; ends after the current epoch",
        "resume_check": f"cat {_rel(ckpt_dir, hdd)}/PROGRESS.json",
    }
    if args.study == "m4" and purpose == "train" and args.member == 0:
        cmds["evaluate_once_cpu"] = (
            '"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/workstation/train_member.py evaluate'
        )
    packet = {
        "schema": 1,
        "job": job,
        "purpose": purpose,
        "protocol": "m5-geometry-disjoint" if args.study == "m5" else "m4-official-800-200",
        "member": args.member,
        "seed": seed,
        "epochs": epochs,
        "reference_epochs": 398,
        "train_epochs": epochs_ref,
        "device": device,
        "revision": git,
        "environment": env_rec,
        "inputs": {
            "airfrans_manifest_json_sha256": manifest_sha,
            "split": split_audit,
            "names_sha256": ident["names_sha256"],
            "n_cases": ident["n_cases"],
            "cache": cache,
            "airfrans_reference_sha256": spec.sha256_file(ROOT / "manifests" / "airfrans.json"),
            "lock_sha256": spec.sha256_file(ROOT / "uv.lock"),
        },
        "config": {**ident, "config_sha256": cfg_hash},
        "paths": {
            "ckpt_dir": _rel(ckpt_dir, hdd),
            "cache_dir": _rel(cache_dir, hdd),
            "data_root": _rel(data_root, hdd),
        },
        "resume": resume,
        "estimate": {
            "s_per_epoch": s_epoch,
            "basis": "L4 timing 20261218-125830-41309; replace with the 3-epoch timing on the device",
            "run_hours": round(run_h, 2),
            "setup_s_allowance": SETUP_S,
            "request_window_hours": math.ceil(window_s / 1800) / 2,
            "epochs_completed_if_slot_is": slot,
            "peak_rss_gib_observed": 36.39,
            "cache_gib_on_disk": round(cache_gib, 2),
            "hdd_free_gib": round(free_hdd, 1),
        },
        "guards": {
            "stop_file": f"{_rel(ckpt_dir, hdd)}/STOP",
            "reserve_s": RESERVE_S,
            "min_hdd_free_gib": 10,
            "max_ssd_percent": 96,
            "gpu_temp_limit_c": args.temp_limit if device == "cuda" else None,
            "checkpoint": "every epoch (atomic replace), so a stop costs at most one epoch",
        },
        "approval": approval,
        "commands": cmds,
        "blockers": blockers,
    }
    ctx = {
        "hdd": hdd,
        "ckpt_dir": ckpt_dir,
        "cfg": cfg,
        "job": job,
        "hard_stop": hard_stop,
        "approval": ctx_gpu,
        "est_epoch_s": s_epoch,
    }
    return packet, ctx


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def execute(args, packet: dict, ctx: dict, loader=_load_trainer, probes=None) -> int:
    from caetrust.train.spec import Guards, TrainConfig

    probes = probes or {}
    device = packet["device"]
    ckpt_dir: Path = ctx["ckpt_dir"]
    hard_stop = None
    if device == "cuda":
        if not args.approval or ctx["approval"] is None:
            print("refused: a GPU job needs --approval FILE written by the owner", file=sys.stderr)
            return EXIT_NO_GPU
        os.environ["CUDA_VISIBLE_DEVICES"] = str(ctx["approval"]["cuda_index"])
        hard_stop = ctx["hard_stop"]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    train_member, cuda_name = loader()
    if device == "cuda":
        want = str(ctx["approval"]["device"]).lower()
        if cuda_name is None or want not in cuda_name.lower():
            print(f"refused: CUDA device {cuda_name!r} does not match approved {want!r}", file=sys.stderr)
            return EXIT_NO_GPU

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    job_json = ckpt_dir / "JOB.json"
    if not job_json.exists():
        _write_json(
            job_json,
            {
                "job": packet["job"],
                "identity": packet["config"],
                "git_sha": packet["revision"]["git_sha"],
                "dirty": packet["revision"]["dirty"],
                "device": device,
                "created": datetime.now(UTC).isoformat(),
            },
        )
    stop_file = ckpt_dir / "STOP"
    if stop_file.exists():
        stop_file.unlink()  # a leftover STOP belongs to the previous run
    guards = Guards(
        stop_file=stop_file,
        hdd=ctx["hdd"],
        ssd=Path.home(),
        est_epoch_s=ctx["est_epoch_s"],
        hard_stop=hard_stop,
        reserve_s=RESERVE_S,
        temp_limit_c=args.temp_limit if device == "cuda" else None,
        gpu_index=ctx["approval"]["cuda_index"] if device == "cuda" else None,
        **probes,
    )

    def on_signal(signum, _frame):
        guards.signalled.append(signal.Signals(signum).name)
        signal.signal(signum, signal.SIG_DFL)

    old = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
    started = datetime.now(UTC)

    def progress(done: int) -> None:
        _write_json(
            ckpt_dir / "PROGRESS.json", {"epochs_done": done, "updated": datetime.now(UTC).isoformat()}
        )

    try:
        summary = train_member(TrainConfig(**ctx["cfg"]), should_stop=guards, on_epoch=progress)
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    done, target = summary["epochs_done"], summary["epochs_target"]
    result = {
        "job": packet["job"],
        "epochs_done": done,
        "epochs_target": target,
        "stop_reason": summary.get("stop_reason"),
        "complete": done >= target,
        "started": started.isoformat(),
        "ended": datetime.now(UTC).isoformat(),
        "wall_s": summary.get("wall_s"),
        "revision": packet["revision"],
        "config_sha256": packet["config"]["config_sha256"],
    }
    secs = summary.get("epoch_seconds") or []
    if packet["purpose"] == "timing" and secs:
        s = statistics.median(secs)
        result["timing"] = {
            "epochs": len(secs),
            "median_s_per_epoch": round(s, 2),
            "hours_per_member": round(packet["train_epochs"] * s / 3600, 2),
        }
    _write_json(ckpt_dir / "RESULT.json", result)
    print(json.dumps(result, indent=1))
    return EXIT_OK if result["complete"] else EXIT_STOPPED


def cmd_cache(args) -> int:
    from caetrust.data.airfrans import dataset_dir
    from caetrust.data.airfrans_manifest import official_split
    from caetrust.data.airfrans_tensors import write_cache
    from caetrust.train import spec

    hdd = Path(os.environ.get("CAETRUST_HDD") or "")
    if not hdd.is_dir():
        raise SystemExit("CAETRUST_HDD is unset: run `source scripts/workstation/env.sh` first")
    data_root = Path(args.data_root) if args.data_root else hdd / "data" / "airfrans"
    cache_dir = Path(args.cache_dir) if args.cache_dir else default_cache(hdd, args.limit_cases, args.study)
    if not (_under(data_root, hdd) and _under(cache_dir, hdd)):
        raise SystemExit("data root and cache must be on the private HDD")
    ddir = dataset_dir(data_root)
    names, test = official_split(ddir, "full")
    if args.study == "m5":
        names, _ = m5_train_names(names, test)
    if args.limit_cases:
        names = names[: args.limit_cases]

    def guard(_name):
        if spec.free_gib(hdd) < args.min_free_gib:
            raise SystemExit(f"HDD free below {args.min_free_gib:g} GiB: hold, ask the owner to free space")

    write_cache(ddir, names, cache_dir, before_case=guard)
    errs = spec.verify_cache(cache_dir, names, data_dir=ddir)
    if errs:
        print("\n".join(errs[:20]), file=sys.stderr)
        return EXIT_BLOCKED
    _write_json(
        cache_dir / "cache.verified.json",
        {
            "names_sha256": spec.names_sha256(names),
            "cache_json_sha256": spec.sha256_file(cache_dir / "cache.json"),
            "n_cases": len(names),
            "bytes": sum(p.stat().st_size for p in cache_dir.glob("*.npz")),
            "checked": datetime.now(UTC).isoformat(),
        },
    )
    print(f"cache verified: {len(names)} cases")
    return EXIT_OK


def _load_evaluator():
    """Import torch; return fn(member_dir, data_dir, names) -> (metrics, n_params). CPU only."""
    import numpy as np
    import torch

    from caetrust.data.airfrans_tensors import Normalizer
    from caetrust.models.transolver import Transolver
    from caetrust.train.airfrans_eval import evaluate

    def run(member_dir, data_dir, names):
        ck = torch.load(Path(member_dir) / "last.pt", weights_only=False, map_location="cpu")
        c, nd = ck["cfg"], ck["normalizer"]
        model = Transolver(
            in_dim=len(nd["mean_x"]),
            out_dim=len(nd["mean_y"]),
            n_layers=c["n_layers"],
            n_hidden=c["n_hidden"],
            n_heads=c["n_heads"],
            slice_num=c["slice_num"],
            mlp_ratio=c["mlp_ratio"],
        )
        model.load_state_dict(ck["model"])
        model.eval()

        def predict(x):
            with torch.no_grad():
                t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
                return model(t)[0].float().numpy()

        metrics = evaluate(predict, Normalizer.from_dict(nd), data_dir, names)
        return metrics, sum(p.numel() for p in model.parameters())

    return run


def cmd_evaluate(args, evaluator=None) -> int:
    """T10: evaluate member 0 once on the official test split (CPU) and write the reduced-budget result."""
    from caetrust.data.airfrans import dataset_dir
    from caetrust.data.airfrans_manifest import official_split
    from caetrust.train import report, spec

    hdd = Path(os.environ.get("CAETRUST_HDD") or "")
    if not hdd.is_dir():
        raise SystemExit("CAETRUST_HDD is unset: run `source scripts/workstation/env.sh` first")
    run_root = Path(args.run_root) if args.run_root else hdd / "runs" / "m4"
    data_root = Path(args.data_root) if args.data_root else hdd / "data" / "airfrans"
    member_dir = run_root / SUBDIR["train"] / "member_0"
    out = Path(args.out) if args.out else ROOT / "results" / "transolver-single.json"
    problems = []
    try:
        res = json.loads((member_dir / "RESULT.json").read_text())
        summary = json.loads((member_dir / "SUMMARY.json").read_text())
        if res["job"] != job_name("train", 0) or not res["complete"]:
            problems.append("member 0 training is not complete")
        if summary["epochs_target"] != json.loads(BUDGET.read_text())["proposed_epochs"]:
            problems.append("member 0 was not trained on the 345-epoch schedule")
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        problems.append(f"member 0 run records unreadable: {exc!r}")
    if out.exists():
        problems.append(f"{out.name} exists: the test split is evaluated once")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return EXIT_BLOCKED
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ddir = dataset_dir(data_root)
    train, test = official_split(ddir, "full")
    if (spec.names_sha256(train), spec.names_sha256(test)) != FULL_HASHES:
        print("official full split IDs or order changed", file=sys.stderr)
        return EXIT_BLOCKED
    metrics, n_params = (evaluator or _load_evaluator())(member_dir, ddir, test)
    result = report.single_result(
        metrics,
        summary,
        n_test=len(test),
        names_test_sha256=spec.names_sha256(test),
        ckpt_sha256=spec.sha256_file(member_dir / "last.pt"),
        n_params=n_params,
    )
    report.write_once(out, result)
    print(json.dumps({"out": out.name, "metrics": result["metrics"], "gate": result["gate"]}, indent=1))
    return EXIT_OK if result["gate"]["passed"] else EXIT_GATE


def main(argv=None, probes=None, loader=_load_trainer) -> int:
    ap = argparse.ArgumentParser(prog="train_member", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job")
    j.add_argument("--purpose", choices=sorted(SUBDIR), required=True)
    j.add_argument("--member", type=int, default=0)
    j.add_argument("--base-seed", type=int, default=0)
    j.add_argument("--epochs", type=int)
    j.add_argument("--device", choices=["cpu", "cuda"])
    j.add_argument("--temp-limit", type=float, default=85.0)
    j.add_argument("--approval")
    j.add_argument("--execute", action="store_true")
    c = sub.add_parser("cache")
    c.add_argument("--min-free-gib", type=float, default=20.0)
    e = sub.add_parser("evaluate")
    e.add_argument("--out")
    for p in (j, c):
        p.add_argument("--study", choices=["m4", "m5"], default="m4")
    for p in (j, c, e):
        p.add_argument("--data-root")
    for p in (j, e):
        p.add_argument("--run-root")
    for p in (j, c):
        p.add_argument("--cache-dir")
        p.add_argument("--limit-cases", type=int)
    args = ap.parse_args(argv)
    if args.cmd == "cache":
        return cmd_cache(args)
    if args.cmd == "evaluate":
        return cmd_evaluate(args, (probes or {}).get("evaluator"))
    if not 0 <= args.member < 5:
        print("member must be 0..4", file=sys.stderr)
        return EXIT_USAGE
    packet, ctx = build_packet(args, probes=probes)
    print(json.dumps(packet, indent=1))
    if packet["blockers"]:
        return EXIT_BLOCKED
    if not args.execute:
        return EXIT_OK
    return execute(args, packet, ctx, loader=loader, probes=(probes or {}).get("guards"))


if __name__ == "__main__":
    raise SystemExit(main())
