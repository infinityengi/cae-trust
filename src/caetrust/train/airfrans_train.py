"""Train one Transolver member on cached AirfRANS tensors, with checkpoint and resume."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from caetrust.store import host as host_mod
from caetrust.store import provenance
from caetrust.train.spec import TrainConfig, _clean, compat_errors

__all__ = ["TrainConfig", "train_member", "main"]

REPO = Path(__file__).resolve().parents[3]


def _cfg_dict(cfg: TrainConfig) -> dict:
    return _clean(asdict(cfg))


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def _mse(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not bool(mask.any()):
        return pred.sum() * 0.0
    return ((pred[mask] - y[mask]) ** 2).mean()


def train_member(
    cfg: TrainConfig,
    stop_after_epoch: int | None = None,
    should_stop: Callable[[int, list[float]], str | None] | None = None,
    on_epoch: Callable[[int], None] | None = None,
) -> dict:
    """Train (or resume) one member. `stop_after_epoch` ends the run early (tests, preemption).

    `should_stop(epoch, epoch_seconds)` is asked before each epoch; a reason string stops the run after a
    checkpoint and is recorded as `stop_reason`. `on_epoch(epochs_done)` follows each checkpoint write."""
    from caetrust.data.airfrans_tensors import Normalizer, read_cache, subsample
    from caetrust.models.transolver import Transolver

    names = list(cfg.names_train)
    if cfg.batch_size != 1:
        raise ValueError("only batch_size=1 (one case per step) is supported")
    if cfg.scheduler != "onecycle":
        raise ValueError(f"unknown scheduler {cfg.scheduler!r}")
    ckpt_dir = Path(cfg.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last = ckpt_dir / "last.pt"
    dev = _device(cfg.device)

    cases = [read_cache(cfg.cache_dir, n) for n in names]
    norm = Normalizer().fit([(x, y) for x, y, _ in cases])
    data = [(norm.apply_x(x), norm.apply_y(y), np.asarray(s, dtype=bool)) for x, y, s in cases]

    _seed_all(cfg.seed)
    model = Transolver(
        in_dim=data[0][0].shape[1],
        out_dim=data[0][1].shape[1],
        n_layers=cfg.n_layers,
        n_hidden=cfg.n_hidden,
        n_heads=cfg.n_heads,
        slice_num=cfg.slice_num,
        mlp_ratio=cfg.mlp_ratio,
    ).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * len(names))
    use_amp = cfg.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    start = 0
    losses: list[float] = []
    secs: list[float] = []
    prov = None
    if last.exists():
        ck = torch.load(last, weights_only=False, map_location="cpu")
        errs = compat_errors(ck["cfg"], _cfg_dict(cfg), ck["epoch"])
        if errs:
            raise ValueError(f"cannot resume {last.name} under a different configuration: " + "; ".join(errs))
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start = ck["epoch"]
        losses, secs = list(ck["epoch_losses"]), list(ck["epoch_seconds"])
        prov = ck["provenance"]
        torch.set_rng_state(ck["rng"]["torch"])
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
    if prov is None:
        prov = _clean(provenance.collect(REPO, cfg.seed))
    host_rec = _clean(host_mod.host_info())

    def save(epoch: int) -> None:
        tmp = last.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "epoch": epoch,
                "rng": {
                    "torch": torch.get_rng_state(),
                    "numpy": np.random.get_state(),
                    "python": random.getstate(),
                },
                "normalizer": norm.to_dict(),
                "cfg": _cfg_dict(cfg),
                "provenance": prov,
                "host": host_rec,
                "epoch_losses": losses,
                "epoch_seconds": secs,
            },
            tmp,
        )
        tmp.replace(last)

    stop_reason = None
    meter = host_mod.ResourceMeter()
    with meter:
        model.train()
        for epoch in range(start, cfg.epochs):
            if stop_after_epoch is not None and epoch >= stop_after_epoch:
                break
            if should_stop is not None and (stop_reason := should_stop(epoch, secs)):
                if epoch > start and epoch % cfg.ckpt_every:
                    save(epoch)
                break
            t0 = time.perf_counter()
            order = np.random.default_rng(cfg.seed * 7919 + epoch).permutation(len(names))
            total = 0.0
            for ci in order:
                x, y, surf = data[ci]
                idx = subsample(cfg.subsampling, cfg.seed * 100003 + epoch * 1009 + int(ci), surf)
                xt = torch.from_numpy(x[idx]).unsqueeze(0).to(dev)
                yt = torch.from_numpy(y[idx]).unsqueeze(0).to(dev)
                st = torch.from_numpy(surf[idx]).unsqueeze(0).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, enabled=use_amp):
                    pred = model(xt)
                loss = _mse(pred.float(), yt, ~st) + cfg.lambda_surf * _mse(pred.float(), yt, st)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += float(loss.detach())
            losses.append(total / len(names))
            secs.append(time.perf_counter() - t0)
            done = epoch + 1
            if done % cfg.ckpt_every == 0 or done == cfg.epochs:
                save(done)
                if on_epoch is not None:
                    on_epoch(done)
            if stop_after_epoch is not None and done >= stop_after_epoch:
                break

    summary = {
        "epochs_done": len(losses),
        "epochs_target": cfg.epochs,
        "stop_reason": stop_reason,
        "final_train_loss": losses[-1] if losses else None,
        "epoch_losses": losses,
        "wall_s": float(sum(secs)),
        "epoch_seconds": secs,
        "host": host_rec,
        "resources": meter.as_dict(),
        "cfg": _cfg_dict(cfg),
        "git_sha": prov.get("git_sha"),
        "provenance": prov,
    }
    (ckpt_dir / "SUMMARY.json").write_text(json.dumps(_clean(summary), indent=1) + "\n")
    return summary


def main(argv: list[str] | None = None) -> dict:
    import hydra
    from omegaconf import OmegaConf

    from caetrust.config import CONFIG_DIR

    ap = argparse.ArgumentParser(prog="caetrust.train.airfrans_train")
    ap.add_argument("--config", default="configs/train/airfrans.yaml")
    ns, overrides = ap.parse_known_args(argv)
    path = Path(ns.config)
    if not path.is_absolute() and not path.exists():
        path = CONFIG_DIR.parent / path
    name = path.resolve().relative_to(CONFIG_DIR).with_suffix("").as_posix()
    with hydra.initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        raw = hydra.compose(name, overrides=overrides)
    d = OmegaConf.to_container(raw, resolve=True)
    d["names_train"] = [str(n) for n in d["names_train"]]
    return train_member(TrainConfig(**d))


if __name__ == "__main__":
    main()
