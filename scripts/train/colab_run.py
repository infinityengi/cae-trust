"""Runs on the Colab VM: colab run --gpu A100 scripts/train/colab_run.py TARBALL MEMBER EPOCHS [--smoke]

With --smoke the script trains 20 optimiser steps (one epoch over 20 cases, batch size 1) into
/content/ckpt_smoke, prints the GPU name and the loss, and never touches the real cache or checkpoints.

TARBALL is a URL or a path to an archive of this repo. The script installs it, fetches AirfRANS,
checks the sha256 against manifests/airfrans.json, builds the cache and trains one member.
It does not read or write any login material; it only talks to the dataset host.
"""

import hashlib
import json
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

WORK = Path("/content")
CKPT = Path("/content/ckpt")  # one directory per member below here
CACHE = WORK / "cache"
RAW = WORK / "airfrans"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def train_names(data_dir) -> list[str]:
    """Training cases of the full task, from the dataset's own manifest.json."""
    return list(json.loads((Path(data_dir) / "manifest.json").read_text())["full_train"])


def find_dataset_root(base) -> Path:
    hits = sorted(Path(base).rglob("manifest.json"))
    if not hits:
        raise SystemExit(f"no manifest.json under {base}")
    return hits[0].parent


def fetch_repo(src: str) -> Path:
    """Get the repo tarball (URL or path), unpack it under /content/repo and return that directory."""
    dest = WORK / "repo"
    arc = Path(src)
    if "://" in src:
        arc = WORK / "repo.tar.gz"
        urllib.request.urlretrieve(src, arc)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(arc) as t:
        t.extractall(dest, filter="data")
    hits = sorted(dest.rglob("pyproject.toml"))
    if not hits:
        raise SystemExit("no pyproject.toml in the tarball")
    return hits[0].parent


def main(argv) -> int:
    smoke = len(argv) == 4 and argv[3] == "--smoke"
    if len(argv) != 3 and not smoke:
        raise SystemExit("usage: colab_run.py TARBALL_URL_OR_PATH MEMBER EPOCHS [--smoke]")
    src, member, epochs = argv[0], int(argv[1]), int(argv[2])
    repo = fetch_repo(src)
    # Colab runs Python 3.13; the project pin is <3.13 (laptop), torch comes preinstalled on the VM.
    pip = [sys.executable, "-m", "pip", "install", "-q", "--ignore-requires-python", str(repo)]
    subprocess.run(pip, check=True)

    import hydra
    from omegaconf import OmegaConf

    from caetrust.data import airfrans_manifest as am
    from caetrust.data.airfrans_tensors import write_cache
    from caetrust.train.airfrans_train import TrainConfig, train_member

    want = json.loads((repo / "manifests" / "airfrans.json").read_text())["zip_sha256"]
    zip_path = WORK / "Dataset.zip"
    if not any(RAW.rglob("manifest.json")):
        subprocess.run(["curl", "-L", "-C", "-", "-o", str(zip_path), am.URL], check=True)
        got = sha256_file(zip_path)
        if got != want:
            raise SystemExit(f"sha256 mismatch: got {got}, want {want}")
        print("SHA256 OK", got, flush=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(RAW)
        zip_path.unlink()
    root = find_dataset_root(RAW)
    names = train_names(root)
    cache, ckpt = CACHE, CKPT
    if smoke:
        import torch

        dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        print("SMOKE device", dev, "torch", torch.__version__, "cuda", torch.version.cuda, flush=True)
        names, epochs = names[:20], 1
        cache, ckpt = WORK / "cache_smoke", WORK / "ckpt_smoke"
    if not (cache / "cache.json").exists():
        write_cache(root, names, cache)

    out = ckpt / f"member_{member}"
    out.mkdir(parents=True, exist_ok=True)
    over = [f"cache_dir={cache}", f"ckpt_dir={out}", f"seed={member}", f"epochs={epochs}", "ckpt_every=1"]
    with hydra.initialize_config_dir(version_base=None, config_dir=str(repo / "configs")):
        raw = hydra.compose("train/airfrans", overrides=over + ["names_train=[x]"])
    d = OmegaConf.to_container(raw, resolve=True)
    d["names_train"] = names
    cfg = TrainConfig(**d)
    for e in range(1, epochs + 1):  # resumes from last.pt, saves it after every epoch
        summ = train_member(cfg, stop_after_epoch=e)
        print(f"EPOCH {e} loss {summ['final_train_loss']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
