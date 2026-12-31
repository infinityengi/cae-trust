"""Launcher scripts under scripts/train: static checks plus a CPU check of the colab helpers."""

import ast
import hashlib
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "scripts" / "train"


def _sbatch(text):
    return [ln for ln in text.splitlines() if ln.startswith("#SBATCH")]


def test_slurm_directives():
    text = (TRAIN / "train.slurm.sh").read_text()
    joined = "\n".join(_sbatch(text))
    for need in ("--partition=c23g", "--gres=gpu:1", "--cpus-per-task=24", "--time=12:00:00"):
        assert need in joined
    for bad in ("~", "$HOME", "$WORK", "$HPCWORK", "--account", "-A "):
        assert bad not in joined
    for var in ("CAETRUST_CACHE", "CAETRUST_CKPT", "MEMBER", "EPOCHS"):
        assert var in text
    assert "uv run python -m caetrust.train.airfrans_train" in text
    for ov in ("cache_dir=", "ckpt_dir=", "seed=", "epochs="):  # Hydra keys are top level
        assert ov in text


def test_slurm_no_host_or_user():
    text = (TRAIN / "train.slurm.sh").read_text()
    assert "/home/" not in text
    assert not re.search(r"\b(om|rwth|claix\d*|[a-z]{2}\d{6})@", text)
    assert "hostname" not in text
    assert "$USER" not in text and "whoami" not in text


def test_colab_run_static():
    src = (TRAIN / "colab_run.py").read_text()
    tree = ast.parse(src)
    std = set(sys.stdlib_module_names)
    for node in tree.body:
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or ""]
        else:
            continue
        for m in mods:
            assert m.split(".")[0] in std, m
    for line in src.splitlines():
        low = line.lower()
        if "token" in low or "credential" in low:
            code = line.split("#", 1)[0].lower()
            assert "token" not in code and "credential" not in code, line
            assert "not" in low, line
    assert "https://" not in src
    assert "/content/ckpt" in src and "EPOCH" in src


def test_readme_mentions_commands():
    text = (TRAIN / "README.md").read_text()
    for need in (
        "$HPCWORK",
        "login node",
        "rehears",
        "timing",
        "sbatch",
        "--dependency=afterany",
        "SUMMARY.json",
        "colab run",
        "--gpu A100",
        "colab download",
        "colab usage",
        "50",
        "~/data/datasets/cae-trust/airfrans/train/",
    ):
        assert need in text, need


def test_colab_helpers_on_synthetic_cases(tmp_path):
    from caetrust.data.airfrans_fixture import write_case, write_manifest

    names = [
        "airFoil2D_SST_40.000_-2.000_3.000_4.000_10.000",
        "airFoil2D_SST_50.000_1.000_2.000_3.000_9.000",
    ]
    for n in names:
        write_case(tmp_path / "ds", n, n_wall=20, n_layers=4)
    write_manifest(tmp_path / "ds", {"full_train": names})
    spec = importlib.util.spec_from_file_location("colab_run", TRAIN / "colab_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    man = tmp_path / "ds" / "manifest.json"
    assert mod.sha256_file(man) == hashlib.sha256(man.read_bytes()).hexdigest()
    assert mod.train_names(tmp_path / "ds") == names
