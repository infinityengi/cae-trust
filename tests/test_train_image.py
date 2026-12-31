"""Static checks of the GPU training image recipe and its export script (no docker)."""

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "docker" / "train.Dockerfile"
EXPORT = ROOT / "scripts" / "train" / "export-train-image.sh"


def _lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text().splitlines()]


def test_no_latest_and_pinned_base():
    text = DOCKERFILE.read_text()
    assert ":latest" not in text
    froms = [ln for ln in _lines(DOCKERFILE) if ln.upper().startswith("FROM ")]
    assert froms
    assert re.search(r"pytorch/pytorch:\S+-cuda12\.6-cudnn9-runtime", froms[0])


def test_noninteractive_and_env():
    text = DOCKERFILE.read_text()
    assert "DEBIAN_FRONTEND=noninteractive" in text
    assert "MPLBACKEND=Agg" in text
    assert "WORKDIR /app" in text


def test_no_entrypoint():
    assert not [ln for ln in _lines(DOCKERFILE) if ln.upper().startswith("ENTRYPOINT")]


def test_copies_lock_files_and_cuda_torch():
    text = DOCKERFILE.read_text()
    assert re.search(r"COPY\s+pyproject\.toml\s+uv\.lock", text)
    assert "uv sync --frozen --no-dev" in text
    assert "download.pytorch.org/whl/cu126" in text


def test_export_script():
    assert os.access(EXPORT, os.X_OK)
    text = EXPORT.read_text()
    assert "set -euo pipefail" in text
    assert "caetrust-train:dev" in text
    outs = re.findall(r"\.local/\S*", text)
    assert outs
    assert not re.search(r"(?<![\w./])(/tmp|/home|~)/", text)
    assert "OUT=.local/train" in text
