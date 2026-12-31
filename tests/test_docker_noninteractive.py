"""L14: an apt install without DEBIAN_FRONTEND=noninteractive can hang a build on a tzdata prompt."""

import re
from pathlib import Path

DOCKER_DIR = Path(__file__).resolve().parents[1] / "docker"


def _installs_with_apt(text: str) -> bool:
    return re.search(r"apt(-get)?\s+install", text) is not None


def _noninteractive(text: str) -> bool:
    return re.search(r"DEBIAN_FRONTEND[= ]\s*noninteractive", text) is not None


def test_every_apt_dockerfile_is_noninteractive():
    offenders = [
        p.name
        for p in sorted(DOCKER_DIR.glob("*.Dockerfile"))
        if _installs_with_apt(p.read_text()) and not _noninteractive(p.read_text())
    ]
    assert offenders == [], f"set DEBIAN_FRONTEND=noninteractive before apt in: {offenders}"


def test_detector_flags_a_bare_apt_install():
    assert _installs_with_apt("RUN apt-get install -y tzdata")
    assert not _noninteractive("RUN apt-get install -y tzdata")
    assert _noninteractive("ENV DEBIAN_FRONTEND=noninteractive\nRUN apt-get install -y x")
