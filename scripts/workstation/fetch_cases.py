"""Fetch only the named AirfRANS case folders from the official zip, using HTTP Range requests.

The zip is 10 GB; the 4 acceptance cases are ~15 MB each. Only the zip's central directory and the
bytes of the named cases are downloaded (~60 MB in total). Each case is checked against
scripts/workstation/cases.sha256.json (computed on the laptop from the dataset it extracted).
Re-runnable: a case that is already present and matches its sha256 is skipped.

usage: uv run python scripts/workstation/fetch_cases.py NAMES_FILE DEST
Exit codes: 0 ok, 1 a case failed its check, 3 the server does not honour Range (use the scp fallback).
"""

from __future__ import annotations

import io
import json
import sys
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

URL = "https://data.isir.upmc.fr/extrality/NeurIPS_2022/Dataset.zip"
ZIP_BYTES = 10_029_067_577  # manifests/airfrans.json zip_bytes
BLOCK = 1 << 20
CHECKS = Path(__file__).with_name("cases.sha256.json")


class NoRange(RuntimeError):
    """The server answered a Range request with something other than 206."""


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file; `get(start, end)` returns bytes [start, end] inclusive."""

    def __init__(self, size: int, get: Callable[[int, int], bytes]):
        self.size, self.get, self.pos = size, get, 0
        self._blk: tuple[int, bytes] | None = None

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def _block(self, i: int) -> bytes:
        if self._blk is None or self._blk[0] != i:
            lo = i * BLOCK
            self._blk = (i, self.get(lo, min(lo + BLOCK, self.size) - 1))
        return self._blk[1]

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        done = 0
        while done < n:
            i, off = divmod(self.pos, BLOCK)
            chunk = self._block(i)[off : off + (n - done)]
            if not chunk:
                break
            b[done : done + len(chunk)] = chunk
            done += len(chunk)
            self.pos += len(chunk)
        return done


def http_get(url: str) -> Callable[[int, int], bytes]:
    def get(start: int, end: int) -> bytes:
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            status = getattr(resp, "status", None) or resp.getcode()
            if status != 206:
                raise NoRange(f"server answered {status} to a Range request")
            return resp.read()

    return get


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return int(resp.headers["Content-Length"])


def sample_sha256(case_dir: Path) -> str:
    """Same recipe as caetrust.data.airfrans_manifest.sample_sha256 (file name, then bytes, sorted)."""
    import hashlib

    h = hashlib.sha256()
    for f in sorted(p for p in Path(case_dir).iterdir() if p.is_file()):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def fetch_cases(names: list[str], dest: Path, rf: RangeFile, checks: dict) -> list[str]:
    """Extract each named case into dest/<name>/; return the names whose sha256 check failed."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    bad: list[str] = []
    with zipfile.ZipFile(rf) as zf:
        members: dict[str, list[zipfile.ZipInfo]] = {n: [] for n in names}
        for info in zf.infolist():
            parts = PurePosixPath(info.filename).parts
            if info.is_dir() or len(parts) < 2:
                continue
            case = parts[-2]
            if case in members:
                members[case].append(info)
        for name in names:
            want = checks.get(name, {}).get("sha256")
            out = dest / name
            if out.is_dir() and want and sample_sha256(out) == want:
                print(f"skip {name}: already present and verified")
                continue
            if not members[name]:
                print(f"FAIL {name}: not in the zip", file=sys.stderr)
                bad.append(name)
                continue
            out.mkdir(parents=True, exist_ok=True)
            for info in members[name]:
                (out / PurePosixPath(info.filename).name).write_bytes(zf.read(info))  # CRC-checked
            got = sample_sha256(out)
            if want is None or got != want:
                print(f"FAIL {name}: sha256 {got} != {want}", file=sys.stderr)
                bad.append(name)
            else:
                print(f"ok {name}: {len(members[name])} files, sha256 verified")
    return bad


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    names = [n.strip() for n in Path(argv[0]).read_text().splitlines() if n.strip()]
    checks = json.loads(CHECKS.read_text())
    try:
        size = remote_size(URL)
        if size != ZIP_BYTES:
            print(f"FAIL: remote size {size} != expected {ZIP_BYTES}", file=sys.stderr)
            return 1
        bad = fetch_cases(names, Path(argv[1]), RangeFile(size, http_get(URL)), checks)
    except NoRange as e:
        print(f"{e}; use the scp fallback in scripts/workstation/README.md", file=sys.stderr)
        return 3
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
