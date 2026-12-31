"""AirfRANS fetch (resumable), sha256 manifest, official/family splits and case selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from caetrust.data.airfrans import FAMILIES, CaseParams, dataset_dir

URL = "https://data.isir.upmc.fr/extrality/NeurIPS_2022/Dataset.zip"
ZIP_BYTES = 10_029_067_577  # HEAD request 2026-12-15
ZIP_SHA256 = "6b301d75dee77fc6c7de6e551c44332be4acc84e30b253e9c60cfa756f6c96db"  # manifests/airfrans.json
CHUNK = 8 * 1024 * 1024
_TASKS = {
    "full": ("full_train", "full_test"),
    "scarce": ("scarce_train", "full_test"),
    "reynolds": ("reynolds_train", "reynolds_test"),
    "aoa": ("aoa_train", "aoa_test"),
}


def _status(resp) -> int:
    s = getattr(resp, "status", None)
    return int(s if s is not None else resp.getcode())


def fetch(
    root: Path,
    url: str = URL,
    expected_bytes: int = ZIP_BYTES,
    keep_zip: bool = False,
    urlopen=urllib.request.urlopen,
) -> dict:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    info = root / "fetch.json"
    if info.exists() and (dataset_dir(root) / "manifest.json").exists():
        cached = json.loads(info.read_text())
        if url == URL and cached.get("sha256") != ZIP_SHA256:
            raise RuntimeError("AirfRANS cached sha256 does not match the official release")
        return cached
    zpath, part = root / "Dataset.zip", root / "Dataset.zip.part"
    if not zpath.exists():
        have = part.stat().st_size if part.exists() else 0
        if have > expected_bytes:
            part.unlink()
            have = 0
        if have < expected_bytes:
            req = urllib.request.Request(url)
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urlopen(req) as resp:
                if have and _status(resp) != 206:
                    have = 0  # server ignored Range: restart
                with open(part, "ab" if have else "wb") as f:
                    while chunk := resp.read(CHUNK):
                        f.write(chunk)
        size = part.stat().st_size
        if size != expected_bytes:
            raise RuntimeError(f"size mismatch: got {size} bytes, expected {expected_bytes}")
        part.rename(zpath)
    elif zpath.stat().st_size != expected_bytes:
        raise RuntimeError(f"size mismatch: got {zpath.stat().st_size} bytes, expected {expected_bytes}")
    h = hashlib.sha256()
    with open(zpath, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    if url == URL and h.hexdigest() != ZIP_SHA256:
        raise RuntimeError("AirfRANS zip sha256 mismatch; archive retained, not extracted")
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(root)
    if not keep_zip:
        zpath.unlink()
    rec = {
        "url": url,
        "bytes": expected_bytes,
        "sha256": h.hexdigest(),
        "extracted_to": str(dataset_dir(root)),
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    info.write_text(json.dumps(rec, indent=2))
    return rec


def sample_sha256(case_dir: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in Path(case_dir).iterdir() if p.is_file()):
        h.update(f.name.encode())
        with open(f, "rb") as fh:
            while chunk := fh.read(CHUNK):
                h.update(chunk)
    return h.hexdigest()


def _fetch_info(data_dir: Path) -> dict | None:
    for d in (data_dir, data_dir.parent):
        if (d / "fetch.json").exists():
            return json.loads((d / "fetch.json").read_text())
    return None


def _case_dirs(data_dir: Path) -> list[Path]:
    return sorted(p for p in Path(data_dir).iterdir() if p.is_dir())


def build_manifest(data_dir: Path, workers: int = 8) -> dict:
    data_dir = Path(data_dir)
    dirs = _case_dirs(data_dir)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        shas = list(ex.map(sample_sha256, dirs))
    samples = {d.name: s for d, s in zip(dirs, shas, strict=True)}
    info = _fetch_info(data_dir)
    return {
        "dataset": "airfrans",
        "source_url": info["url"] if info else URL,
        "zip_sha256": info["sha256"] if info else None,
        "zip_bytes": info["bytes"] if info else None,
        "n_samples": len(samples),
        "samples": samples,
        "manifest_sha256": hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest(),
    }


def family_counts(names) -> dict[str, int]:
    out = dict.fromkeys(FAMILIES, 0)
    for n in names:
        out[CaseParams.from_name(n).family] += 1
    return out


def write_manifest(man: dict, full_path: Path, summary_path: Path) -> None:
    full_path, summary_path = Path(full_path), Path(summary_path)
    full_path.parent.mkdir(parents=True, exist_ok=True)
    full_path.write_text(json.dumps(man, indent=1, sort_keys=True))
    split_counts: dict[str, int] = {}
    for cand in (full_path.parent / "manifest.json", full_path.parent / "Dataset" / "manifest.json"):
        if cand.exists():
            split_counts = {k: len(v) for k, v in json.loads(cand.read_text()).items()}
            break
    summary = {k: v for k, v in man.items() if k != "samples"}
    summary["split_counts"] = split_counts
    try:
        summary["family_counts"] = family_counts(man["samples"])
    except ValueError:
        summary["family_counts"] = {}
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def verify(data_dir: Path, full_path: Path) -> list[str]:
    data_dir = Path(data_dir)
    samples = json.loads(Path(full_path).read_text())["samples"]
    bad = []
    for name, sha in sorted(samples.items()):
        d = data_dir / name
        if not d.is_dir() or sample_sha256(d) != sha:
            bad.append(name)
    return bad


def official_split(data_dir: Path, task: str) -> tuple[list[str], list[str]]:
    if task not in _TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {sorted(_TASKS)}")
    man = json.loads((Path(data_dir) / "manifest.json").read_text())
    tr, te = _TASKS[task]
    return list(man[tr]), list(man[te])


def resplit(pool, n_calib: int, seed: int) -> tuple[list[str], list[str]]:
    pool = sorted(pool)
    if not 0 <= n_calib <= len(pool):
        raise ValueError("n_calib out of range")
    rng = np.random.default_rng(seed)
    groups = {f: [n for n in pool if CaseParams.from_name(n).family == f] for f in FAMILIES}
    quota = {f: n_calib * len(g) / len(pool) for f, g in groups.items()} if pool else {}
    take = {f: int(q) for f, q in quota.items()}
    rest = n_calib - sum(take.values())
    for f in sorted(quota, key=lambda f: (-(quota[f] - take[f]), f))[:rest]:
        take[f] += 1
    calib: list[str] = []
    for f in FAMILIES:
        g = groups[f]
        idx = rng.permutation(len(g))[: take.get(f, 0)]
        calib += [g[i] for i in idx]
    cs = set(calib)
    return sorted(calib), [n for n in pool if n not in cs]


def select_pilot(test_names) -> str:
    for n in sorted(test_names):
        p = CaseParams.from_name(n)
        if p.family == "naca4" and p.turbulence == "SST" and 2 <= p.aoa_deg <= 8:
            return n
    raise ValueError("no pilot candidate")


def select_acceptance(test_names, seed: int = 0) -> list[str]:
    pilot = select_pilot(test_names)
    cands = [(n, CaseParams.from_name(n)) for n in sorted(test_names) if n != pilot]
    rules = [
        lambda p: p.family == "naca4" and abs(p.aoa_deg) <= 10,
        lambda p: p.family == "naca5" and abs(p.aoa_deg) <= 10,
        lambda p: p.family == "naca5_reflex" and abs(p.aoa_deg) <= 10,
        lambda p: p.aoa_deg < 0,
        lambda p: abs(p.aoa_deg) > 10,  # 40k iterations
    ]
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for i, rule in enumerate(rules):
        opts = [n for n, p in cands if rule(p) and n not in chosen]
        if not opts:
            raise ValueError(f"no candidate for acceptance rule {i}")
        chosen.append(opts[int(rng.integers(len(opts)))])
    return chosen


def _cli(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="airfrans_manifest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--root", required=True, type=Path)
    f.add_argument("--keep-zip", action="store_true")
    f.add_argument("--manifest-summary", type=Path)
    m = sub.add_parser("manifest")
    m.add_argument("--root", required=True, type=Path)
    m.add_argument("--summary", required=True, type=Path)
    s = sub.add_parser("select")
    s.add_argument("--root", required=True, type=Path)
    a = ap.parse_args(argv)
    root = a.root
    if a.cmd == "select":
        _, test = official_split(dataset_dir(root), "full")
        print(json.dumps({"pilot": select_pilot(test), "acceptance": select_acceptance(test)}, indent=2))
        return 0
    if a.cmd == "fetch":
        info = fetch(root, keep_zip=a.keep_zip)
        summary = a.manifest_summary
    else:
        info, summary = None, a.summary
    if summary is not None:
        data_dir = dataset_dir(root)
        man = build_manifest(data_dir)
        write_manifest(man, root / "manifest.sha256.json", summary)
        out = json.loads(Path(summary).read_text())
        print("SUMMARY")
        print(
            json.dumps(
                {
                    "bytes": info["bytes"] if info else man["zip_bytes"],
                    "sha256": info["sha256"] if info else man["zip_sha256"],
                    "n_samples": out["n_samples"],
                    "split_counts": out["split_counts"],
                    "family_counts": out["family_counts"],
                },
                indent=2,
            )
        )
    elif info:
        print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
