"""Command-line entry point."""

import argparse
from pathlib import Path

from caetrust import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="caetrust", description=__doc__)
    parser.add_argument("--version", action="version", version=f"caetrust {__version__}")
    sub = parser.add_subparsers(dest="command")
    bench = sub.add_parser("bench", help="run a benchmark")
    bsub = bench.add_subparsers(dest="bench_cmd", required=True)
    syn = bsub.add_parser("synthetic", help="synthetic regression benchmark")
    syn.add_argument("--seed", type=int, default=None)
    syn.add_argument("--out", default=None)
    demo = sub.add_parser("demo", help="run a demo")
    dsub = demo.add_subparsers(dest="demo_cmd", required=True)
    brk = dsub.add_parser("bracket", help="bracket trust pipeline with live ccx fallback")
    brk.add_argument("--data", default=None)
    brk.add_argument("--seed", type=int, default=None)
    brk.add_argument("--out", default=None)
    brk.add_argument("--workers", type=int, default=None)
    args = parser.parse_args(argv)
    if args.command == "bench":
        return _bench_synthetic(args.seed, args.out)
    if args.command == "demo":
        return _demo_bracket(args.data, args.seed, args.out, args.workers)
    parser.print_help()
    return 0


def _bench_synthetic(seed: int | None, out: str | None) -> int:
    from caetrust.bench import run_synthetic
    from caetrust.config import load
    from caetrust.store.leaderboard import append_row

    cfg = load([] if seed is None else [f"seed={seed}"])
    row = run_synthetic(cfg)
    path = out if out is not None else str(cfg.out)
    append_row(Path(path), row)
    print(
        f"synthetic seed={row['seed']} coverage={row['uq']['coverage']:.3f} "
        f"risk={row['gate']['risk']:.3f} accept={row['gate']['accept_rate']:.3f} "
        f"hours_saved={row['gate']['hours_saved']:.1f} -> {path}"
    )
    return 0


def _demo_bracket(data: str | None, seed: int | None, out: str | None, workers: int | None) -> int:
    from caetrust import bracket_demo
    from caetrust.config import load
    from caetrust.store.leaderboard import append_row

    ov = []
    if data is not None:
        ov.append(f"data.path={data}")
    if seed is not None:
        ov.append(f"seed={seed}")
    if workers is not None:
        ov.append(f"fallback.workers={workers}")
    cfg = load(ov, config_name="bracket")
    row = bracket_demo.run_bracket_demo(cfg, bracket_demo.ccx_fallback(cfg))
    path = out if out is not None else str(cfg.out)
    append_row(Path(path), row)
    g, u = row["gate"], row["uq"]
    rec = bracket_demo.fallback_recipe(cfg)
    ms = "t/3" if rec["mesh_size"] is None else f"{rec['mesh_size']:g}"
    split = "/".join(f"{float(f):g}" for f in cfg.data.fractions)
    print(
        "\n".join(
            [
                "SUMMARY",
                f"seed: {row['seed']}  dataset: {row['dataset']}  members: {row['members']}",
                f"accept rate: pool {g['accept_rate']:.3f}  in-dist {g['accept_rate_in']:.3f}",
                f"defer rate: thin {g['defer_rate_thin']:.3f}  rotated {g['defer_rate_rotated']:.3f}",
                f"risk (in-dist accepted): {g['risk']:.3f}  risk (all accepted): {g['risk_all']:.3f}",
                f"final violation rate: {g['final_violation_rate']:.3f}",
                f"gate: eps {g['eps']:g}  delta {g['delta']:g}  eta {g['eta']:g}  split {split}",
                f"resolve max rel diff: {g['resolve_max_rel_diff']:.3e}",
                f"fallback: mesh {ms}  refine {rec['refine']}  solver {rec['solver'] or 'default'}  "
                f"timeout {rec['timeout_s']:g} s",
                f"tau: {g['tau']:.4g}  tau_crc: {g['tau_crc']:.4g}",
                f"coverage: in-dist {u['coverage']:.3f}  shifted {u['coverage_shifted']:.3f}",
                f"deferred: {g['n_deferred']}/{g['n_pool']}  resolved: {g['n_resolved']}",
                f"hours saved: {g['hours_saved']:.3f}  (k=1 {g['hours_saved_k1']:.3f}, "
                f"k=10 {g['hours_saved_k10']:.3f})",
                f"row: {path}",
            ]
        )
    )
    return 0
