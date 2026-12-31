# cae-trust specification

## Intent
Neural surrogates for CFD and FEM answer in milliseconds, but nobody downstream can tell when an
answer is wrong. NVIDIA's 2026 UQ study (arXiv 2609.25430) found that ensemble uncertainty only
loosely tracks error and is overconfident until rescaled. It lists conformal prediction under shift as
future work. cae-trust closes that loop. It wraps published surrogates in an ensemble and calibrates
their uncertainty with split-conformal prediction. A gate keeps confident predictions and re-runs the
real solver for the rest. The result is one honest number: **solver hours saved while the accepted
designs stay within a stated error.**

## Goals
1. **A tested trust library** (`caetrust.uq`, `calib`, `gate`, `metrics`) that works with any surrogate:
   ensemble aggregation, split, normalised and CQR conformal intervals, a risk-controlled gate,
   and the metrics below.
2. **A structural track that runs end to end on the laptop.** A parametric gmsh bracket solved with
   CalculiX, a small surrogate ensemble, conformal intervals on peak von Mises stress and maximum
   displacement, and a live CalculiX fallback. This is the first complete demo.
3. **An aerodynamic track on AirfRANS.** Reproduce the published Transolver baseline, train a 5-member
   ensemble, add conformal intervals on C_L and C_D and a live OpenFOAM v2112 fallback, and produce
   the headline.
4. **Headline:** solver hours saved at 95th-percentile |ΔC_L| ≤ 0.02 among accepted AirfRANS designs,
   with the realised accept rate on in-distribution designs and the deferral rate on shifted designs.
   It is reported whatever the numbers turn out to be.
5. **Portfolio deliverables:** README with GIF, architecture diagram, 4–8 page report, figures F1–F8,
   60–90 s video, 8–10 slides, locally built Pages-ready site (no publishing).

## Non-goals
- New surrogate architectures, or beating published accuracy.
- Live 3D CFD fallback for cars. DrivAerML is replay-only (stretch).
- Simultaneous (whole-field) coverage guarantees. Field uncertainty is pointwise and labelled that way.
- Production-grade job orchestration. The solver queue is a local process pool / Slurm array.

## Anti-goals (a failure even if it runs)
- Any threshold, τ or calibration fitted on the test split.
- A headline quoted without its error level, its δ, and the split it was measured on.
- Hiding a negative result. If uncertainty doesn't track error under shift, the report says so with
  the numbers.
- Geometry leakage between splits (the same airfoil family or bracket design in calibration and test).
- Committing dataset samples, or code from non-commercial-licensed projects.

## Constraints
- **Inputs:** public data and open-source tools only.
- **Data:** `$CAETRUST_HDD/data/<name>/` with a manifest (ids + sha256) in `manifests/`.
  AirfRANS archive 10,029,067,577 bytes (ODbL). DrivAerML surface subset only, after a dry-run size check (CC BY-SA 4.0).
- **Licenses:** cae-trust is Apache-2.0. OpenFOAM and CalculiX (GPL) run only in containers or
  subprocesses. Not used: SMART, DrivAerNet++, SHIFT-Crash, AB-UPT code.
- **Stack:** Python 3.12, uv, ruff, pytest, Hydra configs, Docker images (Apptainer `.sif` built from
  the same Dockerfiles for CLAIX), PyTorch from M2. Versions are pinned in `uv.lock`
  and the Dockerfiles.

## Design
**Package `caetrust`:**

| Module | Responsibility |
| --- | --- |
| `data` | Dataset adapters (synthetic, bracket, AirfRANS, DrivAerML), manifests, group splits |
| `geometry` | NACA 4-digit generator, parametric bracket (gmsh OCC) |
| `models` | Surrogate wrappers (MLP, Transolver) behind one `predict(x) -> members × outputs` interface |
| `uq` | Ensemble aggregation (mean, member std, sample-wise propagation to integrals) |
| `calib` | Split, normalised (score \|y−μ\|/σ) and CQR conformal; finite-sample quantile |
| `gate` | Threshold selection on the calibration split (learn-then-test with a Clopper-Pearson bound; CRC alongside), accept/defer |
| `metrics` | Coverage, width, Spearman(σ,\|e\|), AUSE, AURC, risk–coverage curve, OOD AUROC |
| `solvers`, `queue` | CalculiX and OpenFOAM case builders, container runners, result parsers; a local pool or Slurm array |
| `fem` | Own linear-elastic FEM (tet10 or hex8), checked against CalculiX |
| `store`, `report` | Run provenance, `results/leaderboard.jsonl`, cost ledger, figures |

**Splits:** train / calibration / test, plus a shifted test set per track, split by geometry family
(group split). Calibration is never used for training or model selection.

**Gate:** score s(x) = the conformal half-width of the decision quantity. Candidate thresholds are the
calibration-score quantiles at accept fractions 5 %, 10 %, …, 100 %, tested in that order (fixed-sequence
learn-then-test). τ is the last candidate before the first one whose Clopper-Pearson upper bound
(confidence 1−η, η = 0.05) on P(|e| > ε | s ≤ τ), computed on the calibration split, exceeds δ
(δ = 0.05 for AirfRANS, δ = 0.1 for the bracket). Candidates that accept fewer than
n_min = ⌈ln η / ln(1−δ)⌉ calibration points (29 at δ = 0.1, 59 at δ = 0.05) are skipped: their bound
exceeds δ even with zero errors, so they could only stop the scan. Skipping depends on the scores alone,
so it does not bias the scan. (Dec 30: because the thresholds are quantiles of the calibration
scores, the bound is a design target checked by experiment, not a proven guarantee.) If no remaining candidate passes, everything is deferred. (Found in M1 with a
one-point first candidate, and again in M2 planning: with ~100 calibration designs the 5 % candidate holds
5 points.) Accepted designs keep the surrogate answer; deferred ones go to the solver and the solver's
answer replaces it.

**Cost model:** H_saved = N·c_solver − (N_defer·c_solver + N·c_surr), with c_solver measured on the
machine that runs the fallback. A second row subtracts training cost amortised over K = 1 and K = 10
studies.

**Leaderboard row:** `{run_id, git_sha, dirty, container_digest, dataset, split, seed, model,
members, metrics{...}, uq{coverage, width, spearman, ause}, gate{eps, delta, eta, tau, accept_rate,
risk, hours_saved}}`.

## Evaluation protocol
- **Scalars:** R², relative and absolute error, Spearman ρ of the prediction. **Fields:** area-weighted
  relative L1/L2.
- **Intervals:** coverage and mean width at α = 0.1 and 0.05; reliability plot.
- **Error tracking:** Spearman(σ,|e|), AUSE, AURC, OOD AUROC, per family and in-dist vs shifted.
- **Baselines:** single model, raw-σ threshold (uncalibrated), always solve, never solve. MC dropout
  is optional.
- **Ablations:** ensemble size M ∈ {1,3,5}; calibration size {25,50,100,200}; normalised vs absolute
  score; per-family vs pooled calibration.
- **Statistics:** at least 3 seeds × 5 random calibration/test re-splits, bootstrap 95 % CIs.
- **AirfRANS reference numbers** (Transolver): volume MSE and surface MSE of z-scored fields 0.0037 and
  0.0142, C_L rel. error 0.1030, Spearman ρ_L 0.9978. The Transolver README says the paper's "Relative L2"
  is a typo: the reported numbers are MSE, as in the AirfRANS paper.
- **Reporting rule** (2026-12-17; replaces a pass/fail tolerance because the schedule is reduced
  to fit the free Colab budget): the single-model result is reported next to the Transolver reference on
  the official full test split (200 cases; volume MSE 0.0037, surface MSE 0.0142, ρ_L 0.9978, C_L rel.
  error 0.1030; MSE of z-scored fields, as the Transolver README states), together with the schedule used
  (epochs E of the reference 398, model size) and the label "reduced-budget reproduction". No claim of
  matching the paper. Sanity gate only, to show the model learned: all metrics finite, volume MSE <= 0.02
  and ρ_L >= 0.9.

## Fixed decisions
- Order: trust library → bracket track → AirfRANS → local presentation. DrivAerML is optional.
- Bracket track (2026-12-14, M2 plan): gate on σ_vm,max (max over integration points) with ε = 5 %
  relative error, δ = 0.1, η = 0.05; in-distribution split 200/100/100. Initial ranges (checked by the
  pilot): L 0.06–0.10 m, H 0.04–0.08 m, W 0.02–0.04 m, t 4–8 mm, fillet 3–8 mm, hole 6–12 mm,
  θ ±15°; shifted = 25 thin (t 2.5–3.5 mm) + 25 rotated (θ 30–45°); F = 200 N, steel.
- Bracket label mesh (2026-12-14): σ_vm,max is computed on global h = t/3 plus local fillet/hole
  refinement h_f = min(r, d/2, t)/7. Known limit: the peak converges slowly (observed order about 0.6), so the label
  sits several percent below the Richardson-extrapolated value (about 8 % at nominal, estimated; the pilot
  reports the measured gap). The gate's ε is error against this solver label, not against the converged stress.
- AirfRANS re-solve (2026-12-15, M3 plan): k-ω SST, as the dataset names and the NACA_simulation generator show; the pilot also runs SA on one case as a contrast. The fallback uses the dataset recipe
  (NACA_simulation 2dbf00c, its params.yaml, 16 MPI ranks, 20k iterations or 40k when |AoA| > 10°). Tolerance, stated
  before any re-solve: |ΔC_L| ≤ 0.005 and |ΔC_D|/C_D ≤ 2 % against C_L, C_D from the airfrans definition on the dataset
  files.
- Run records (2026-12-15): every leaderboard row, solver summary and training summary carries the host
  (`caetrust.store.host`: machine label, CPU, cores, RAM, GPU, Docker limits, Slurm) and the resources used (wall, CPU
  time, peak RSS, ranks or workers), so speed and quality can be compared across machines. No hostnames or user paths.
