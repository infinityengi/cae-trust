# cae-trust

**Neural surrogates for simulation that know when to call the solver, and a measured account of when they don't.**

A small ensemble of networks predicts a simulation result in a fraction of the solver time. A calibrated gate keeps the
predictions it can vouch for and sends the rest back to CalculiX or OpenFOAM. This repository measures how
many solver hours that saves, how often a kept answer is wrong, and where the method fails.

![Each bracket design is scored, then accepted or sent to the solver](docs/figures/gate-demo.gif)

[Technical report](docs/report/report.pdf) | [Slides](docs/report/slides.pdf) |
[87-second video](docs/media/cae-trust.mp4) | Interactive page: open `docs/index.html` in a browser

## Result on the bracket

The part is a steel L-bracket with seven parameters. All 450 designs were solved with CalculiX. The gate is
set to a target: with 95 % confidence, at most 10 % of kept designs have a stress error above 5 %. The 15 runs
below check that target by experiment; it is not a proven guarantee.

| Test designs | Kept by the gate | Wrong among kept | 90 % interval coverage |
|---|---:|---:|---:|
| Like the training designs | 99 % (97-100) | 0 % | 90 % |
| Rotated load, outside training | 26 % (0-64) | 20 % (0-50) | 91 % |
| Thin plate, outside training | 79 % (48-96) | **72 % (50-92)** | 25 % |

Mean and range over 15 runs (3 training seeds, 5 data splits). "Wrong" means a stress error above 5 %.
One run kept no rotated load, so that error is averaged over 14 runs.

- **On familiar designs the target was met**, but the test is easy: without a gate, none were wrong either. Keeping
  them saved 3.2 of 3.2 solver hours per run.
- **Most rotated loads went to the solver.** The networks disagree there, so the interval widens.
- **Most thin plates were missed.** The networks agree on stresses that are too low. The target only covers
  designs like the calibration set. A range check on the inputs should run before the gate.
- Over the mixed pool, wrong answers fell from 21 % to 11 %. The gate avoided 6.0 of 7.4 solver hours, partly by
  keeping wrong thin plates. One third of that pool is shifted on purpose, so these numbers describe this test only.

![Share of designs kept correctly, kept but wrong, or sent to the solver](docs/figures/f10-bracket-outcomes.png)

![Von Mises stress on one design from each group](docs/figures/f7-bracket-stress.png)

## Result on airfoils

![Particles following the solver flow and the predicted flow past an airfoil](docs/figures/flow-particles.gif)

*Particles in the steady flow at 14.7°, the steepest official test case. Left: OpenFOAM. Right: five networks.*

Twenty Transolver networks were trained on AirfRANS, 98 GPU hours in total. Five were tested on the official 200
cases, where they reproduce the flow. The other fifteen form three ensembles for the gate study, and **the gate accepted none of
their designs**. The limit, set in advance, is a lift error of 0.02 at the 95th percentile. These ensembles reach about 0.09.

| Surrogate, same gate and data | Lift error, 95th percentile | Accepted | Solver hours saved, 200 designs |
|---|---:|---:|---:|
| Transolver ensembles (planned study) | 0.088 | **0 %** | -16 (-35 with training) |
| Regression on the design inputs (follow-up) | 0.0034 | 99.5 % | 92 of 92 |

Mean over 15 runs. Hours apply one measured mean solve time to every design and exclude the 368 training solves, about 170 hours.
Network time covers inference only, not reading the mesh or integrating forces, so the network cost is slightly understated.

- **Ranking is not accuracy.** On the official test, the five networks rank lift almost perfectly (correlation 0.996), yet
  the 95th percentile of their lift error is 0.14.
- **Drag fails at the wall.** In a sample of 40 designs and one ensemble, predicted friction is about ten times too high. A loss on wall shear stress is the next thing to try.
- **The regression was added after the network result was known.** It predicts lift and drag only, not the flow, and the gate still
  accepts a few errors above the limit, up to 0.05.
- **Live fallback worked.** Over all runs the regression deferred only three different designs. OpenFOAM solved them again in 1.8 hours
  and matched the dataset, with lift differences below 0.001. The designs deferred by the networks were not solved again.

![Vorticity and streamlines, solver beside networks](docs/figures/flow-vorticity.png)

![Lift error of the networks and the regression](docs/figures/f12-airfrans-lift-error.png)

![Training loss of all twenty networks](docs/figures/f11-airfrans-training.png)

More pictures, including the worst case, are in the [report](docs/report/report.pdf).

## Status

| Track | State |
|---|---|
| Bracket, CalculiX | Complete: data, study, live fallback, report |
| Airfoil solver, OpenFOAM | Verified: 5 of 5 AirfRANS cases reproduced within tolerances fixed in advance |
| Airfoil surrogate, Transolver | Complete, negative result: 20 networks trained, no design accepted, drag not usable |
| Airfoil regression | Complete, exploratory: passes the gate for lift |

## How it works

![Pipeline from design to accepted answer or solver](docs/figures/f1-pipeline.png)

1. Five networks predict the result. Their spread is the raw doubt.
2. Split-conformal calibration scales that spread into a 90 % interval on held-out designs.
3. A Clopper-Pearson test picks the widest interval the gate may keep.
4. Kept designs use the prediction. The others are solved in a container, and a ledger records the hours.

## Try it

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). This part runs on a CPU, without a solver.

```bash
uv sync
uv run caetrust bench synthetic
uv run pytest -q
```

Redraw the figures, report and slides from the stored results:

```bash
uv run python -m caetrust.report.figures --out docs/figures
uv run --with typst python scripts/media/build_docs.py
```

## Reproduce the bracket study

The solver step needs Docker or Apptainer and about 17 solver-hours of CPU work. It can be interrupted and resumed.

```bash
bash scripts/docker-build.sh calculix
uv run python -m caetrust.data.bracket build --out DATA --workers 10 --refine \
  --solver "ITERATIVE CHOLESKY" --timeout 2700
uv run python -m caetrust.bracket_study --data DATA --out results/bracket-study.json
uv run caetrust demo bracket --data DATA --seed 0    # solves every deferred design again
```

Each result file records its Git commit, machine type and data checksum. Those commits belong to the private
development history, which is published here as a single commit.

## Reproduce the airfoil study

Training needs a GPU with 48 GB, about 98 hours, and the AirfRANS dataset. `scripts/workstation/` holds the launcher and the evaluation.
The exact training list and the five calibration/test splits are in `manifests/`. After training, everything runs on a CPU:

```bash
uv run python scripts/workstation/evaluate_ensembles.py m5 --out EVAL
uv run python -m caetrust.airfrans_regression --data DATASET --study EVAL --train-names manifests/airfrans-m5-train.json --out GP
uv run python -m caetrust.study --predictions GP/airfrans-gp.npz --costs GP/costs.json --splits manifests/airfrans-m5-splits.json --out GP/study
uv run python scripts/media/flow_fields.py predict --data DATASET --ckpt CKPT --work WORK
uv run python scripts/media/flow_fields.py draw --data DATASET --work WORK --out docs/figures
```

## Limits

- Peak stress is not mesh-converged: it was 3.3 % below the finest mesh in the mesh study. Errors are measured
  against the solver at the study mesh, not against the exact stress.
- Each shifted group has 25 designs, so its percentages are coarse.
- Solve times were measured with 10 solves in parallel, which inflates the hours saved.
- The bracket is a small, linear problem. It demonstrates the method, not production performance.

## Repository

| Path | Contents |
|---|---|
| `src/caetrust/` | Library: data, models, calibration, gate, solvers, figures |
| `docker/` | CalculiX, OpenFOAM and training images |
| `results/` | Measured results behind the numbers above |
| `docs/SPEC.md` | Scientific specification and acceptance rules |
| `scripts/` | Container builds, cluster and workstation launchers, media |

## Licence

Code is Apache-2.0. The Barlow fonts in `docs/fonts` use the SIL Open Font License. The airfoil figures are
made from the [AirfRANS](https://github.com/Extrality/AirfRANS) dataset (Bonnet et al., 2022), available under the ODbL. The dataset itself is not
redistributed. OpenFOAM and CalculiX (GPL) are called only as separate programs in containers.
