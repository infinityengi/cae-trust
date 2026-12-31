#import "data.typ": *
#set document(title: "Calibrated solver fallback for neural CAE surrogates", author: "Om Prakash Sahu")
#set page(paper: "a4", margin: (x: 22mm, y: 20mm), numbering: "1")
#set text(font: "Libertinus Serif", size: 10pt, fill: ink, lang: "en")
#set par(justify: true, leading: 0.68em, spacing: 1em)
#set heading(numbering: "1.1")
#show heading: set text(font: "Barlow", stretch: 87.5%, weight: "semibold")
#show heading.where(level: 1): set block(above: 1.7em, below: 0.8em)
#show heading.where(level: 2): set block(above: 1.3em, below: 0.7em)
#show figure.caption: set text(size: 9pt, fill: muted)
#show figure.caption: set align(left)
#show link: set text(fill: accept)
#set table(stroke: none, inset: (x: 6pt, y: 4.5pt))
#set figure(gap: 0.8em)
#let fig(name, cap, w: 100%) = figure(image("/docs/figures/" + name + ".png", width: w), caption: cap)

#par(justify: false, leading: 0.65em)[#text(font: "Barlow", stretch: 87.5%, weight: "semibold", size: 20pt, hyphenate: false)[Calibrated solver fallback for neural CAE surrogates]]
#v(4pt)
#v(-0.5em)
#text(fill: muted)[Technical report for cae-trust, December 2026]
#v(0.8em)

#block(inset: (left: 12pt), stroke: (left: 2pt + accept))[
  *Summary.* A neural surrogate answers a finite element question in microseconds, but it does not say when
  it is wrong. This project calibrates the disagreement of a small network ensemble on held-out designs and
  uses it as a gate: confident answers are kept, the rest go back to the solver. On a parametric steel
  bracket, over #runs runs, the gate kept #M(ens.accept_rate_test, d: 1) of designs from the training
  range, and #M(ens.risk_test, d: 1) of those missed the #pct(P.eps_rel) stress error limit. Outside that
  range the result is mixed. It sent #pct(1 - ens.accept_rate_rotated.mean) of rotated-load designs to the
  solver, but kept #M(ens.accept_rate_thin) of thin-plate designs, of which #M(ens.risk_thin) were wrong. The gate
  is reliable where its calibration data applies and must not be used as the only guard elsewhere.

  On AirfRANS airfoils the same gate accepted *none* of the designs predicted by Transolver ensembles, in all #net-runs runs.
  Their lift errors are too large for the limit of #NP.eps, so the networks save no solver time. They do reproduce the
  flow field. A simple regression on the design inputs, added afterwards, predicts lift well enough to pass.
]

= The question

Design studies run the same solver many times on similar shapes. A surrogate trained on earlier runs can
replace most of those solves, if somebody can say which ones. The usual signal is the spread of an
ensemble of networks. That spread is not an error bar until it is calibrated, and it can stay small on
designs unlike anything in the training set.

This work asks a practical question. *How many solver hours can be saved while the accepted designs stay
within a stated error, and does that limit survive when the designs change?*

Two tracks share the same code. The structural track is an L-bracket solved with CalculiX. The aerodynamic track
(@sec-cfd) uses the AirfRANS airfoil dataset and OpenFOAM, with a neural network that predicts the whole flow field.

#fig("f1-pipeline", [How a design moves through the system. The threshold τ is chosen on calibration designs only.], w: 88%)

= Structural data

== Bracket model

The part is an L-bracket with an inner fillet and a bolt hole, clamped at the back and loaded with 200 N at
the free end. Seven parameters vary: arm lengths, width, thickness, fillet radius, hole diameter and load
angle. Material is linear elastic steel. Each design is meshed with gmsh and solved with CalculiX
#labels.ccx_version. The two outputs are peak von Mises stress and peak displacement.

#figure(
  table(
    columns: (auto, auto, auto, 1fr),
    align: (left, right, left, left),
    table.hline(stroke: 0.8pt + ink),
    [*Group*], [*Designs*], [*Thickness, load angle*], [*Use*],
    table.hline(stroke: 0.4pt + muted),
    [In distribution], [#labels.n_ok_per_kind.at("in")], [4–8 mm, within ±15°], [#P.n_train train, #P.n_cal calibration, #P.n_test test],
    [Thin plate], [#labels.n_ok_per_kind.thin], [2.5–3.5 mm, within ±15°], [shifted test only],
    [Rotated load], [#labels.n_ok_per_kind.rotated], [4–8 mm, 30–45°], [shifted test only],
    table.hline(stroke: 0.8pt + ink),
  ),
  caption: [The #labels.n solved designs. All #labels.n_ok solves succeeded.],
)

#fig("f7-bracket-stress", [Von Mises stress for one design from each group, on one colour scale.
  Peak values are the solver's integration-point maxima, so they can exceed the smoothed colours.], w: 88%)

== What the labels mean

Labels come from one mesh rule: element size of a third of the thickness, refined at the fillet and hole.
Displacement is converged on this mesh. Peak stress is not. In the mesh study it was
#pct(pilot.rel_svm_default_vs_finest, d: 1) below the finest mesh and still rising. *Every error in this report is
therefore measured against the solver at this mesh, not against the exact stress.* A separate finite
element code written for this project agrees with CalculiX within 1 % on three reference cases.

The median solve took #solve-min("test") minutes in distribution, #solve-min("rotated") for rotated loads and #solve-min("thin")
for thin plates, whose mesh is finer. Hours in this report add up the measured time of each design. Time was measured with #study.costs.label_workers solves
running side by side at low priority, which makes each solve slower than it would be alone. Saved hours
are inflated by the same factor. Shares of designs are not affected.

= Method

== Ensemble

The ensemble has #P.members multilayer perceptrons with two hidden layers of 64 units. They are trained on the logarithm of both
outputs from different random starts. For a design $x$, their mean is $mu(x)$ and their standard deviation is
$sigma(x)$. Training one ensemble takes about #fix(study.costs.train_h_per_ensemble * 3600, 0) s on a CPU.

== Conformal interval

On the calibration designs, the scaled error $|y - mu| slash sigma$ is computed for log stress. Its
finite-sample 90 % quantile $hat(q)$ gives the interval $mu plus.minus hat(q) sigma$. If new designs are
exchangeable with the calibration designs, the interval covers the solver value at least 90 % of the time on average
@angelopoulos. The half-width $s = hat(q) sigma$ is the score used by the gate.

== Gate

A design is kept if $s <= tau$. Candidate thresholds are tested from strict to loose. For each one, a
Clopper-Pearson bound with confidence #pct(1 - P.eta) is placed on the share of kept calibration designs
with error above $epsilon = #pct(P.eps_rel)$. The scan stops at the first candidate whose bound exceeds
$delta = #pct(P.delta)$, and the last passing one becomes $tau$. This follows
fixed-sequence learn-then-test @ltt, with one departure: the candidates are quantiles of the calibration scores, not values
fixed in advance.

The target is precise and limited: with #pct(1 - P.eta) confidence over the draw of calibration data, at
most #pct(P.delta) of kept designs exceed the limit, *for designs drawn like the calibration set*. Because the candidates
depend on calibration scores, and the designs come from a space-filling Sobol sequence instead of independent draws, this is a design
target checked by experiment here, not a proven guarantee. With
$delta$ and $eta$ at these values, at least 29 kept calibration designs are needed before any threshold can pass.

== Cost and statistics

Hours saved are the measured solver hours of the kept designs, minus inference. A wrong answer that is kept also
counts as saved time, so hours must be read together with the error rate. The study
uses #P.training_seeds training seeds and #P.splits random splits, so #runs runs. Tables show the mean and
the range over runs. Splits overlap, so the runs are not independent. No threshold was fitted on a test design.

The #(runs)-run study replays stored solver labels. The live demonstration in @sec-live runs CalculiX again
for each deferred design.

= Results on the bracket

== Accuracy

Inside the training range the median stress error is #M(study.uq.test.median_rel_err, d: 1). It rises to
#M(study.uq.rotated.median_rel_err, d: 1) for rotated loads and #M(study.uq.thin.median_rel_err, d: 1) for thin plates.
In the run shown in @fig-parity, the ensemble underestimates peak stress for all 25 thin plates, which is the unsafe direction.

#fig("f2-bracket-parity", [Surrogate against solver for one run, with 90 % intervals.], w: 82%) <fig-parity>

== What the gate does

#fig("f10-bracket-outcomes", [Outcome for each group, without and with the gate. Red is the failure that matters:
  a wrong answer that was kept.], w: 82%) <fig-outcomes>

#figure(
  table(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    table.hline(stroke: 0.8pt + ink),
    [*Group*], [*Kept*], [*Wrong among kept*], [*90 % interval coverage*],
    table.hline(stroke: 0.4pt + muted),
    [In distribution], R(ens.accept_rate_test, d: 1), R(ens.risk_test, d: 1), R(study.uq.test.coverage90),
    [Rotated load], R(ens.accept_rate_rotated), R(ens.risk_rotated), R(study.uq.rotated.coverage90),
    [Thin plate], R(ens.accept_rate_thin), R(ens.risk_thin), R(study.uq.thin.coverage90),
    table.hline(stroke: 0.8pt + ink),
  ),
  caption: [Gate results: mean and range over #runs runs. Wrong means a stress error above #pct(P.eps_rel). Its mean is taken over the
  runs that kept at least one design: #kept-runs("test"), #kept-runs("rotated") and #kept-runs("thin").],
)

*In distribution, the target is met, but the test is easy.* Keeping everything would also have met the limit:
#M(S.never_solve.risk_test, d: 1) of ungated predictions were wrong. Here the gate mainly confirms that the
surrogate can be trusted.

*Rotated loads are mostly caught.* The networks disagree, the intervals widen, and
#pct(1 - ens.accept_rate_rotated.mean) go to the solver.

*Thin plates are mostly missed.* The networks agree with each other on a wrong answer. The 90 % interval covers the
solver value only #M(study.uq.thin.coverage90) of the time. The gate removes some errors but leaves most.

Across the whole pool of #(P.n_test + P.n_shift.thin + P.n_shift.rotated) designs, wrong answers fall from
#M(S.never_solve.final_violation_rate, d: 1) without a gate to #M(ens.final_violation_rate, d: 1) with it. The
gate avoids #fix(hours.mean, 1) of #fix(study.costs.pool_solver_h.mean, 1) solver hours, partly by keeping wrong thin-plate answers. On the
#P.n_test in-distribution designs alone it saves #fix(hours-test.mean, 1) of #fix(study.costs.test_solver_h.mean, 1) hours. The mixed pool is one-third shifted
by construction, so its numbers describe this test, not a typical design study.

#fig("f4-bracket-error-tracking", [Interval width against actual error for one run. Points in the upper left are
  the dangerous ones: a narrow interval and a large error. Most are thin plates.], w: 62%)

#fig("f8-bracket-hardest", [The largest errors in one run and what happened to them.], w: 48%)

== How strict can the limit be?

#fig("f6-bracket-hours", [Kept in-distribution designs and hours saved on them as the allowed error changes. Training cost is too small
  to separate the two lines.], w: 78%)

Below 5 % allowed error the result depends strongly on the run, and at 1 % the gate keeps nothing.
That is the intended behaviour: when calibration data cannot support the target, everything goes to the solver.

== Which parts matter

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    table.hline(stroke: 0.8pt + ink),
    [*Variant*], [*Kept, test*], [*Kept, thin*], [*Kept, rotated*], [*Wrong in final pool*],
    table.hline(stroke: 0.4pt + muted),
    ..(
      ("ensemble", [Full method]),
      ("raw_sigma", [Fixed rule, no calibration]),
      ("cal_50", [50 calibration designs]),
      ("cal_25", [25 calibration designs]),
      ("members_3", [3 networks]),
      ("ensemble_absolute", [Same interval width everywhere]),
      ("single", [One network]),
      ("never_solve", [No gate]),
    ).map(((k, n)) => (
      n, M(S.at(k).accept_rate_test, d: 1), M(S.at(k).accept_rate_thin), M(S.at(k).accept_rate_rotated),
      M(S.at(k).final_violation_rate, d: 1),
    )).flatten(),
    table.hline(stroke: 0.8pt + ink),
  ),
  caption: [Ablations, mean over #runs runs.],
)

- A score that does not vary between designs cannot reject anything selectively. A single network and a constant
  interval width both keep every shifted design.
- With 25 calibration designs no threshold can pass, because at least 29 are needed. Everything is deferred.
- Three networks keep more rotated loads than five, #M(S.members_3.accept_rate_rotated) against #M(ens.accept_rate_rotated), and leave more
  wrong answers in the pool.
- Scaling the spread by $hat(q)$ does not change the ranking of designs. It makes the score readable as an error;
  the gate's selectivity comes from the ensemble. The fixed rule keeps a design
  if twice its raw spread is below #pct(P.eps_rel), which lets more shifted designs through.

== Live fallback <sec-live>

The demonstration trains an ensemble, sets the gate, and runs CalculiX for each deferred design. In one run it
deferred #live.gate.n_deferred of #live.gate.n_pool designs and all #live.gate.n_resolved solves finished. The new
answers matched the stored labels, with a largest relative difference below 0.1 %.

= Aerodynamic track <sec-cfd>

A fallback solver is useful only if it reproduces the data the surrogate learned from. Five AirfRANS cases @airfrans were
solved again with OpenFOAM from the published recipe. The tolerances were fixed beforehand: #cfd.tol_cl_abs in lift
coefficient and #pct(cfd.tol_cd_rel) in drag. All #cfd.n_pass of #cfd.n_requested passed. The largest differences were
#fix(dcl, 5) in lift and #pct(dcd, d: 2) in drag.

#fig("f9-openfoam-resolve", [Repeated OpenFOAM runs against the dataset. Dashed lines are the tolerances.], w: 78%)

== Networks and training

The surrogate is a Transolver @transolver. It reads the mesh points, the flow speed and the distance to the wall, and predicts velocity,
pressure and turbulent viscosity at every point. Lift and drag are then integrated from the predicted field.
Twenty networks were trained for #five.schedule.epochs epochs each, #fix(training.wall_h_total, 0) hours in total on one RTX 6000 Ada GPU. Five of them use the official
800 training cases. The other fifteen form three ensembles for the trust study, trained on 368 cases so that
separate calibration, test and shifted designs remain.

#fig("f11-airfrans-training", [Training loss of all twenty networks, smoothed over nine epochs. Final losses differ by more than ten times between
  networks that differ only in their random seed.], w: 82%)

== The flow field is learned well

On the #five.split.n_test official test cases, the five-network ensemble has a normalised volume error of #fix(five.metrics.volume, 4) (limit 0.02) and a lift
rank correlation of #fix(five.metrics.rho_l, 3) (minimum 0.90). Both checks were set in advance. This is a reproduction with a reduced
schedule, not a match of the published accuracy.

The pictures use test cases chosen by rule: the steepest angle of attack and the largest lift error.
The simulations are steady, so they show attached and separated shear layers and the wake, not vortices shed over time.

#fig("flow-vorticity", [Vorticity and streamlines at the steepest angle of attack in the test set. The ensemble recovers the separated layer
  and the wake. The speckle around its nose is error: the solver field is smooth there.]) <fig-vorticity>

#fig("flow-worst", [The case with the largest lift error: a thin, cambered airfoil at 14°. The pressure is wrong under the front of the airfoil and in the wake.], w: 88%)

== The lift is not accurate enough, so the gate accepts nothing <sec-airgate>

The limit was fixed before training: a lift error of #NP.eps at the 95th percentile of the accepted designs. On the official test the
ensemble has a median lift error of #fix(q(five-dcl, 0.5), 3) and a 95th percentile of #fix(q(five-dcl, 0.95), 3). Averaging helps the tail but not the typical case: for the first network alone the values are #fix(q(air-dcl, 0.5), 3) and #fix(q(air-dcl, 0.95), 3).

The trust study uses #NP.training_seeds ensembles and #NP.splits splits, each with #NP.n_cal calibration and #NP.n_test test designs, plus #NP.n_shift
designs from an airfoil family left out of training. *In all #net-runs runs no threshold passed, and every design was deferred.* That is the correct
decision. Without a gate, the 95th percentile of the lift error is #fix(net-all.p95_abs_dcl.mean, 3), about four times the limit.
Ranking designs by ensemble spread does not isolate an accurate subset either.

Running the networks and then solving everything costs more than solving alone. Over #NP.n_test designs the balance is
#fix(net.headline.hours_saved_test.no_training.mean, 1) hours without training and #fix(net.headline.hours_saved_test.K1.mean, 1) hours with it. These hours use measured training and five-network inference times, without mesh reading or force integration, and one measured mean of #fix(net.costs.solver_h, 2) hours per OpenFOAM solve.

== Why drag fails

#fig("f13-airfrans-drag-split", [The two parts of drag for #parts.rows.len() calibration designs. Pressure drag scatters around the exact line. Friction drag is far too high.], w: 78%)

Drag has two parts. The friction part depends on how fast the velocity rises within a very thin layer at the wall. The predicted value is typically
#fix(friction-ratio, 0) times too large. A likely reason is that the loss measures velocity, not its slope at the wall, so a small
error close to the surface is divided by a very small distance. A loss term on wall shear stress is the natural next experiment.

== A follow-up: regression on the design inputs <sec-regression>

_This part was added after the result above was known. It was not planned in advance and does not replace it._

If only lift is needed, is a flow field necessary? A Gaussian process was fitted to the lift and drag of the same 368 training designs.
Its eight inputs are speed, angle of attack, thickness and the camber at five chord positions. The gate, limits,
calibration sets and test sets are unchanged.

#figure(
  table(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    table.hline(stroke: 0.8pt + ink),
    [*Surrogate*], [*Lift error, 95th percentile*], [*Accepted, test*], [*Accepted, shifted*],
    table.hline(stroke: 0.4pt + muted),
    [Transolver ensemble], [#fix(net-all.p95_abs_dcl.mean, 3)], [#pct(net.headline.accept_rate.mean, d: 1)], [#pct(net.summary.ensemble.shift.accept_rate.mean)],
    [Regression (follow-up)], [#fix(reg-all.p95_abs_dcl.mean, 4)], [#pct(reg.headline.accept_rate.mean, d: 1)], [#pct(reg.summary.ensemble.shift.accept_rate.mean)],
    table.hline(stroke: 0.8pt + ink),
  ),
  caption: [Mean over #net-runs runs. The error is taken over all #NP.n_test test designs, before any gate.],
)

#fig("f12-airfrans-lift-error", [Lift error of both surrogates on the test and shifted designs of one run each. The shaded band is the limit.], w: 82%)

The regression passes in all #reg.headline.runs_with_p95_le_eps runs, takes under a minute to fit on a CPU, and would avoid #fix(reg.headline.hours_saved_test.K1.mean, 0) of
#fix(NP.n_test * net.costs.solver_h, 0) estimated solver hours. Four limits apply:

- The 368 training solves are not counted for either surrogate. They would cost about #fix(label-h, 0) hours, so the approach pays off
  only when that data already exists or many designs are studied.
- The gate has little left to do, because almost every prediction is already good. It still accepts a few errors above the limit. The largest in the run shown
  is #fix(calc.max(..reg-err), 3). They occur on thin airfoils at high angles of attack.
- All shifted designs were accepted. Most were predicted well, but the gate gives no protection for them.
- It returns two numbers. Pressure, wake and separation still need the network or the solver.

*Live fallback.* Over all runs the regression deferred only #solved.rows.len() different designs. Each was solved again with OpenFOAM, #fix(solved.rows.map(r => r.wall_s).sum() / 3600, 1) hours in total.
All #solved.n_pass agree with the dataset, with a largest lift difference of #fix(solved.max_dcl_abs, 4).

= Limits

- *The error target does not cover shifted designs.* The thin-plate result shows what that means in practice. A check that each
  input lies inside the training range would send every shifted design in this study to the solver. It should run before the gate.
  It would not detect a shift in something that is not an input.
- *The gate has no formal proof here.* Thresholds fixed in advance and independent calibration draws would be needed for one.
- *Each shifted group has only 25 designs*, so its percentages are coarse.
- *Peak stress is mesh dependent.* The surrogate learns the solver at one mesh.
- *Airfoil hours are estimates.* They apply one mean solve time to every design. The networks' airfoil designs were not solved again.
- *The bracket is a small problem.* Seven parameters, linear material and one load case. It demonstrates the method, not
  production performance.
- *Saved hours depend on the machine*, and here on ten solves running at once.

= Conclusion

Calibration turned a vague spread into a rule with a stated error limit, and the rule held for designs like the ones it
was calibrated on. It also gave a measured example of where it fails: when the networks extrapolate
wrongly but still agree, their agreement looks like confidence. A useful gate needs both parts, calibrated uncertainty inside the known
range and a plain range check at its edge.

On airfoils the gate did its job by refusing. The networks reproduce the flow but not the lift to the required accuracy, and high rank
correlation hid that. A small regression meets the lift limit from the same data. The general lesson is to compare a large
network with a simple model on the exact quantity that will be used, before training twenty of them.

= Reproducing the results

```bash
uv sync
uv run python -m caetrust.bracket_study --data DATA --out results/bracket-study.json
uv run python -m caetrust.report.figures --out docs/figures
uv run --with typst python scripts/media/build_docs.py
```

`DATA` is the folder of solved bracket designs. The README explains how to build it. The label file used
here has SHA-256 starting #raw(labels.results_sha256.slice(0, 16)). The study ran at commit #raw(study.provenance.git_sha.slice(0, 10)).

#bibliography("refs.yml", title: "References", style: "ieee")
