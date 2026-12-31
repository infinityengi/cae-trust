#import "data.typ": *
#set document(title: "cae-trust slides", author: "Om Prakash Sahu")
#set page(width: 320mm, height: 180mm, margin: (x: 18mm, top: 16mm, bottom: 13mm), fill: white)
#set text(font: "Barlow", size: 22pt, fill: ink, lang: "en")
#set par(leading: 0.6em, spacing: 0.95em)
#set list(spacing: 0.85em, marker: text(fill: accept)[–])
#set table(stroke: none, inset: (x: 8pt, y: 8pt))
#let img(name, ..a) = image("/docs/figures/" + name + ".png", ..a)
#let slide(title, body, ..foot) = {
  pagebreak(weak: true)
  block(below: 9mm, text(font: "Barlow", stretch: 87.5%, weight: "semibold", size: 32pt, title))
  block(height: 116mm, width: 100%, align(horizon, body))
  for f in foot.pos() { place(bottom + left, dy: 5mm, text(size: 13pt, fill: muted, f)) }
}
#let big(x, c) = text(font: "Barlow", stretch: 87.5%, weight: "semibold", size: 44pt, fill: c, x)

#text(font: "Barlow", stretch: 87.5%, weight: "semibold", size: 42pt)[Trust the fast answer,\ or run the solver?]
#block(width: 90%)[cae-trust: neural surrogates for simulation that send doubtful designs back to CalculiX or OpenFOAM]
#place(bottom + left, dy: 5mm, img("f7-bracket-stress", height: 92mm))

#slide[Fast, and silently wrong outside familiar designs][
  #grid(columns: (1fr, 1.9fr), gutter: 8mm, align: horizon,
    text(size: 20pt)[
      One bracket solve takes #solve-min("test") to #solve-min("thin") minutes. The surrogate answers in microseconds.

      Median stress error:
      - #M(study.uq.test.median_rel_err, d: 1) inside the training range
      - #M(study.uq.rotated.median_rel_err, d: 1) with a rotated load
      - #M(study.uq.thin.median_rel_err, d: 1) for thin plates, underestimated

      Nothing in the answer itself shows the difference.
    ],
    img("f2-bracket-parity", width: 100%),
  )
][Error against CalculiX at the study mesh. Median solve times by group, measured with #study.costs.label_workers solves in parallel.]

#slide[Keep confident answers, solve the rest][
  #align(center, img("f1-pipeline", width: 100%))
][The threshold τ is chosen on held-out calibration designs, never on test designs.]

#slide[The gate has a specific target][
  With #pct(1 - P.eta) confidence, at most #pct(P.delta) of the kept designs have a stress error over #box(pct(P.eps_rel)).

  #v(4mm)
  #grid(columns: (1fr, 1fr), gutter: 14mm,
    [
      *Where it comes from*
      - #P.members networks, trained from different starts
      - conformal scaling on #P.n_cal calibration designs
      - a Clopper-Pearson bound for each threshold
    ],
    [
      *Where it stops*
      - it is meant for designs like the calibration set, and is checked by experiment
      - it says nothing about new kinds of design
      - so the study tests two: thin plates and rotated loads
    ],
  )
][#runs runs: #P.training_seeds training seeds × #P.splits splits. #P.n_train training, #P.n_cal calibration and #P.n_test test designs, plus 25 of each shifted kind.]

#slide[It works on familiar designs and misses thin plates][
  #align(center, img("f10-bracket-outcomes", height: 112mm))
][Red is the dangerous case: a wrong answer that was kept.]

#slide[Why thin plates get through][
  #grid(columns: (1.9fr, 1fr), gutter: 8mm, align: horizon,
    img("f4-bracket-error-tracking", width: 100%),
    text(size: 20pt)[
      The prediction is too low for all 25 thin plates in this run, but the networks still agree. Agreement looks like confidence.

      #big(M(study.uq.thin.coverage90), warn)\
      of thin-plate values fall inside the "90 %" interval.

      A simple check that inputs lie inside the training range would send all of these to the solver. It belongs in front of the gate.
    ],
  )
]

#slide[Calibration data and ensemble size both matter][
  #table(
    columns: (1.9fr, 1fr, 1fr, 1.15fr, 1.25fr),
    align: (left, right, right, right, right),
    table.hline(stroke: 1pt + ink),
    [*Variant*], [*Kept, test*], [*Kept, thin*], [*Kept, rotated*], [*Wrong in pool*],
    table.hline(stroke: 0.5pt + muted),
    ..(
      ("ensemble", [Full method]), ("cal_50", [50 calibration designs]), ("cal_25", [25 calibration designs]),
      ("members_3", [3 networks]), ("single", [One network]), ("never_solve", [No gate]),
    ).map(((k, n)) => (
      n, M(S.at(k).accept_rate_test, d: 1), M(S.at(k).accept_rate_thin), M(S.at(k).accept_rate_rotated),
      M(S.at(k).final_violation_rate, d: 1),
    )).flatten(),
    table.hline(stroke: 1pt + ink),
  )
][With 25 calibration designs the bound can never pass, so everything goes to the solver.]

#slide[The airfoil solver reproduces its dataset][
  #align(center, img("f9-openfoam-resolve", width: 95%))
  #v(3mm)
  All #cfd.n_pass of #cfd.n_requested repeated OpenFOAM cases met tolerances fixed in advance.
]

#slide[Networks reproduce the airfoil flow][
  #align(center, img("flow-vorticity", width: 100%))
  #v(3mm)
  Twenty Transolver networks, #fix(training.wall_h_total, 0) GPU hours. This is the steepest of #five.split.n_test test cases. Lift is ranked well (#fix(five.metrics.rho_l, 3)).
][Steady flow: vorticity in the boundary layer and wake, not shed vortices. Data: AirfRANS (ODbL).]

#slide[Their lift is not accurate enough, so the gate refuses][
  #align(center, img("f12-airfrans-lift-error", width: 74%))
  #v(1mm)
  #text(size: 19pt)[Networks: #pct(net.headline.accept_rate.mean) accepted in #net-runs runs. No solver hours saved. \
  A regression on eight design inputs passes the same gate: #pct(reg.headline.accept_rate.mean, d: 1) accepted.]
][The limit was fixed in advance. The regression was added after the network result was known.]

#slide[Drag fails at the wall][
  #grid(columns: (1.9fr, 1fr), gutter: 8mm, align: horizon,
    img("f13-airfrans-drag-split", width: 100%),
    text(size: 20pt)[
      Predicted friction is about

      #big([#fix(friction-ratio, 0)×], warn)\
      too high.

      It depends on the slope of the velocity at the wall. The training loss never saw that slope.
    ],
  )
][#parts.rows.len() calibration designs, one ensemble.]

#slide[What this shows, and what comes next][
  #grid(columns: (1fr, 1fr), gutter: 14mm,
    [
      *Shown*
      - #M(ens.accept_rate_test, d: 1) of familiar designs kept, #M(ens.risk_test, d: 1) of those wrong
      - #fix(hours-test.mean, 1) of #fix(study.costs.test_solver_h.mean, 1) solver hours saved on them
      - #live.gate.n_resolved of #live.gate.n_deferred deferred designs solved live
      - a measured failure on thin plates
      - airfoil networks refused by the gate, a small regression accepted
    ],
    [
      *Next*
      - add wall shear stress to the network loss
      - compare with a simple model first
      - put an input range check before the gate
      - test shifts that are not visible in the inputs
    ],
  )
][Code, data checksums, report and figures: github.com/infinityengi/cae-trust]
