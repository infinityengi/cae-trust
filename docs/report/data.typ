// All result numbers in the report and slides come from the files in results/.
#let study = json("/results/bracket-study.json")
#let labels = json("/results/bracket-dataset.json")
#let pilot = json("/results/bracket-pilot.json")
#let cfd = json("/results/airfrans-resolve.json")
#let live = read("/results/leaderboard.jsonl").trim().split("\n").map(l => json(bytes(l))).filter(r => (
  r.dataset == "bracket-v1" and not r.dirty and r.gate.at("n_resolved", default: 0) > 0
)).last()

#let fix(x, d) = {
  let s = str(calc.round(x, digits: d))
  if d > 0 {
    let parts = s.split(".")
    let frac = if parts.len() > 1 { parts.at(1) } else { "" }
    s = parts.at(0) + "." + frac + "0" * (d - frac.len())
  }
  s
}
#let pct(x, d: 0) = fix(100 * x, d) + " %"
#let S = study.summary
#let ens = S.ensemble
#let P = study.protocol
#let M(v, d: 0) = if v.mean == none { [none kept] } else { pct(v.mean, d: d) }
#let R(v, d: 0) = if v.mean == none { [none kept] } else { [#pct(v.mean, d: d) (#fix(100 * v.min, d)–#fix(100 * v.max, d))] }
#let runs = P.training_seeds * P.splits
#let solve-s = study.costs.median_solver_h.all * 3600
#let solve-min(k) = fix(study.costs.median_solver_h.at(k) * 60, 1)
#let hours = ens.hours_saved.excl_training
#let hours-test = ens.hours_saved_test.excl_training
#let kept-runs(k) = ens.at("risk_" + k).runs
#let dcl = calc.max(..cfd.rows.map(r => r.dcl_abs))
#let dcd = calc.max(..cfd.rows.map(r => r.dcd_rel))

#let air = json("/results/transolver-single.json")
#let q(xs, p) = {
  let s = xs.sorted()
  let k = p * (s.len() - 1)
  let i = calc.floor(k)
  if i + 1 < s.len() { s.at(i) + (k - i) * (s.at(i + 1) - s.at(i)) } else { s.at(i) }
}
#let air-dcl = air.per_case.cl_pred.zip(air.per_case.cl_true).map(((a, b)) => calc.abs(a - b))
#let air-dcd = air.per_case.cd_pred.zip(air.per_case.cd_true).map(((a, b)) => a - b)
#let air-within = air-dcl.filter(e => e <= 0.02).len() / air-dcl.len()

#let ink = rgb("#1c2b36")
#let muted = rgb("#5b6a75")
#let accept = rgb("#1f6f8b")
#let defer = rgb("#d9622b")
#let warn = rgb("#a61c3c")

#let one = air
#let five = json("/results/transolver-ensemble.json")
#let net = json("/results/m5-study.json")
#let reg = json("/results/airfrans-gp-study.json")
#let training = json("/results/airfrans-training.json")
#let parts = json("/results/airfrans-drag-split.json")
#let solved = json("/results/airfrans-gp-live.json")
#let median-of(xs) = q(xs, 0.5)
#let five-dcl = five.per_case.cl_pred.zip(five.per_case.cl_true).map(((a, b)) => calc.abs(a - b))
#let net-all = net.summary.never_solve.test
#let reg-all = reg.summary.never_solve.test
#let NP = net.protocol
#let net-runs = NP.training_seeds * NP.splits
#let reg-err = reg.figures.F2.mu.zip(reg.figures.F2.y).map(((a, b)) => calc.abs(a.at(0) - b.at(0)))
#let friction-ratio = median-of(parts.rows.map(r => r.pred.cdv / r.true.cdv))
#let label-h = 368 * net.costs.solver_h
