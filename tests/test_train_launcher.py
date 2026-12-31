"""M4A workstation launcher: dry-run packet, GPU refusal, guards, interrupted resume, cache checks.

Everything here is torch-free. A fake trainer follows the `train_member` contract (last.pt resume with
`compat_errors`, `should_stop`, `on_epoch`, SUMMARY.json); the real trainer's resume is covered by
tests/test_airfrans_train.py where torch is installed."""

import builtins
import importlib.util
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from caetrust.train import spec

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "workstation" / "train_member.py"
TRAIN = [
    "airFoil2D_SST_40.000_-2.000_3.000_4.000_10.000",
    "airFoil2D_SST_50.000_1.000_2.000_3.000_9.000",
    "airFoil2D_SST_60.000_2.000_1.000_5.000_11.000",
]
TEST = ["airFoil2D_SST_45.000_3.000_2.000_4.000_12.000"]
SHA_A, SHA_B = "a" * 40, "b" * 40
READY = dict(
    git=lambda: {"git_sha": SHA_A, "dirty": False},
    ram=lambda: 100.0,
    torch=lambda: "2.14.1+cu126",
    free=lambda p: 500.0,
    ssd=lambda p: 50,
)
GUARDS = {"disk_free": lambda p: 500.0, "ssd_pct": lambda p: 50}
REHEARSAL = ("--purpose", "rehearsal", "--epochs", "4")


@pytest.fixture
def launcher(monkeypatch):
    # Other test modules import torch at collection time. Guard the launcher itself.
    original_import = builtins.__import__

    def torch_free_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            pytest.fail(f"Unexpected launcher import: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", torch_free_import)
    s = importlib.util.spec_from_file_location("train_member", SCRIPT)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


@pytest.fixture
def hdd(tmp_path, monkeypatch, launcher):
    root = tmp_path / "hdd"
    root.mkdir()
    monkeypatch.setenv("CAETRUST_HDD", str(root))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(launcher, "EXPECTED_SPLIT", (len(TRAIN), len(TEST)))
    monkeypatch.setattr(
        launcher, "FULL_HASHES", (spec.names_sha256(TRAIN), spec.names_sha256(TEST)), raising=False
    )
    return root


@pytest.fixture
def dataset(hdd):
    from caetrust.data.airfrans_fixture import write_case, write_manifest

    root = hdd / "data" / "airfrans"
    for n in TRAIN + TEST:
        write_case(root, n, n_wall=20, n_layers=4)
    write_manifest(root, {"full_train": TRAIN, "full_test": TEST})
    return root


@pytest.fixture
def cache(hdd, dataset, launcher, capsys):
    """A verified tensor cache of the synthetic training cases, built by the `cache` subcommand."""
    out = hdd / "data" / "cache"
    argv = ["cache", "--data-root", str(dataset), "--cache-dir", str(out), "--min-free-gib", "0"]
    assert launcher.main(argv) == 0
    capsys.readouterr()
    return out


class Job:
    """Runs `train_member.py job ...` in-process against the synthetic HDD."""

    def __init__(self, launcher, dataset, cache, capsys):
        self.m, self.dataset, self.cache, self.capsys = launcher, dataset, cache, capsys

    def __call__(self, *extra, probes=READY, trainer=None, cuda_name=None):
        argv = ["job", "--data-root", str(self.dataset), "--cache-dir", str(self.cache), *extra]
        kw = {"loader": lambda: (trainer, cuda_name)} if trainer else {}
        rc = self.m.main(argv, probes=probes, **kw)
        out = self.capsys.readouterr().out
        self.packet = json.loads(out[out.index("{") : out.index("\n}\n") + 2]) if "{" in out else None
        return rc

    def blockers(self):
        return " ".join(self.packet["blockers"])


@pytest.fixture
def job(launcher, dataset, cache, capsys):
    return Job(launcher, dataset, cache, capsys)


class FakeTrainer:
    """Mirrors train_member's file protocol without torch."""

    def __init__(self):
        self.starts = []

    def __call__(self, cfg, should_stop=None, on_epoch=None):
        d = Path(cfg.ckpt_dir)
        d.mkdir(parents=True, exist_ok=True)
        last = d / "last.pt"
        c = asdict(cfg)
        ck = json.loads(last.read_text()) if last.exists() else {"epoch": 0, "cfg": c, "secs": []}
        errs = spec.compat_errors(ck["cfg"], c, ck["epoch"])
        if errs:
            raise ValueError("; ".join(errs))
        self.starts.append(ck["epoch"])
        reason = None
        for epoch in range(ck["epoch"], cfg.epochs):
            if should_stop and (reason := should_stop(epoch, ck["secs"])):
                break
            ck = {"epoch": epoch + 1, "cfg": c, "secs": [*ck["secs"], 1.0]}
            last.write_text(json.dumps(ck))
            on_epoch(epoch + 1)
        s = {
            "epochs_done": ck["epoch"],
            "epochs_target": cfg.epochs,
            "stop_reason": reason,
            "epoch_seconds": ck["secs"],
            "wall_s": float(len(ck["secs"])),
        }
        (d / "SUMMARY.json").write_text(json.dumps(s))
        return s


def fills_after(n_epochs):
    """Guard probes where the HDD fills once `n_epochs` epochs have been admitted."""
    calls = {"n": 0}

    def disk_free(_):
        calls["n"] += 1
        return 500.0 if calls["n"] <= n_epochs else 1.0

    return {**GUARDS, "disk_free": disk_free}


def rehearsal(job, trainer, *extra, guards=GUARDS):
    return job(*REHEARSAL, *extra, "--execute", probes={**READY, "guards": guards}, trainer=trainer)


def approval(tmp_path, *, now, job="m4-train-member-0", device="rtx", index=0, start=-60, end=20 * 3600):
    ap = {
        "device": device,
        "cuda_index": index,
        "job": job,
        "start": datetime.fromtimestamp(now + start, UTC).isoformat(),
        "end": datetime.fromtimestamp(now + end, UTC).isoformat(),
    }
    f = tmp_path / "approval.json"
    f.write_text(json.dumps(ap))
    return str(f)


def test_dry_run_reports_missing_inputs_without_torch_or_gpu(launcher, hdd, capsys):
    rc = launcher.main(
        ["job", "--purpose", "train", "--member", "0"], probes={**READY, "torch": lambda: None}
    )
    out = capsys.readouterr().out
    p = json.loads(out)
    assert rc == launcher.EXIT_BLOCKED
    text = " ".join(p["blockers"])
    assert "manifest.json missing" in text and "torch is not installed" in text
    assert str(hdd) not in out and p["paths"]["ckpt_dir"].startswith("$CAETRUST_HDD/")


def test_member0_packet_is_allocation_ready(launcher, job):
    ref_epochs = json.loads(launcher.BUDGET.read_text())["proposed_epochs"]
    assert job("--purpose", "train", "--member", "0") == 0
    p = job.packet
    assert (p["epochs"], p["member"], p["seed"], p["device"]) == (ref_epochs, 0, 0, "cuda")
    assert ref_epochs == 345 and p["reference_epochs"] == 398
    assert p["blockers"] == [] and p["inputs"]["cache"]["verified"]
    assert p["paths"]["ckpt_dir"] == "$CAETRUST_HDD/runs/m4/ckpt/member_0"
    est = p["estimate"]
    assert est["run_hours"] == round(345 * est["s_per_epoch"] / 3600, 2)
    assert est["epochs_completed_if_slot_is"]["2h"] < est["epochs_completed_if_slot_is"]["8h"] <= 345
    assert "touch" in p["commands"]["stop"] and "--execute" in p["commands"]["launch_and_resume"]
    assert p["approval"]["status"].startswith("none")


def test_member_seed_follows_ensemble_rule_and_timing_dir_is_separate(job):
    job("--purpose", "train", "--member", "3")
    assert job.packet["seed"] == 3
    job("--purpose", "timing", "--member", "0")
    t = job.packet
    assert t["epochs"] == 3 and t["paths"]["ckpt_dir"] == "$CAETRUST_HDD/runs/m4/timing/member_0"


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        (["--purpose", "train", "--epochs", "398"], "must be 345"),
        (["--purpose", "train", "--device", "cpu"], "cpu is refused"),
        (["--purpose", "timing", "--epochs", "9"], "1-5 epochs"),
        (["--purpose", "rehearsal", "--device", "cuda"], "CPU-only"),
        (["--purpose", "train", "--limit-cases", "2"], "rehearsal only"),
    ],
)
def test_job_rules(launcher, job, extra, needle):
    assert job(*extra) == launcher.EXIT_BLOCKED
    assert needle in job.blockers()


def test_cpu_torch_build_cannot_run_a_gpu_job(launcher, job):
    probes = {**READY, "torch": lambda: "2.15.0+cpu"}
    assert job("--purpose", "train", probes=probes) == launcher.EXIT_BLOCKED
    assert "not a CUDA build" in job.blockers()


def test_wrong_cuda_build_is_not_a_ready_timing_packet(launcher, job):
    probes = {**READY, "torch": lambda: "2.15.0+cu132"}
    assert job("--purpose", "timing", probes=probes) == launcher.EXIT_BLOCKED
    assert "2.14.1+cu126" in job.blockers()


def test_m4_rejects_another_training_seed_series(launcher, job):
    assert job("--purpose", "train", "--base-seed", "1") == launcher.EXIT_BLOCKED
    assert "seed" in job.blockers()


def test_m5_trains_only_on_airfoils_outside_every_held_out_role(
    launcher, dataset, hdd, monkeypatch, capsys, tmp_path
):
    sizes = {"train": None, "calib": 1, "test": 1}
    monkeypatch.setattr(launcher, "M5_SIZES", sizes)
    monkeypatch.setattr(launcher, "M5_SHIFT_FAMILY", None)
    names, _ = launcher.m5_train_names(TRAIN, TEST)
    monkeypatch.setattr(launcher, "M5_TRAIN_HASH", spec.names_sha256(names))
    out = hdd / "data" / "m5"
    argv = ["cache", "--study", "m5", "--data-root", str(dataset), "--cache-dir", str(out)]
    assert launcher.main([*argv, "--min-free-gib", "0"]) == 0
    capsys.readouterr()
    m5 = Job(launcher, dataset, out, capsys)
    args = ("--study", "m5", "--purpose", "train", "--base-seed", "2", "--member", "3")
    assert m5(*args) == 0
    p = m5.packet
    assert (p["job"], p["seed"]) == ("m5-train-seed-2-member-3", 2003)
    assert p["paths"]["ckpt_dir"] == "$CAETRUST_HDD/runs/m5/ckpt/seed_2/member_3"
    assert p["inputs"]["n_cases"] == 2 and p["inputs"]["names_sha256"] == spec.names_sha256(names)
    assert "--study m5" in p["commands"]["launch_and_resume"]
    m4_approval = approval(tmp_path, now=datetime.now(UTC).timestamp())
    assert m5(*args, "--execute", "--approval", m4_approval) == launcher.EXIT_BLOCKED
    assert m5(*args[:4], "--base-seed", "0") == launcher.EXIT_BLOCKED
    assert "base seed" in m5.blockers()
    monkeypatch.setattr(launcher, "M5_TRAIN_HASH", "0" * 64)
    assert m5(*args) == launcher.EXIT_BLOCKED
    assert "geometry-disjoint" in m5.blockers()


def test_same_size_test_substitution_blocks_training_and_evaluation(launcher, job, hdd, tmp_path, capsys):
    from caetrust.data.airfrans import dataset_dir

    path = dataset_dir(job.dataset) / "manifest.json"
    data = json.loads(path.read_text())
    data["full_test"] = [TRAIN[0].replace("40.000", "41.000")]
    path.write_text(json.dumps(data))
    assert job("--purpose", "train") == launcher.EXIT_BLOCKED
    assert "split" in job.blockers()
    member0_run(hdd)
    rc, seen = evaluate(launcher, hdd, job.dataset, tmp_path, GOOD, capsys)
    assert rc == launcher.EXIT_BLOCKED and not seen
    assert not (tmp_path / "single.json").exists()


def test_dirty_tree_is_recorded_and_blocks_a_gpu_launch(launcher, job, tmp_path):
    dirty = {**READY, "git": lambda: {"git_sha": SHA_A, "dirty": True}}
    assert job("--purpose", "train", probes=dirty) == 0
    assert job.packet["revision"]["dirty"] is True
    f = approval(tmp_path, now=datetime.now(UTC).timestamp())
    assert job("--purpose", "train", "--execute", "--approval", f, probes=dirty) == launcher.EXIT_BLOCKED
    assert "working tree is dirty" in job.blockers()


def test_paths_outside_private_hdd_are_blocked(launcher, job, tmp_path):
    assert job("--purpose", "rehearsal", "--run-root", str(tmp_path / "elsewhere")) == launcher.EXIT_BLOCKED
    assert "run root is outside the private HDD" in job.blockers()


def test_gpu_execute_refused_without_owner_approval(launcher, job):
    trainer = FakeTrainer()
    assert job("--purpose", "train", "--execute", trainer=trainer, cuda_name="RTX") == launcher.EXIT_NO_GPU
    assert trainer.starts == [] and launcher.os.environ["CUDA_VISIBLE_DEVICES"] == ""


def test_approval_window_job_and_device_are_enforced(launcher, job, tmp_path):
    now = datetime.now(UTC).timestamp()
    trainer = FakeTrainer()

    def go(f, cuda_name):
        return job("--purpose", "train", "--execute", "--approval", f, trainer=trainer, cuda_name=cuda_name)

    ok = approval(tmp_path, now=now)
    assert go(ok, "NVIDIA L4") == launcher.EXIT_NO_GPU  # a different device is visible
    assert go(ok, None) == launcher.EXIT_NO_GPU  # no CUDA device: no silent CPU fallback
    assert go(approval(tmp_path, now=now, job="m4-train-member-1"), "RTX") == launcher.EXIT_BLOCKED
    assert "approval is for job" in job.blockers()
    assert go(approval(tmp_path, now=now, end=-5), "RTX") == launcher.EXIT_BLOCKED
    assert "outside the approved window" in job.blockers()
    assert trainer.starts == []


def test_cuda_job_uses_only_the_approved_device_and_stops_at_hard_stop(launcher, job, hdd, tmp_path):
    # 400 s window minus the 300 s reserve leaves 100 s: the 167.73 s epoch estimate does not fit
    f = approval(tmp_path, now=datetime.now(UTC).timestamp(), index=1, end=400)
    trainer, seen = FakeTrainer(), {}

    def spy(cfg, **kw):
        seen["cuda"], seen["device"] = launcher.os.environ["CUDA_VISIBLE_DEVICES"], cfg.device
        return trainer(cfg, **kw)

    probes = {**READY, "guards": {**GUARDS, "gpu_temp": lambda i: 60.0}}
    rc = job(
        "--purpose",
        "train",
        "--execute",
        "--approval",
        f,
        probes=probes,
        trainer=spy,
        cuda_name="RTX 6000 Ada",
    )
    assert rc == launcher.EXIT_STOPPED and seen == {"cuda": "1", "device": "cuda"}
    res = json.loads((hdd / "runs/m4/ckpt/member_0/RESULT.json").read_text())
    assert res["epochs_done"] == 0 and "deadline" in res["stop_reason"]


def test_interrupted_rehearsal_resumes_and_completes(launcher, job, hdd):
    trainer = FakeTrainer()
    assert rehearsal(job, trainer, guards=fills_after(2)) == launcher.EXIT_STOPPED
    d = hdd / "runs/m4/rehearsal/member_0"
    assert json.loads((d / "PROGRESS.json").read_text())["epochs_done"] == 2
    assert "HDD free" in json.loads((d / "RESULT.json").read_text())["stop_reason"]
    recorded = (d / "JOB.json").read_text()
    assert rehearsal(job, trainer) == 0  # the same command resumes
    assert trainer.starts == [0, 2]
    assert json.loads((d / "PROGRESS.json").read_text())["epochs_done"] == 4
    assert (d / "JOB.json").read_text() == recorded
    assert json.loads((d / "RESULT.json").read_text())["complete"] is True
    assert launcher.os.environ["CUDA_VISIBLE_DEVICES"] == ""


def test_stop_file_ends_run_after_checkpoint(launcher, job, hdd):
    d = hdd / "runs/m4/rehearsal/member_0"
    n = {"i": 0}

    def disk_free(_):
        n["i"] += 1
        if n["i"] == 1:
            (d / "STOP").touch()  # the operator touches STOP while epoch 0 runs
        return 500.0

    rc = rehearsal(job, FakeTrainer(), guards={**GUARDS, "disk_free": disk_free})
    assert rc == launcher.EXIT_STOPPED
    assert json.loads((d / "RESULT.json").read_text())["stop_reason"] == "stop file present"
    assert json.loads((d / "PROGRESS.json").read_text())["epochs_done"] == 1


@pytest.mark.parametrize(
    ("extra", "probes", "needle"),
    [
        (("--base-seed", "1"), READY, "resume mismatch seed"),
        (("--limit-cases", "2"), READY, "resume mismatch names_sha256"),
        (("--epochs", "6"), READY, "resume mismatch epochs"),
        ((), {**READY, "git": lambda: {"git_sha": SHA_B, "dirty": False}}, "resume revision"),
    ],
)
def test_resume_rejects_changed_identity_or_revision(launcher, job, hdd, extra, probes, needle):
    trainer = FakeTrainer()
    rehearsal(job, trainer, guards=fills_after(1))
    last = hdd / "runs/m4/rehearsal/member_0/last.pt"
    before = last.read_text()
    argv = ("--purpose", "rehearsal", "--epochs", "4", *extra, "--execute")
    # a later --epochs overrides the first: argparse keeps the last value
    assert job(*argv, probes=probes, trainer=trainer) == launcher.EXIT_BLOCKED
    assert needle in job.blockers()
    assert last.read_text() == before and trainer.starts == [0]


def test_checkpoint_without_job_record_is_not_resumed(launcher, job, hdd):
    trainer = FakeTrainer()
    rehearsal(job, trainer, guards=fills_after(1))
    (hdd / "runs/m4/rehearsal/member_0/JOB.json").unlink()
    assert rehearsal(job, trainer) == launcher.EXIT_BLOCKED
    assert "last.pt without JOB.json" in job.blockers() and trainer.starts == [0]


def test_compat_errors():
    base = {
        "seed": 0,
        "epochs": 345,
        "lr": 1e-3,
        "batch_size": 1,
        "subsampling": 32000,
        "lambda_surf": 1.0,
        "scheduler": "onecycle",
        "amp": False,
        "n_layers": 8,
        "n_hidden": 256,
        "n_heads": 8,
        "slice_num": 32,
        "mlp_ratio": 1.0,
        "names_train": ["a", "b"],
        "cache_dir": "/x",
        "ckpt_dir": "/y",
        "device": "cuda",
    }
    assert spec.compat_errors(base, {**base, "cache_dir": "/z", "ckpt_dir": "/w", "device": "cpu"}, 10) == []
    for key, val in (
        ("epochs", 398),
        ("seed", 1),
        ("lr", 1e-4),
        ("n_hidden", 128),
        ("names_train", ["a", "c"]),
    ):
        assert spec.compat_errors(base, {**base, key: val}), key
    assert "exceeds" in " ".join(spec.compat_errors(base, {**base, "epochs": 5}, 6))
    assert "unreadable" in spec.compat_errors({}, base)[0]
    assert spec.config_sha256(base) != spec.config_sha256({**base, "epochs": 398})


def test_check_approval():
    now = datetime(2026, 12, 23, 9, 0, tzinfo=UTC)
    ap = {
        "device": "x",
        "cuda_index": 0,
        "job": "j",
        "start": "2026-12-23T08:00:00+00:00",
        "end": "2026-12-23T20:00:00+00:00",
    }
    stop, errs = spec.check_approval(ap, "j", now, 300)
    assert errs == [] and stop == datetime(2026, 12, 23, 20, 0, tzinfo=UTC).timestamp() - 300
    assert spec.check_approval({k: v for k, v in ap.items() if k != "end"}, "j", now, 300)[1]
    assert spec.check_approval({**ap, "start": "2026-12-23T08:00:00"}, "j", now, 300)[1]
    assert spec.check_approval(ap, "j", datetime(2026, 12, 24, tzinfo=UTC), 300)[1]
    assert spec.check_approval({**ap, "end": "2026-12-23T09:03:00+00:00"}, "j", now, 300)[1]


def test_guards(tmp_path):
    t = {"now": 1000.0, "temp": 60.0}
    g = spec.Guards(
        stop_file=tmp_path / "STOP",
        hdd=tmp_path,
        ssd=tmp_path,
        est_epoch_s=100.0,
        hard_stop=1500.0,
        reserve_s=300.0,
        clock=lambda: t["now"],
        disk_free=lambda p: 50.0,
        ssd_pct=lambda p: 90,
        temp_limit_c=85.0,
        gpu_index=0,
        gpu_temp=lambda i: t["temp"],
    )
    assert g(0, []) is None  # 1000 + 100 + 300 <= 1500
    t["now"] = 1101.0
    assert "deadline" in g(1, [])
    assert g(1, [10.0, 12.0]) is None  # measured epochs are shorter than the estimate
    t["now"], t["temp"] = 1000.0, 85.0
    assert "temperature" in g(2, [])
    t["temp"] = 60.0
    g.ssd_pct = lambda p: 96
    assert "SSD at 96%" in g(2, [])
    g.ssd_pct = lambda p: 90
    g.disk_free = lambda p: 5.0
    assert "HDD free" in g(2, [])
    g.disk_free = lambda p: 50.0
    (tmp_path / "STOP").touch()
    assert g(2, []) == "stop file present"
    (tmp_path / "STOP").unlink()
    g.signalled.append("SIGTERM")
    assert g(2, []) == "signal SIGTERM"


def test_cache_marker_and_damage_detection(cache, dataset):
    marker = json.loads((cache / "cache.verified.json").read_text())
    assert marker["n_cases"] == len(TRAIN) and marker["names_sha256"] == spec.names_sha256(TRAIN)
    assert spec.verify_cache(cache, TRAIN, data_dir=dataset) == []
    assert "differ" in " ".join(spec.verify_cache(cache, TRAIN[:2]))
    path = cache / f"{TRAIN[0]}.npz"
    with np.load(path) as z:
        X, Y, s = z["X"], z["Y"], z["surface"]
    np.savez(path, X=X.astype(np.float64), Y=Y, surface=s)
    assert "dtypes" in " ".join(spec.verify_cache(cache, TRAIN))
    bad = X.copy()
    bad[0, 0] = np.nan
    np.savez(path, X=bad, Y=Y, surface=s)
    assert "non-finite" in " ".join(spec.verify_cache(cache, TRAIN))
    np.savez(path, X=X + 1.0, Y=Y, surface=s)  # finite, right dtype, but not the raw case
    assert "fresh read" in " ".join(spec.verify_cache(cache, TRAIN, data_dir=dataset))


def test_dry_run_blocks_on_a_changed_cache(launcher, job, cache):
    (cache / "cache.json").write_text(json.dumps({"names": TRAIN[:2], "features": [], "targets": []}))
    assert job("--purpose", "train") == launcher.EXIT_BLOCKED
    assert "cache.json names differ" in job.blockers()


def test_cache_command_holds_when_hdd_is_short(launcher, hdd, dataset):
    argv = ["cache", "--data-root", str(dataset), "--cache-dir", str(hdd / "c"), "--min-free-gib", "1e9"]
    with pytest.raises(SystemExit, match="HDD free below"):
        launcher.main(argv)
    assert not (hdd / "c" / "cache.verified.json").exists()


GOOD = {"volume": 0.004, "surface": 0.02, "cl_rel_err": 0.2, "rho_l": 0.97, "rho_d": 0.9}
CURVES = {"cl_pred": [0.1], "cl_true": [0.1], "cd_pred": [0.01], "cd_true": [0.01]}


def member0_run(hdd, *, complete=True, epochs=345):
    d = hdd / "runs/m4/ckpt/member_0"
    d.mkdir(parents=True)
    (d / "last.pt").write_bytes(b"checkpoint")
    cfg = {"seed": 0, "n_layers": 8, "n_hidden": 256, "n_heads": 8, "slice_num": 32, "mlp_ratio": 1.0}
    done = epochs if complete else 10
    (d / "SUMMARY.json").write_text(
        json.dumps(
            {
                "cfg": cfg,
                "epochs_done": done,
                "epochs_target": epochs,
                "host": {"gpus": ["x"]},
                "resources": {},
            }
        )
    )
    (d / "RESULT.json").write_text(json.dumps({"job": "m4-train-member-0", "complete": complete}))


def evaluate(launcher, hdd, dataset, tmp_path, metrics, capsys):
    seen = {}

    def evaluator(member_dir, data_dir, names):
        seen["names"] = list(names)
        return {**metrics, **CURVES}, 1234

    argv = ["evaluate", "--data-root", str(dataset), "--out", str(tmp_path / "single.json")]
    rc = launcher.main(argv, probes={"evaluator": evaluator})
    capsys.readouterr()
    return rc, seen


def test_evaluate_runs_once_on_the_official_test_cases_and_writes_the_gate(
    launcher, hdd, dataset, tmp_path, capsys
):
    member0_run(hdd)
    rc, seen = evaluate(launcher, hdd, dataset, tmp_path, GOOD, capsys)
    assert rc == 0 and seen["names"] == TEST
    r = json.loads((tmp_path / "single.json").read_text())
    assert r["label"] == "reduced-budget reproduction" and r["gate"]["passed"] is True
    assert r["schedule"] == {"epochs": 345, "epochs_target": 345, "reference_epochs": 398, "seed": 0}
    assert r["reference"]["rho_l"] == 0.9978 and r["split"]["n_test"] == len(TEST)
    assert r["split"]["names_sha256"] == spec.names_sha256(TEST) and r["model"]["n_params"] == 1234
    rc, _ = evaluate(launcher, hdd, dataset, tmp_path, GOOD, capsys)  # the test split is evaluated once
    assert rc == launcher.EXIT_BLOCKED


@pytest.mark.parametrize(
    "bad", [{"volume": 0.05}, {"rho_l": 0.5}, {"surface": float("nan")}, {"rho_d": float("inf")}]
)
def test_failed_gate_is_reported_and_still_written(launcher, hdd, dataset, tmp_path, capsys, bad):
    member0_run(hdd)
    rc, _ = evaluate(launcher, hdd, dataset, tmp_path, {**GOOD, **bad}, capsys)
    assert rc == launcher.EXIT_GATE
    assert json.loads((tmp_path / "single.json").read_text())["gate"]["passed"] is False


def test_evaluate_needs_a_finished_345_epoch_member0(launcher, hdd, dataset, tmp_path, capsys):
    member0_run(hdd, complete=False)
    rc, seen = evaluate(launcher, hdd, dataset, tmp_path, GOOD, capsys)
    assert rc == launcher.EXIT_BLOCKED and seen == {} and not (tmp_path / "single.json").exists()
