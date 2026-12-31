import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/workstation/gpu_pace.py"
spec = importlib.util.spec_from_file_location("gpu_pace", SCRIPT)
gpu_pace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpu_pace)


def test_pause_follows_temperature_within_bounds():
    assert gpu_pace.next_pause(0.2, 85, 83) > 0.2 > gpu_pace.next_pause(0.2, 81, 83)
    assert gpu_pace.next_pause(0.0, 60, 83) == 0.0
    assert gpu_pace.next_pause(0.69, 99, 83) == gpu_pace.MAX_PAUSE


def test_process_is_resumed_when_the_sensor_fails(monkeypatch):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    sent = []
    send = gpu_pace.signal.pidfd_send_signal
    readings = iter([90.0])
    monkeypatch.setattr(gpu_pace, "temperature", lambda _: next(readings))
    monkeypatch.setattr(gpu_pace, "CYCLE_S", 0.01)
    monkeypatch.setattr(
        gpu_pace.signal, "pidfd_send_signal", lambda fd, sig: (sent.append(sig), send(fd, sig))
    )
    monkeypatch.setattr(sys, "argv", ["gpu_pace", "--pid", str(child.pid)])
    try:
        with pytest.raises(StopIteration):
            gpu_pace.main()
        assert gpu_pace.signal.SIGSTOP in sent
        assert sent[-1] == gpu_pace.signal.SIGCONT
    finally:
        child.terminate()
        child.wait()


@pytest.mark.parametrize("pid", ["0", "-1", "1"])
def test_process_groups_are_refused(monkeypatch, pid):
    monkeypatch.setattr(sys, "argv", ["gpu_pace", f"--pid={pid}"])
    with pytest.raises(SystemExit):
        gpu_pace.main()
