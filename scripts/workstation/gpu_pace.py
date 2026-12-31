"""Hold a GPU near a target temperature by briefly pausing one of your own training processes.

    python scripts/workstation/gpu_pace.py --pid PID --target 80

Needs no root. Pauses use SIGSTOP/SIGCONT, so the computation is unchanged and only takes longer.
The process is always resumed when this helper exits.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time

CYCLE_S = 2.0
MAX_PAUSE = 0.7


def temperature(index: int) -> float:
    q = ["nvidia-smi", f"--id={index}", "--query-gpu=temperature.gpu", "--format=csv,noheader"]
    return float(subprocess.run(q, capture_output=True, text=True, check=True, timeout=20).stdout)


def next_pause(pause: float, temp: float, target: float) -> float:
    """Integral step on the paused share of each cycle, clamped to [0, MAX_PAUSE]."""
    return min(MAX_PAUSE, max(0.0, pause + 0.01 * (temp - target)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--target", type=float, default=80.0)
    a = ap.parse_args()
    if a.pid <= 1:
        ap.error("--pid must name one ordinary process")
    proc = os.pidfd_open(a.pid)  # stays bound to this process even if the number is reused
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(0))
    pause, n = 0.15, 0
    try:
        while True:
            if n % 5 == 0:
                temp = temperature(a.gpu)
                pause = next_pause(pause, temp, a.target)
            if n % 150 == 0:
                print(f"{time.strftime('%H:%M:%S')} {temp:.0f} C, paused {pause:.0%}", flush=True)
            if pause > 0:
                signal.pidfd_send_signal(proc, signal.SIGSTOP)
                time.sleep(CYCLE_S * pause)
            signal.pidfd_send_signal(proc, signal.SIGCONT)
            time.sleep(CYCLE_S * (1 - pause))
            n += 1
    except ProcessLookupError:
        return 0
    finally:
        try:
            signal.pidfd_send_signal(proc, signal.SIGCONT)
        except ProcessLookupError:
            pass


if __name__ == "__main__":
    sys.exit(main())
