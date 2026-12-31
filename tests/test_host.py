"""Host and resource record (M3-T2)."""

from __future__ import annotations

import json
import socket
import time

CPUINFO = """processor\t: 0
model name\t: Test CPU @ 3.0GHz
physical id\t: 0
core id\t: 0

processor\t: 1
model name\t: Test CPU @ 3.0GHz
physical id\t: 0
core id\t: 0

processor\t: 2
model name\t: Test CPU @ 3.0GHz
physical id\t: 0
core id\t: 1

processor\t: 3
model name\t: Test CPU @ 3.0GHz
physical id\t: 0
core id\t: 1
"""

KEYS = {
    "machine",
    "host_id",
    "os",
    "python",
    "cpu_model",
    "cpu_physical",
    "cpu_logical",
    "cpu_affinity",
    "ram_gb",
    "gpus",
    "docker",
    "slurm",
}


def test_parse_cpuinfo():
    from caetrust.store.host import parse_cpuinfo

    assert parse_cpuinfo(CPUINFO) == ("Test CPU @ 3.0GHz", 2)
    assert parse_cpuinfo("") == (None, None)


def test_parse_meminfo():
    from caetrust.store.host import parse_meminfo

    assert parse_meminfo("MemTotal:       16000000 kB") == 15.3
    assert parse_meminfo("") is None


def test_parse_nvidia_smi():
    from caetrust.store.host import parse_nvidia_smi

    out = parse_nvidia_smi("NVIDIA GeForce RTX 3050 Laptop GPU, 4096, 550.54")
    assert out == [{"name": "NVIDIA GeForce RTX 3050 Laptop GPU", "memory_gb": 4.0, "driver": "550.54"}]
    assert parse_nvidia_smi("") == []


def test_host_info_shape():
    from caetrust.store.host import host_info

    host_info.cache_clear()
    info = host_info()
    assert set(info) == KEYS
    json.dumps(info)
    assert len(info["host_id"]) == 12
    int(info["host_id"], 16)
    assert info["host_id"] != socket.gethostname()


def test_machine_env(monkeypatch):
    from caetrust.store.host import host_info

    monkeypatch.setenv("CAETRUST_MACHINE", "laptop")
    host_info.cache_clear()
    try:
        assert host_info()["machine"] == "laptop"
    finally:
        host_info.cache_clear()


def test_probes_fail_soft(monkeypatch):
    from caetrust.store import host

    def boom(*a, **k):
        raise FileNotFoundError("nope")

    monkeypatch.setattr(host.subprocess, "run", boom)
    host.host_info.cache_clear()
    try:
        info = host.host_info()
        assert info["gpus"] == []
        assert info["docker"] is None
    finally:
        host.host_info.cache_clear()


def test_resource_meter():
    from caetrust.store.host import ResourceMeter

    with ResourceMeter() as m:
        end = time.perf_counter() + 0.2
        while time.perf_counter() < end:
            sum(range(1000))
    d = m.as_dict()
    assert d["wall_s"] >= 0.2
    assert d["cpu_user_s"] > 0
    assert d["max_rss_mb"] > 0
    assert d["started_at"] and d["ended_at"]
    json.dumps(d)


def test_provenance_has_host(tmp_path):
    from caetrust.store import provenance

    class R:
        returncode = 1
        stdout = ""

    rec = provenance.collect(tmp_path, 0, run=lambda *a, **k: R())
    assert isinstance(rec["host"], dict)
    assert rec["schema_version"] == 1
