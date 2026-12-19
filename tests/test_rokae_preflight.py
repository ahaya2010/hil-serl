import json
from types import SimpleNamespace as NS

from rokae_force import preflight as pf


def test_failed_route_suppresses_ping(monkeypatch):
    monkeypatch.setenv("LUOSHI_ARM_LEFT_HOST", "192.0.2.5")
    monkeypatch.setenv("LUOSHI_LOCAL_HOST", "192.0.2.6")
    calls = []

    def run(*args):
        calls.append(args)
        return NS(stdout='[{"gateway":"192.0.2.1"}]')

    monkeypatch.setattr(pf, "_run", run)
    assert not pf._network()["direct_route"]
    assert len(calls) == 1


def test_targeted_echo_and_redacted_report(tmp_path, monkeypatch):
    host, local = "192.0.2.5", "192.0.2.6"
    monkeypatch.setenv("LUOSHI_ARM_LEFT_HOST", host)
    monkeypatch.setenv("LUOSHI_LOCAL_HOST", local)
    calls = []

    def run(*args):
        calls.append(args)
        if args[0] == "ip" and "route" in args:
            return NS(stdout=json.dumps([{"dev": "arm-link", "prefsrc": local}]))
        if args[0] == "ip":
            return NS(stdout=json.dumps([{"dst": host, "state": ["FAILED"]}]))
        return NS(returncode=int(args[0] == "ping"))

    def fail(_):
        raise RuntimeError("private-camera-id")

    monkeypatch.setattr(pf, "_run", run)
    monkeypatch.setattr(pf, "_camera", fail)
    report = pf.preflight(tmp_path / "missing.json")
    assert not report["motion_qualified"] and not report["checks_passed"]
    assert report["checks"]["direct_route"]
    assert not report["checks"]["neighbor_resolved"]
    assert [a for a in calls if a[0] == "ping"] == [("ping", "-n", "-c", "1", "-W", "1", "-I", local, host)]
    assert all(secret not in json.dumps(report) for secret in (host, local, "private-camera-id"))
