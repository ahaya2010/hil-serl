"""Record checkout identity and verify that stage-two review evidence is readable."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import tempfile
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def probe(command, cwd=ROOT):
    started = time.monotonic()
    try:
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=8)
        return dict(command=command, returncode=result.returncode,
                    stdout=result.stdout.strip(), stderr=result.stderr.strip(),
                    seconds=round(time.monotonic() - started, 4))
    except (OSError, subprocess.TimeoutExpired) as error:
        return dict(command=command, error=str(error), seconds=round(time.monotonic() - started, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integration-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), root=str(ROOT),
                  hostname=socket.gethostname(), uid=os.getuid(),
                  mount_namespace=os.readlink("/proc/self/ns/mnt"), status="failed")
    try:
        report["probes"] = [
            probe(["bash", "--noprofile", "--norc", "-c", "pwd"], Path("/tmp")),
            probe(["bash", "-lc", "pwd"]),
            probe(["git", "rev-parse", "HEAD"]),
            probe(["git", "status", "--short", "--untracked-files=normal"]),
            probe(["findmnt", "-T", str(ROOT), "-o", "TARGET,SOURCE,FSTYPE,OPTIONS"]),
            probe(["df", "-h", str(ROOT), "/tmp"]),
            probe(["dmesg", "--level=err,warn"], Path("/tmp")),
        ]
        report["filesystem"] = []
        for relative in ("environment", "docs/reports", "docs/reports/stage2"):
            path = ROOT / relative
            started = time.monotonic()
            entries = sorted(child.name for child in path.iterdir())
            with tempfile.TemporaryDirectory(prefix=".audit-", dir=path) as temporary:
                check = Path(temporary) / "probe"
                with check.open("wb") as handle:
                    handle.write(b"stage2-read-write-probe\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                assert check.read_bytes() == b"stage2-read-write-probe\n"
            report["filesystem"].append(dict(path=relative, entries=entries,
                mode=stat.filemode(path.stat().st_mode), uid=path.stat().st_uid,
                read_write_fsync=True, seconds=round(time.monotonic() - started, 4)))
        source_paths = []
        for folder in ("scripts", "tests", "examples", "serl_launcher", "serl_robot_infra"):
            source_paths.extend((ROOT / folder).rglob("*.py"))
        source_paths.extend((ROOT / "scripts").glob("*.sh"))
        source_paths.extend((ROOT / "environment").glob("*.txt"))
        report["source_sha256"] = {str(path.relative_to(ROOT)): digest(path)
                                   for path in sorted(source_paths)}
        integration = json.loads(args.integration_report.read_text())
        assert integration["status"] == "passed"
        artifacts = Path(integration["artifacts"])
        report["artifacts"] = str(artifacts)
        report["artifact_files"] = {str(path.relative_to(artifacts)):
            dict(bytes=path.stat().st_size, sha256=digest(path), mode=stat.filemode(path.stat().st_mode))
            for path in sorted(artifacts.rglob("*")) if path.is_file()}
        assert report["artifact_files"], "No artifacts found"
        required = ["scripts/verify_stage1.py", "scripts/verify_stage2.py", "tests/test_stage2.py",
                    "examples/train_rlpd.py", "serl_robot_infra/nubelax/env.py",
                    "serl_robot_infra/nubelax/mock_server.py"]
        assert all(name in report["source_sha256"] for name in required)
        report["status"] = "passed"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['status'].upper()}: {args.report}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
