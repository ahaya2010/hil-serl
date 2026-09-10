"""Run and archive headless simulation, BC and classifier acceptance checks."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--resume", action="store_true", help="Reuse completed phases in the specified report directory")
    args = parser.parse_args()
    os.umask(0o022)
    root = ROOT / "docs/reports/stage3"
    root.mkdir(parents=True, exist_ok=True)
    report_dir = args.report_dir.resolve() if args.report_dir else Path(tempfile.mkdtemp(prefix="review-", dir=root))
    report_dir.mkdir(parents=True, exist_ok=True)
    report_dir.chmod(0o755)
    run = root / "runs" / report_dir.name
    run.mkdir(parents=True, exist_ok=True)
    result = dict(status="running", started_utc=datetime.now(timezone.utc).isoformat(),
                  run=str(run), report_dir=str(report_dir), phases=[],
                  git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  scope="MuJoCo rigid peg; offline BC and visual classifier; no real robot")
    env = os.environ.copy()
    env.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", PYTHONDONTWRITEBYTECODE="1",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", WANDB_MODE="disabled", TF_CPP_MIN_LOG_LEVEL="2")
    env.pop("DISPLAY", None)
    env.pop("PYNPUT_BACKEND", None)
    python = sys.executable
    started = time.monotonic()
    try:
        print(f"Report: {report_dir}\nArtifacts: {run}", flush=True)
        source_paths = [p for folder in ("examples", "serl_launcher", "serl_robot_infra", "scripts", "tests", "environment")
                        for p in (ROOT / folder).rglob("*") if p.suffix in (".py", ".xml", ".txt") and p.is_file()
                        and ".egg-info" not in str(p)]
        result["source_sha256"] = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(source_paths)}
        phases = [("unit", ["-m", "unittest", "discover", "-s", "tests", "-p", "test_stage3.py", "-v"], None, 120),
                  ("collect", ["scripts/stage3_pipeline.py", "collect", "--run-dir", str(run)], "collection.json", 1200),
                  ("bc", ["scripts/stage3_pipeline.py", "bc", "--run-dir", str(run)], "bc.json", 1200),
                  ("classifier", ["scripts/stage3_pipeline.py", "classifier", "--run-dir", str(run)], "classifier.json", 1200)]
        with (report_dir / "wall-clock.jsonl").open("a") as wall:
            for name, command, product, timeout in phases:
                phase = dict(name=name, started_utc=datetime.now(timezone.utc).isoformat(), command=[python, "-B", *command])
                phase_started = time.monotonic()
                if args.resume and product and (run / product).is_file():
                    phase["status"] = "reused"
                else:
                    print(f"START {name}", flush=True)
                    with (report_dir / f"{name}.log").open("w") as log:
                        subprocess.run([python, "-B", *command], cwd=ROOT, env=env,
                                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout)
                    phase["status"] = "passed"
                phase.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                             elapsed_s=time.monotonic()-phase_started)
                wall.write(json.dumps(phase) + "\n")
                wall.flush()
                result["phases"].append(phase)
                print(f"PASS {name} ({phase['elapsed_s']:.1f}s)", flush=True)
        for name in ("collection", "bc", "classifier"):
            result[name] = json.loads((run / f"{name}.json").read_text())
        import cv2
        import numpy as np
        for path in (run / "previews").glob("*.png"):
            image = cv2.imread(str(path))
            assert image is not None and image.std() > 15, str(path)
        for path in (run / "previews").glob("*.mp4"):
            video = cv2.VideoCapture(str(path))
            try:
                ok, frame = video.read()
                assert ok and np.std(frame) > 15 and video.get(cv2.CAP_PROP_FRAME_COUNT) > 10, str(path)
            finally:
                video.release()
        result["artifact_files"] = {str(path.relative_to(ROOT)): dict(bytes=path.stat().st_size, sha256=sha256(path))
                                    for path in sorted(run.rglob("*")) if path.is_file()}
        with (report_dir / "files.sha256").open("w") as handle:
            for path, entry in result["artifact_files"].items():
                handle.write(f"{entry['sha256']}  {path}\n")
        result["status"] = "passed"
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        print(result["error"], flush=True)
    finally:
        result.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_s=time.monotonic()-started)
        (report_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"{result['status'].upper()}: {report_dir / 'result.json'}", flush=True)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
