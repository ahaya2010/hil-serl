"""Re-simulate archived proposed actions and compare every saved state/image."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
from nubelax.sim_env import NubelaXSimEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--episode", type=int, action="append")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "dataset.json").read_text())
    env = NubelaXSimEnv()
    result = dict(status="failed", episodes=[], source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    started = time.monotonic()
    try:
        for index in args.episode or [0, 1, 4]:
            item = next(row for row in manifest["episodes"] if row["index"] == index)
            path = args.run_dir / item["path"]
            audit = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
            commands = [row for row in audit if row["event"] == "step"]
            with np.load(path, allow_pickle=False) as data:
                obs, info = env.reset(seed=item["seed"])
                assert info["randomization"] == item["randomization"]
                max_error = 0.0
                for frame in range(len(commands) + 1):
                    error = float(np.max(np.abs(obs["state"][0] - data["state"][frame])))
                    max_error = max(max_error, error)
                    np.testing.assert_allclose(obs["state"][0], data["state"][frame], atol=1e-6, rtol=1e-6)
                    for key in ("wrist_1", "wrist_2"):
                        np.testing.assert_array_equal(obs[key][0], data[key][frame])
                    if frame < len(commands):
                        obs, reward, term, trunc, info = env.step(commands[frame]["proposed_action"])
                        np.testing.assert_allclose(info["executed_action"], data["actions"][frame], atol=1e-6)
                        assert bool(term or trunc) == bool(data["dones"][frame])
                        assert reward == data["rewards"][frame]
                result["episodes"].append(dict(index=index, transitions=len(commands),
                    max_state_error=max_error, images_identical=True, delay_steps=item["randomization"]["delay_steps"]))
        result["status"] = "passed"
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    finally:
        env.close()
        result["elapsed_s"] = time.monotonic()-started
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
