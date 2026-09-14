#!/usr/bin/env python3
"""Evaluate the D3.8 policy with a simulator-safe Z action guard.

The guard is deliberately small: it only replaces a positive vertical delta
with zero.  It does not read privileged target state or change the checkpoint.
OSMesa is the default renderer because the server's EGL pixel readback can
abort during long headless rollouts.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["WANDB_MODE"] = "disabled"

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import scripts.stage3_d38 as d38


DEFAULT_CHECKPOINT = (
    REPO
    / "docs/reports/stage3/runs/diagnosis-d38-20260911T073918Z/checkpoints/step-30000"
)
DEFAULT_STATS = (
    REPO / "docs/reports/stage3/runs/diagnosis-d38-20260911T073918Z/state-stats.json"
)
DEFAULT_SEED_START = 10000
DEFAULT_SEED_COUNT = 20
EVAL_SEEDS = tuple(range(DEFAULT_SEED_START, DEFAULT_SEED_START + DEFAULT_SEED_COUNT))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_policy(jax, checkpoint: Path, stats_path: Path):
    from serl_launcher.utils.launcher import make_bc_agent
    from nubelax.sim_env import NubelaXSimEnv

    spec = NubelaXSimEnv(spec_only=True)
    agent = make_bc_agent(
        d38.AGENT_SEED,
        spec.observation_space.sample(),
        spec.action_space.sample(),
        d38.IMAGE_KEYS,
    )
    agent = agent.replace(
        state=d38.restore_checkpoint(checkpoint, agent.state, expected_step=30000)
    )
    stats_data = json.loads(stats_path.read_text())
    stats = {
        "mean": np.asarray(stats_data["mean"], dtype=np.float32),
        "std": np.asarray(stats_data["std"], dtype=np.float32),
    }
    return agent, stats


def guarded_action(agent, stats, obs, mode: str) -> tuple[np.ndarray, int]:
    action = np.array(
        agent.sample_actions(d38.normalize_observation(obs, stats), argmax=True),
        dtype=np.float32,
        copy=True,
    )
    changed = 0
    if mode == "z_nonpositive" and action[2] > 0.0:
        action[2] = 0.0
        changed = 1
    return action, changed


def evaluate(agent, stats, jax, mode: str, seeds: tuple[int, ...]) -> dict:
    from nubelax.sim_env import NubelaXSimEnv

    env = NubelaXSimEnv()
    rows = []
    try:
        warm = env.observation_space.sample()
        jax.block_until_ready(
            agent.sample_actions(d38.normalize_observation(warm, stats), argmax=True)
        )
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            depth = 0.0
            reason = "not_started"
            steps = 0
            peak_force = 0.0
            max_z = float(obs["state"][0, 2])
            min_z = max_z
            guard_steps = 0
            positive_raw_z_steps = 0
            started = time.monotonic()
            for _ in range(env.max_episode_steps):
                raw_action, _ = guarded_action(agent, stats, obs, "raw")
                if raw_action[2] > 0.0:
                    positive_raw_z_steps += 1
                action, changed = guarded_action(agent, stats, obs, mode)
                guard_steps += changed
                obs, reward, terminated, truncated, info = env.step(action)
                steps += 1
                depth = float(info["insertion_depth_m"])
                reason = info["termination_reason"]
                peak_force = max(peak_force, float(info["peak_force_n"]))
                z = float(obs["state"][0, 2])
                max_z = max(max_z, z)
                min_z = min(min_z, z)
                if terminated or truncated:
                    break
            rows.append(
                {
                    "seed": seed,
                    "success": bool(reward),
                    "reason": reason,
                    "steps": steps,
                    "insertion_depth_m": depth,
                    "peak_force_n": peak_force,
                    "initial_z_m": 0.085,
                    "max_z_m": max_z,
                    "min_z_m": min_z,
                    "positive_raw_z_steps": positive_raw_z_steps,
                    "guard_steps": guard_steps,
                    "elapsed_s": time.monotonic() - started,
                }
            )
    finally:
        env.close()
    return {
        "mode": mode,
        "seeds": list(seeds),
        "successes": sum(row["success"] for row in rows),
        "total": len(rows),
        "rollouts": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--name", default=None)
    parser.add_argument(
        "--seed-start",
        type=int,
        default=DEFAULT_SEED_START,
        help="First simulator seed (default: %(default)s).",
    )
    parser.add_argument(
        "--seed-count",
        type=int,
        default=DEFAULT_SEED_COUNT,
        help="Number of consecutive simulator seeds (default: %(default)s).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Repeat the same seed set this many times (default: %(default)s).",
    )
    args = parser.parse_args()

    if args.seed_count <= 0:
        parser.error("--seed-count must be greater than zero")
    if args.repeats <= 0:
        parser.error("--repeats must be greater than zero")
    eval_seeds = tuple(range(args.seed_start, args.seed_start + args.seed_count))

    checkpoint = args.checkpoint.resolve()
    stats_path = args.stats.resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if not stats_path.exists():
        raise FileNotFoundError(stats_path)
    name = args.name or f"z-guard-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run = REPO / "docs/reports/stage3/runs" / name
    if run.exists():
        raise SystemExit(f"Run directory already exists: {run}")
    run.mkdir(parents=True)

    jax = d38.learning_modules()
    agent, stats = load_policy(jax, checkpoint, stats_path)
    repetitions = []
    for repeat_index in range(args.repeats):
        repetitions.append(
            {
                "repeat": repeat_index + 1,
                "raw": evaluate(agent, stats, jax, "raw", eval_seeds),
                "z_nonpositive": evaluate(
                    agent, stats, jax, "z_nonpositive", eval_seeds
                ),
            }
        )
    # Keep the original results shape for the default one-pass invocation.
    # Additional repetitions are nested while retaining the first pass at the
    # top level for consumers of the original report format.
    results = {
        "raw": repetitions[0]["raw"],
        "z_nonpositive": repetitions[0]["z_nonpositive"],
    }
    if args.repeats > 1:
        results["repetitions"] = repetitions
    manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint.relative_to(REPO)),
        "checkpoint_step": 30000,
        "state_stats": str(stats_path.relative_to(REPO)),
        "eval_seeds": list(eval_seeds),
        "seed_start": args.seed_start,
        "seed_count": args.seed_count,
        "repeats": args.repeats,
        "renderer": {"mujoco_gl": os.environ["MUJOCO_GL"], "pyopengl_platform": os.environ["PYOPENGL_PLATFORM"]},
        "single_variable_change": "replace positive BC z action with zero",
        "purpose": "verify that Z-axis safety guard removes D3.8 failure mode without retraining",
    }
    write_json(run / "manifest.json", manifest)
    write_json(run / "results.json", results)
    summary = {
        "raw_successes": results["raw"]["successes"],
        "guarded_successes": results["z_nonpositive"]["successes"],
        "total": len(eval_seeds),
        "raw_failed_seeds": [
            row["seed"] for row in results["raw"]["rollouts"] if not row["success"]
        ],
        "guarded_failed_seeds": [
            row["seed"]
            for row in results["z_nonpositive"]["rollouts"]
            if not row["success"]
        ],
        "repeats": args.repeats,
    }
    if args.repeats > 1:
        summary["raw_successes_by_repeat"] = [
            repetition["raw"]["successes"] for repetition in repetitions
        ]
        summary["guarded_successes_by_repeat"] = [
            repetition["z_nonpositive"]["successes"] for repetition in repetitions
        ]
        summary["raw_successes_min"] = min(summary["raw_successes_by_repeat"])
        summary["guarded_successes_min"] = min(summary["guarded_successes_by_repeat"])
    write_json(run / "summary.json", summary)
    source_paths = [
        "scripts/stage3_z_guard_eval.py",
        "scripts/stage3_d38.py",
        "serl_robot_infra/nubelax/sim_env.py",
        "serl_launcher/serl_launcher/common/encoding.py",
        "serl_launcher/serl_launcher/agents/continuous/bc.py",
    ]
    write_json(run / "source-hashes.json", {p: sha256_file(REPO / p) for p in source_paths})

    files = sorted(path for path in run.rglob("*") if path.is_file())
    with (run / "files.sha256").open("w") as handle:
        for path in files:
            if path.name == "files.sha256":
                continue
            handle.write(f"{sha256_file(path)}  {path.relative_to(REPO)}\n")
    print(f"run={run}")
    print(f"raw={results['raw']['successes']}/{len(eval_seeds)}")
    print(f"z_nonpositive={results['z_nonpositive']['successes']}/{len(eval_seeds)}")
    if args.repeats > 1:
        print(f"raw_by_repeat={summary['raw_successes_by_repeat']}")
        print(f"z_nonpositive_by_repeat={summary['guarded_successes_by_repeat']}")


if __name__ == "__main__":
    main()
