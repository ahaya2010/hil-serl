"""Run the real HIL-SERL Actor/Learner entry point against MuJoCo."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "serl_robot_infra"))
sys.path.insert(0, str(ROOT / "serl_launcher"))

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

from nubelax.sim_env import NubelaXSimEnv, scripted_action  # noqa: E402


def reserve_ports(count: int) -> list[int]:
    sockets = [socket.socket() for _ in range(count)]
    try:
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


def collect_demos(path: Path, episodes: int) -> int:
    env = NubelaXSimEnv()
    transitions = []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=episode)
            for _ in range(env.max_episode_steps):
                action = scripted_action(obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                transitions.append(dict(
                    observations=obs,
                    actions=np.asarray(info["executed_action"], dtype=np.float32),
                    next_observations=next_obs,
                    rewards=float(reward),
                    masks=float(not terminated),
                    dones=bool(terminated or truncated),
                ))
                obs = next_obs
                if terminated or truncated:
                    if not reward:
                        raise RuntimeError(
                            f"scripted demo failed at episode {episode}: "
                            f"{info['termination_reason']}"
                        )
                    break
            else:
                raise RuntimeError(f"scripted demo did not terminate: episode {episode}")
    finally:
        env.close()
    if not transitions:
        raise RuntimeError("No scripted demonstration transitions were generated")
    with path.open("wb") as handle:
        pickle.dump(transitions, handle)
    return len(transitions)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--demo-episodes", type=int, default=20)
    parser.add_argument("--actor-steps", type=int, default=160)
    parser.add_argument("--learner-steps", type=int, default=10,
                        help="Learner updates; use at least 4 to observe a mid-run publish")
    parser.add_argument("--intervention-every", type=int, default=10)
    parser.add_argument("--step-sleep", type=float, default=0.75,
                        help="Seconds to sleep per simulated Actor step")
    parser.add_argument("--episode-steps", type=int, default=20,
                        help="Simulated episode length; short episodes force upload acknowledgements")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if min(args.demo_episodes, args.actor_steps, args.learner_steps) < 1:
        parser.error("episode and step counts must be positive")
    if args.intervention_every < 1:
        parser.error("--intervention-every must be positive")
    if args.step_sleep < 0:
        parser.error("--step-sleep must be non-negative")
    if args.episode_steps < 1:
        parser.error("--episode-steps must be positive")

    artifact_root = args.artifact_root.resolve() if args.artifact_root else None
    if artifact_root:
        artifact_root.mkdir(parents=True, exist_ok=True)
    artifacts = Path(tempfile.mkdtemp(prefix="hilserl-sim-p0-", dir=artifact_root)).resolve()
    checkpoint = artifacts / "checkpoint"
    checkpoint.mkdir()
    report_path = args.report.resolve() if args.report else artifacts / "report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        status="running",
        started_utc=datetime.now(timezone.utc).isoformat(),
        artifacts=str(artifacts),
        scope="MuJoCo HIL-SERL Actor/Learner smoke test; no real robot",
        settings=dict(
            demo_episodes=args.demo_episodes,
            actor_steps=args.actor_steps,
            learner_steps=args.learner_steps,
            intervention_every=args.intervention_every,
            step_sleep=args.step_sleep,
            episode_steps=args.episode_steps,
        ),
    )

    ports = reserve_ports(2)
    trainer_port, broadcast_port = ports
    run_env = os.environ.copy()
    run_env.update(
        MUJOCO_GL=os.environ.get("MUJOCO_GL", "osmesa"),
        PYOPENGL_PLATFORM=os.environ.get("PYOPENGL_PLATFORM", "osmesa"),
        PYTHONDONTWRITEBYTECODE="1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        WANDB_MODE="disabled",
        MPLBACKEND="Agg",
        TF_CPP_MIN_LOG_LEVEL="2",
        NUBELAX_SIM_INTERVENTION_EVERY=str(args.intervention_every),
        NUBELAX_SIM_STEP_SLEEP_S=str(args.step_sleep),
        NUBELAX_SIM_MAX_EPISODE_STEPS=str(args.episode_steps),
        PYTHONPATH=os.pathsep.join(
            [str(ROOT / "examples"), str(ROOT / "serl_robot_infra"),
             str(ROOT / "serl_launcher"), run_env.get("PYTHONPATH", "")]
        ),
    )
    run_env.pop("DISPLAY", None)
    run_env.pop("PYNPUT_BACKEND", None)
    run_env.pop("NUBELAX_STATE_STATS", None)
    run_env.pop("NUBELAX_Z_GUARD", None)

    children: list[subprocess.Popen] = []
    logs = []

    def start(name: str, command: list[str]) -> subprocess.Popen:
        log = (artifacts / f"{name}.log").open("w")
        logs.append(log)
        process = subprocess.Popen(
            [sys.executable, "-u", *command],
            cwd=ROOT,
            env=run_env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        children.append(process)
        return process

    def wait_for_port(port: int, process: subprocess.Popen, timeout_s: float = 120) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"process exited with {process.returncode}; inspect {artifacts}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    return
            except OSError:
                time.sleep(0.2)
        raise TimeoutError(f"port {port} did not become ready")

    started = time.monotonic()
    try:
        if args.require_gpu:
            import jax
            if not any(device.platform == "gpu" for device in jax.devices()):
                raise RuntimeError("--require-gpu was set but JAX found no GPU")

        demo_path = artifacts / "scripted_demos.pkl"
        report["demo_transitions"] = collect_demos(demo_path, args.demo_episodes)
        common = [
            "examples/train_rlpd.py",
            "--exp_name=nubelax_sim",
            "--debug",
            f"--checkpoint_path={checkpoint}",
            f"--trainer_port={trainer_port}",
            f"--broadcast_port={broadcast_port}",
            "--completion_timeout=180",
        ]
        learner = start(
            "learner",
            common + ["--learner", f"--max_steps={args.learner_steps}", f"--demo_path={demo_path}"],
        )
        wait_for_port(trainer_port, learner)
        actor = start("actor", common + ["--actor", f"--max_steps={args.actor_steps}"])

        actor_timeout = max(240, args.actor_steps * 5)
        actor.wait(timeout=actor_timeout)
        if actor.returncode:
            raise RuntimeError(f"actor failed with {actor.returncode}; inspect {artifacts}/actor.log")
        learner.wait(timeout=240)
        if learner.returncode:
            raise RuntimeError(f"learner failed with {learner.returncode}; inspect {artifacts}/learner.log")

        actor_summary = json.loads((checkpoint / "actor_summary.json").read_text())
        learner_summary = json.loads((checkpoint / "learner_summary.json").read_text())
        if actor_summary["steps"] != args.actor_steps:
            raise AssertionError(actor_summary)
        if actor_summary["received_networks"] < 1:
            raise AssertionError(f"Actor did not receive a network: {actor_summary}")
        if learner_summary["updates"] != args.learner_steps:
            raise AssertionError(learner_summary)

        online = []
        corrections = []
        for path in sorted((checkpoint / "buffer").glob("transitions_*.pkl")):
            online.extend(pickle.loads(path.read_bytes()))
        for path in sorted((checkpoint / "demo_buffer").glob("transitions_*.pkl")):
            corrections.extend(pickle.loads(path.read_bytes()))
        expected_corrections = args.actor_steps // args.intervention_every
        if len(online) != args.actor_steps:
            raise AssertionError(f"Expected {args.actor_steps} online transitions, got {len(online)}")
        if len(corrections) != expected_corrections:
            raise AssertionError(
                f"Expected {expected_corrections} corrections, got {len(corrections)}"
            )
        if not corrections or not all(transition["dones"] for transition in corrections):
            raise AssertionError("Intervention transitions must be terminal demo fragments")

        from flax.training import checkpoints
        import jax
        restored = checkpoints.restore_checkpoint(str(checkpoint), target=None)
        if restored is None:
            raise AssertionError("Saved checkpoint cannot be restored")
        leaves = jax.tree_util.tree_leaves(restored)
        if not all(np.isfinite(np.asarray(leaf)).all() for leaf in leaves if np.issubdtype(np.asarray(leaf).dtype, np.number)):
            raise AssertionError("Checkpoint contains non-finite values")

        report.update(
            status="passed",
            actor=actor_summary,
            learner=learner_summary,
            online_transitions=len(online),
            correction_transitions=len(corrections),
            restored_checkpoint=True,
            elapsed_seconds=time.monotonic() - started,
        )
        print("PASS MuJoCo Actor/Learner, intervention routing and checkpoint restore", flush=True)
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        print(report["error"], flush=True)
    finally:
        for process in reversed(children):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        for log in logs:
            log.close()
        report.update(
            finished_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.monotonic() - started,
        )
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Report: {report_path}", flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
