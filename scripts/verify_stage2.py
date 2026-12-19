"""Run the real RLPD entry point against the mock server in separate processes."""

import argparse
import json
import os
from pathlib import Path
import pickle
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

import numpy as np
import requests
from nubelax.env import NubelaXRobotEnv

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--artifact-root", type=Path, help="Parent for persistent run artifacts")
    args = parser.parse_args()
    if args.steps < 100:
        parser.error("Use at least 100 actor steps")
    if args.artifact_root:
        args.artifact_root.mkdir(parents=True, exist_ok=True)
    artifacts = Path(tempfile.mkdtemp(prefix="hilserl-stage2-", dir=args.artifact_root))
    artifacts = artifacts.resolve()
    artifacts.chmod(0o755)  # Reviewers must be able to traverse the generated run directory.
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(), artifacts=str(artifacts),
                  scope="mock protocol and real SAC software; no contact physics")
    sockets = [socket.socket() for _ in range(3)]
    for sock in sockets:
        sock.bind(("127.0.0.1", 0))
    robot_port, trainer_port, broadcast_port = [s.getsockname()[1] for s in sockets]
    for sock in sockets:
        sock.close()
    url = f"http://127.0.0.1:{robot_port}"
    run_env = os.environ.copy()
    run_env.update(PYTHONDONTWRITEBYTECODE="1", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                   WANDB_MODE="disabled", MPLBACKEND="Agg", TF_CPP_MIN_LOG_LEVEL="2",
                   NUBELAX_MOCK_URL=url, NUBELAX_LOG_DIR=str(artifacts / "episodes"),
                   NUBELAX_MOCK_INTERVENTION_EVERY="10")
    run_env.pop("DISPLAY", None)
    run_env.pop("PYNPUT_BACKEND", None)
    children, logs = [], []
    http = requests.Session()
    http.trust_env = False

    def start(name, command):
        log = (artifacts / f"{name}.log").open("w")
        logs.append(log)
        proc = subprocess.Popen([sys.executable, "-u", *command], cwd=ROOT,
                                env=run_env, stdout=log, stderr=subprocess.STDOUT)
        children.append(proc)
        return proc

    def wait_ready(proc, check, timeout=120):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Process exited ({proc.returncode}); inspect {artifacts}")
            try:
                if check():
                    return
            except (OSError, requests.RequestException):
                pass
            time.sleep(0.2)
        raise TimeoutError("Service readiness timed out")

    def trainer_ready():
        with socket.create_connection(("127.0.0.1", trainer_port), timeout=0.2):
            return True

    try:
        print(f"Artifacts: {artifacts}", flush=True)
        mock = start("mock", ["-m", "nubelax.mock_server", "--port", str(robot_port)])
        wait_ready(mock, lambda: http.get(url + "/state", timeout=0.2).status_code == 200)
        env = NubelaXRobotEnv(url, hz=0)
        transitions = []
        try:
            for episode in range(20):
                obs, _ = env.reset(seed=episode)
                for _ in range(40):
                    action = np.r_[np.clip((np.array([0., 0., 0.02]) - obs["state"][0, :3]) / 0.002,
                                            -1, 1), np.zeros(3)].astype(np.float32)
                    next_obs, reward, term, trunc, info = env.step(action)
                    transitions.append(dict(observations=obs, actions=info["executed_action"],
                                            next_observations=next_obs, rewards=reward,
                                            masks=float(not term), dones=term or trunc))
                    obs = next_obs
                    if term or trunc:
                        assert reward == 1.0, "Synthetic demonstration failed"
                        break
                else:
                    raise AssertionError("Synthetic episode failed to finish")
        finally:
            env.close()
        demo_path = artifacts / "synthetic_demos.pkl"
        with demo_path.open("wb") as handle:
            pickle.dump(transitions, handle)
        report["synthetic_demo_transitions"] = len(transitions)
        del transitions
        print("Synthetic demonstrations generated; starting learner", flush=True)
        checkpoint = artifacts / "checkpoints"
        checkpoint.mkdir()  # Explicitly exercise the previously broken empty-directory case.
        common = ["examples/train_rlpd.py", "--exp_name=nubelax_mock", "--debug",
                  f"--checkpoint_path={checkpoint}", f"--trainer_port={trainer_port}",
                  f"--broadcast_port={broadcast_port}", "--completion_timeout=180"]
        learner = start("learner", common + ["--learner", "--max_steps=10", f"--demo_path={demo_path}"])
        wait_ready(learner, trainer_ready)
        print(f"Learner ready; starting actor for {args.steps} steps", flush=True)
        actor = start("actor", common + ["--actor", f"--max_steps={args.steps}"])
        actor.wait(timeout=max(180, args.steps / 10))
        if actor.returncode:
            raise RuntimeError(f"Actor failed: {actor.returncode}; inspect {artifacts}/actor.log")
        learner.wait(timeout=180)
        if learner.returncode:
            raise RuntimeError(f"Learner failed: {learner.returncode}; inspect {artifacts}/learner.log")
        actor_summary = json.loads((checkpoint / "actor_summary.json").read_text())
        learner_summary = json.loads((checkpoint / "learner_summary.json").read_text())
        assert actor_summary["steps"] == args.steps
        assert actor_summary["received_networks"] >= 1
        assert learner_summary["updates"] == 10
        assert learner_summary["last_update_ids"]["actor_env"] == args.steps - 1
        assert learner_summary["last_update_ids"]["actor_env_intvn"] == args.steps // 10 - 1
        from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
        configure_tensorflow_cpu()
        from flax.training import checkpoints
        import jax
        from serl_launcher.utils.launcher import make_sac_pixel_agent
        sys.path.insert(0, str(ROOT / "examples"))
        from experiments.nubelax_mock.config import TrainConfig
        config = TrainConfig()
        template = make_sac_pixel_agent(
            seed=42, sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(), image_keys=config.image_keys,
            encoder_type=config.encoder_type, discount=config.discount,
        )
        # Orbax needs an explicit target for PositionalSharding checkpoints.
        restored = checkpoints.restore_checkpoint(str(checkpoint), target=template.state)
        assert restored is not None, "Saved checkpoint cannot be restored"
        assert int(restored.step) == 20, "Expected two optimizer updates per learner round"
        assert all(np.isfinite(np.asarray(leaf)).all()
                   for leaf in jax.tree_util.tree_leaves(restored.params))
        assert all(np.isfinite(np.asarray(leaf)).all()
                   for leaf in jax.tree_util.tree_leaves(restored.opt_states))
        saved_transitions = 0
        time_limits = 0
        for path in (checkpoint / "buffer").glob("*.pkl"):
            with path.open("rb") as handle:
                batch = pickle.load(handle)
            saved_transitions += len(batch)
            time_limits += sum(bool(t["dones"]) and t["masks"] == 1.0 for t in batch)
            assert all(np.isfinite(t["actions"]).all() for t in batch)
        assert saved_transitions == args.steps
        assert time_limits > 0
        corrections = []
        for path in (checkpoint / "demo_buffer").glob("*.pkl"):
            with path.open("rb") as handle:
                corrections.extend(pickle.load(handle))
        assert len(corrections) == args.steps // 10
        assert all(t["dones"] for t in corrections), "Nonadjacent corrections must separate image frames"
        from serl_launcher.data.memory_efficient_replay_buffer import MemoryEfficientReplayBuffer
        replay = MemoryEfficientReplayBuffer(env.observation_space, env.action_space,
                                            capacity=len(corrections) * 2 + 2,
                                            pixel_keys=("wrist_1", "wrist_2"))
        for transition in corrections:
            replay.insert(transition)
        batch = replay.sample(200)
        for index, state in enumerate(batch["observations"]["state"]):
            candidates = [t for t in corrections if np.array_equal(t["observations"]["state"], state)]
            assert any(all(np.array_equal(batch[part][key][index], t[part][key])
                           for part in ("observations", "next_observations")
                           for key in ("wrist_1", "wrist_2")) for t in candidates), "Correction frame mismatch"
        resumed, resume_info = template.replace(state=restored).update(
            replay.sample(2, pack_obs_and_next_obs=False))
        jax.block_until_ready(resumed)
        assert int(resumed.state.step) == int(restored.step) + 1
        assert all(np.isfinite(np.asarray(leaf)).all()
                   for leaf in jax.tree_util.tree_leaves(resume_info))
        assert any(not np.array_equal(np.asarray(a), np.asarray(b))
                   for a, b in zip(jax.tree_util.tree_leaves(restored.params),
                                   jax.tree_util.tree_leaves(resumed.state.params)))
        audit_steps = 0
        for path in (artifacts / "episodes").glob("*.jsonl"):
            audit_steps += sum(json.loads(row)["event"] == "step" for row in path.read_text().splitlines())
        assert audit_steps == args.steps
        report.update(status="passed", actor=actor_summary, learner=learner_summary,
                      saved_transitions=saved_transitions, time_limit_boundaries=time_limits,
                      correction_transitions=len(corrections), correction_frame_samples=200,
                      restored_optimizer_step=int(restored.step),
                      resumed_optimizer_step=int(resumed.state.step),
                      audit_steps=audit_steps)
        print("PASS actor/learner, policy sync, intervention routing, boundaries and audit logs", flush=True)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        print(report["error"], flush=True)
    finally:
        for proc in reversed(children):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        for log in logs:
            log.close()
        http.close()
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Report: {args.report}", flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
