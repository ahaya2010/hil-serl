"""Verify the SSH-only learning environment without a robot or simulator."""

import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--sac-updates", type=int, default=1,
                        help="Consecutive visual SAC updates (P0 requires 100)")
    args = parser.parse_args()
    if args.sac_updates < 1:
        parser.error("--sac-updates must be positive")

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["MPLBACKEND"] = "Agg"
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "executable": sys.executable,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "scope": "Synthetic tensor checks only; no robot, simulator or rollout.",
        "checks": [],
    }

    def check(name, fn):
        print(f"START {name}", flush=True)
        started = time.monotonic()
        entry = {"name": name}
        report["checks"].append(entry)
        try:
            entry["detail"] = fn()
            entry["status"] = "passed"
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["seconds"] = round(time.monotonic() - started, 3)
        print(f"PASS {name}", flush=True)

    def syntax():
        files = []
        for folder in ("serl_launcher", "serl_robot_infra", "examples", "scripts"):
            for path in sorted((ROOT / folder).rglob("*.py")):
                ast.parse(path.read_text(), filename=str(path))
                files.append(str(path.relative_to(ROOT)))
        return {"count": len(files)}

    def dependencies():
        result = subprocess.run(
            [sys.executable, "-m", "pip", "check"],
            text=True, capture_output=True, check=True,
        )
        names = [
            "jax", "jaxlib", "flax", "optax", "chex",
            "orbax-checkpoint", "tensorflow", "tensorflow-probability",
            "gymnasium", "numpy", "scipy", "agentlace", "pyrealsense2",
            "serl_launcher", "serl_robot_infra", "distrax", "tf-keras", "ml-dtypes",
        ]
        names += sorted(
            dist.metadata["Name"] for dist in importlib.metadata.distributions()
            if dist.metadata["Name"].lower().startswith(("nvidia-", "jax-cuda"))
        )
        return {
            "pip_check": result.stdout.strip(),
            "versions": {name: importlib.metadata.version(name) for name in names},
        }

    def imports():
        # TensorFlow is a dependency; JAX owns the GPU in this process.
        from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
        configure_tensorflow_cpu()
        modules = [
            "agentlace.trainer", "agentlace.data.data_store",
            "serl_launcher.agents.continuous.bc",
            "serl_launcher.agents.continuous.sac",
            "serl_launcher.agents.continuous.sac_hybrid_single",
            "serl_launcher.agents.continuous.sac_hybrid_dual",
            "serl_launcher.data.data_store",
            "serl_launcher.networks.reward_classifier",
            "serl_launcher.utils.launcher",
            "serl_launcher.wrappers.serl_obs_wrappers",
            "serl_launcher.wrappers.chunking",
            "franka_env.envs.franka_env", "franka_env.envs.relative_env",
            "franka_env.envs.wrappers", "pyrealsense2", "cv2",
        ]
        for name in modules:
            importlib.import_module(name)
        return modules

    try:
        check("syntax", syntax)
        check("dependencies", dependencies)
        check("core_imports", imports)

        import gymnasium as gym
        import jax
        import jax.numpy as jnp
        import numpy as np
        import optax
        from flax.training import checkpoints
        from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore
        from serl_launcher.networks.reward_classifier import create_classifier
        from serl_launcher.utils.launcher import (
            make_bc_agent, make_sac_pixel_agent, make_trainer_config,
        )

        def accelerator():
            devices = jax.devices()
            if args.require_gpu:
                assert all(device.platform == "gpu" for device in devices), devices
            x = jnp.ones((256, 256), dtype=jnp.float32)
            y = jax.jit(lambda a: a @ a)(x).block_until_ready()
            np.testing.assert_allclose(np.asarray(y), 256.0)
            return [{"device": str(device), "platform": device.platform,
                     "device_kind": device.device_kind} for device in devices]

        check("jax_device_and_jit", accelerator)

        image_keys = ["wrist_1", "wrist_2"]
        observation_space = gym.spaces.Dict({
            "state": gym.spaces.Box(-np.inf, np.inf, (1, 19), dtype=np.float32),
            **{key: gym.spaces.Box(0, 255, (1, 128, 128, 3), dtype=np.uint8)
               for key in image_keys},
        })
        action_space = gym.spaces.Box(-1, 1, (6,), dtype=np.float32)
        sample = {"state": np.zeros((1, 19), dtype=np.float32),
                  **{key: np.zeros((1, 128, 128, 3), dtype=np.uint8)
                     for key in image_keys}}
        buffer = MemoryEfficientReplayBufferDataStore(
            observation_space, action_space, capacity=32, image_keys=image_keys,
        )

        def replay():
            for step in range(16):
                obs = {k: np.full_like(v, step) for k, v in sample.items()}
                next_obs = {k: np.full_like(v, step + 1) for k, v in sample.items()}
                buffer.insert(dict(observations=obs, next_observations=next_obs,
                                   actions=np.zeros(6, np.float32),
                                   rewards=float(step == 15), masks=float(step != 15),
                                   dones=step == 15))
            batch = buffer.sample(4, pack_obs_and_next_obs=False)
            for key in image_keys:
                assert batch["observations"][key].shape == (4, 1, 128, 128, 3)
                np.testing.assert_array_equal(
                    batch["next_observations"][key], batch["observations"][key] + 1,
                )
            packed = buffer.sample(4, pack_obs_and_next_obs=True)
            assert packed["observations"]["wrist_1"].shape == (4, 2, 128, 128, 3)
            cfg = make_trainer_config()
            return {"inserted_transitions": 16, "buffer_slots": len(buffer),
                    "action_shape": list(action_space.shape),
                    "observation_shapes": {k: list(v.shape) for k, v in sample.items()},
                    "trainer_ports": [cfg.port_number, cfg.broadcast_port]}

        check("replay_and_contract", replay)

        def weights():
            path = Path.home() / ".serl/resnet10_params.pkl"
            assert path.is_file(), f"Pretrained weights missing: {path}"
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            assert sha256 == "175745d43d30233eb01b5369465d1c24c11b8ee71ccb734cc1c1bca13e07f57b"
            return {"path": str(path), "sha256": sha256}

        check("pretrained_weights", weights)
        batch = buffer.sample(2, pack_obs_and_next_obs=False)

        def distributions():
            from serl_launcher.networks.actor_critic_nets import TanhMultivariateNormalDiag
            low = jnp.array([-2.0, 0.5, -0.25])
            high = jnp.array([1.0, 4.5, 0.75])
            loc = jnp.array([0.1, -0.2, 0.3])
            scale = jnp.array([0.7, 0.8, 0.9])
            dist = TanhMultivariateNormalDiag(loc, scale, low, high)
            samples, log_probs = dist.sample_and_log_prob(
                seed=jax.random.PRNGKey(5), sample_shape=(128,))
            assert np.all(np.asarray(samples) > np.asarray(low))
            assert np.all(np.asarray(samples) < np.asarray(high))
            np.testing.assert_allclose(log_probs, dist.log_prob(samples), rtol=1e-4, atol=1e-4)
            z = jnp.array([0.2, -0.4, 0.6])
            action = (high + low) / 2 + (high - low) / 2 * jnp.tanh(z)
            expected = jnp.sum(-0.5 * ((z - loc) / scale) ** 2
                               - jnp.log(scale) - 0.5 * jnp.log(2 * jnp.pi)
                               - jnp.log((high - low) / 2)
                               - jnp.log(1 - jnp.tanh(z) ** 2))
            np.testing.assert_allclose(dist.log_prob(action), expected, rtol=1e-5)
            grad = jax.grad(lambda mean: TanhMultivariateNormalDiag(
                mean, scale, low, high).log_prob(action))(loc)
            np.testing.assert_allclose(grad, (z - loc) / scale ** 2, rtol=1e-5)
            for edge in (low + 1e-5, high - 1e-5):
                assert np.isfinite(np.asarray(dist.log_prob(edge))).all()
            return {"samples": 128, "bounds": True, "analytic_log_prob": True,
                    "analytic_gradient": True, "near_boundary_finite": True}

        check("distribution_sample_log_prob_grad", distributions)

        def agent_check(factory, bounded):
            agent = factory(seed=42, sample_obs=sample, sample_action=action_space.sample(),
                            image_keys=image_keys, encoder_type="resnet-pretrained")
            action = np.asarray(agent.sample_actions(sample, seed=jax.random.PRNGKey(1)))
            assert action.shape == (6,) and np.isfinite(action).all()
            if bounded:
                assert np.all(np.abs(action) <= 1)
            updated = agent
            updates = args.sac_updates if bounded else 1
            update_started = time.monotonic()
            for index in range(updates):
                updated, info = updated.update(batch)
                jax.block_until_ready(updated)
                assert all(np.isfinite(np.asarray(x)).all()
                           for x in jax.tree_util.tree_leaves(info)), index
            update_seconds = time.monotonic() - update_started
            assert all(np.isfinite(np.asarray(x)).all()
                       for x in jax.tree_util.tree_leaves(updated.state))
            assert any(not np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(
                jax.tree_util.tree_leaves(agent.state.params),
                jax.tree_util.tree_leaves(updated.state.params),
            )), "Optimizer did not change parameters"
            with tempfile.TemporaryDirectory(prefix="hilserl-stage1-") as tmp:
                checkpoints.save_checkpoint(tmp, updated.state, step=1)
                assert checkpoints.latest_checkpoint(tmp) is not None
                restored = checkpoints.restore_checkpoint(tmp, target=agent.state)
                for a, b in zip(jax.tree_util.tree_leaves(updated.state),
                                jax.tree_util.tree_leaves(restored)):
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            return {"action": action.tolist(), "optimizer_updates": updates,
                    "update_seconds_including_compile": update_seconds,
                    "checkpoint_roundtrip": True,
                    "metrics": jax.tree_util.tree_map(lambda v: np.asarray(v).tolist(), info)}

        check("bc_forward_update_checkpoint", lambda: agent_check(make_bc_agent, False))
        jax.clear_caches()
        check("sac_forward_update_checkpoint", lambda: agent_check(make_sac_pixel_agent, True))
        jax.clear_caches()

        def classifier():
            model = create_classifier(jax.random.PRNGKey(2), sample, image_keys)

            @jax.jit
            def update(state):
                def loss(params):
                    logits = state.apply_fn({"params": params}, batch["observations"], train=False)
                    labels = jnp.array([[0.0], [1.0]])
                    return optax.sigmoid_binary_cross_entropy(logits, labels).mean()
                value, grads = jax.value_and_grad(loss)(state.params)
                return state.apply_gradients(grads=grads), value

            updated, loss = update(model)
            jax.block_until_ready(updated)
            assert np.isfinite(float(loss)) and int(updated.step) == 1
            assert any(not np.array_equal(np.asarray(a), np.asarray(b))
                       for a, b in zip(jax.tree_util.tree_leaves(model.params),
                                       jax.tree_util.tree_leaves(updated.params)))
            with tempfile.TemporaryDirectory(prefix="hilserl-classifier-") as tmp:
                checkpoints.save_checkpoint(tmp, updated, step=1)
                restored = checkpoints.restore_checkpoint(tmp, target=model)
                for a, b in zip(jax.tree_util.tree_leaves(updated),
                                jax.tree_util.tree_leaves(restored)):
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            return {"binary_cross_entropy": float(loss), "optimizer_updates": 1,
                    "parameters_changed": True, "checkpoint_roundtrip": True}

        check("reward_classifier_forward_update", classifier)
        report["status"] = "passed"
    except Exception:
        report["status"] = "failed"
        report["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"Report: {args.report}", flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
