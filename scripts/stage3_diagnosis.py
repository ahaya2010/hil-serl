"""Inference-only D0-D3 audit of the frozen stage-three BC checkpoint."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["WANDB_MODE"] = "disabled"

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from nubelax.sim_env import NubelaXSimEnv, scripted_action
from stage3_pipeline import IMAGE_KEYS, learning_modules, observation, replay_from
from verify_stage3 import ROOT, sha256

SEEDS = list(range(10000, 10020))
BASE = ROOT / "docs/reports/stage3/runs/review-lclebayy"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def gpu_status():
    return subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader"], text=True, timeout=10).strip()


@contextmanager
def phase(run, name):
    started = time.monotonic()
    row = dict(phase=name, started_utc=datetime.now(timezone.utc).isoformat(), gpu_start=gpu_status())
    print(f"START {name}", flush=True)
    try:
        yield
        row["status"] = "completed"
    except BaseException as error:
        row.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        row.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_s=time.monotonic()-started)
        with (run / "wall-clock.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(f"{row['status'].upper()} {name} {row['elapsed_s']:.1f}s", flush=True)


def queue_array(env):
    return np.asarray(list(env._queue), np.float64).reshape(-1, 6)


def checked_oracle(env, obs):
    before = (env.data.qpos.copy(), env.data.qvel.copy(), queue_array(env), env.data.time)
    saved = {key: value.copy() for key, value in obs.items()}
    command = scripted_action(obs)
    for left, right in zip(before, (env.data.qpos, env.data.qvel, queue_array(env), env.data.time)):
        np.testing.assert_array_equal(left, right)
    for key in obs:
        np.testing.assert_array_equal(saved[key], obs[key])
    return command


def phase_label(state, contact):
    if NubelaXSimEnv.socket_top - state[2] > 0:
        return "insertion"
    if contact:
        return "contact"
    return "approach" if state[2] > NubelaXSimEnv.socket_top else "off_contact"


def contact_now(env):
    return any(env.peg_id in (env.data.contact[i].geom1, env.data.contact[i].geom2)
               for i in range(env.data.ncon))


def expected_executed(state, selected):
    xyz = state[:3].astype(np.float64)
    target = np.clip(xyz + selected[:3] * NubelaXSimEnv.scale[:3],
                     NubelaXSimEnv.lower, NubelaXSimEnv.upper)
    current = Rotation.from_euler("xyz", state[3:6])
    rotation = Rotation.from_rotvec(selected[3:] * NubelaXSimEnv.scale[3:]) * current
    if np.any(np.abs(rotation.as_rotvec()) > 0.25):
        rotation = current
    return np.r_[(target-xyz)/NubelaXSimEnv.scale[:3],
                 (rotation * current.inv()).as_rotvec()/NubelaXSimEnv.scale[3:]]


def assert_pair(initial, candidate, old_params, new_params):
    for key in initial:
        np.testing.assert_array_equal(initial[key], candidate[key])
    assert {k: v for k, v in old_params.items() if k != "delay_steps"} == {
        k: v for k, v in new_params.items() if k != "delay_steps"}
    assert new_params["delay_steps"] == 0


def load_agent():
    jax = learning_modules()
    from flax.training import checkpoints
    from serl_launcher.agents.continuous.bc import BCAgent
    from serl_launcher.common.common import JaxRLTrainState
    from serl_launcher.utils.launcher import make_bc_agent
    spec = NubelaXSimEnv(spec_only=True)
    spec.observation_space.seed(0)
    spec.action_space.seed(0)
    agent = make_bc_agent(0, spec.observation_space.sample(), spec.action_space.sample(), IMAGE_KEYS)
    state = checkpoints.restore_checkpoint(str(BASE / "bc-final"), agent.state)
    assert int(state.step) == 1000
    agent = agent.replace(state=state)
    # Fail closed if a later diagnostic accidentally attempts an optimizer update.
    def forbidden(*args, **kwargs):
        raise RuntimeError("Training updates are forbidden during D0-D3")
    BCAgent.update = forbidden
    JaxRLTrainState.apply_gradients = forbidden
    def encoder(module, obs):
        return module.modules["actor"].get_features(obs)
    encode = jax.jit(lambda obs: state.apply_fn({"params": state.params}, obs, method=encoder))
    sample = spec.observation_space.sample()
    np.asarray(encode(sample))
    np.asarray(agent.sample_actions(sample, argmax=True))
    spec.close()
    return agent, encode


def rollout(run, condition, seed, agent, encode, reference=None):
    folder = run / "rollouts" / condition
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / str(seed)
    env = NubelaXSimEnv()
    video = None
    try:
        options = {"randomization": {"delay_steps": 0}} if condition == "zero-delay" else None
        obs, reset = env.reset(seed=seed, options=options)
        if reference is not None:
            with np.load(run / "rollouts/baseline" / f"{seed}.npz", allow_pickle=False) as old:
                assert_pair({key: old[key][:1] for key in ("state", *IMAGE_KEYS)}, obs,
                            reference["randomization"], reset["randomization"])
        rows = {key: [obs[key][0].copy()] for key in obs}
        features, commands, raw_actions, oracles, applied, phases = [], [], [], [], [], []
        contacts, sim_times = [], []
        videos = run / "videos" / condition
        videos.mkdir(parents=True, exist_ok=True)
        video = cv2.VideoWriter(str(videos / f"{seed}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (256, 128))
        if not video.isOpened():
            raise RuntimeError("Video writer unavailable")
        video.write(np.concatenate([obs[key][0] for key in IMAGE_KEYS], axis=1))
        with path.with_suffix(".jsonl").open("w") as handle:
            handle.write(json.dumps(dict(event="reset", **reset)) + "\n")
            for step in range(env.max_episode_steps):
                before_state = obs["state"][0].copy()
                oracle = checked_oracle(env, obs)
                raw = np.asarray(agent.sample_actions(obs, argmax=True))
                assert np.isfinite(raw).all()
                command = oracle if condition == "oracle" else raw
                features.append(np.asarray(encode(obs)).reshape(-1))
                before_queue = queue_array(env)
                selected = before_queue[0] if len(before_queue) else np.clip(command, -1, 1)
                contact = contact_now(env)
                label = phase_label(before_state, contact)
                sim_before = float(env.data.time)
                next_obs, reward, term, trunc, info = env.step(command)
                np.testing.assert_allclose(expected_executed(before_state, selected),
                                           info["executed_action"], atol=3e-6, rtol=1e-5)
                for key in rows:
                    rows[key].append(next_obs[key][0].copy())
                commands.append(np.clip(command, -1, 1))
                raw_actions.append(raw)
                oracles.append(oracle)
                applied.append(info["executed_action"])
                phases.append(label)
                contacts.append(contact)
                sim_times.append(sim_before)
                record = dict(event="step", step=step, frame_before=step, frame_after=step+1,
                    utc=datetime.now(timezone.utc).isoformat(), monotonic_s=time.monotonic(),
                    sim_time_before=sim_before, sim_time_after=info["sim_time_s"],
                    bc_raw=raw.tolist(), command_clipped=np.clip(command, -1, 1).tolist(),
                    oracle_command=oracle.tolist(), selected=selected.tolist(),
                    executed=info["executed_action"].tolist(), queue_before=before_queue.tolist(),
                    queue_after=queue_array(env).tolist(), state_before=before_state.tolist(),
                    state_after=next_obs["state"][0].tolist(), phase=label, contact=contact,
                    xy_error_m=float(np.linalg.norm(before_state[:2])),
                    rotation_error_rad=float(Rotation.from_euler("xyz", before_state[3:6]).magnitude()),
                    insertion_depth_m=info["insertion_depth_m"], force_before_n=float(np.linalg.norm(before_state[12:15])),
                    peak_force_n=info["peak_force_n"], reward=reward, terminated=term, truncated=trunc,
                    termination_reason=info["termination_reason"])
                handle.write(json.dumps(record) + "\n")
                video.write(np.concatenate([next_obs[key][0] for key in IMAGE_KEYS], axis=1))
                obs = next_obs
                if term or trunc:
                    break
        np.savez_compressed(path.with_suffix(".npz"), **{key: np.stack(value) for key, value in rows.items()},
            features=np.stack(features), bc_raw=np.stack(raw_actions), commands=np.stack(commands),
            oracle=np.stack(oracles), executed=np.stack(applied), phase=np.array(phases),
            contact=np.array(contacts), sim_time=np.array(sim_times))
        result = dict(seed=seed, condition=condition, randomization=reset["randomization"],
            steps=len(commands), success=bool(reward), reason=info["termination_reason"],
            peak_force_n=info["peak_force_n"], final_xy_error_m=float(np.linalg.norm(obs["state"][0, :2])),
            final_depth_m=info["insertion_depth_m"], phase_counts={p: phases.count(p) for p in sorted(set(phases))})
        if reference and reference["randomization"]["delay_steps"] == 0:
            with np.load(run / "rollouts/baseline" / f"{seed}.npz", allow_pickle=False) as old:
                with np.load(path.with_suffix(".npz"), allow_pickle=False) as new:
                    for key in new.files:
                        np.testing.assert_array_equal(old[key], new[key])
            result["original_zero_delay_trajectory_identical"] = True
        return result
    finally:
        if video is not None:
            video.release()
        env.close()


def audit_episode(item, data, events):
    commands = [row for row in events if row["event"] == "step"]
    count = len(data["actions"])
    assert count == len(commands) == item["transitions"]
    assert events[0]["episode_id"] == item["episode_id"]
    assert events[0]["randomization"] == item["randomization"]
    assert all(len(data[key]) == count+1 for key in ("state", *IMAGE_KEYS))
    assert bool(data["dones"][-1]) and not np.any(data["dones"][:-1])
    proposals = np.asarray([row["proposed_action"] for row in commands], np.float32)
    delay = item["randomization"]["delay_steps"]
    selected = np.concatenate([np.zeros((delay, 6)), np.clip(proposals, -1, 1)])[:count]
    for t, row in enumerate(commands):
        assert row["step"] == t and row["episode_id"] == item["episode_id"]
        np.testing.assert_array_equal(data["state"][t+1], np.asarray(row["state"], np.float32))
        np.testing.assert_array_equal(data["actions"][t], np.asarray(row["executed_action"], np.float32))
        np.testing.assert_allclose(expected_executed(data["state"][t], selected[t]), data["actions"][t], atol=3e-6, rtol=1e-5)
        assert data["rewards"][t] == row["reward"]
        assert data["dones"][t] == (row["terminated"] or row["truncated"])
        assert data["masks"][t] == float(not row["terminated"])
        if item["expert"]:
            np.testing.assert_allclose(scripted_action(observation(data, t)), proposals[t], atol=1e-7)
    return proposals, dict(index=item["index"], transitions=count, delay=delay,
        input_clip_steps=int(np.any(np.abs(proposals) > 1, axis=1).sum()),
        target_clip_steps=int(np.any(np.abs(selected-data["actions"]) > 3e-6, axis=1).sum()),
        proposed_executed_different_steps=int(np.any(np.abs(proposals-data["actions"]) > 3e-6, axis=1).sum()))


def check_replay(item, data):
    spec = NubelaXSimEnv(spec_only=True)
    replay = replay_from([(item, data)], spec, 3)
    # Feed explicit indices through the public sampler's RNG interface.
    indices = np.flatnonzero(replay._is_correct_index[:len(replay)])
    assert len(indices) == len(data["actions"])
    class FixedIndices:
        def __init__(self, values):
            self.values = values
        def integers(self, *args, **kwargs):
            return self.values.copy()
    for start in range(0, len(indices), 32):
        selected = indices[start:start+32]
        replay._np_random = FixedIndices(selected)
        sampled = replay.sample(len(selected))
        for key in ("state", *IMAGE_KEYS):
            np.testing.assert_array_equal(sampled["observations"][key][:, 0], data[key][start:start+len(selected)])
            np.testing.assert_array_equal(sampled["next_observations"][key][:, 0], data[key][start+1:start+len(selected)+1])
        np.testing.assert_array_equal(sampled["actions"], data["actions"][start:start+len(selected)])
    spec.close()


def analyse_dataset(run, agent, encode):
    from stage3_diagnosis_metrics import grouped_errors
    manifest = json.loads((BASE / "dataset.json").read_text())
    audits, output = [], {"train": [], "validation": []}
    for item in manifest["episodes"]:
        path = BASE / item["path"]
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        events = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
        proposals, audit = audit_episode(item, data, events)
        audits.append(audit)
        check_replay(item, data)
        if item["expert"] and item["success"]:
            predicted, features = [], []
            for offset in range(0, len(proposals), 32):
                obs = {key: data[key][offset:min(offset+32, len(proposals)), None] for key in ("state", *IMAGE_KEYS)}
                predicted.append(np.asarray(agent.sample_actions(obs, argmax=True)))
                features.append(np.asarray(encode(obs)))
            # Archived data has forces, not contact counts; name this proxy explicitly.
            phases = [phase_label(state, np.linalg.norm(state[12:15]) > 1e-6) for state in data["state"][:-1]]
            output[item["split"]].append(dict(predicted=np.concatenate(predicted), features=np.concatenate(features),
                proposed=proposals, executed=data["actions"], state=data["state"][:-1], phase=np.array(phases),
                episode=np.full(len(proposals), item["index"]), frame=np.arange(len(proposals)),
                delay=np.full(len(proposals), item["randomization"]["delay_steps"])))
        if (item["index"]+1) % 30 == 0:
            print(f"Audited dataset {item['index']+1}/360", flush=True)
    write_json(run / "timing-audit.json", dict(status="passed", episodes=audits,
        all_replay_frames_checked=True, archived_phase_contact="net contact force norm > 1e-6 N (proxy)",
        actual_hardware_timestamps="unverified; no robot",
        intervention_semantics="record_demos: pre-step obs + commanded/intervention action; SpacemouseIntervention returns input before Franka action clipping and pose safety clipping; RelativeFrame maps it back using pre-step transform; no executed feedback label"))
    combined = {}
    for split, chunks in output.items():
        combined[split] = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}
        folder = run / "open-loop"
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / f"{split}.npz", **combined[split])
        write_json(folder / f"{split}.json", grouped_errors(combined[split]))
    assert len(combined["train"]["predicted"]) == 15279
    return combined


def archive(run, report):
    paths = [path for path in sorted(run.rglob("*")) if path.is_file()]
    with (report / "files.sha256").open("w") as handle:
        for path in paths:
            handle.write(f"{sha256(path)}  {path.relative_to(ROOT)}\n")
    return dict(files=len(paths), bytes=sum(path.stat().st_size for path in paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="diagnosis-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()
    if not args.name.startswith("diagnosis-") or Path(args.name).name != args.name:
        parser.error("name must be a single directory starting with diagnosis-")
    os.umask(0o022)
    report = ROOT / "docs/reports/stage3" / args.name
    run = ROOT / "docs/reports/stage3/runs" / args.name
    if report.exists() or run.exists():
        parser.error("Use a new run name; existing evidence cannot be overwritten")
    report.mkdir(parents=True)
    run.mkdir(parents=True)
    print(f"RUN {run}", flush=True)
    result = dict(status="running", training_updates=0, phases={})
    try:
        with phase(run, "D0-integrity"):
            check = subprocess.run(["sha256sum", "-c", "docs/reports/stage3/review-lclebayy/files.sha256"],
                                   cwd=ROOT, capture_output=True, text=True, timeout=120)
            (run / "baseline-integrity.log").write_text(check.stdout+check.stderr)
            check.check_returncode()
            old_result = json.loads((ROOT / "docs/reports/stage3/review-lclebayy/result.json").read_text())
            source = {path: sha256(ROOT / path) for path in old_result["source_sha256"]}
            assert source == old_result["source_sha256"], "Baseline runtime source changed"
            new_source = {str(path.relative_to(ROOT)): sha256(path) for path in [
                Path(__file__), ROOT / "scripts/stage3_diagnosis_metrics.py",
                ROOT / "tests/test_stage3_diagnosis.py", ROOT / "docs/stage3-diagnosis-plan.md"]}
            write_json(run / "manifest.json", dict(git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                baseline_source_sha256=source, diagnosis_source_sha256=new_source,
                baseline=str(BASE.relative_to(ROOT)), seeds=SEEDS, command=[sys.executable, *sys.argv],
                oracle="nubelax.sim_env.scripted_action", oracle_sha256=hashlib.sha256(inspect.getsource(scripted_action).encode()).hexdigest(),
                gpu=gpu_status(), python=sys.version, zero_delay_only_override={"delay_steps": 0},
                thresholds=dict(rmse=0.05, p95=0.10, class_accuracy=0.95, min_episode_support=5, variance_floor=1e-6),
                archive_policy="Full arrays and videos local ignored runs; only README and SHA list in report directory"))
            agent, encode = load_agent()
        with phase(run, "D0-baseline-and-D1-traces"):
            baseline = []
            for seed in SEEDS:
                baseline.append(rollout(run, "baseline", seed, agent, encode))
                print(f"BC baseline {seed}: {baseline[-1]['reason']}", flush=True)
            write_json(run / "baseline.json", baseline)
            assert all(not row["success"] and row["reason"] == "time_limit" for row in baseline)
            result["phases"]["D0"] = "passed"
        with phase(run, "D0-oracle-reference"):
            oracle = [rollout(run, "oracle", seed, agent, encode) for seed in SEEDS]
            write_json(run / "oracle.json", dict(identity="nubelax.sim_env.scripted_action", episodes=oracle,
                                                successes=sum(row["success"] for row in oracle)))
            print(f"Oracle {sum(row['success'] for row in oracle)}/20", flush=True)
        with phase(run, "D2-zero-delay"):
            zero = [rollout(run, "zero-delay", seed, agent, encode, baseline[index]) for index, seed in enumerate(SEEDS)]
            write_json(run / "zero-delay.json", dict(episodes=zero, successes=sum(row["success"] for row in zero),
                paired_parameters_passed=True, original_zero_delay_identical=sum(row.get("original_zero_delay_trajectory_identical", False) for row in zero)))
            print(f"BC zero delay {sum(row['success'] for row in zero)}/20", flush=True)
        with phase(run, "D2-timing-and-D3-open-loop"):
            combined = analyse_dataset(run, agent, encode)
            result["phases"]["D2"] = "passed"
            result["phases"]["D3"] = json.loads((run / "open-loop/train.json").read_text())["gate"]
        with phase(run, "D1-distributions-and-plots"):
            from stage3_diagnosis_metrics import distributions_and_plots
            distributions_and_plots(run, combined)
            result["phases"]["D1"] = "passed"
        with phase(run, "evidence-validation"):
            for path in sorted((run / "videos").rglob("*.mp4")):
                capture = cv2.VideoCapture(str(path))
                frames = 0
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    assert frame.shape == (128, 256, 3) and frame.std() > 15
                    frames += 1
                capture.release()
                with np.load(run / "rollouts" / path.parent.name / f"{path.stem}.npz", allow_pickle=False) as data:
                    assert frames == len(data["state"])
            assert int(agent.state.step) == 1000
            result.update(status="completed", oracle_successes=sum(row["success"] for row in oracle),
                          baseline_successes=0, zero_delay_successes=sum(row["success"] for row in zero))
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        (run / "error.log").write_text(traceback.format_exc())
        traceback.print_exc()
    finally:
        write_json(run / "result.json", result)
        sizes = archive(run, report)
        (report / "README.md").write_text(
            f"# Stage-three BC diagnosis\n\nStatus: `{result['status']}`. No training updates.\n\n"
            f"Full evidence: `docs/reports/stage3/runs/{args.name}/` ({sizes['files']} files, {sizes['bytes']} bytes), ignored by Git.\n\n"
            f"Result and phase gates: `result.json` in that directory. A completed audit does not mean BC passed.\n\n"
            "Reproduce from repository root with the hilserl environment (a new name is required):\n\n"
            "```bash\n/opt/conda/envs/hilserl/bin/python -B scripts/stage3_diagnosis.py\n"
            f"sha256sum -c docs/reports/stage3/{args.name}/files.sha256\n```\n")
        print(json.dumps(result, indent=2), flush=True)
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
