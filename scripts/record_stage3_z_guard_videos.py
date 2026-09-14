#!/usr/bin/env python3
"""Record frozen BC/guard rollouts from the policy's existing camera frames."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts import stage3_z_guard_eval as evaluation

import cv2
import imageio.v2 as imageio
import numpy as np

from nubelax.sim_env import NubelaXSimEnv
from nubelax.wrappers import guard_nonpositive_z

FPS = 20


def video_writer(path):
    return imageio.get_writer(
        str(path), fps=FPS, codec="libx264", pixelformat="yuv420p",
        quality=8, macro_block_size=16, ffmpeg_params=["-movflags", "+faststart"],
    )


def frame(obs, mode, seed, step, sim_time, status, raw_z=0.0, sent_z=0.0, executed_z=0.0):
    canvas = np.full((384, 512, 3), 24, dtype=np.uint8)
    cameras = np.concatenate([obs[key][0][..., ::-1] for key in evaluation.d38.IMAGE_KEYS], axis=1)
    canvas[48:304] = cv2.resize(cameras, (512, 256), interpolation=cv2.INTER_NEAREST)
    state = obs["state"][0]
    title = "RAW BC" if mode == "raw" else "BC + Z GUARD"
    color = (126, 186, 245) if mode == "raw" else (111, 217, 161)
    lines = [
        (f"{title} | seed {seed}", (12, 22), color, 0.6),
        ("wrist_1                         wrist_2", (12, 42), (200, 200, 200), 0.45),
        (f"step {step:03d} | sim {sim_time:5.2f}s | {status.upper()}", (12, 325), color, 0.53),
        (f"depth {(0.05-state[2])*1000:6.2f} mm | XY {np.linalg.norm(state[:2])*1000:5.2f} mm", (12, 348), (230, 230, 230), 0.52),
        (f"Z raw/send/exec: {raw_z:+.3f} / {sent_z:+.3f} / {executed_z:+.3f}", (12, 372), (200, 200, 200), 0.48),
    ]
    for text, origin, ink, scale in lines:
        cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, ink, 1, cv2.LINE_AA)
    return canvas


def record(run, agent, stats, seed, mode):
    env = NubelaXSimEnv()
    started = time.monotonic()
    frames = []
    trace_path = run / "rollouts" / f"{mode}-seed-{seed}.jsonl"
    video_path = run / "videos" / f"{mode}-seed-{seed}.mp4"
    try:
        obs, reset_info = env.reset(seed=seed)
        frames.append(frame(obs, mode, seed, 0, float(env.data.time), "reset"))
        with trace_path.open("x") as trace, video_writer(video_path) as writer:
            trace.write(json.dumps(dict(event="reset", state=obs["state"][0].tolist(), **reset_info)) + "\n")
            writer.append_data(frames[-1])
            for step in range(1, env.max_episode_steps + 1):
                before = obs["state"][0].copy()
                raw, _ = evaluation.guarded_action(agent, stats, obs, "raw")
                action, changed = guard_nonpositive_z(raw) if mode == "z_nonpositive" else (raw, False)
                obs, reward, terminated, truncated, info = env.step(action)
                executed = info["executed_action"]
                trace.write(json.dumps(dict(
                    event="step", step=step, frame_before=step-1, frame_after=step,
                    state_before=before.tolist(), state_after=obs["state"][0].tolist(),
                    raw_action=raw.tolist(), commanded_action=action.tolist(),
                    executed_action=executed.tolist(), z_guard_applied=bool(changed),
                    sim_time_s=info["sim_time_s"], insertion_depth_m=info["insertion_depth_m"],
                    peak_force_n=info["peak_force_n"], termination_reason=info["termination_reason"],
                    terminated=terminated, truncated=truncated, reward=reward,
                )) + "\n")
                frames.append(frame(obs, mode, seed, step, info["sim_time_s"],
                                    info["termination_reason"], raw[2], action[2], executed[2]))
                writer.append_data(frames[-1])
                if terminated or truncated:
                    break
        result = dict(seed=seed, mode=mode, success=bool(reward), steps=step,
                      frames=len(frames), reason=info["termination_reason"],
                      depth_m=info["insertion_depth_m"], peak_force_n=info["peak_force_n"],
                      elapsed_s=time.monotonic()-started, video=str(video_path.relative_to(run)),
                      trace=str(trace_path.relative_to(run)))
        print(f"{mode} seed={seed}: {result['reason']}, steps={step}", flush=True)
        return frames, result
    finally:
        env.close()


def validate_video(path, count, width):
    capture = cv2.VideoCapture(str(path))
    decoded = 0
    varied = False
    try:
        while True:
            ok, pixels = capture.read()
            if not ok:
                break
            if pixels.shape != (384, width, 3):
                raise RuntimeError(f"Unexpected video shape: {path}: {pixels.shape}")
            varied |= float(pixels[48:304].std()) > 15
            decoded += 1
    finally:
        capture.release()
    if decoded != count or not varied:
        raise RuntimeError(f"Video validation failed: {path}, {decoded}/{count} frames")
    return dict(path=path.name, decoded_frames=decoded, width=width, height=384)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[10004, 10017, 10018, 20011])
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    name = args.name or "z-guard-videos-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if Path(name).name != name:
        parser.error("--name must be a directory name")
    run = REPO / "docs/reports/stage3/runs" / name
    run.mkdir(exist_ok=False)
    (run / "videos").mkdir()
    (run / "rollouts").mkdir()
    started = time.monotonic()
    evaluation.write_json(run / "manifest.json", dict(
        started_utc=datetime.now(timezone.utc).isoformat(), seeds=args.seeds,
        checkpoint=str(evaluation.DEFAULT_CHECKPOINT.relative_to(REPO)),
        stats=str(evaluation.DEFAULT_STATS.relative_to(REPO)), fps=FPS,
        images="existing policy observation frames, BGR converted to RGB, nearest 2x enlargement",
        comparison="RAW left; guard right; finished rollout held at its final frame",
        inference="argmax=True; zero optimizer updates", renderer="osmesa",
    ))
    source_paths = [Path(__file__), REPO / "scripts/stage3_z_guard_eval.py",
                    REPO / "scripts/stage3_d38.py", REPO / "serl_robot_infra/nubelax/sim_env.py",
                    REPO / "serl_robot_infra/nubelax/wrappers.py", evaluation.DEFAULT_STATS]
    source_paths += [path for path in evaluation.DEFAULT_CHECKPOINT.rglob("*") if path.is_file()]
    evaluation.write_json(run / "source-hashes.json", {
        str(path.relative_to(REPO)): evaluation.sha256_file(path) for path in source_paths
    })
    jax = evaluation.d38.learning_modules()
    agent, stats = evaluation.load_policy(jax, evaluation.DEFAULT_CHECKPOINT, evaluation.DEFAULT_STATS)
    episodes, videos = [], []
    overview_path = run / "videos" / "comparison-overview.mp4"
    overview_count = 0
    with video_writer(overview_path) as overview:
        for seed in args.seeds:
            raw, raw_result = record(run, agent, stats, seed, "raw")
            guarded, guarded_result = record(run, agent, stats, seed, "z_nonpositive")
            episodes.extend([raw_result, guarded_result])
            for result in (raw_result, guarded_result):
                videos.append(validate_video(run / result["video"], result["frames"], 512))
            comparison = run / "videos" / f"compare-seed-{seed}.mp4"
            count = max(len(raw), len(guarded)) + FPS
            with video_writer(comparison) as writer:
                for index in range(count):
                    pixels = np.concatenate([raw[min(index, len(raw)-1)],
                                             guarded[min(index, len(guarded)-1)]], axis=1)
                    writer.append_data(pixels)
                    overview.append_data(pixels)
                    overview_count += 1
            videos.append(validate_video(comparison, count, 1024))
            cv2.imwrite(str(run / f"preview-seed-{seed}.jpg"), pixels[..., ::-1])
    videos.append(validate_video(overview_path, overview_count, 1024))
    evaluation.write_json(run / "summary.json", dict(episodes=episodes, elapsed_s=time.monotonic()-started))
    evaluation.write_json(run / "validation.json", dict(status="passed", videos=videos))
    with (run / "files.sha256").open("x") as hashes:
        for path in sorted(run.rglob("*")):
            if path.is_file() and path.name != "files.sha256":
                hashes.write(f"{evaluation.sha256_file(path)}  {path.relative_to(REPO)}\n")
    print(f"Overview: {overview_path}", flush=True)


if __name__ == "__main__":
    main()
