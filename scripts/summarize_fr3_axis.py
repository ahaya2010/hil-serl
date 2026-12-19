#!/usr/bin/env python3
"""Export recorded finite-axis states and plots; never connects to the robot."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def summarize(directory):
    rows = [
        json.loads(line)
        for line in (directory / "states.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if not rows:
        raise RuntimeError("No recorded states")
    fault_path = directory / "fault-state.json"
    if fault_path.exists():
        fault = json.loads(fault_path.read_text())
        if fault["robot_time_ms"] > rows[-1]["robot_time_ms"]:
            extra = dict(rows[-1])
            extra.update(fault)
            extra["phase"] += " [fault]"
            # Do not carry a previous sample's model values into the fault row.
            for key in ("model_gravity_Nm", "model_gravity_no_payload_Nm", "model_coriolis_Nm"):
                extra[key] = [float("nan")] * 7
            rows.append(extra)
    plan = json.loads((directory / "plan.json").read_text())
    origin = np.asarray(plan["origin"])[12:15]
    times = np.asarray([s["robot_time_ms"] for s in rows], dtype=float) / 1000
    times -= times[0]
    positions = np.asarray([s["O_T_EE"][12:15] for s in rows])
    vectors = {
        key: np.asarray([s[key] for s in rows])
        for key in (
            "q", "q_d", "q_target", "dq", "dq_d", "ddq_d",
            "tau_J", "tau_J_d", "tau_ext_hat_filtered",
            "model_gravity_Nm", "model_gravity_no_payload_Nm",
            "model_coriolis_Nm", "K_F_ext_hat_K", "O_F_ext_hat_K",
        )
    }
    fields = ["time_s", "robot_time_ms", "phase", "segment", "command_index"]
    fields += ["x_m", "y_m", "z_m", "dx_mm", "dy_mm", "dz_mm"]
    fields += [f"{key}_{i+1}" for key, value in vectors.items() for i in range(value.shape[1])]
    with (directory / "joint_states.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for i, row in enumerate(rows):
            writer.writerow(
                [times[i], row["robot_time_ms"], row["phase"], row["segment"], row["command_index"]]
                + positions[i].tolist() + ((positions[i]-origin)*1000).tolist()
                + [float(v) for value in vectors.values() for v in value[i]]
            )
    wrench = vectors["K_F_ext_hat_K"]
    summary = {
        "samples": len(rows),
        "duration_s": float(times[-1]),
        "measured_recording_hz": float((len(rows)-1)/times[-1]) if times[-1] else None,
        "peak_force_N": float(np.linalg.norm(wrench[:, :3], axis=1).max()),
        "peak_torque_Nm": float(np.linalg.norm(wrench[:, 3:], axis=1).max()),
        "peak_abs_joint_torque_Nm": np.abs(vectors["tau_J"]).max(axis=0).tolist(),
        "peak_abs_desired_joint_acceleration_rad_s2": np.abs(vectors["ddq_d"]).max(axis=0).tolist(),
        "max_sample_gap_ms": float(np.diff(times).max()*1000) if len(rows)>1 else None,
        "max_sampled_native_loop_gap_ms": max(s["native_loop_gap_ms"] for s in rows),
        "note": "tau_J includes arm gravity; tau_ext_hat_filtered and K_F_ext_hat_K are estimated external quantities. ddq_d is desired acceleration, not measured joint acceleration.",
    }
    (directory / "analysis.json").write_text(json.dumps(summary, indent=2)+"\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    axes[0].plot(times, (positions-origin)*1000)
    axes[0].set_ylabel("TCP offset (mm)")
    axes[0].legend(["base X", "base Y", "base Z"], loc="upper right")
    for ax, field, ylabel in zip(
        axes[1:], ["q", "dq", "tau_J"],
        ["Joint angle (rad)", "Joint speed (rad/s)", "Measured joint torque (Nm)"],
    ):
        ax.plot(times, vectors[field], linewidth=.7)
        ax.set_ylabel(ylabel)
        ax.legend([f"J{i}" for i in range(1, 8)], ncol=7, fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    for ax in axes:
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(directory / "motion-curves.png", dpi=150)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
