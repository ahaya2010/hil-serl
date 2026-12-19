# FR3 preheld MuJoCo simulation (P1/P2)

`NubelaXSimEnv` implements the P2 insertion task and registers `NubelaXSim-v0`.
The experiment names are `nubelax_sim` and `fr3_preheld`; their fake environments
expose the same spaces without loading physics, devices or network clients.
`fr3_preheld` currently supports offline conversion only. See
[the P2 report](../../docs/reports/sim/p2-20260920/README.md).

The lower-level `FR3PhysicsEnv` remains the P1 diagnostic environment: its reward
is always zero. Use `NubelaXSimEnv` for task success, failure and reset semantics.

From the repository root, in the P0 Python 3.10 environment:

```bash
python scripts/fetch_sim_assets.py
python -m pip install -c environment/constraints-local-candidate.txt -e ./serl_robot_infra
python scripts/verify_sim.py --phase p1 --exp-name nubelax_sim --steps 1000 \
  --render-backend egl --run-dir runs/p1/my-check
python scripts/verify_sim.py --phase p2 --steps 1000 --episodes 20 \
  --run-dir runs/p2/my-check
python scripts/preview_sim.py --phase p2 --seconds 60
```

Run directories must be new. `--help` is available on all three scripts. Select
EGL or GLFW before importing MuJoCo, in separate processes. Headless observation
rendering uses EGL; the native window lazily imports `mujoco.viewer` with GLFW.

Window commands: W/S = base X, A/D = base Y, Q/E = base Z; I/K, J/L, U/O rotate
about base X/Y/Z. Each key event submits one 0.2-scale policy command; Esc exits.
The window stops on a fault or the episode limit. This is an inspection tool:
no held-key HIL logic, focus-loss handling, or replay/intervention collection is
claimed. The automatic window smoke test does not represent human task operation.

P6 uses the separate `--intervention keyboard` training mode, which provides
held-key input, focus-loss pause, video and online/demo replay recording through
`intervention.py`. See [keyboard and USB instructions](../../docs/simulation-training.md#p6键盘接管与-usb-演示).
`scripts/demo_usb_sim.py` opens a native GLFW/MuJoCo window for a separately
versioned, scripted USB-shaped insertion/withdrawal demo. Neither the old preview
nor this USB demo is evidence of 20 human HIL segments.

The separate `usb_sim` experiment trains a USB-specific BC policy with the same
default RGB/state/action contract, randomized socket positions and rectangular
insertion checks. `scripts/run_usb_policy.py` displays learned insertion and
optional feedback-controlled withdrawal. See [USB simulation](../../docs/usb-simulation.md)
for collection, training, evaluation and window commands.

## Scene and control

- Pinned Menagerie `franka_fr3` (not Panda and not FR3 v2), Apache-2.0. Exact source
  commit and per-file SHA-256 are in `assets/source.json`; original MJCF/license
  remain unmodified. The 33.7 MB downloaded subset includes 40 files; large meshes
  are ignored and fetched with checksum verification instead of committed.
- `scene.py` replaces all seven position actuators with direct torque motors and
  adds a 0.20 kg cylindrical fixture plus a 0.012 kg, radius 5 mm rigid peg. The
  TCP is 40 mm beyond the upstream attachment site; tip is a further 20 mm along
  tool +Z. This is a simulation fixture, not a model of a confirmed real gripper.
- The 24 overlapping convex wall boxes form an open bore of inscribed radius
  5.5 mm. Rim is at base `[0.5, 0, 0.20]` m, walls extend 30 mm down. The table
  top is at 0.145 m and feet are outside the bore. No concave collision mesh or
  hidden cap fills the insertion path.
- `configs/sim_p1.json` records the candidate parameters. Workspace bounds are in
  a fixture frame with base-aligned axes: `p_base = p_fixture + hole_center`.
  P2 additionally supports rotated fixture frames via `fixture_quaternion_xyzw`.
- 20 Hz high-level commands, 1 ms physics/control, 50 substeps. Translation is
  2 mm per unit action and rotation 0.02 rad, left multiplied in the base frame.
  Every high-level target starts from measured TCP; it never accumulates through
  a wall. The substep reference error is limited to 5 mm / 0.05 rad.
- `tau = J.T @ (K*pose_error - D*twist) + N @ posture + qfrc_bias`.
  `qfrc_bias` compensates MuJoCo gravity/Coriolis terms. `N = I - pinv(J) @ J` is a
  kinematic nullspace projector, not dynamically consistent operational-space
  control. Gains, torque limits, and 1000 Nm/s slew limits are explicitly saved.
- Original link mass/inertia/damping/armature are retained. Joint frictionloss is
  deliberately set to the documented candidate 0.05 Nm for insertion debugging;
  this and the controller/contact parameters are not identified FR3 dynamics.
- Reset alone writes qpos via damped IK. It settles for at least 0.2 s, at most
  1 s, requiring <1 mm/s TCP speed and no contact. During step all motion comes
  from torque and `mj_step`. Failed reset requires a new reset.
- Contact wrench sums tool contacts at TCP in the base frame, including moment
  arms. It is physics contact ground truth, not a real sensor or a load estimate.
  The 10 N threshold is checked each substep and freezes further stepping until
  reset; it is a termination trigger, not a guarantee that transient force never
  exceeds 10 N. Larger/faster impacts can overshoot it.

## Observations and evidence

P1 exposes `(1,19)` state and two RGB `(1,128,128,3)` observations for exercising
rendering. Field order is TCP xyz/Euler xyz, base linear/angular velocity, base
contact force/torque, configured 0.01 m opening. `wrist_1` is tool-mounted and
`wrist_2` is fixed oblique/global. Camera images are observations, not diagnostic
synthetic patterns. P2 freezes the candidate layout in `configs/sim_p2_l1.json`
and validates the shared FR3 adapter offline.
`render_images=False` provides state-only observations for physical unit checks.

The verifier saves two 640x480 views, close-ups, contact video, CSV/PNG response
curves, final generated MJCF/config and JSON provenance. Video samples every two
policy steps and plays at 20 fps (2x simulation speed). The CSV time is simulation
time. Plotted force samples are at policy rate; reported peaks cover every
substep, so peaks can exceed the plotted values.

`controller_traces.npz` contains `references` (base position 3, xyzw orientation 4,
commanded joint torque 7), `reference_times`, `wrenches` (base force 3/torque 3), and
`accepted_actions` (simulation command time, accepted target xyz+xyzw, clipped
normalized action 6). Each of aligned/rim/sidewall has 195 commands with 50 rows
per command. Simulation time restarts on reset; scenario order is preserved.

No ROS, camera device, robot endpoint, or controller server is opened. This
physics baseline does not demonstrate real-robot insertion, policy success,
photorealism, or exact real-time performance. Model/tool revisions remain
candidates until the hardware manifest can be completed on site.

## P2 contract and task

`configs/fr3_preheld/policy_schema.json` freezes `fr3-preheld-v1`: base-frame
XYZ increments and left-multiplied rotation vectors, 2 mm / 0.02 rad per unit at
20 Hz. State is float32 `(1,19)`: TCP xyz, Euler xyz, base linear/angular TCP
velocity, external base force/torque about TCP, gripper width in metres.
Both images are RGB uint8 `(1,128,128,3)`; legacy Mock BGR is unchanged.
Workspace clipping preserves translation direction; `executed_action` records
the accepted command, not the measured displacement. Interventions last one
step and report the same clipped action in `intervene_action`.

L1 samples XY ±1 mm and roll/pitch ±1 degree. Success requires depth ≥15 mm,
lateral error ≤0.2 mm and tilt ≤1 degree continuously for 0.2 simulation seconds.
Safety and geometry checks run every 1 ms, including penetration tolerance
0.1 mm. Only success rewards 1. Force >10 N, workspace/joint limits, invalid
geometry or sustained contact without progress terminate failure. Stagnation
requires inward commands, force >2 N and progress <0.2 mm over 1 second; stopping
or retracting clears that timer. At 200 steps the task truncates; replay masks
are `1 - terminated`, including bootstrap on timeout. Infrastructure errors
raise and require reset. `oracle_action` uses privileged geometry for validation;
it is not a learned visual policy.

The offline FR3 packet uses column-major transforms `O_T_EE`, `EE_T_K` and a
separately calibrated `EE_T_TCP`. `O_dP_EE` is a **custom normalized packet field**
for measured EE twist in base coordinates, to be supplied by a future driver
(e.g. measured Jacobian times joint velocity); it is not asserted to be a native
libfranka RobotState field or commanded twist. The converter shifts velocity to
TCP and converts bias-corrected K-frame wrench using
`F_base = R_base_K F_K`,
`tau_tcp = R_base_K tau_K + (p_K - p_tcp) × F_base`.
Units, image color order, calibration ID, timestamps/clock and measured versus
configured gripper source must be declared. Analytic packet fixtures validate
this calculation; no live transport or hardware calibration is implemented.

Camera calibration `sim-fr3-camera-v1` freezes mounting poses, FOV, 128×128
resolution, RGB, 20 fps and no crop. Exported calibration includes intrinsic K
and base-to-optical pose at reset (optical +X right, +Y down, +Z forward).
The wrist camera moves with the tool; its reset extrinsic is not a constant
world pose. The synthetic renderer has zero lens distortion. Images may vary
by one uint8 level across GPU renderings even when seeded physics state matches
exactly. The near camera partly occludes the bore at insertion; visual learning
and real camera suitability remain to be evaluated in later phases.

## P3 collection

Use `scripts/collect_sim_demos.py` for independent episodes and successful replay
exports, `scripts/verify_sim_dataset.py` for integrity and physical replay checks,
and `scripts/replay_sim_episode.py --physics --window` for windowed replay. See
[the data format and CLI guide](../../docs/simulation-data.md).

## P4 offline training

Explicit BC/classifier data paths, complete checkpoint recovery, independent
rollout and frozen reward gating are documented in
[the training guide](../../docs/simulation-training.md).
[The P4 report](../../docs/reports/sim/p4-20260920/README.md) records unsuccessful
BC rollouts and a classifier precision gate failure; retain oracle reward.
