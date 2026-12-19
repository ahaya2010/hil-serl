# FR3 finite six-direction waypoint test

## Whole-leg Cartesian quintic update, 2026-10-20

The operator requested another full six-direction 50 mm run with smoother TCP
motion. `axis_buffered.cpp` now uses one Cartesian quintic for each complete
outbound or return leg: `p(u) = p0 + (p1-p0)(10u³-15u⁴+6u⁵)`, `u=t/T`.
Velocity and acceleration are zero at both ends. The original 5 mm waypoints
remain geometric feasibility checks; they are no longer stopping points.
Only the initial hold and complete-leg endpoints wait for measured settling.
Each 1 ms Cartesian target is converted to a joint target before control,
using continuous-seed, fixed-iteration IK. The realtime callback performs
neither IK nor interpolation. `stream-plan.jsonl` saves both joint and
Cartesian targets.

Leg timing bounds planned TCP speed to 40 mm/s and acceleration to 50 mm/s².
It lengthens each whole leg if needed to keep joint speed at or below
0.095 rad/s, acceleration at or below 0.8 rad/s², and jerk at or below
40 rad/s³. Derivative validation includes entry into endpoint holds.
Workspace, external wrench, collision, tracking and feedback stop limits
remain as in the completed run below. No safety-rated limits are changed.
`tests/test_fr3_cartesian_quintic.cpp` checks all six outbound/return legs
against the saved robot model, including dense FK, contiguous joints,
the Cartesian polynomial, absence of intermediate stops and derivative bounds.

The repeat run completed successfully in 40.617 seconds, with all six 50 mm
outbound legs and returns verified. The final state was Idle with no errors,
and the final distance from the original origin was 0.073589 mm.
It used 32,586 precomputed samples and recorded 3,854 seven-axis states.
Estimated external force/torque peaks were 7.4790 N / 2.2485 Nm.
The actual TCP plot no longer shows the repeated intermediate stopping pattern.
The successful run is referenced by `runs/fr3_usb_insert/active-axis-quintic-run.txt`;
its `joint_states.csv`, `motion-curves.png`, `report.json` and
`stream-plan.jsonl` retain the measurements, result and precomputed targets.

## Completed, 2026-10-20

All remaining directions completed using `axis_buffered.cpp`. The successful
run is recorded by `runs/fr3_usb_insert/active-axis-six-path.txt`.
It completed the unfinished +X return, then −X, +Y, −Y, +Z and −Z, each 50 mm
out and back. The final controller state was Idle, without errors, and the
final position error from the original origin was 0.069804 mm.
The successful record contains 6,781 state samples over 71.362 seconds.
External estimated wrench peaks were 13.2893 N / 2.1696 Nm.
Together with the earlier verified +X outbound, all six requested directions
are complete.
The consolidated archive is recorded by
`runs/fr3_usb_insert/active-axis-completion-path.txt`. Its
`all-joint-states.csv` contains 19,993 samples, including earlier attempts and
stationary checks, with source-run provenance. Each run's `time_s` starts
separately; the archive does not imply continuous recording between runs.

The final implementation uses libfranka's synchronous 1 kHz joint-position
control. All 49,604 distinct trajectory samples are precomputed before control;
the callback only selects cached samples and checks feedback. Repeated endpoint
holds resulted in 71,369 sent commands. Each joint follows the same monotonic
quintic interpolation fraction, with bounded speed, acceleration and jerk.
The successful buffer's peak joint speed was 0.046037 rad/s, planned peak
acceleration 0.605033 rad/s² and planned peak jerk 46.4009 rad/s³.
The callback performs no IK or file I/O. A separate bounded-queue consumer
records the seven-axis state at approximately 95 Hz.

The variable-rate interface used in earlier attempts produced desired joint
positions beyond a small submitted target; the orientation guard stopped that
attempt. Its 1,539 samples remain saved. Fast-profile execution through
`fr3_axis_waypoints` is now disabled; `run_fr3_axis_ready.py` uses only
`fr3_axis_buffered`. Planning helpers and geometric checks are shared.

The original starting orientation drifted while stopped. Plan schema v4
therefore restores the first return gradually with steps no larger than
5 mm / 0.0015 rad, inside the unchanged 52 mm / 0.035 rad reviewed envelope.
The measured orientation remains within a 0.005 rad corridor of each planned
step; subsequent axis legs keep the original orientation.

The initial 1 kHz hold ran for 20 seconds without communication or path failure,
but raw encoder-velocity noise reset the settling timer. Settling now requires
a 50 ms measured-pose window below 1 mm/s and 0.01 rad/s, desired velocity
below 0.0001 rad/s in norm, desired joint endpoint error below 0.0002 rad in
norm, and Cartesian endpoint error below 0.3 mm. This does not change the
independent path, joint-speed, wrench or feedback stop limits.
A subsequent five-second hold passed before the full path was executed.

Execution data includes measured/desired position and velocity, desired
acceleration, measured/desired torque, estimated external joint torque,
Cartesian wrench and gravity diagnostics. `ddq_d` is desired acceleration.
Robot collision settings retain the prepared 20 N nominal XYZ upper thresholds;
joint collision thresholds were not increased.

## RT preparation before motion, 2026-10-20

The workstation has booted `6.8.1-1015-realtime`; `/sys/kernel/realtime` is 1,
FIFO 80 is available, and NVIDIA 595.99.02 passes a CUDA memory round trip.
A 60-second stationary FCI read test had a maximum read time of 0.269385 ms,
maximum loop gap of 1.496006 ms, no receive error/CRC increments and no timeout.
This improves on the preceding OEM test but does not establish which kernel,
driver or link condition caused the earlier errors. A separate 30-second
cyclictest reached 208 us: the historical 100 us scheduling target is not met.
This is a limited stationary check, not sustained-load or 1 kHz streamed-control
qualification.

Current evidence is in the directory recorded by
`runs/fr3_usb_insert/active-post-rt-check.txt`. The prepared finite motion bundle
is recorded by `runs/fr3_usb_insert/active-axis-ready-path.txt`.
During initial preparation the operator had the emergency stop engaged; the
captured mode was Other, without errors. No motion or collision-configuration
command was sent during that preparation. The operator subsequently confirmed
release and Idle before the completed run described above.

The new `axis-rt-waypoints-v3` motion profile is restricted to this finite
executor. It preserves the original center and 52 mm radius, completes the
unfinished +X return, and then performs −X, +Y, −Y, +Z, −Z, each 50 mm out and
back. +X outbound was already completed and is not repeated.

| Parameter | New prepared profile |
| --- | --- |
| Joint target speed ceiling | 0.10 rad/s; reduced for the whole path to keep predicted TCP speed at most 0.04 m/s |
| Current offline selected speed | 0.069969 rad/s, approximately 14 times the previous 0.005 rad/s cap |
| Desired/measured translation speed guard | 0.05 m/s |
| Desired/measured rotation speed guard | 0.05 rad/s; orientation deviation still limited to 0.005 rad |
| Measured/desired joint speed guard | 0.15 rad/s |
| Desired joint acceleration guard | 10.01 rad/s², allowing numerical tolerance around the published 10 limit |
| Raw external wrench norm stop | 15 N / 5 Nm, compared with earlier observed peaks of 6.91 N / 2.52 Nm |
| Intermediate/endpoint settling | 100 ms / 250 ms, with endpoint position error below 0.3 mm |
| Initial holding transition | Existing 0.5 mm / 0.002 rad displacement guards and five-second settling retained |
| State/watchdog guards | Existing 40 ms feedback limit and independent watchdog retained |

The offline draft has 103 targets, predicted lateral deviation 0.00953 mm,
predicted angular deviation 0.001906 rad and estimated minimum duration
32.4 seconds. Acceleration and settling make real duration longer. These
values must be recomputed after Idle; they do not certify execution success.

`--draft` uses a saved snapshot and model without connecting to the robot.
While the emergency stop is active, desired holding joints may be stale.
The draft therefore assumes measured joints as the initial hold for geometric
analysis only. Such drafts are explicitly rejected by live checking/execution.
The launcher first requires a fresh error-free Idle state, then runs a
10-second read-only communication check requiring no receive error/drop
increments and no read/loop gap above 10 ms. It generates all targets again,
checks them, and only then starts control. It does not wait indefinitely for
an emergency-stop release or perform automatic error recovery.

The new collision profile writes nominal Cartesian contact thresholds of
`[10,10,10,10,10,10]` and upper thresholds of `[20,20,20,10,10,10]`, in
`[N,N,N,Nm,Nm,Nm]`. Acceleration Cartesian thresholds remain 20 for each
component; joint thresholds remain 10 Nm nominal and 20 Nm during acceleration.
Only the upper nominal translational threshold increases from the previous
official example profile. The 15 N / 5 Nm software norm guard remains separate.
API success acknowledges the write; this libfranka interface has no threshold
readback. These settings persist. No safety-rated settings are modified.

The manufacturer's FCI constraint table lists joint velocity caps of
`[2.62,2.62,2.62,2.62,5.26,4.18,5.26]` rad/s, joint acceleration 10 rad/s²,
and joint torque caps `[87,87,87,87,12,12,12]` Nm. Joint velocity also depends on
position. Its Cartesian translation constraint is 3 m/s, while the product
datasheet specifies up to 2 m/s end-effector speed. These are different
specifications, not evidence that a given tool, configuration or workspace can
use those values. Drive torque caps are not contact/collision thresholds.
[FCI specifications](https://frankarobotics.github.io/docs/robot_specifications.html),
[FR3 datasheet](https://download.franka.de/documents/Datasheet%20Franka%20Research%203_R02212_1.0_EN.pdf),
[collision API](https://frankarobotics.github.io/libfranka/latest/classfranka_1_1Robot.html).

From the repository root, verify the prepared bundle without moving:

```bash
scripts/fr3_usb_python.sh scripts/run_fr3_axis_ready.py \
  --prepared "$(cat runs/fr3_usb_insert/active-axis-ready-path.txt)"
```

After the operator releases the stop, restores Idle and is ready for movement,
the same command with `--execute` performs the finite run. It rejects changed
files, a different boot, non-Idle state, stale/erroneous feedback and changed
payload/workspace. Each attempt receives a new output directory; there is no
automatic retry. Logs and exported seven-axis states are retained on a fault.
Live completion requires all remaining legs and final return within 0.3 mm.

## Earlier waypoint profile and recorded attempts

`serl_robot_infra/usb_insertion/axis_waypoints.cpp` prepares all targets before
motion. The requested path is base-frame +X, −X, +Y, −Y, +Z, −Z, each 50 mm
from the recorded starting pose, returning after each direction. Orientation
is fixed. Waypoints are no more than 5 mm apart. A resumed run retains
the original reviewed origin and begins with the remaining +X distance,
or its unfinished return if +X already completed. It does not reset the
origin to the stopping position.

The native process sends a waypoint once and waits for measured settling.
It does not repeatedly retarget the asynchronous position generator at 50 Hz.
Robot-side interpolation remains the controller's responsibility; the saved
plan contains every joint target, not the controller's internal 1 kHz trajectory.
The model is not queried by a language model during motion.

## Guards and initialization

- Controller joint velocity is limited to 0.005 rad/s, increased from
  0.002 rad/s after the operator requested higher speed. Offline Jacobian
  checks require predicted speed below 4.5 mm/s and 0.0045 rad/s.
- Desired Cartesian speed guards remain 5 mm/s and 0.005 rad/s.
  Measured speed guards are 5 mm/s and 0.01 rad/s. The latter was adjusted
  after a measured angular-speed transient of approximately 0.00514 rad/s
  stopped a run despite total orientation error of only 0.000373 rad.
  The separate orientation-deviation guard remains 0.005 rad.
- An initial target preserves the existing `q_d`. Starting desired and
  measured positions can differ because the idle robot is compliant.
  Before enabling control, predicted holding displacement must be below
  0.5 mm. During the initial hold, total measured displacement must remain
  below 0.5 mm and orientation change below 0.002 rad.
- Only the first 0.5 seconds of that initial hold allow measured speed up to
  10 mm/s and 0.02 rad/s. This does not apply to any axis waypoint or later
  return. Desired speed, force, tracking and state freshness guards remain
  active throughout. The hold must settle for five seconds.
- Raw estimated external wrench norms stop the run at 10 N or 3 Nm.
  Payload configuration must match its readback fingerprint. This is not
  proof of physical payload calibration.
- The entire run retains a fixed reviewed origin and 52 mm radius.
  Planned joint interpolation is checked by forward kinematics. Actual
  motion must stay within a 1.2 mm waypoint corridor and 0.005 rad orientation
  deviation. A waypoint requires <0.3 mm endpoint error and 250 ms settling.
- A native state gap over 40 ms stops the run. A separate watchdog stops
  stalled execution. Disk writes and gravity diagnostics run in a separate
  bounded-queue consumer.
- Any fault stops the controller and records the fault. There is no
  automatic error recovery, restart, or return after a fault. Attempted
  directories cannot be executed again.

The initial hold exception was introduced after a 2026-10-20 trial stopped
before the first axis move: measured take-up was approximately 0.36 mm;
over a 50 ms window it reached 5.92 mm/s and 0.0119 rad/s. Estimated
external force/torque at that stop were 0.323 N / 0.278 Nm, with no robot
error. This measurement characterizes that observed transition; it does
not validate future motion or justify disabling the remaining guards.

## Local execution and evidence

Compile using `build()` in `scripts/build_fr3_usb.py`, against the pinned
project-local libfranka installation. Local deployment configuration and
robot addresses belong outside version control.

The executable accepts `--plan DIR`, `--check DIR`, and `--execute DIR`.
`DIR/origin.json` contains the original `O_T_EE` pose and must remain fixed
when resuming an interrupted path. Its optional `first_leg: 1` skips only
the already completed +X outbound leg; default `0` includes it.
The earlier plan schemas were v2/v3; current geometry plans use v4.
`DIR/limits.json` must already contain the reviewed deployment, payload,
workspace and diagnostic gravity configuration. Planning and checking
are read-only hardware operations. Execution is a physical motion command
and requires current operator authorization, workspace clearance and an
available emergency stop.

The run directory contains the immutable plan, validation report, attempt
marker, actual states, endpoint completions, fault if any, final state,
and execution report. The caller should save a SHA-256 hash before execution.

Run `scripts/fr3_usb_python.sh scripts/summarize_fr3_axis.py DIR` after
execution to export `joint_states.csv`, `analysis.json`, and
`motion-curves.png`. The CSV includes seven-axis measured and desired
positions/velocities, desired acceleration, measured/desired torque,
estimated external joint torque, Cartesian wrench, and diagnostic gravity.
`ddq_d` is commanded acceleration, not measured acceleration.

Large `tau_J` values alone do not establish large contact forces:
they include the arm's own gravitational loading. Compare external estimates
and the gravity model using the actual mounting orientation. The configured
1.05 kg payload is readback, not an independent weighing or force calibration.

Offline regression coverage is in `tests/test_fr3_axis_waypoints.cpp` and
`tests/test_fr3_axis_playback.cpp`. Hardware success must be established by
`report.json`, all twelve completed axis legs, and a final Idle/error-free
state; source compilation and path validation alone are insufficient.

## 2026-10-20 communication fault

The accelerated run completed +X at 50 mm, with approximately 0.0325 mm
endpoint error. Its return stopped about 10.05 mm from the original origin
after the state watchdog tripped. No other 50 mm direction completed.
The robot subsequently reported Idle with no errors.

The new `state_latency.cpp` diagnostic never enables a controller or sends
a motion target. It measures `readOnce()` wall time, thread CPU time, robot
timestamps, and an independent 1 ms scheduler probe, retaining events over
5 ms. It uses a 60-second sampling window unless a network exception ends it;
an outstanding receive call can extend that window.

Read-only reproduction showed receive calls blocked for about 0.51 seconds.
A syscall trace localized those pauses to `recvfrom`; another untraced
run also reproduced the fault. A subsequent 60-second check after the operator
reported checking the original cable recorded four gaps over 40 ms, a maximum 626.834 ms
read-loop interval, and 254 additional NIC receive CRC errors. The independent
scheduler probe maximum was 2.157 ms. These observations identify a real
receive-link problem; they do not uniquely distinguish cable, connector,
NIC, or robot-port failure.

At that stage, no force, torque, or feedback-watchdog threshold was increased to hide
this communication fault. EEE was observed enabled/active, but was not
changed and is not established as the cause. ICMP and privileged packet
capture were unavailable in that tool environment. The subsequent RT boot
and clean stationary test are recorded above; the cable was not replaced.
Retain the original origin and recorded +X completion when resuming, and
require a clean current read-only validation before starting control.
