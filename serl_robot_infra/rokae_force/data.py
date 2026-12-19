"""One immutable, lossless episode per file. Observations are indexed 0..T."""
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

SCALE = np.array([0.002] * 3 + [0.01] * 3)
LIVE_SCALE = np.array([0.0008] * 3 + [0.004] * 3)
STATE_SCALE = np.array([0.01] * 3 + [0.1] * 3 + [0.02] * 3 + [0.1] * 3
                       + [5.0] * 3 + [0.5] * 3)
FIELDS = dict(pose=(4, 4), velocity=(6,), wrench=(6,), raw_wrench=(6,),
              q=(7,), dq=(7,), tau=(7,), tau_ext=(7,))
STAMPS = ("time_ns", "wrench_ns", "force_request_ns", "image_ns", "frame_id")
TRACE = ("wrench_ns", "raw_wrench", "wrench", "tau", "tau_ext")
SCHEMA = "rokae-tcp-wrench-v1"


def contract(task, backend, calibration=None):
    cfg = dict(schema=SCHEMA, task=task, backend=backend, scale=(LIVE_SCALE if backend == "real" else SCALE).tolist(),
               calibration=calibration, hz=10, camera="wrist-rgb-128-v1",
               axes="local-tcp-xyz-rotvec", wrench="tcp-Fxyz-N-Txyz-Nm")
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("xb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def validate_frames(d, n):
    for key, shape in FIELDS.items():
        if d[key].shape != (n, *shape) or not np.isfinite(d[key]).all():
            raise ValueError(f"Invalid or missing {key}")
    rot = d["pose"][:, :3, :3]
    if (not np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-5)
            or (np.linalg.det(rot) < 0).any()
            or not np.allclose(d["pose"][:, 3], [0, 0, 0, 1], atol=1e-7)):
        raise ValueError("Invalid TCP transform")
    if d["rgb"].shape != (n, 128, 128, 3) or d["rgb"].dtype != np.uint8:
        raise ValueError("Expected uint8 wrist RGB")
    for k in STAMPS:
        a = d[k]
        if a.shape != (n,) or a.dtype.kind != "i" or (np.diff(a) <= 0).any():
            raise ValueError(f"Repeated or invalid {k}")
    if ((d["time_ns"] < d["wrench_ns"]).any()
            or (d["wrench_ns"] < d["force_request_ns"]).any()
            or (d["time_ns"] - d["force_request_ns"] > 60_000_000).any()
            or (np.abs(d["time_ns"] - d["image_ns"]) > 60_000_000).any()):
        raise ValueError("Stale, acausal or unsynchronized sensor data")


def state(d):
    """Initial TCP-relative pose, current TCP twist at its origin, TCP wrench."""
    poses = d["pose"]
    rot = poses[:, :3, :3]
    p = (poses[:, :3, 3] - poses[0, :3, 3]) @ rot[0]
    rv = Rotation.from_matrix(rot[0].T @ rot).as_rotvec()
    vel = (d["velocity"].reshape(-1, 2, 3) @ rot).reshape(-1, 6)
    return (np.column_stack((p, rv, vel, d["wrench"])) / STATE_SCALE).astype(np.float32)


def _trace_metadata(d):
    """Bind the complete stream, including rows between policy observations."""
    digest = hashlib.sha256()
    for name in ("request_ns", *TRACE):
        a = np.ascontiguousarray(d["trace_" + name])
        digest.update(f"{name}:{a.dtype.str}:{a.shape}\n".encode())
        digest.update(memoryview(a).cast("B"))
    return {"trace_count": len(d["trace_wrench_ns"]), "trace_sha256": digest.hexdigest()}


def _validate_wrench(d, meta):
    # All rows must agree with the raw flange signal, including off-frame peaks.
    if meta["backend"] == "real":
        arm = meta["calibration_record"]["arm"]
        transform = np.asarray(arm["flange_T_tcp"], dtype=float)
        bias = np.asarray(arm["unloaded_bias"], dtype=float)
        if transform.shape != (4, 4) or bias.shape != (6,):
            raise ValueError("Invalid wrench calibration")
        rotation, lever = transform[:3, :3], transform[:3, 3]
    else:
        rotation, lever, bias = np.eye(3), [0, 0, 0.205], np.zeros(6)
    calibrated = d["trace_raw_wrench"] - bias
    force = calibrated[:, :3]
    moment = calibrated[:, 3:] - np.cross(lever, force)
    tcp = np.column_stack((force @ rotation, moment @ rotation))
    if not np.allclose(tcp, d["trace_wrench"], atol=1e-8, rtol=1e-7):
        raise ValueError("TCP wrench disagrees with calibrated flange measurements")


def validate(d, expected):
    meta = json.loads(str(d["meta"]))
    if meta["schema"] != SCHEMA or meta["contract"] != expected:
        raise ValueError("Wrong task, calibration, schema or backend")
    if contract(meta["task"], meta["backend"], meta.get("calibration_record")) != expected:
        raise ValueError("Inconsistent acquisition metadata")
    n = len(d["actions"])
    if not n or "fault" in meta or meta.get("outcome") not in ("success", "failure", "timeout"):
        raise ValueError("Empty, aborted or faulted episode")
    validate_frames(d, n + 1)
    t = d["trace_wrench_ns"]
    if t.ndim != 1 or t.dtype.kind != "i" or not len(t) or (np.diff(t) <= 0).any():
        raise ValueError("Missing or nonmonotonic wrench stream")
    req = d["trace_request_ns"]
    if (req.shape != t.shape or req.dtype.kind != "i" or (np.diff(req) <= 0).any()
            or (req > t).any() or (req[1:] < t[:-1]).any()
            or (t - req > 20_000_000).any()):
        raise ValueError("Invalid force RPC timing")
    # Keep stationary qualification readings, but only the active trajectory
    # has a 60 ms gap constraint. Starting the native RT mode can take longer.
    active = t[(t >= d["wrench_ns"][0]) & (t <= d["wrench_ns"][-1])]
    if meta["backend"] == "real" and (np.diff(active) > 60_000_000).any():
        raise ValueError("Gap in live wrench stream")
    dispatch = d["command_ns"]
    if (dispatch.shape != (n,) or dispatch.dtype.kind != "i"
            or (dispatch < d["time_ns"][:-1]).any() or (dispatch < d["image_ns"][:-1]).any()
            or (dispatch >= d["force_request_ns"][1:]).any() or (dispatch >= d["image_ns"][1:]).any()):
        raise ValueError("Incorrect action alignment")
    ix = np.searchsorted(t, d["wrench_ns"])
    if (ix >= len(t)).any() or not np.array_equal(d["force_request_ns"], d["trace_request_ns"][ix]):
        raise ValueError("Missing force request")
    for k in TRACE:
        a = d["trace_" + k]
        if (a.shape != (len(t), *FIELDS.get(k, ())) or not np.isfinite(a).all()
                or not np.array_equal(a[ix], d[k])):
            raise ValueError(f"Force stream mismatch: {k}")
    _validate_wrench(d, meta)
    if any(meta.get(k) != v for k, v in _trace_metadata(d).items()):
        raise ValueError("Wrench stream length or checksum mismatch")
    for k in ("actions", "proposed"):
        if d[k].shape != (n, 6) or not np.isfinite(d[k]).all() or (np.abs(d[k]) > 1).any():
            raise ValueError(f"Invalid {k}")
    if d["source"].shape != (n,) or not np.isin(d["source"], ["policy", "human", "expert", "hold"]).all():
        raise ValueError("Unknown action source")
    if np.any(d["actions"][d["source"] == "hold"]):
        raise ValueError("Hold must dispatch zero motion")
    policy = d["source"] == "policy"
    if not np.array_equal(d["actions"][policy], d["proposed"][policy]):
        raise ValueError("Executed policy action differs without takeover")
    score = d["score"]
    if score.shape != (n,) or not np.isfinite(score).all():
        raise ValueError("Invalid reward score")
    if meta.get("reward") == "classifier":
        if (score < 0).any() or (score > 1).any():
            raise ValueError("Expected classifier probability")
        if (meta["outcome"] == "success" and "operator_label" not in meta
                and float(score[-1]) <= 0.85):
            raise ValueError("Success without positive classifier score")
    elif (score != -1).any():
        raise ValueError("Scores without a classifier must be -1")
    if not np.array_equal(d["state"], state(d)):
        raise ValueError("State does not match the recorded TCP/wrench")
    return meta


def load(path, expected):
    with np.load(path, allow_pickle=False) as z:
        d = dict(z)
    return validate(d, expected), d


def observation(d, index, use_force=True):
    s = d["state"][index].copy()
    if not use_force:
        s[..., -6:] = 0  # Explicit ablation only. Raw force is still mandatory.
    return {"wrist": d["rgb"][index][..., None, :, :, :], "state": s[..., None, :]}


class Episode:
    def __init__(self, meta):
        self.meta = dict(meta, schema=SCHEMA)
        self.frames, self.actions, self.proposed, self.sources = [], [], [], []
        self.scores, self.command_ns = [], []

    def append_frame(self, sample, image, stamp, frame_id):
        frame = dict(sample, rgb=image, image_ns=stamp, frame_id=frame_id)
        if self.meta["backend"] == "sim":
            frame.setdefault("force_request_ns", frame["wrench_ns"])
        elif "force_request_ns" not in frame:
            raise ValueError("Missing live force request timestamp")
        one = {k: np.asarray(frame[k])[None] for k in (*FIELDS, *STAMPS, "rgb")}
        validate_frames(one, 1)
        if self.frames and any(frame[k] <= self.frames[-1][k] for k in STAMPS):
            raise ValueError("Non-increasing camera, state or force timestamp")
        self.frames.append(frame)
        pair = {k: np.stack((self.frames[0][k], frame[k])) for k in ("pose", "velocity", "wrench")}
        return {"wrist": image[None], "state": state(pair)[1:]}

    def arrays(self, arm, outcome):
        d = {k: np.stack([f[k] for f in self.frames]) for k in (*FIELDS, *STAMPS, "rgb")}
        for k, values in zip(TRACE, zip(*arm.wrench_log)):
            d["trace_" + k] = np.asarray(values)
        d["trace_request_ns"] = (np.asarray(arm.wrench_requested_ns) if self.meta["backend"] == "real"
                                 else d["trace_wrench_ns"].copy())
        meta = dict(self.meta, outcome=outcome, **_trace_metadata(d))
        d.update(meta=np.array(json.dumps(meta, sort_keys=True)),
                 state=state(d), actions=np.array(self.actions, np.float32),
                 proposed=np.array(self.proposed, np.float32), source=np.array(self.sources),
                 score=np.array(self.scores, np.float32), command_ns=np.asarray(self.command_ns))
        return d

    def save(self, root, arm, outcome):
        name = f"{time.time_ns()}-{uuid.uuid4().hex[:10]}.npz"
        kind = self.meta["kind"]
        path = Path(root) / kind / name
        try:
            d = self.arrays(arm, outcome)
            validate(d, self.meta["contract"])
        except Exception:
            # A partial trial must be recoverable for fault analysis, never replayed.
            self.fault(root, arm, name, outcome)
            raise
        atomic_write(path, lambda f: np.savez_compressed(f, **d))
        return path

    def fault(self, root, arm, name, reason):
        d = dict(actions=np.asarray(self.actions), source=np.asarray(self.sources),
                 proposed=np.asarray(self.proposed), command_ns=np.asarray(self.command_ns),
                 score=np.asarray(self.scores))
        for k in (*FIELDS, *STAMPS, "rgb"):
            if self.frames:
                d[k] = np.stack([f[k] for f in self.frames])
        for k, values in zip(TRACE, zip(*arm.wrench_log)):
            d["trace_" + k] = np.asarray(values)
        d["trace_request_ns"] = (np.asarray(getattr(arm, "wrench_requested_ns", []))
                                 if self.meta["backend"] == "real"
                                 else d.get("trace_wrench_ns", np.array([], np.int64)))
        integrity = _trace_metadata(d) if "trace_wrench_ns" in d else {}
        d["meta"] = np.array(json.dumps(dict(self.meta, fault=reason, **integrity)))
        atomic_write(Path(root) / "faults" / name, lambda f: np.savez_compressed(f, **d))
