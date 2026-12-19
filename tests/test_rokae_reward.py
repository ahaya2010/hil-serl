"""Data split and live qualification tests. No accelerator or SDK required."""

from pathlib import Path

from flax import serialization
import numpy as np
import pytest

from rokae_force import reward


def test_outcome_stratification_and_frame_labels(tmp_path, monkeypatch):
    labels = tmp_path / "labels"
    labels.mkdir()
    for i in range(12):
        (labels / f"{i}.npz").touch()

    def load(path, expected):
        assert expected == "contract"
        trial = int(path.stem)
        outcome = ("success", "failure", "timeout")[trial % 3]
        return dict(kind="labels", backend="sim", outcome=outcome, seed=trial), {"rgb": np.arange(5) + trial}

    monkeypatch.setattr(reward, "load", load)
    backend, train, test = reward._episodes(tmp_path, "contract", 42)
    assert backend == "sim"
    assert len(train) == 9 and len(test) == 3
    assert not {row[0] for row in train}.intersection(row[0] for row in test)
    for name, _, y in train + test:
        assert not y[:-1].any()
        assert y[-1] == (int(Path(name).stem) % 3 == 0)
    _, _, repeat = reward._episodes(tmp_path, "contract", 42)
    assert [row[0] for row in repeat] == [row[0] for row in test]


def test_exact_threshold_and_preterminal_fp():
    trials = [("s", None, np.array([False, False, True])),
              ("f", None, np.array([False, False]))]
    metrics = reward._evaluate(trials, np.array([0.85, 0.9, 0.99, 0.1, 0.85]))
    assert metrics["tp"] == 1 and metrics["fp"] == 1 and metrics["tn"] == 3
    assert metrics["false_positive_trials"] == ["s"]
    assert metrics["precision"] == 0.5 and metrics["recall"] == 1.0
    assert not reward._qualifies(metrics)


def test_live_gate_recomputes_counts_and_rejects_contract(tmp_path):
    metrics = dict(tp=9, fn=1, fp=0, tn=120, negative_episodes=10)
    assert reward._qualifies(metrics)
    assert not reward._qualifies(dict(metrics, negative_episodes=9))
    assert not reward._qualifies(dict(metrics, tp=8, fn=2))
    report = dict(format=reward.FORMAT, contract="hardware", backend="real", threshold=0.85,
                  qualified=True, metrics=dict(metrics, fp=1))
    (tmp_path / "reward.msgpack").write_bytes(serialization.msgpack_serialize({"report": report}))
    with pytest.raises(ValueError, match="activation criteria"):
        reward.load_reward(tmp_path, "hardware", require_qualified=False)
    with pytest.raises(ValueError, match="contract"):
        reward.load_reward(tmp_path, "different")


@pytest.mark.parametrize("backend,duplicate", [("sim", "seed"), ("sim", "RGB"), ("real", "RGB")])
def test_reject_duplicate_labels_before_splitting(tmp_path, monkeypatch, backend, duplicate):
    labels = tmp_path / "labels"
    labels.mkdir()
    for i in range(2):
        (labels / f"{i}.npz").touch()

    def load(path, expected):
        i = int(path.stem)
        seed = i if duplicate == "RGB" else 7
        frames = np.full((3, 2, 2, 3), 5 if duplicate == "RGB" else i, np.uint8)
        return dict(kind="labels", backend=backend, outcome="failure", seed=seed), {"rgb": frames}

    monkeypatch.setattr(reward, "load", load)
    with pytest.raises(ValueError, match=duplicate):
        reward._episodes(tmp_path, "contract", 1)


def test_static_hold_only_trimmed_for_successful_real_trials(tmp_path, monkeypatch):
    labels = tmp_path / "labels"
    labels.mkdir()
    for i in range(4):
        (labels / f"{i}.npz").touch()
    backend = "real"

    def load(path, expected):
        i = int(path.stem)
        frames = (np.array([0, 20, 50, 51, 50], dtype=np.uint8) + i * 10)[:, None, None, None]
        data = {"rgb": frames, "source": ["human", "hold", "hold", "hold"]}
        outcome = "success" if i < 2 else "failure"
        return dict(kind="labels", backend=backend, outcome=outcome, seed=i), data

    monkeypatch.setattr(reward, "load", load)
    indices = {}
    _, train, heldout = reward._episodes(tmp_path, "contract", 2, indices)
    for name, rgb, y in train + heldout:
        if y[-1]:
            assert np.array_equal(rgb[:, 0, 0, 0], np.array([0, 20, 50]) + int(Path(name).stem) * 10)
            assert y.tolist() == [False, False, True]
        else:
            assert len(rgb) == 5
    metrics = reward._evaluate(heldout, np.zeros(8), indices)
    assert metrics["review_frames"][0]["rgb_index"] == 4
    assert metrics["review_frames"][0]["error"] == "fn"
    backend = "sim"
    _, train, heldout = reward._episodes(tmp_path, "contract", 2)
    assert all(len(y) == 5 for _, _, y in train + heldout)


def test_export_review_is_local_and_uses_original_rgb(tmp_path, monkeypatch):
    import cv2
    import json

    images = np.array([[[[255, 128, 11]]], [[[2, 17, 0]]]], np.uint8)
    y = np.array([False, True])
    metrics = reward._evaluate([("sample.npz", images, y)], np.array([0.9, 0.1]))
    report = dict(metrics=metrics, contract="contract", heldout_episodes=["sample.npz"])
    (tmp_path / "reward.msgpack").write_bytes(serialization.msgpack_serialize({"report": report}))
    monkeypatch.setattr(reward, "load", lambda *args: ({}, {"rgb": images}))
    out = tmp_path / "review"
    rows = reward.export_review(tmp_path, out)
    assert rows == json.loads((out / "frames.json").read_text())
    assert [row["error"] for row in rows] == ["fp", "fn"]
    assert [row["probability"] for row in rows] == [0.9, 0.1]
    for row in rows:
        pixel = cv2.imread(str(out / row["image"]))[..., ::-1]
        np.testing.assert_array_equal(pixel, images[row["rgb_index"]])
