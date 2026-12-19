"""Tests for the separate supervised simulation reference."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest


script = Path(__file__).resolve().parents[1] / "examples/experiments/rokae_force/visual_baseline.py"
spec = spec_from_file_location("visual_baseline", script)
reference = module_from_spec(spec)
spec.loader.exec_module(reference)


@pytest.fixture(scope="module")
def model():
    return reference.fit(37, 512)


def test_fit_from_pixels(model):
    weights, metrics = model
    assert weights.shape == (20, 3)
    assert max(metrics["validation"]["rmse_mm"]) < 0.25
    with pytest.raises(ValueError, match="not visible"):
        reference.features(np.zeros((128, 128, 3), np.uint8))


def test_feedback_changes_motion_without_reading_geometry(model):
    weights, _ = model
    rgb = reference.sim.SimArm(seed=5).image()
    unloaded = reference.action(rgb, np.zeros(6), "insert", weights)
    loaded = reference.action(rgb, np.array([0, 0, -3, 0, 0, 0]), "insert", weights)
    assert 0 < loaded[2] < unloaded[2] <= 0.002


def test_no_expert_no_reset_between_phases(model, monkeypatch):
    weights, _ = model
    arm = reference.sim.SimArm(compliant=True)
    events = []

    def score():
        events.append((arm.task, arm.data.time))
        return reference.sim.SimArm.success(arm)

    monkeypatch.setattr(arm, "success", score)
    monkeypatch.setattr(arm, "expert", lambda: pytest.fail("expert called during inference"))
    trial = reference.trial(arm, weights, "visual_force", 0)
    assert [task for task, _ in events] == ["insert", "extract", "extract"]
    assert events[1][1] > events[0][1] and events[2][1] < events[1][1]
    assert all(row[0] == "success" for row in trial.values())
    assert trial["cycle"][1] > trial["insert"][1]
    assert trial["cycle"][2] >= trial["insert"][2]
