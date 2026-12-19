"""Offline safety checks for the taught bottle path; poses are synthetic."""

import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("fr3_bottle", ROOT / "scripts/fr3_bottle.py")
BOTTLE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BOTTLE)


def synthetic_config():
    config = json.loads((ROOT / "configs/fr3_bottle/task.example.json").read_text())
    config["task"].update({
        "bottle_capacity_ml": 500, "bottle_mass_kg": 0.03,
        "bottle_diameter_m": 0.06, "bottle_length_m": 0.20,
        "bottle_orientation": "horizontal", "bottle_contains_water": False,
        "placement_on_same_table": True,
    })
    config["workspace"] = {"ee_min_m": [0.3, -0.2, 0.1], "ee_max_m": [0.6, 0.2, 0.5]}
    config["gripper"].update({
        "measured_max_width_m": 0.08, "open_width_m": 0.075,
        "grasp_width_m": 0.06, "grasp_force_n": 10, "speed_m_s": 0.01,
        "epsilon_inner_m": 0.002, "epsilon_outer_m": 0.002,
    })
    points = {
        "home": [0.4, 0, 0.35], "pregrasp": [0.4, 0, 0.3], "grasp": [0.4, 0, 0.2],
        "lift": [0.4, 0, 0.3], "preplace": [0.5, 0, 0.3], "place": [0.5, 0, 0.2],
        "retreat": [0.5, 0, 0.3],
    }
    for name, xyz in points.items():
        pose = np.eye(4)
        pose[:3, 3] = xyz
        config["waypoints"][name] = {
            "O_T_EE_column_major": pose.reshape(-1, order="F").tolist(),
            "F_T_EE_column_major": np.eye(4).reshape(-1, order="F").tolist(),
            "m_ee_kg": 0.9, "m_load_kg": 0.0,
            "F_x_Cee": [0, 0, 0.05], "F_x_Cload": [0, 0, 0],
            "I_ee": (np.eye(3) * 0.001).reshape(-1).tolist(), "I_load": [0] * 9,
        }
    return config


class BottlePlanningTests(unittest.TestCase):
    def assert_rejected(self, config, message):
        with self.assertRaisesRegex(ValueError, message):
            BOTTLE.prepare_plan(config)

    def test_horizontal_sequence_and_speed_bound(self):
        config = synthetic_config()
        plan = BOTTLE.prepare_plan(config)
        self.assertEqual([item["to"] for item in plan["segments"]],
                         ["pregrasp", "grasp", "proof_lift", "lift", "preplace", "place", "retreat"])
        lift = BOTTLE.transform(plan["segments"][2]["target_O_T_EE_column_major"], "proof")
        self.assertAlmostEqual(lift[2, 3], 0.23)
        transfer = plan["segments"][4]
        self.assertLessEqual(1.875 * transfer["translation_m"] / transfer["minimum_quintic_duration_s"], 0.02)
        self.assertFalse(plan["motion_sent"])
        self.assertFalse(plan["live_executor_implemented"])

    def test_review_remains_required(self):
        plan = BOTTLE.prepare_plan(synthetic_config())
        self.assertEqual(set(plan["onsite_review_pending"]), set(BOTTLE.REVIEW_KEYS))

    def test_template_cannot_be_used_as_measured_configuration(self):
        config = json.loads((ROOT / "configs/fr3_bottle/task.example.json").read_text())
        self.assert_rejected(config, "fixed bottle orientation")

    def test_row_major_pose_is_rejected(self):
        config = synthetic_config()
        pose = BOTTLE.transform(config["waypoints"]["grasp"]["O_T_EE_column_major"], "grasp")
        config["waypoints"]["grasp"]["O_T_EE_column_major"] = pose.reshape(-1).tolist()
        self.assert_rejected(config, "homogeneous row")

    def test_nan_and_nonrotation_are_rejected(self):
        for value in (float("nan"), 2.0):
            config = synthetic_config()
            config["waypoints"]["grasp"]["O_T_EE_column_major"][0] = value
            self.assert_rejected(config, "finite|SO")

    def test_tool_change_invalidates_path(self):
        config = synthetic_config()
        config["waypoints"]["place"]["F_T_EE_column_major"][14] = 0.02
        self.assert_rejected(config, "EE configuration changed")

    def test_missing_waypoint_and_workspace_exit_are_rejected(self):
        config = synthetic_config()
        del config["waypoints"]["home"]
        self.assert_rejected(config, "home")
        config = synthetic_config()
        config["workspace"]["ee_max_m"][2] = 0.25
        self.assert_rejected(config, "outside")

    def test_carried_rotation_is_rejected(self):
        config = synthetic_config()
        pose = BOTTLE.transform(config["waypoints"]["preplace"]["O_T_EE_column_major"], "preplace")
        pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        config["waypoints"]["preplace"]["O_T_EE_column_major"] = pose.reshape(-1, order="F").tolist()
        self.assert_rejected(config, "orientation")

    def test_lateral_approach_and_insufficient_lift_are_rejected(self):
        config = synthetic_config()
        config["waypoints"]["pregrasp"]["O_T_EE_column_major"][12] += 0.02
        self.assert_rejected(config, "vertical")
        config = synthetic_config()
        config["waypoints"]["lift"]["O_T_EE_column_major"][14] = 0.22
        self.assert_rejected(config, "clearance")

    def test_inconsistent_table_height_is_rejected(self):
        config = synthetic_config()
        config["waypoints"]["place"]["O_T_EE_column_major"][14] += 0.015
        self.assert_rejected(config, "heights")

    def test_gripper_measurements_and_empty_bottle_force_limit(self):
        for field, value in (("grasp_force_n", None), ("grasp_force_n", 130),
                             ("open_width_m", 0.09), ("grasp_width_m", 0.04),
                             ("epsilon_inner_m", float("nan"))):
            config = synthetic_config()
            config["gripper"][field] = value
            with self.subTest(field=field, value=value):
                self.assert_rejected(config, "value|required|limits|diameter")

    def test_quintic_speed_limit_uses_peak_not_mean(self):
        config = synthetic_config()
        config["planning_candidates"]["max_linear_speed_m_s"] = 0.005
        plan = BOTTLE.prepare_plan(config)
        for segment in plan["segments"]:
            self.assertLessEqual(
                1.875 * segment["translation_m"] / segment["minimum_quintic_duration_s"],
                0.005 + 1e-12,
            )

    def test_payload_changes_require_new_teaching(self):
        for key in BOTTLE.PAYLOAD_FIELDS:
            config = synthetic_config()
            waypoint = config["waypoints"]["place"]
            if isinstance(waypoint[key], list):
                waypoint[key][0] += 0.001
            else:
                waypoint[key] += 0.001
            with self.subTest(key=key):
                self.assert_rejected(config, "Payload configuration changed")

    def test_incomplete_and_invalid_payload_rejected(self):
        for key, value in (("m_ee_kg", -1), ("m_load_kg", float("nan")),
                           ("F_x_Cee", [0, 0]), ("I_ee", [-1] + [0] * 8)):
            config = synthetic_config()
            config["waypoints"]["home"][key] = value
            self.assert_rejected(config, "invalid payload")
        config = synthetic_config()
        del config["waypoints"]["home"]["I_ee"]
        self.assert_rejected(config, "missing payload field")

    def test_status_lists_all_missing_points_and_all_reviews(self):
        config = json.loads((ROOT / "configs/fr3_bottle/task.example.json").read_text())
        blockers = BOTTLE.configuration_status(config)
        for name in BOTTLE.WAYPOINT_NAMES:
            self.assertIn(f"Missing waypoint: {name}", blockers)
        for key in BOTTLE.REVIEW_KEYS:
            self.assertIn(f"Onsite review pending: {key}", blockers)
        config = synthetic_config()
        config["onsite_review"] = {key: True for key in BOTTLE.REVIEW_KEYS}
        self.assertEqual(BOTTLE.configuration_status(config), [])

    def test_latency_requires_complete_samples_and_finite_maximum(self):
        raw = {"thread": {"0": {"cycles": 30000, "max": 85}}}
        self.assertTrue(BOTTLE.latency_summary(raw, 30, 100)["within_candidate_limit"])
        self.assertFalse(BOTTLE.latency_summary(raw, 30, 80)["within_candidate_limit"])
        for cycles, maximum in ((0, 20), (30000, float("nan")), (30000, -1)):
            with self.assertRaises(ValueError):
                BOTTLE.latency_summary({"thread": {"0": {"cycles": cycles, "max": maximum}}}, 30, 100)

    def test_connection_success_does_not_authorize_motion(self):
        config = synthetic_config()
        config["onsite_review"] = {key: True for key in BOTTLE.REVIEW_KEYS}
        robot = {"ok": True, "data": {"arm": {"has_errors": False, "robot_mode": 1,
                                                "dq": [0] * 7}}}
        camera = {"ok": True, "data": {"devices": [{"name": "D405"}]}}
        fake_rs = SimpleNamespace(context=lambda: SimpleNamespace(query_devices=lambda: []))
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            config_path = directory / "config.json"
            BOTTLE.write_json(config_path, config)
            args = SimpleNamespace(config=config_path, native_dir=directory)
            with (patch.object(BOTTLE, "new_run", return_value=directory),
                  patch.object(BOTTLE, "realtime_status", return_value={
                      "preempt_rt": True, "priority_limit_at_least_80": True, "memlock_unlimited": True}),
                  patch.object(BOTTLE, "run_native", side_effect=[camera, robot]),
                  patch.dict("os.environ", {"FR3_ROBOT_HOST": "test-host"}),
                  patch.dict("sys.modules", {"pyrealsense2": fake_rs}),
                  patch("builtins.print")):
                self.assertEqual(BOTTLE.preflight(args), 1)
            report = json.loads((directory / "preflight.json").read_text())
            self.assertFalse(report["ready_for_motion"])
            self.assertFalse(report["motion_sent"])
            self.assertEqual(report["configuration_blockers"], [])
            self.assertTrue(any("1 kHz" in item for item in report["motion_prerequisite_blockers"]))

    def test_legacy_point_is_listed_for_reteaching(self):
        config = synthetic_config()
        del config["waypoints"]["home"]["F_x_Cee"]
        self.assertTrue(any("home: missing payload field F_x_Cee" in item
                            for item in BOTTLE.configuration_status(config)))


if __name__ == "__main__":
    unittest.main()
