"""人工接管的纯逻辑验证：不创建机器人句柄，不读取 USB。"""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dual_arm_human_intervention as app


def state():
    left, right = app.core.pose([.4, .2, .3, 1., 0., 0., 0.]), app.core.pose([.4, -.2, .3, 1., 0., 0., 0.])
    return {"initial": {"left": left.copy(), "right": right.copy()},
            "command": {"left": left.copy(), "right": right.copy()},
            "left": {"tcp_pose": left.tolist()}, "right": {"tcp_pose": right.tolist()}}


def model_packet(s, epoch=0, seq=1, now=1.):
    return {"epoch": epoch, "seq": seq, "observed_at": now, "created_at": now,
            "left": s["command"]["left"].copy(), "right": s["command"]["right"].copy()}


class InterventionTests(unittest.TestCase):
    def setUp(self):
        self.s = state()

    def neutral(self, sup, now=1.):
        sup.step(self.s, np.zeros(6), now, now, .05)
        sup.step(self.s, np.zeros(6), now+.2, now+.2, .05)

    def test_manual_needs_center_once_and_holds_other_arm(self):
        sup = app.Supervisor(self.s, 0., mode="manual")
        pushed = np.array([.6, 0., 0., 0., 0., 0.])
        sup.step(self.s, pushed, .1, .1, .05)
        np.testing.assert_equal(sup.goals["left"], self.s["command"]["left"])
        self.neutral(sup)
        sup.step(self.s, pushed, 1.3, 1.3, .05)
        self.assertGreater(sup.goals["left"][0], .4)
        np.testing.assert_equal(sup.goals["right"], self.s["command"]["right"])

    def test_center_stops_integrating(self):
        sup = app.Supervisor(self.s, 0., mode="manual")
        self.neutral(sup)
        sup.step(self.s, [.6, 0, 0, 0, 0, 0], 1.3, 1.3, .05)
        before = sup.goals["left"].copy()
        for i in range(20):
            sup.step(self.s, np.zeros(6), 1.4+i*.05, 1.4+i*.05, .05)
        np.testing.assert_equal(sup.goals["left"], before)

    def test_switch_arm_does_not_reuse_nonzero_input(self):
        sup = app.Supervisor(self.s, 0., mode="manual")
        self.neutral(sup)
        sup.event("right", self.s, 1.3)
        sup.step(self.s, [.6, 0, 0, 0, 0, 0], 1.4, 1.4, .05)
        np.testing.assert_equal(sup.goals["right"], self.s["command"]["right"])
        self.neutral(sup, 1.5)
        sup.step(self.s, [.6, 0, 0, 0, 0, 0], 1.8, 1.8, .05)
        self.assertGreater(sup.goals["right"][0], .4)
        np.testing.assert_equal(sup.goals["left"], self.s["command"]["left"])

    def test_stale_nonzero_mouse_holds(self):
        sup = app.Supervisor(self.s, 0., mode="manual")
        self.neutral(sup)
        sup.step(self.s, [.6, 0, 0, 0, 0, 0], 1., 2., .05)
        self.assertFalse(sup.armed)
        np.testing.assert_equal(sup.goals["left"], self.s["command"]["left"])

    def test_timeout_rebases_from_sent_command_not_distant_rl_goal(self):
        sup = app.Supervisor(self.s, 1., mode="assist")
        packet = model_packet(self.s)
        sup.model_result(packet, self.s, 1.)
        packet = model_packet(self.s, seq=2, now=1.1)
        packet["left"][0] += .06
        sup.model_result(packet, self.s, 1.1)
        self.s["command"]["left"][0] += .005
        sup.step(self.s, np.zeros(6), 1.5, 1.5, .05)
        self.assertEqual(sup.mode, "human")
        self.assertEqual(sup.epoch, 1)
        np.testing.assert_equal(sup.goals["left"], self.s["command"]["left"])

    def test_resume_discards_old_generation_and_accepts_new_anchor(self):
        sup = app.Supervisor(self.s, 1., mode="assist")
        old = model_packet(self.s)
        sup.takeover(self.s, "任务异常")
        self.neutral(sup)
        sup.event("resume", self.s, 1.3)
        self.assertEqual(sup.mode, "wait_rl")
        sup.model_result(old, self.s, 1.3)
        self.assertEqual(sup.mode, "wait_rl")
        fresh = model_packet(self.s, epoch=sup.epoch, now=1.3)
        sup.model_result(fresh, self.s, 1.31)
        self.assertEqual(sup.mode, "rl")

    def test_late_result_never_overrides_manual(self):
        sup = app.Supervisor(self.s, 1., mode="assist")
        sup.takeover(self.s, "异常")
        sup.model_result(model_packet(self.s), self.s, 1.1)
        self.assertEqual(sup.mode, "human")

    def test_full_manual_never_enters_rl(self):
        sup = app.Supervisor(self.s, 1., mode="manual")
        self.neutral(sup)
        sup.event("resume", self.s, 1.3)
        sup.model_result(model_packet(self.s), self.s, 1.3)
        self.assertEqual(sup.mode, "human")

    def test_invalid_model_or_old_observation_transfers_to_human(self):
        for problem in ("nan", "old", "task"):
            sup = app.Supervisor(self.s, 1., mode="assist")
            result = model_packet(self.s)
            if problem == "nan":
                result["left"][0] = np.nan
            elif problem == "old":
                result["observed_at"] = .1
            else:
                result["problem"] = "置信度过低"
            sup.model_result(result, self.s, 1.01)
            self.assertEqual(sup.mode, "human")

    def test_new_plan_start_cannot_jump_back_to_old_start(self):
        sup = app.Supervisor(self.s, 1., mode="assist")
        result = model_packet(self.s)
        result["left"][0] += .03
        sup.model_result(result, self.s, 1.01)
        self.assertEqual(sup.mode, "human")
        self.assertIn("首点", sup.reason)

    def test_quaternion_teleop_preserves_unit_norm(self):
        result = app.mouse_target(self.s["command"]["left"], [0, 0, 0, .7, .5, -.3], .05, "left")
        self.assertAlmostEqual(np.linalg.norm(result[3:]), 1.)
        self.assertGreater(app.core.rotation_distance(result, self.s["command"]["left"]), 0.)

    def test_current_world_to_base_direction(self):
        # 世界向左：当前左臂基坐标 +Z，右臂基坐标 -Z。
        left = app.mouse_target(self.s["command"]["left"], [0, 1, 0, 0, 0, 0], .05, "left")
        right = app.mouse_target(self.s["command"]["right"], [0, 1, 0, 0, 0, 0], .05, "right")
        self.assertGreater(left[2], .3)
        self.assertLess(right[2], .3)


if __name__ == "__main__":
    unittest.main()
