"""Offline camera/state contracts; never opens a camera or robot."""

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from tabletop_pick.cameras import Frame, crop_rgb, load_frame, load_metadata, pair_receipts, policy_images
from tabletop_pick.env import TabletopPickEnv, pack_observation
from tabletop_pick.recording import associate_states


def samples(times):
    return [{'host_received_monotonic_ns': int(t * 1e6)} for t in times]


def frames():
    wrist = Frame('d405', 0, 100, 1., 'device_ms', np.full((4, 8, 3), [10, 20, 30], np.uint8),
                  np.full((4, 8), .25, np.float32))
    side = Frame('zed', 2, 105, 2, 'zed_image_ns', np.full((8, 12, 3), [40, 50, 60], np.uint8))
    return wrist, side


class PairTests(unittest.TestCase):
    def test_nearest_unique_pairs_and_dropped_frame(self):
        pairs = pair_receipts(samples([100, 170, 240, 310]), samples([104, 239, 314]), 10)
        self.assertEqual([(p['d405_index'], p['zed_index']) for p in pairs], [(0, 0), (2, 1), (3, 2)])

    def test_no_reuse_or_large_skew(self):
        pairs = pair_receipts(samples([100, 101, 102]), samples([101, 300]), 10)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pair_receipts(samples([100]), samples([300]), 20), [])

    def test_nonmonotonic_or_invalid_timestamps(self):
        for bad in ([], samples([1, 1]), samples([3, 2]), samples([0, 1])):
            with self.assertRaises(ValueError):
                pair_receipts(bad, samples([1, 2]), 10)
        for bad in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                pair_receipts(samples([1]), samples([1]), bad)

    def test_same_source_frame_for_both_side_views(self):
        wrist, side = frames()
        result = policy_images(wrist, side)
        np.testing.assert_array_equal(result['side_policy'], result['side_classifier'])
        np.testing.assert_array_equal(result['wrist_1'][0, 0, 0], [10, 20, 30])
        result['side_policy'][...] = 0
        self.assertTrue(np.all(result['side_classifier'][0, 0, 0] == [40, 50, 60]))
        self.assertEqual(int(side.rgb[0, 0, 0]), 40)

    def test_roi_is_original_pixel_coordinates(self):
        image = np.zeros((8, 12, 3), np.uint8)
        image[2:6, 3:9] = [100, 120, 140]
        result = crop_rgb(image, [3, 2, 9, 6])
        self.assertEqual(result.shape, (1, 128, 128, 3))
        np.testing.assert_array_equal(result[0, 40, 40], [100, 120, 140])
        for bad in ([0, 0, 13, 8], [1, 1, 1, 3], [0., 0, 3, 3]):
            with self.assertRaises(ValueError):
                crop_rgb(image, bad)

    def test_frame_rejects_wrong_depth_units_representation(self):
        wrist, _ = frames()
        for depth in (np.zeros((4, 8), np.float32), np.ones((4, 8), np.uint16),
                      np.full((4, 8), np.inf, np.float32), np.ones((3, 8), np.float32)):
            with self.assertRaises(ValueError):
                Frame('d405', 0, 1, 1., 'device_ms', wrist.rgb, depth)


class RecordingTests(unittest.TestCase):
    def state_rows(self):
        return [dict(host_received_monotonic_ns=t * 1000000, q=[0.] * 7, dq=[0.] * 7,
                     O_T_EE=np.eye(4).flatten(order='F').tolist(), has_errors=False, robot_mode=1)
                for t in range(80, 181, 20)]

    def test_reference_association_uses_each_camera_receipt(self):
        pairs = pair_receipts(samples([101, 141]), samples([118, 158]), 20)
        links, stats = associate_states(self.state_rows(), pairs, samples([101, 141]), samples([118, 158]))
        self.assertEqual(links[0]['d405_state_index'], 1)
        self.assertEqual(links[0]['zed_state_index'], 2)
        self.assertTrue(stats['stationary_reference_qualified'])

    def test_motion_between_camera_frames_invalidates_reference(self):
        rows = self.state_rows()
        rows[2]['dq'][3] = .1
        pairs = pair_receipts(samples([100, 160]), samples([100, 160]), 5)
        _, stats = associate_states(rows, pairs, samples([100, 160]), samples([100, 160]))
        self.assertFalse(stats['stationary_reference_qualified'])

    def test_gaps_and_out_of_coverage_are_not_hidden(self):
        rows = self.state_rows()[::5]
        pairs = pair_receipts(samples([100, 160]), samples([100, 160]), 5)
        _, stats = associate_states(rows, pairs, samples([100, 160]), samples([100, 160]))
        self.assertFalse(stats['stationary_reference_qualified'])
        with self.assertRaisesRegex(ValueError, 'coverage'):
            associate_states(self.state_rows(), pairs, samples([50, 160]), samples([50, 160]))

    def test_nonfinite_or_non_idle_state_is_not_a_reference(self):
        rows = self.state_rows()
        pairs = pair_receipts(samples([100, 160]), samples([100, 160]), 5)
        rows[2]['robot_mode'] = 4
        _, stats = associate_states(rows, pairs, samples([100, 160]), samples([100, 160]))
        self.assertFalse(stats['stationary_reference_qualified'])
        rows[2]['q'][0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            associate_states(rows, pairs, samples([100, 160]), samples([100, 160]))

    def test_user_stopped_is_readonly_reference_not_motion_authorization(self):
        rows = self.state_rows()
        for row in rows:
            row['robot_mode'] = 5
        pairs = pair_receipts(samples([100, 160]), samples([100, 160]), 5)
        _, stats = associate_states(rows, pairs, samples([100, 160]), samples([100, 160]))
        self.assertTrue(stats['stationary_reference_qualified'])
        self.assertFalse(stats['idle_during_capture'])
        self.assertFalse(stats['motion_authorized_by_recording'])

    def test_depth_scale_rgb_and_metadata_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for i in range(2):
                folder = root / f'frame-{i}'
                folder.mkdir()
                cv2.imwrite(str(folder / 'color.ppm'), np.full((2, 3, 3), [5, 10, 20], np.uint8))
                cv2.imwrite(str(folder / 'depth.pgm'), np.array([[0, 1000, 2000]] * 2, np.uint16))
                rows.append(dict(frame_directory=folder.name, host_received_monotonic_ns=i + 1,
                                 color_number=i + 1, depth_number=i + 1, color_timestamp_ms=i + 1,
                                 depth_timestamp_ms=i + 1, color_clock='hardware', depth_clock='hardware'))
            meta = dict(ok=True, frames=2, samples=rows, depth_scale_m=.001, depth_aligned_to='color')
            path = root / 'camera.json'
            path.write_text(json.dumps(meta))
            frame = load_frame(root, 'd405', 0)
            np.testing.assert_array_equal(frame.rgb[0, 0], [20, 10, 5])
            self.assertTrue(np.isnan(frame.depth_m[0, 0]))
            np.testing.assert_allclose(frame.depth_m[0, 1:], [1., 2.])
            rows[1]['color_number'] = rows[0]['color_number']
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'Non-increasing'):
                load_metadata(root, 'd405')
            rows[1]['color_number'] = 2
            rows[0]['frame_directory'] = '..'
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'directory'):
                load_metadata(root, 'd405')


class EnvironmentTests(unittest.TestCase):
    def test_target_in_tcp_frame_and_image_spaces(self):
        env = TabletopPickEnv()
        rotation = Rotation.from_euler('z', np.pi / 2).as_matrix()
        obs = pack_observation([.4, 0, .3], rotation, np.zeros(6), np.zeros(6), .06,
                               [.4, .02, .3], policy_images(*frames()))
        np.testing.assert_allclose(obs['state'][0, 19:23], [.02, 0, 0, 1], atol=1e-7)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(env.action_space.shape, (7,))

    def test_unknown_target_is_explicit(self):
        obs = pack_observation([.4, 0, .3], np.eye(3), np.zeros(6), np.zeros(6), .06,
                               None, policy_images(*frames()))
        np.testing.assert_array_equal(obs['state'][0, 19:23], np.zeros(4))

    def test_live_or_spec_actions_never_execute(self):
        with self.assertRaisesRegex(RuntimeError, 'Live tabletop control'):
            TabletopPickEnv(spec_only=False)
        env = TabletopPickEnv()
        with self.assertRaises(RuntimeError):
            env.reset()
        with self.assertRaises(RuntimeError):
            env.step(np.zeros(7))
        env.close()

    def test_missing_or_corrupt_observation_rejected(self):
        images = policy_images(*frames())
        images.pop('side_policy')
        with self.assertRaises(ValueError):
            pack_observation([0, 0, 0], np.eye(3), np.zeros(6), np.zeros(6), .06, None, images)
        with self.assertRaises(ValueError):
            pack_observation([np.nan, 0, 0], np.eye(3), np.zeros(6), np.zeros(6), .06,
                             None, policy_images(*frames()))


if __name__ == '__main__':
    unittest.main()
