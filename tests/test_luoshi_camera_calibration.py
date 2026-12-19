"""Calibration must describe the stored stream, not a different raw lens image."""

import json
from types import SimpleNamespace as NS
import unittest

from usb_insertion.camera_calibration import pinhole, realsense_calibration, zed_calibration


class CameraCalibrationTests(unittest.TestCase):
    def test_zed_rectified_image_does_not_inherit_raw_distortion(self):
        intrinsics = NS(fx=700, fy=701, cx=640, cy=360, disto=[.1, -.2, 0, 0, 0])
        info = NS(camera_model='ZED_M', serial_number=123, camera_configuration=NS(
            resolution=NS(width=1280, height=720), calibration_parameters=NS(left_cam=intrinsics)))
        result = zed_calibration(NS(get_camera_information=lambda: info))
        self.assertEqual(result['color_intrinsics']['coefficients'], [0]*5)
        self.assertEqual(result['sdk_reported_distortion'][:2], [.1, -.2])
        self.assertEqual(json.loads(json.dumps(result))['color_intrinsics']['width'], 1280)

    def test_realsense_aligned_depth_retains_native_and_color_calibration(self):
        def stream(focal):
            intrinsics = NS(width=640, height=480, fx=focal, fy=focal, ppx=320, ppy=240,
                            model='brown_conrady', coeffs=[0]*5)
            s = NS(get_intrinsics=lambda: intrinsics,
                   get_extrinsics_to=lambda target: NS(rotation=[1,0,0,0,1,0,0,0,1], translation=[.01,0,0]))
            s.as_video_stream_profile = lambda: s
            return s
        profiles = {'color': stream(400), 'depth': stream(390)}
        device = NS(get_info=lambda key: {'name':'Intel RealSense D405','serial':'123'}[key])
        profile = NS(get_device=lambda: device, get_stream=lambda key: profiles[key])
        sdk = NS(stream=NS(color='color',depth='depth'), camera_info=NS(name='name',serial_number='serial'))
        result = realsense_calibration(profile, sdk)
        self.assertEqual(result['color_intrinsics']['fx'], 400)
        self.assertEqual(result['native_depth_intrinsics']['fx'], 390)
        self.assertIn('aligned to color', result['stored_depth'])
        self.assertEqual(json.loads(json.dumps(result))['serial'], '123')

    def test_invalid_focal_length_is_rejected(self):
        for focal in (0, -1, float('nan')):
            with self.assertRaises(ValueError):
                pinhole(640,480,focal,400,320,240,'none',[])


if __name__ == '__main__':
    unittest.main()
