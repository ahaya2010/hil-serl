"""Serializable SDK calibration for the exact captured image streams."""

import numpy as np


def pinhole(width, height, fx, fy, cx, cy, distortion, coefficients):
    values = np.asarray([fx, fy, cx, cy, *coefficients], dtype=float)
    if not np.isfinite(values).all() or fx <= 0 or fy <= 0 or min(width, height) <= 0:
        raise ValueError('Invalid camera calibration')
    return dict(width=int(width), height=int(height), fx=float(fx), fy=float(fy),
                cx=float(cx), cy=float(cy), distortion_model=str(distortion),
                coefficients=[float(x) for x in coefficients])


def realsense_calibration(profile, rs):
    device = profile.get_device()
    color = profile.get_stream(rs.stream.color).as_video_stream_profile()
    depth = profile.get_stream(rs.stream.depth).as_video_stream_profile()
    def intrinsics(stream):
        i = stream.get_intrinsics()
        return pinhole(i.width, i.height, i.fx, i.fy, i.ppx, i.ppy, i.model, i.coeffs)
    extrinsics = depth.get_extrinsics_to(color)
    return dict(camera_model=device.get_info(rs.camera_info.name),
                serial=device.get_info(rs.camera_info.serial_number),
                color_intrinsics=intrinsics(color), native_depth_intrinsics=intrinsics(depth),
                stored_depth='aligned to color; use color intrinsics with depth_scale_m',
                sdk_depth_to_color=dict(rotation_column_major=list(extrinsics.rotation),
                                        translation_m=list(extrinsics.translation)))


def zed_calibration(camera):
    info = camera.get_camera_information()
    configuration = info.camera_configuration
    i = configuration.calibration_parameters.left_cam
    # VIEW.LEFT is rectified; raw lens coefficients must not be used with it.
    intrinsics = pinhole(configuration.resolution.width, configuration.resolution.height,
                          i.fx, i.fy, i.cx, i.cy, 'rectified', [0.] * 5)
    return dict(camera_model=str(info.camera_model), serial=str(info.serial_number),
                color_intrinsics=intrinsics, image_stream='rectified VIEW.LEFT',
                depth_stream='disabled', sdk_reported_distortion=[float(x) for x in i.disto])
