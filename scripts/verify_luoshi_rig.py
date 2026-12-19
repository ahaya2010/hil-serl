#!/usr/bin/env python3
"""Verify CAD use, rigid sensor mounting, actual view visibility and approach gates."""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))

import imageio.v2 as imageio
import mujoco
import numpy as np

from fetch_luoshi_assets import verify_assets
from luoshi_sim.approach import FixtureApproach, handoff_measurements, initialize_ready
from luoshi_sim.env import identity, make_env
from luoshi_sim.gripper_model import TOOL
from luoshi_sim.sensors import RIG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    verify_assets()
    env = make_env('table72', images=True, max_steps=500)
    checks = []
    try:
        obs, _ = env.reset(seed=200)
        assert env.model.nq == 14  # Fixed CAD articulation, no unactuated gripper joints.
        camera_positions = {k: env.data.camera(k).xpos.copy() for k in env.image_keys}
        zed_rotation = env.data.camera('scene').xmat.copy()
        assert env.model.camera('scene').bodyid == env.model.body('scene_camera_body').id
        assert env.model.body('scene_camera_body').parentid == 0
        for side in ('left', 'right'):
            assert env.model.body(side+'_wrist_camera_body').parentid == env.model.body(side+'_ag_cad').id
            assert env.model.geom(side+'_gripper_base_link_visual').type == mujoco.mjtGeom.mjGEOM_MESH
        visible = {}
        for key in env.image_keys:
            width, height = RIG[key]['render_size']
            frame = env.render(key, width, height)
            imageio.imwrite(args.output / (key+'-native-aspect.png'), frame)
            imageio.imwrite(args.output / (key+'-policy.png'), obs[key][0])
            renderer = env.renderers[(width, height)]
            renderer.enable_segmentation_rendering()
            renderer.update_scene(env.data, camera=key)
            segmentation = renderer.render()
            renderer.disable_segmentation_rendering()
            ids = [i for i in range(env.model.ngeom) if (env.model.geom(i).name or '').startswith('socket_')]
            socket_pixels = int(np.count_nonzero(np.isin(segmentation[..., 0], ids)))
            plug_pixels = int(np.count_nonzero(segmentation[..., 0] == env.model.geom('plug').id))
            visible[key] = dict(socket_pixels=socket_pixels, plug_pixels=plug_pixels,
                                rgb_std=float(frame.std()), render_size=[width,height])
            if key in ('left_wrist', 'scene'):
                assert socket_pixels > 5 and plug_pixels > 0, visible
        imageio.imwrite(args.output/'overview.png', env.render())
        imageio.imwrite(args.output/'gripper-closeup.png', env.render('closeup'))
        obs = initialize_ready(env, 9000)
        imageio.imwrite(args.output/'ready.png', env.render())
        approach = FixtureApproach()
        for _ in range(450):
            action = approach.action(env)
            if approach.complete:
                break
            obs, _, term, trunc, info = env.step(action)
            checks.append(dict(step=env.steps, waypoint=approach.index, geometry=info['geometry'],
                               force_n=info['peak_contact_force_n'], failure=info['failure']))
            assert not term and not trunc, info
            np.testing.assert_array_equal(env.data.camera('scene').xpos, camera_positions['scene'])
            np.testing.assert_array_equal(env.data.camera('scene').xmat, zed_rotation)
        assert approach.complete
        gate = handoff_measurements(env)
        assert gate['passed']
        assert np.linalg.norm(env.data.camera('left_wrist').xpos-camera_positions['left_wrist']) > .001
        imageio.imwrite(args.output/'handoff.png', env.render('closeup'))
        for key in ('left_wrist', 'scene'):
            imageio.imwrite(args.output/(key+'-handoff.png'),obs[key][0])
        result = dict(status='passed', identity=identity('table72'), gripper=TOOL, rig=RIG,
                      visibility=visible, approach_steps=env.steps, handoff=gate,
                      approach_source='known fixed fixture pose in simulation; no vision estimator',
                      checks=checks, hardware_accepted=False)
        (args.output/'rig-approach.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k not in ('identity','rig','checks','gripper')},indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    main()
