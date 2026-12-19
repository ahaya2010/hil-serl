"""Camera-version identity, ISP readback and offline preprocessing parity."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from luoshi_env.episodes import digest
from luoshi_env.images import camera_preprocess, policy_image
from luoshi_env.session_config import load, deployment, contract, validate_record_paths
from usb_insertion.image_settings import validate_image_settings
from usb_insertion.sources import _configure_d405_image, _configure_zed_image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('camera_tools', ROOT/'scripts/luoshi_camera_tools.py')
camera_tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(camera_tools)


class CameraV2Tests(unittest.TestCase):
    def test_old_shell_output_and_buffer_paths_are_rejected_before_live_capture(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ',{'TEST_DATA_ROOT':'/tmp/new-luoshi-batch'}):
            config={'data_root_env':'TEST_DATA_ROOT'}
            validate_record_paths(config,'live',Path('/tmp/new-luoshi-batch/demo'),Path('/tmp/new-luoshi-batch/replay'))
            for output,buffers in [(Path(tmp)/'old-demo',None),(Path('/tmp/new-luoshi-batch/demo'),Path(tmp)/'old-replay')]:
                with self.assertRaisesRegex(ValueError,'old shell variables'):
                    validate_record_paths(config,'live',output,buffers)
            validate_record_paths(config,'synthetic',Path(tmp)/'test',None)

    def test_invalid_image_settings_rejected(self):
        for settings in ({}, {'brightness':float('nan')}, {'gamma':True}, {'unknown':3}):
            with self.assertRaises(ValueError):
                validate_image_settings('realsense',settings)
        for settings in ({'brightness':9},{'gamma':0},{'gamma':2.5}):
            with self.assertRaises(ValueError):
                validate_image_settings('zed',settings)

    def test_configured_d405_values_override_environment_and_readback_is_checked(self):
        values={}
        sensor=NS(supports=lambda option:True,is_option_read_only=lambda option:False,
            get_option_range=lambda option:NS(min=0,max=1000,step=1),
            set_option=lambda option,value:values.update({option:value}),get_option=lambda option:values[option])
        device=NS(get_info=lambda key:'Intel RealSense D405',first_depth_sensor=lambda:sensor)
        sdk=NS(camera_info=NS(name='name'),option=NS(brightness='brightness',gamma='gamma'))
        with patch.dict('os.environ',{'D405_RGB_BRIGHTNESS':'1','D405_RGB_GAMMA':'100'}):
            actual=_configure_d405_image(device,sdk,{'brightness':20,'gamma':450})
        self.assertEqual(actual,{'brightness':20,'gamma':450})
        sensor.get_option=lambda option:-1
        with self.assertRaisesRegex(RuntimeError,'readback'):
            _configure_d405_image(device,sdk,{'brightness':20})

    def test_zed_readback_and_environment_compatibility(self):
        values={}
        def setter(option,value):
            values[option]=value
            return 0
        camera=NS(set_camera_settings=setter,get_camera_settings=lambda option:(0,values[option]))
        sdk=NS(VIDEO_SETTINGS=NS(BRIGHTNESS='brightness',GAMMA='gamma'),ERROR_CODE=NS(SUCCESS=0))
        with patch.dict('os.environ',{'ZED_RGB_BRIGHTNESS':'2','ZED_RGB_GAMMA':'3'}):
            self.assertEqual(_configure_zed_image(camera,sdk),{'brightness':2,'gamma':3})
            self.assertEqual(_configure_zed_image(camera,sdk,{'brightness':6,'gamma':7}),{'brightness':6,'gamma':7})

    def test_view_isp_and_dataset_changes_invalidate_model_contract(self):
        config=load(ROOT/'configs/luoshi_session/insertion-v2.example.json')
        arms,cameras=deployment(config,'synthetic')
        original=digest(contract(config,'synthetic',arms,cameras))
        cameras['scene']['image_settings']['gamma']=6
        self.assertNotEqual(original,digest(contract(config,'synthetic',arms,cameras)))
        cameras['scene']['image_settings']['gamma']=7
        cameras['scene']['view_version']='another-pose'
        self.assertNotEqual(original,digest(contract(config,'synthetic',arms,cameras)))
        cameras['scene']['view_version']=config['cameras']['scene']['view_version']
        config['data_version']='another-batch'
        self.assertNotEqual(original,digest(contract(config,'synthetic',arms,cameras)))

    def test_offline_export_matches_online_transform_and_preserves_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run=root/'raw';(run/'cam').mkdir(parents=True)
            y,x=np.mgrid[:16,:20];rgb=np.stack([x,y,x+y],axis=-1).astype(np.uint8)
            raw=run/'cam/frame-000000.npz';np.savez(raw,rgb=rgb);before=raw.read_bytes()
            row=dict(file='cam/frame-000000.npz',host_received_monotonic_ns=1,device_time=1,device_clock='test')
            (run/'cam/frames.jsonl').write_text(json.dumps(row)+'\n')
            config=dict(cameras={'cam':dict(raw_size=[20,16],crop_xyxy=[2,3,14,15])})
            output=root/'derived';camera_tools.process_frames(config,run,output)
            with np.load(output/'cam/frame-000000.npz') as data:
                np.testing.assert_array_equal(data['policy_rgb'],policy_image(rgb,camera_preprocess(config['cameras']['cam'])))
            self.assertEqual(before,raw.read_bytes())
            with self.assertRaises(FileExistsError):
                camera_tools.process_frames(config,run,output)
            with self.assertRaisesRegex(ValueError,'outside'):
                camera_tools.raw_path(run,{'file':'../elsewhere.npz'})


if __name__=='__main__':
    unittest.main()
