"""Startup configuration and additive telemetry compatibility, no hardware."""
import copy
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from luoshi_env.episodes import verify_episode_commit

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('start_online',ROOT/'scripts/start_luoshi_v5_sac.py')
start = importlib.util.module_from_spec(spec)
spec.loader.exec_module(start)


class OnlineStartupTests(unittest.TestCase):
    def test_profile_passes_requested_hyperparameters_and_sources(self):
        p=start.load_profile(ROOT/'configs/luoshi_session/v5-online-sac.json')
        cmd=start.command(p,Path('/tmp/replay'))
        for flag,value in {'--actor-lr':'1e-06','--critic-lr':'1e-06',
                '--target-entropy':'-18.0','--temperature-init':'0.01',
                '--temperature-lr':'0.0003','--online-block-steps':'50',
                '--online-block-episodes':'10','--online-utd':'0'}.items():
            self.assertEqual(cmd[cmd.index(flag)+1],value)
        self.assertTrue(p['bc_checkpoint'].endswith('step_00001000'))
        self.assertTrue(p['critic_checkpoint'].endswith('step_00020000'))
        self.assertIn('--watch-replay',cmd)
        self.assertIn('--serve',cmd)
        self.assertNotIn('--resume',cmd)

    def test_rollout_start_option_launches_learner_before_collection(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);(root/'scripts').mkdir();(root/'configs/local').mkdir(parents=True)
            shutil.copyfile(ROOT/'scripts/rollout_luoshi_v5_bc.sh',root/'scripts/rollout_luoshi_v5_bc.sh')
            (root/'configs/local/luoshi-v5-session.env').write_text(
                'LUOSHI_DATA_ROOT="$PWD/data"\nLUOSHI_REPLAY_DIR="$PWD/replay"\n'
                'LUOSHI_SESSION_CONFIG="$PWD/config.json"\n')
            (root/'scripts/luoshi_python.sh').write_text(
                'if [[ "$*" == *start_luoshi_v5_sac.py* ]]; then\n'
                '  echo "$PWD/learner"\nelse\n  printf "ARG:%s\\n" "$@"\nfi\n')
            env=dict(os.environ);env.pop('LUOSHI_LEARNER_OUTPUT',None)
            result=subprocess.run(['bash',str(root/'scripts/rollout_luoshi_v5_bc.sh'),'--start-learner'],
                cwd=root,env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('ARG:'+str(root/'learner'),result.stdout)
            self.assertIn('ARG:stochastic',result.stdout)
            self.assertNotIn('ARG:--start-learner',result.stdout)

    def test_unrelated_stale_range_does_not_block_other_episodes(self):
        from luoshi_env.training_ranges import load_ranges, INTERVAL_SCHEMA
        with TemporaryDirectory() as folder:
            snapshot=dict(schema=INTERVAL_SCHEMA,episodes={'other':dict(commit_sha256='stale')})
            selected=load_ranges(Path(folder),snapshot,episode_ids={'current'})
            self.assertEqual(selected['episodes'],{})
            self.assertIn('other',snapshot['episodes'])
            with self.assertRaises(FileNotFoundError):
                load_ranges(Path(folder),snapshot)

    def verify(self, with_payload, changed=False):
        with TemporaryDirectory() as folder:
            b=Path(folder);(b/'commits').mkdir()
            session=dict(episode_id='e',contract_sha256='c',backend='live',mode='demo',input_origin='human')
            final=dict(outcome='success')
            raw=[dict(actions=[.1],infos=dict(action_source='human',takeover_id=0,
                runtime_payloads={'left':{'mass_kg':1.4}}))]
            actual=copy.deepcopy(raw)
            if not with_payload:actual[0]['infos'].pop('runtime_payloads')
            if changed:actual[0]['actions']=[.9]
            manifest=dict(session,final=final)
            (b/'commits/e.json').write_text(json.dumps(manifest))
            with patch('luoshi_env.episodes.episode_rows',return_value=(session,final,raw)), \
                 patch('luoshi_env.episodes.raw_identity',return_value={}), \
                 patch('luoshi_env.episodes.read_buffers',return_value=dict(buffer=actual,demo_buffer=actual,intervention_buffer=[])):
                return verify_episode_commit(b/'episode',b)

    def test_legacy_missing_derived_payload_is_compatible(self):
        self.verify(False)

    def test_current_payload_is_checked(self):
        self.verify(True)

    def test_action_difference_is_still_rejected(self):
        with self.assertRaisesRegex(ValueError,'transitions differ'):
            self.verify(False,changed=True)


if __name__=='__main__':unittest.main()
