import unittest
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from luoshi_env.trial_metrics import TrialRecorder, summarize


class TrialMetricsTest(unittest.TestCase):
    def finish(self, r, outcome='success', status='passed'):
        return r.finish(dict(status=status, outcome=outcome), dict(episode_id='a', backend='synthetic',
                         contract_sha256='hash', policy={'kind':'bc', 'version':'ckpt'}), 10_000_000_000)

    def test_clock_phases_and_no_reset_or_startup_time(self):
        r = TrialRecorder()
        r.submit({'source':'human'}, 1_000_000_000, 0)  # setup is not trial
        r.submit({'source':'policy'}, 2_000_000_000, 1)
        r.mark(['c'], 4_000_000_000, 2)
        r.mark(['i'], 5_000_000_000, 3)
        t = self.finish(r)
        self.assertEqual(t['cycle_time_s'], 8)
        self.assertEqual(t['phase_seconds'], {'alignment':2, 'contact':1, 'insertion':5})
        self.assertTrue(t['autonomous_success'])

    def test_takeover_handback_and_denominator(self):
        trials = []
        for mode in ('pure','assisted','hold','failure','abort','startup'):
            r = TrialRecorder()
            if mode != 'startup':
                r.submit({'source':'policy'}, 2_000_000_000, 0)
            if mode in ('assisted','hold'):
                r.submit({'source':'human' if mode=='assisted' else 'hold'}, 3_000_000_000, 1)
                r.submit({'source':'policy'}, 4_000_000_000, 2)
            trials.append(self.finish(r, 'failure' if mode=='failure' else 'success',
                                     'failed' if mode in ('abort','startup') else 'passed'))
        s = summarize(trials)
        self.assertEqual(s['attempts'],5)
        self.assertEqual(s['successes'],3)
        self.assertEqual(s['autonomous_successes'],1)
        self.assertEqual(s['success_rate_percent'],60)
        self.assertEqual(s['autonomous_success_rate_percent'],20)
        self.assertEqual(s['not_started'],1)
        self.assertIsNone(trials[-2]['cycle_time_s'])

    def test_missing_out_of_order_duplicate_marks(self):
        r = TrialRecorder()
        r.mark(['c'], 1, 0)
        r.submit({'source':'policy'}, 2, 0)
        r.mark(['i'], 3, 1)
        self.assertEqual(r.marked,set())
        r.mark(['c','c'], 4, 2)
        self.assertEqual(len([e for e in r.events if e['event']=='first_contact']),1)
        t = self.finish(r)
        self.assertIsNone(t['phase_seconds']['insertion'])
        self.assertIsNone(t['phase_seconds']['contact'])

    def test_synthetic_record_writes_metrics_and_keeps_reward(self):
        from luoshi_env.session import record, fixture
        from luoshi_env.session_config import ROOT, load
        from luoshi_env.episodes import episode_rows
        class Policy:
            info = dict(kind='bc', version='synthetic-metrics-fixture')
            def observe(self, obs):
                pass
            def propose(self, obs):
                return np.zeros(6, np.float32)
        def marked_fixture(step, mode, ending):
            keys, mouse = fixture(step, mode, ending)
            if step == 2:
                keys.append('c')
            if step == 4:
                keys.append('i')
            return keys, mouse
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(backend='synthetic', mode='online', policy='checkpoint', checkpoint=None,
                buffers=root/'replay', output=root/'trial', scripted=True, mouse_path=None,
                seconds=10, ending='success', sdk_root=ROOT/'unused-sdk', evaluation=True)
            config = load(ROOT/'configs/luoshi_session/insertion-v5.example.json')
            with patch('luoshi_env.session.fixture', marked_fixture):
                self.assertEqual(record(args, config, policy=Policy()), 0)
            t = json.loads((args.output/'trial-metrics.json').read_text())
            self.assertTrue(t['success'])
            self.assertTrue(t['assisted'])
            self.assertFalse(t['autonomous_success'])
            self.assertGreater(t['phase_seconds']['contact'], 0)
            self.assertAlmostEqual(sum(t['phase_seconds'].values()), t['cycle_time_s'])
            _, final, rows = episode_rows(args.output/'episode')
            self.assertEqual(final['outcome'], 'success')
            self.assertEqual(sum(row['rewards'] for row in rows), 1)
            self.assertEqual(t['policy_steps']+t['human_steps']+t['hold_steps'], len(rows))

    def test_summary_cli_pending_and_mixed_checkpoint_rejection(self):
        import importlib.util
        import sys
        spec = importlib.util.spec_from_file_location('trial_cli', Path(__file__).resolve().parents[1]/'scripts/luoshi_trial_metrics.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            r = TrialRecorder()
            r.submit({'source':'policy'}, 1_000_000_000, 0)
            t = self.finish(r)
            session = {k:t[k] for k in ('episode_id','backend','contract_sha256','policy')}
            session['evaluation_enabled'] = True
            run = root/'trials'/'one'
            run.mkdir(parents=True)
            (run/'session.json').write_text(json.dumps(session))
            (run/'trial-metrics.json').write_text(json.dumps(t))
            (run/'report.json').write_text(json.dumps(dict(status='passed',outcome='success')))
            pending = root/'trials'/'pending'
            pending.mkdir()
            (pending/'session.json').write_text(json.dumps(dict(session,episode_id='pending')))
            with patch.object(sys, 'argv', ['metrics','summarize','--root',str(root/'trials'),'--output',str(root/'report')]):
                self.assertEqual(cli.main(),0)
            report = json.loads((root/'report/summary.json').read_text())
            self.assertEqual(report['attempts'],1)
            self.assertFalse(report['results_complete'])
            self.assertEqual(len(report['pending_or_incomplete_runs']),1)
            self.assertTrue((root/'report/trials.csv').exists())
            other = dict(t, episode_id='pending', policy=dict(kind='bc',version='different'))
            (pending/'trial-metrics.json').write_text(json.dumps(other))
            (pending/'session.json').write_text(json.dumps(dict(session,episode_id='pending',policy=other['policy'])))
            (pending/'report.json').write_text(json.dumps(dict(status='passed',outcome='success')))
            with patch.object(sys, 'argv', ['metrics','summarize','--root',str(root/'trials'),'--output',str(root/'mixed')]):
                with self.assertRaisesRegex(ValueError, 'Mixed checkpoints'):
                    cli.main()
            checkpoint = root/'checkpoint'
            checkpoint.mkdir()
            (checkpoint/'metadata.json').write_text(json.dumps(dict(state_sha256='different')))
            with patch.object(sys, 'argv', ['metrics','summarize','--root',str(root/'trials'),
                                          '--checkpoint',str(checkpoint),'--output',str(root/'filtered')]):
                self.assertEqual(cli.main(),0)
            filtered = json.loads((root/'filtered/summary.json').read_text())
            self.assertEqual([row['episode_id'] for row in filtered['trials']], ['pending'])
            self.assertEqual(filtered['checkpoint_version_filter'], 'different')

    def test_empty_denominator_not_zero_percent(self):
        self.assertIsNone(summarize([])['success_rate_percent'])


if __name__ == '__main__':
    unittest.main()
