import json
from pathlib import Path
import tempfile
import unittest

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from luoshi_env.tensorboard_logs import LogBridge, event_step


class TensorBoardTests(unittest.TestCase):
    def test_actual_step_counters_override_pretraining_and_planned_budget(self):
        self.assertEqual(event_step({'learner_steps': 7}), 7)
        row = dict(step=21000, update_counts={'learner_steps':500},
                   training_config={'learner_steps':10000, 'cta_ratio':2, 'initial_critic_updates':20000})
        self.assertEqual(event_step(row, checkpoint=True), 500)
        del row['update_counts']
        self.assertEqual(event_step(row, checkpoint=True), 500)
        self.assertEqual(event_step(dict(step=5000, training_config={'current_sac_cta_ratio':2}),
                                    checkpoint=True), 5000)

    def test_snapshot_order_late_insert_correction_and_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root/'source/experiment'

            def snapshot(step, value):
                folder = f'step_{20000 + step * 2:08d}'
                metadata = run/'checkpoints'/folder/'metadata.json'
                report = run/'framewise'/folder/'report.json'
                metadata.parent.mkdir(parents=True, exist_ok=True)
                report.parent.mkdir(parents=True, exist_ok=True)
                metadata.write_text(json.dumps(dict(step=20000+step*2,
                    update_counts={'learner_steps':step}, validation={'mse':value})))
                report.write_text(json.dumps({'metrics':{'actor_mse':{'mean':value}}}))

            for step in (1000, 0, 500):  # Filesystem order must not be event order.
                snapshot(step, step/1000)
            (run/'metrics.jsonl').write_text(json.dumps(dict(learner_steps=1, metrics={'loss':.2}))+'\n')
            bridge = LogBridge(root/'source', root/'events')
            bridge.poll()
            snapshot(250, .25)  # Earlier assessment arriving after the 1000 checkpoint.
            self.assertTrue(bridge.poll())
            snapshot(500, .55)  # Corrected source replaces, never duplicates, a point.
            self.assertTrue(bridge.poll())
            bridge.close()
            bridge = LogBridge(root/'source', root/'events')
            self.assertFalse(bridge.poll())
            bridge.close()
            events = EventAccumulator(str(root/'events/experiment')).Reload()
            for tag in ('validation/mse', 'my_metrics/actor_mse/mean'):
                points = events.Scalars(tag)
                self.assertEqual([p.step for p in points], [0,250,500,1000])
                self.assertAlmostEqual(points[2].value, .55)
            self.assertEqual([p.step for p in events.Scalars('train/loss')], [1])

    def test_incremental_logs_partial_line_checkpoint_units_and_late_framewise(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root/'source/run/training'
            run.mkdir(parents=True)
            log = run/'metrics.jsonl'
            row = dict(step=2, learner_step=1, metrics={'critic':{'critic_loss':.1}, 'actor':{'entropy':-18.}})
            log.write_text(json.dumps(row)+'\n'+ '{"unfinished"')
            bridge = LogBridge(root/'source', root/'events')
            bridge.poll()
            with log.open('r+') as stream:
                stream.truncate(len(json.dumps(row)+'\n'))
                stream.seek(0,2)
                stream.write(json.dumps(dict(row,step=4,learner_step=2))+'\n')
            checkpoint = run/'checkpoints/step_00002000'
            checkpoint.mkdir(parents=True)
            (checkpoint/'metadata.json').write_text(json.dumps(dict(learner_steps=1000,
                validation={'normalized_action_mse':.002, 'active_axis_sign_error':.15})))
            bridge.poll()
            framewise = run/'framewise/step_00002000'
            framewise.mkdir(parents=True)
            (framewise/'report.json').write_text(json.dumps({'metrics':{'online_gap':{'positive_fraction':.9}}}))
            bridge.poll()
            bridge.close()
            # A bridge restart must not duplicate already imported scalar points.
            bridge = LogBridge(root/'source', root/'events')
            bridge.poll(); bridge.close()
            events = EventAccumulator(str(root/'events/run/training')).Reload()
            self.assertEqual([r.step for r in events.Scalars('train/critic/critic_loss')],[1,2])
            self.assertEqual(events.Scalars('validation/normalized_action_mse')[0].step,1000)
            self.assertAlmostEqual(events.Scalars('my_metrics/online_gap/positive_fraction')[0].value,.9)
