"""Offline data separation, classifier thresholds and checkpoint integrity."""

import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from serl_launcher.utils.offline_training import (check_disjoint, load_demonstrations, initialize_parameters,
                                                  restore_snapshot, save_snapshot, tree_equal)
from serl_launcher.utils.classifier_data import confusion, rates, select_threshold, evaluation_metrics


class OfflineTests(unittest.TestCase):
    def test_parameter_initialization_preserves_fresh_optimizer(self):
        import jax.numpy as jnp
        from flax.training.train_state import TrainState
        import optax
        fresh = TrainState.create(apply_fn=lambda *args: None,
                                  params={'x': jnp.ones(2)}, tx=optax.adam(.01))
        trained = fresh.apply_gradients(grads={'x': jnp.ones(2)})
        with tempfile.TemporaryDirectory() as directory:
            path = save_snapshot(directory, trained, {})
            initialized, _ = initialize_parameters(path, fresh)
            self.assertTrue(tree_equal(initialized.params, trained.params))
            self.assertTrue(tree_equal(initialized.opt_state, fresh.opt_state))
            self.assertEqual(int(initialized.step), 0)
            with self.assertRaises(ValueError):
                initialize_parameters(path, trained)
            incompatible = fresh.replace(params={'x': jnp.ones(3)})
            with self.assertRaises(ValueError):
                initialize_parameters(path, incompatible)

    def test_zero_actions_are_preserved_and_invalid_markers_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.pkl'
            with open(path, 'wb') as f:
                pickle.dump([{'actions':np.zeros(6), 'dones':False, 'masks':1.}, {'actions':np.ones(6), 'valid':False}], f)
            records, source = load_demonstrations(path)
            self.assertEqual(len(records), 1)
            self.assertEqual(source['zero_actions'], 1)
            self.assertTrue(records[0]['dones'])
            self.assertEqual(records[0]['masks'],1.)

    def test_data_overlap_rejected(self):
        first = {'path':'train', 'sha256':'a', 'episodes':['one']}
        with self.assertRaises(ValueError):
            check_disjoint(first, dict(first, path='validation'))
        with self.assertRaises(ValueError):
            check_disjoint(first, {'path':'validation', 'sha256':'b', 'episodes':['one']})
        check_disjoint(first, {'path':'validation', 'sha256':'b', 'episodes':['two']})

    def test_threshold_uses_tied_scores_as_one_group(self):
        labels = np.array([1,0,1,0])
        scores = np.array([.9,.9,.8,.1])
        threshold, rule = select_threshold(labels, scores)
        self.assertGreater(threshold, .1)
        self.assertLess(threshold, .8)
        self.assertIn('no threshold', rule)
        result = rates(confusion(labels, scores, threshold))
        self.assertAlmostEqual(result['precision'], 2/3)
        self.assertEqual(result['recall'], 1)
        perfect, rule = select_threshold(labels, np.array([.9,.2,.8,.1]))
        self.assertGreater(perfect, .2)
        self.assertLess(perfect, .8)
        self.assertEqual(confusion(labels, [.9,.2,.8,.1], perfect).tolist(), [2,0,0,2])
        self.assertIn('subject to', rule)

    def test_empty_predictions_are_not_perfect_precision(self):
        result = rates(confusion([0,1], [.1,.2], .9))
        self.assertEqual(result['precision'], 0)
        self.assertEqual(result['recall'], 0)

    def test_provider_gate_cannot_hide_policy_false_positive(self):
        # A large expert group can hide one false positive from a small policy group.
        labels = np.r_[np.ones(100), np.zeros(100), np.ones(10), np.zeros(10)]
        scores = np.r_[np.full(100,.99), np.full(100,.1), np.full(10,.98), [.97], np.full(9,.1)]
        providers = np.array(['scripted']*200 + ['frozen_bc']*20)
        threshold, _ = select_threshold(labels, scores, providers)
        self.assertGreater(threshold, .97)
        self.assertLessEqual(threshold, .98)
        for provider in set(providers):
            member = providers == provider
            self.assertEqual(rates(confusion(labels[member],scores[member],threshold))['precision'],1.)

    def test_precision_first_preserves_provider_recall_margin(self):
        labels = np.r_[np.ones(20),np.zeros(20),np.ones(20),np.zeros(20)]
        scores = np.r_[np.full(20,.9999),[.9986],np.full(19,.01),
                       [.9972,.9995],np.full(18,.9998),np.full(20,.01)]
        providers = np.array(['scripted']*40 + ['frozen_bc']*40)
        threshold, _ = select_threshold(labels,scores,providers,policy='precision_first')
        self.assertGreater(threshold,.9986)
        self.assertLess(threshold,.9995)
        for provider in set(providers):
            member = providers == provider
            result = rates(confusion(labels[member],scores[member],threshold))
            self.assertEqual(result['precision'],1.)
            self.assertGreaterEqual(result['recall'],.95)

    def test_bootstrap_groups_whole_episodes(self):
        class Data:
            labels = np.array([0,1,0,1])
            episodes = np.array(['a','a','b','b'])
            frame_indices = np.array([0,1,0,1])
            episode_files = {'a':'a.npz','b':'b.npz'}
        result = evaluation_metrics(Data(), np.array([.1,.9,.1,.9]), .5)
        self.assertEqual(result['episodes'], 2)
        self.assertEqual(result['episode_cluster_bootstrap_95ci']['precision'], [1,1])
        self.assertEqual(result['confusion_matrix'], [[2,0],[0,2]])

    def test_classifier_label_belongs_to_current_observation(self):
        from serl_launcher.utils.classifier_data import ClassifierData
        from serl_launcher.utils.offline_training import sha256
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'a.npz').write_bytes(b'fixture')
            (root/'manifest.json').write_text(json.dumps({'status':'passed','episodes':[
                {'episode_id':'a','sha256':sha256(root/'a.npz'),'succeed':True}]}))
            entry = {'episode_id':'a','file':'a.npz','observations':3,
                     'positive_observation_indices':[2]}
            manifest = {'splits':{'train':[entry],'validation':[],'test':[]}}
            path = root/'classifier_manifest.json'
            path.write_text(json.dumps(manifest))
            data = {'infos_json':np.asarray(json.dumps([
                {'succeed':False,'success_hold_s':0},
                {'succeed':False,'success_hold_s':.15},
                {'succeed':True,'success_hold_s':.20}]))}
            for key in ('wrist_1','wrist_2'):
                data['obs_'+key] = np.stack([np.full((1,128,128,3),i,np.uint8) for i in range(3)])
            data['obs_state'] = np.stack([np.full((1,19),i,np.float32) for i in range(3)])
            with patch('serl_launcher.utils.classifier_data.load_episode',return_value=data):
                loaded = ClassifierData(path,'train')
                np.testing.assert_array_equal(loaded.labels,[0,0,1])
                np.testing.assert_array_equal(loaded.images['wrist_1'][:,0,0,0,0],[0,1,2])
                history = ClassifierData(path, 'train', state_history=3)
                np.testing.assert_array_equal(history.images['state'][:,:,0], [[0,0,0],[0,0,1],[0,1,2]])
                np.testing.assert_array_equal(history.labels, [0,0,1])
                # Additional real 198/199 ms observations stay negative, aligned,
                # and training-only. The original terminal remains the only positive.
                data['observation_timestamp_ns'] = np.array([0,150000000,200000000])
                source_hash = sha256(root/'a.npz')
                np.savez(root/'history.npz', state_history=history.images['state'],
                         timestamps_ns=data['observation_timestamp_ns'],
                         episode_sha256=np.asarray(source_hash), period_ns=np.asarray(50000000))
                negative = {'state':np.full((2,3,19),9,np.float32),
                            'hold_s':np.array([.198,.199]),
                            'timestamps_ns':np.array([198000000,199000000]),
                            'episode_sha256':np.asarray(source_hash)}
                for key in ('wrist_1','wrist_2'):
                    negative[key] = np.full((2,1,128,128,3),9,np.uint8)
                np.savez(root/'negative.npz', **negative)
                entry.update(state_history_file='history.npz',
                             state_history_sha256=sha256(root/'history.npz'),
                             hard_negative_file='negative.npz',
                             hard_negative_sha256=sha256(root/'negative.npz'))
                path.write_text(json.dumps(manifest))
                kwargs = dict(state_history=3,history_period_s=.05,history_source='controller_1khz')
                augmented = ClassifierData(path,'train',training=True,**kwargs)
                np.testing.assert_array_equal(augmented.labels,[0,0,1,0,0])
                np.testing.assert_array_equal(augmented.images['wrist_1'][:,0,0,0,0],[0,1,2,9,9])
                np.testing.assert_array_equal(augmented.images['state'][:,-1,0],[0,1,2,9,9])
                self.assertEqual(augmented.additional_negative_frames,2)
                unaugmented = ClassifierData(path,'train',training=False,**kwargs)
                np.testing.assert_array_equal(unaugmented.labels,[0,0,1])
                negative['timestamps_ns'][0] += 1000000
                np.savez(root/'negative.npz',**negative)
                entry['hard_negative_sha256'] = sha256(root/'negative.npz')
                path.write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    ClassifierData(path,'train',training=True,**kwargs)
                entry['positive_observation_indices'] = [1]
                path.write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    ClassifierData(path,'train')

    def test_complete_snapshot_rejects_corruption_and_overwrite(self):
        import jax.numpy as jnp
        from flax.training.train_state import TrainState
        import optax
        state = TrainState.create(apply_fn=lambda *args: None,
                                  params={'x':jnp.ones(2)}, tx=optax.adam(.01))
        state = state.apply_gradients(grads={'x':jnp.ones(2)})
        with tempfile.TemporaryDirectory() as directory:
            path = save_snapshot(directory, state, {'data_rng': {'example':1}})
            restored, metadata = restore_snapshot(path, state)
            self.assertTrue(tree_equal(state, restored))
            self.assertEqual(metadata['data_rng'], {'example':1})
            with self.assertRaises(FileExistsError):
                save_snapshot(directory, state, {})
            with open(path/'state.msgpack','ab') as stream:
                stream.write(b'corruption')
            with self.assertRaises(ValueError):
                restore_snapshot(path, state)


if __name__ == '__main__':
    unittest.main()
