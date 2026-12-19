"""Offline continuation invariants; no hardware or image downloads."""
import copy
import unittest
import numpy as np

from luoshi_env.visual_reward_training import check_resume_contract, sampling_streams, binary_metrics


class VisualResumeTests(unittest.TestCase):
    def test_resume_retains_earlier_best_and_rejects_corruption(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from luoshi_env.visual_reward_training import best_prior_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            candidate = run / 'checkpoints' / 'step_00002000'
            candidate.mkdir(parents=True)
            (candidate / 'state.msgpack').write_bytes(b'snapshot')
            common = dict(kind='visual-inserted-classifier', contract={}, image_keys=['wrist_left'],
                          seed=44, reward_threshold=.85, reward_comparison='>')
            meta = dict(common, step=2000, validation_bce=.07,
                        state_sha256=hashlib.sha256(b'snapshot').hexdigest())
            (candidate / 'metadata.json').write_text(json.dumps(meta))
            (run / 'best.json').write_text(json.dumps(dict(checkpoint=str(candidate), validation_bce=.07)))
            resume = run / 'checkpoints' / 'step_00005000'
            selected, score = best_prior_checkpoint(run, resume, dict(common, step=5000, validation_bce=.14))
            self.assertEqual(selected, candidate.resolve())
            self.assertEqual(score, .07)
            selected, _ = best_prior_checkpoint(run, resume, dict(common, step=1000, validation_bce=.14))
            self.assertEqual(selected, resume.resolve())
            (candidate / 'state.msgpack').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                best_prior_checkpoint(run, resume, dict(common, step=5000, validation_bce=.14))

    def test_legacy_and_saved_rng_match_uninterrupted_draws(self):
        import jax
        pos, neg = np.arange(9), np.arange(9, 39)
        rng = np.random.default_rng(44)
        key = jax.random.PRNGKey(45)
        for _ in range(450):
            rng.choice(pos, 16)
            rng.choice(neg, 16)
            key, _ = jax.random.split(key)
        metadata = dict(numpy_rng_state=copy.deepcopy(rng.bit_generator.state),
                        jax_rng_key=np.asarray(key).tolist())
        legacy, lk, mode = sampling_streams(44, 450, pos, neg, 32, {})
        saved, sk, mode2 = sampling_streams(44, 450, pos, neg, 32, metadata)
        self.assertEqual(mode, 'legacy_replayed_rng')
        self.assertEqual(mode2, 'checkpoint_rng')
        np.testing.assert_array_equal(lk, key)
        np.testing.assert_array_equal(sk, key)
        for _ in range(3):
            for pool in (pos, neg):
                expected = rng.choice(pool, 16)
                np.testing.assert_array_equal(legacy.choice(pool, 16), expected)
                np.testing.assert_array_equal(saved.choice(pool, 16), expected)

    def test_changed_split_labels_batch_and_threshold_rejected(self):
        names = ('groups', 'effective_ranges', 'commit_sha256', 'contract', 'image_keys',
                 'visual_history', 'negative_source', 'seed', 'frame_sampling', 'reward_rule')
        previous = {name: {'frozen': name} for name in names}
        previous.update(seed=44, reward_rule={'threshold': .85}, annotation_sha256={'old_path': 'hash'})
        meta = dict(kind='visual-inserted-classifier', contract=previous['contract'], seed=44,
                    reward_threshold=.85, reward_comparison='>')
        current = copy.deepcopy(previous)
        current['annotation_sha256'] = {'new_path': 'hash'}
        check_resume_contract(current, previous, meta, 32)
        for name in names:
            changed = copy.deepcopy(current); changed[name] = 'changed'
            with self.assertRaises(ValueError): check_resume_contract(changed, previous, meta, 32)
        changed = copy.deepcopy(current); changed['annotation_sha256'] = {'new_path': 'other'}
        with self.assertRaises(ValueError): check_resume_contract(changed, previous, meta, 32)
        with self.assertRaises(ValueError): check_resume_contract(current, previous, meta, 16)
        changed = copy.deepcopy(current); changed['training_ranges'] = {'changed': True}
        with self.assertRaisesRegex(ValueError, 'training ranges changed'):
            check_resume_contract(changed, previous, meta, 32)

    def test_full_optimizer_restore_preserves_next_update(self):
        import tempfile
        import jax
        import jax.numpy as jnp
        import optax
        from flax.training.train_state import TrainState
        from serl_launcher.utils.offline_training import save_snapshot, restore_snapshot, tree_equal
        state = TrainState.create(apply_fn=lambda *a: None, params={'w': jnp.array([1.])}, tx=optax.adam(1e-4))
        for _ in range(5): state = state.apply_gradients(grads={'w': state.params['w'] * .7})
        with tempfile.TemporaryDirectory() as path:
            ckpt = save_snapshot(path, state, {})
            restored, _ = restore_snapshot(ckpt, state)
            expected = state.apply_gradients(grads={'w': state.params['w'] * .7})
            actual = restored.apply_gradients(grads={'w': restored.params['w'] * .7})
            self.assertTrue(tree_equal(expected, actual))

    def test_threshold_is_strict(self):
        self.assertEqual(binary_metrics([.85, .9, .99], [0, 1, 0], .85)['fp'], 1)


if __name__ == '__main__':
    unittest.main()
