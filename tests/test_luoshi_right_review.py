"""Offline label corrections/exclusions must preserve provenance and routing."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from review_luoshi_right import curate
from luoshi_env.right_pipeline import export_episode, read_buffers, verify_episode_commit, file_hash
import test_luoshi_right_pipeline as fixtures


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root/'source'

    def episode(self, identifier, **options):
        episode = fixtures.StorageTests().make_episode(self.root, identifier=identifier, **options)
        export_episode(episode, self.source)
        return episode

    def test_relabel_both_directions_updates_rewards_and_demo_and_preserves_raw(self):
        episode = self.episode('demo', mode='demo', outcome='failure')
        checksum = file_hash(episode/'episode.json')
        for index, outcome in enumerate(('success', 'failure')):
            output = self.root/f'review-{index}'
            curate(self.source, output, labels={'demo':outcome}, reason='Correct terminal key',
                   allow_diagnostic=True)
            manifest, data = verify_episode_commit(episode, output, allow_diagnostic=True)
            self.assertEqual(len(data['demo_buffer']), 4 if outcome == 'success' else 0)
            self.assertEqual(data['buffer'][-1]['rewards'], float(outcome == 'success'))
            self.assertEqual(data['buffer'][-1]['masks'], 0.)
            self.assertEqual(manifest['recorded_final']['outcome'], 'failure')
            self.assertEqual(len(manifest['reviews']), index+1)
            self.assertEqual(file_hash(episode/'episode.json'), checksum)
            self.source = output

    def test_exclusion_removes_all_routes_and_rerecord_appends_without_old_episode(self):
        old = self.episode('bad')
        good = self.episode('good', mode='demo')
        output = self.root/'review'
        curate(self.source, output, exclude=['bad'], reason='Repeat this attempt', allow_diagnostic=True)
        fresh = fixtures.StorageTests().make_episode(self.root, identifier='rerecorded')
        export_episode(fresh, output)
        data = read_buffers(output, allow_diagnostic=True)
        for rows in data.values():
            self.assertNotIn('bad', {r['infos']['episode_id'] for r in rows})
        self.assertEqual(len(data['buffer']), 8)
        self.assertEqual(len(read_buffers(self.source, allow_diagnostic=True)['buffer']), 8)
        self.assertTrue((old/'episode.json').exists())
        verify_episode_commit(good, output, allow_diagnostic=True)

    def test_crash_does_not_publish_partial_snapshot_or_touch_source(self):
        self.episode('demo', mode='demo')
        output = self.root/'review'
        with patch('review_luoshi_right.export_episode', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                curate(self.source, output, labels={'demo':'failure'}, reason='Correction',
                       allow_diagnostic=True)
        self.assertFalse(output.exists())
        self.assertEqual(len(read_buffers(self.source, allow_diagnostic=True)['demo_buffer']), 4)

    def test_bad_ids_overwrite_and_aborted_promotion_are_rejected(self):
        self.episode('aborted', outcome='aborted')
        for kwargs in ({'exclude':['missing']}, {'labels':{'aborted':'success'}}):
            with self.assertRaises(ValueError):
                curate(self.source, self.root/'review', reason='Review', allow_diagnostic=True, **kwargs)
            self.assertFalse((self.root/'review').exists())
        with self.assertRaises(ValueError):
            curate(self.source, self.source, exclude=['aborted'], reason='Review')

    def test_unlabelled_review_removes_truncation_without_changing_raw_marker(self):
        episode = self.episode('timeout', outcome='unlabelled')
        output = self.root/'review'
        curate(self.source, output, labels={'timeout':'failure'}, reason='Observed failure at timeout',
               allow_diagnostic=True)
        _, data = verify_episode_commit(episode, output, allow_diagnostic=True)
        self.assertTrue(data['buffer'][-1]['infos']['terminated'])
        self.assertFalse(data['buffer'][-1]['infos']['truncated'])
        self.assertEqual(json.loads((episode/'episode.json').read_text())['outcome'], 'unlabelled')


if __name__ == '__main__':
    unittest.main()
