import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from luoshi_env.pool_import import import_pool


class PoolImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / 'source'
        self.target = Path(self.temp.name) / 'target'
        (self.source / 'commits').mkdir(parents=True)
        self.target.mkdir()
        self.marker = self.source / 'commits' / 'episode.json'
        self.manifest = dict(episode_id='episode', schema='luoshi-hil-v2',
                             contract_sha256='contract', buffers={})
        for folder in ('buffer', 'demo_buffer', 'intervention_buffer'):
            p = self.source / folder / 'episode.pkl'
            p.parent.mkdir()
            p.write_bytes(b'fixture ' + folder.encode())
            self.manifest['buffers'][folder] = dict(file=f'{folder}/episode.pkl',
                sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        self.marker.write_text(json.dumps(self.manifest))

    def test_plan_import_idempotence_and_exact_bytes(self):
        report = import_pool(self.source, self.target)
        self.assertEqual(report['planned'], ['episode'])
        self.assertFalse((self.target / 'commits').exists())
        report = import_pool(self.source, self.target, execute=True)
        self.assertEqual(report['imported'], ['episode'])
        self.assertEqual(self.marker.read_bytes(), (self.target / 'commits/episode.json').read_bytes())
        for folder in self.manifest['buffers']:
            self.assertEqual((self.source / folder / 'episode.pkl').stat().st_ino,
                             (self.target / folder / 'episode.pkl').stat().st_ino)
        self.assertEqual(import_pool(self.source, self.target, execute=True)['unchanged'], ['episode'])

    def test_reject_corruption_before_publish(self):
        (self.source / 'buffer/episode.pkl').write_bytes(b'bad')
        with self.assertRaises(ValueError):
            import_pool(self.source, self.target, execute=True)
        self.assertFalse((self.target / 'commits').exists())

    def test_reject_conflicting_commit_and_readonly_target(self):
        import_pool(self.source, self.target, execute=True)
        (self.target / 'commits/episode.json').write_text('{}')
        with self.assertRaises(ValueError):
            import_pool(self.source, self.target, execute=True)
        (self.target / 'view.json').write_text('{}')
        with self.assertRaises(ValueError):
            import_pool(self.source, self.target)


if __name__ == '__main__':
    unittest.main()
