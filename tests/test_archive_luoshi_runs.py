import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    'archive_runs', Path(__file__).parents[1] / 'scripts/archive_luoshi_runs.py')
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


class ArchiveTests(unittest.TestCase):
    def test_matching_copies_changed_since_backup_cannot_be_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, destination, audit = root / 'source', root / 'dest', root / 'audit'
            for p in (source, destination, audit):
                p.mkdir()
            original = root / 'original'
            original.write_bytes(b'original')
            expected = {'frame.npz': dict(bytes=8, sha256=archive.sha256(original))}
            (source / 'frame.npz').write_bytes(b'changed!')
            (destination / 'frame.npz').write_bytes(b'changed!')
            with self.assertRaises(ValueError):
                archive.archive_run(source, destination, audit, expected)
            self.assertFalse(source.is_symlink())
            self.assertEqual((source / 'frame.npz').read_bytes(), b'changed!')

    def test_verified_copy_keeps_original_paths_and_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, destination, audit = root / 'source', root / 'disk/run', root / 'audit'
            (source / 'scene').mkdir(parents=True)
            (source / 'empty').mkdir()
            audit.mkdir()
            payload = bytes(range(256)) * 8192
            (source / 'scene/frame.npz').write_bytes(payload)
            result = archive.archive_run(source, destination, audit)
            self.assertEqual(result['status'], 'passed')
            self.assertTrue(source.is_symlink())
            self.assertEqual((source / 'scene/frame.npz').read_bytes(), payload)
            self.assertTrue((destination / 'empty').is_dir())
            self.assertIn(source.resolve(), (source / 'scene/frame.npz').resolve().parents)
            self.assertFalse((root / '.source.archive-original').exists())
            rows = [json.loads(line) for line in (audit / 'source.sha256.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['sha256'], archive.sha256(destination / rows[0]['path']))

    def test_conflicting_destination_never_releases_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, destination, audit = root / 'source', root / 'dest', root / 'audit'
            for p in (source, destination, audit):
                p.mkdir()
            (source / 'frame.npz').write_bytes(b'original')
            (destination / 'frame.npz').write_bytes(b'damaged!')
            with self.assertRaises(ValueError):
                archive.archive_run(source, destination, audit)
            self.assertFalse(source.is_symlink())
            self.assertEqual((source / 'frame.npz').read_bytes(), b'original')

    def test_source_change_prevents_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, destination, audit = root / 'source', root / 'dest', root / 'audit'
            source.mkdir()
            audit.mkdir()
            (source / 'frame.npz').write_bytes(b'original')
            copy = archive.copy_verified

            def changed(src, dst):
                value = copy(src, dst)
                src.write_bytes(b'new data during migration')
                return value

            with patch.object(archive, 'copy_verified', changed), self.assertRaises(ValueError):
                archive.archive_run(source, destination, audit)
            self.assertFalse(source.is_symlink())
            self.assertTrue((source / 'frame.npz').exists())


if __name__ == '__main__':
    unittest.main()
