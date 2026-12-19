import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest


scripts = Path(__file__).parents[1] / 'scripts'
sys.path.insert(0, str(scripts))
import archive_luoshi_runs as archive
import backup_luoshi_runs as backup


class BackupTests(unittest.TestCase):
    def test_restore_leaves_two_real_identical_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, dest = root / 'ssd/run', root / 'hdd/run'
            source.mkdir(parents=True)
            (source / 'data').write_bytes(b'original frames')
            old, new = root / 'old-audit', root / 'new-audit'
            old.mkdir()
            new.mkdir()
            archive.archive_run(source, dest, old)
            self.assertTrue(source.is_symlink())
            result = backup.restore_link(source, dest, new, old)
            self.assertTrue(result['both_copies_retained'])
            self.assertFalse(source.is_symlink())
            self.assertFalse(dest.is_symlink())
            self.assertEqual((source / 'data').read_bytes(), b'original frames')
            self.assertEqual((dest / 'data').read_bytes(), b'original frames')

    def test_copy_only_never_releases_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, dest = root / 'source', root / 'dest'
            source.mkdir()
            (source / 'data').write_bytes(b'original frames')
            before = (source / 'data').stat().st_ino
            backup.copy_tree_verified(source, dest, root / 'manifest')
            self.assertEqual((source / 'data').stat().st_ino, before)
            self.assertFalse(source.is_symlink())
            self.assertEqual((source / 'data').read_bytes(), (dest / 'data').read_bytes())


if __name__ == '__main__':
    unittest.main()
