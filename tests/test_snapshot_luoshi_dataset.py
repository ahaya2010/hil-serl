import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import snapshot_luoshi_dataset as snapshot


class SnapshotTests(unittest.TestCase):
    def test_verified_release_and_internal_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, dst, audit = root/'source', root/'archive', root/'audit'
            (src/'demo-a/episode').mkdir(parents=True)
            (audit/'receipts').mkdir(parents=True)
            (src/'demo-a/episode/frame').write_bytes(b'image data')
            (src/'replay').mkdir()
            (src/'replay/view').symlink_to(src/'demo-a/episode/frame')
            evidence = {rel: snapshot.copy_entry(src,dst,rel,info)
                        for rel,info in sorted(snapshot.inventory(src).items())}
            self.assertEqual((dst/'replay/view').read_bytes(), b'image data')
            receipt=snapshot.release_run(src,dst,'demo-a',evidence,audit)
            self.assertEqual(receipt['status'],'passed')
            self.assertTrue((src/'demo-a').is_symlink())
            self.assertEqual((src/'replay/view').read_bytes(),b'image data')
            self.assertEqual((dst/'replay/view').resolve(),dst/'demo-a/episode/frame')

    def test_source_mutation_prevents_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'source';dst=root/'archive';audit=root/'audit'
            (src/'demo-a').mkdir(parents=True);(audit/'receipts').mkdir(parents=True)
            (src/'demo-a/file').write_bytes(b'original')
            evidence={r:snapshot.copy_entry(src,dst,r,i) for r,i in snapshot.inventory(src).items()}
            (src/'demo-a/file').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Run changed'):
                snapshot.release_run(src,dst,'demo-a',evidence,audit)
            self.assertFalse((src/'demo-a').is_symlink())
            self.assertEqual((src/'demo-a/file').read_bytes(),b'changed')

    def test_external_link_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'source';src.mkdir()
            (root/'other').write_text('external')
            (src/'link').symlink_to(root/'other')
            with self.assertRaises(ValueError):snapshot.inventory(src)


if __name__=='__main__':unittest.main()
