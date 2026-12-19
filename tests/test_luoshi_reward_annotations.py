"""Mixed-source catalog, preservation and optimistic annotation edits."""
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import socket
import shutil
import tempfile
import time
import unittest
from urllib.request import Request, urlopen

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'serl_robot_infra'))
from luoshi_env.reward_annotations import AnnotationStore, build_catalog


class AnnotationTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'Node is needed to exercise page JavaScript')
    def test_all_negative_page_handlers(self):
        result = subprocess.run(['node', 'tests/annotation_all_negative_ui.cjs'],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.buffers = self.root / 'replay'
        (self.buffers / 'commits').mkdir(parents=True)
        self.store = AnnotationStore(self.root / 'annotations')

    def tearDown(self):
        self.temp.cleanup()

    def episode(self, eid, mode='demo', outcome='success', status='passed'):
        run = self.root / eid
        episode = run / 'episode'
        episode.mkdir(parents=True)
        session = episode / 'session.json'
        session.write_text(json.dumps(dict(episode_id=eid, mode=mode, contract={
            'data_version': 'insertion-v5-test', 'images': {'wrist_left': {'preprocess': {
                'raw_size': [640, 480], 'crop_xyxy': [240, 70, 432, 262]}}}})))
        (run / 'report.json').write_text(json.dumps(dict(status=status)))
        for i in (0, 4):
            (episode / f'step-{i:06d}.npz').write_bytes(b'fixture')
        marker = self.buffers / 'commits' / (eid + '.json')
        marker.write_text(json.dumps(dict(schema='luoshi-hil-v2', episode_id=eid, backend='live',
            mode=mode, final=dict(steps=5, outcome=outcome), episode_path=str(episode),
            session_sha256=hashlib.sha256(session.read_bytes()).hexdigest(), raw_steps_sha256={})))
        return marker

    def test_sources_and_terminal_filters(self):
        self.episode('demo')
        self.episode('online', 'online', 'failure')
        self.episode('aborted', outcome='aborted')
        self.episode('bad-recording', status='failed')
        entries, excluded = build_catalog(self.buffers)
        self.assertEqual(set(entries), {'demo', 'online'})
        self.assertEqual(entries['online']['mode'], 'online')
        self.assertEqual(len(excluded), 2)

    def test_old_annotations_preserved_and_stale_edits_rejected(self):
        self.episode('online', 'online')
        entries, _ = build_catalog(self.buffers)
        entry = entries['online']
        old = dict(schema='luoshi-visual-stage-labels-v1', episode_id='online',
                   commit_sha256=entry['commit_sha256'], ranges=[dict(start=1, end=3, label='inserted')])
        path = self.store.output / 'online.json'
        path.write_text(json.dumps(old))
        original = path.read_bytes()
        annotation, revision, error = self.store.read(entry)
        self.assertEqual(annotation, old)
        self.assertEqual(path.read_bytes(), original)
        self.assertIsNone(error)
        updated = [dict(start=1, end=4, label='inserted')]
        saved, new_revision, error = self.store.save(entry, updated, revision=revision, complete=True)
        self.assertEqual(saved['source_mode'], 'online')
        self.assertEqual((self.store.output/'history/online'/(revision+'.json')).read_bytes(), original)
        with self.assertRaises(ValueError):
            self.store.save(entry, old['ranges'], revision=revision, complete=True)
        self.assertEqual(self.store.read(entry)[1], new_revision)

    def test_explicit_all_negative_and_complete_confirmation(self):
        self.episode('failure', outcome='failure')
        entry = build_catalog(self.buffers)[0]['failure']
        with self.assertRaises(ValueError):
            self.store.save(entry, [], revision=None, complete=True)
        with self.assertRaises(ValueError):
            self.store.save(entry, [], revision=None, no_insertions=True)
        saved, revision, error = self.store.save(entry, [], revision=None, complete=True, no_insertions=True)
        self.assertTrue(saved['no_insertions'])
        self.assertTrue(saved['inserted_intervals_complete'])
        with self.assertRaises(ValueError):
            self.store.save(entry, [dict(start=0, end=1, label='inserted')], revision=revision,
                            complete=True, no_insertions=True)

    def test_audit_binding_and_previous_validation_role(self):
        marker = self.episode('online', 'online')
        audit = self.root/'audit.json'
        audit.write_text(json.dumps(dict(results=[dict(episode_id='online', eligible=True,
            commit_sha256=hashlib.sha256(marker.read_bytes()).hexdigest())])))
        split = self.root/'split.json'
        split.write_text(json.dumps(dict(groups={'validation': ['online']})))
        entry = build_catalog(self.buffers, audit, split)[0]['online']
        self.assertEqual(entry['verification'], 'full_audit')
        self.assertEqual(entry['previous_split'], 'validation')
        marker.write_text(marker.read_text()+' ')
        self.assertFalse(build_catalog(self.buffers, audit, split)[0])

    def test_training_prepare_keeps_confirmed_all_negative_episode(self):
        for i in range(12):
            self.episode(f'fixture-{i:02d}')
        entries, _ = build_catalog(self.buffers)
        for i, entry in enumerate(entries.values()):
            self.store.save(entry, [] if i == 0 else [dict(start=1, end=3, label='inserted')],
                            revision=None, complete=True, no_insertions=(i == 0))
        output = self.root/'prepared'
        result = subprocess.run([sys.executable, '-B', 'scripts/luoshi_train_visual_reward.py',
            '--annotations', str(self.store.output), '--buffers', str(self.buffers),
            '--output', str(output), '--prepare-only', '--negative-source', 'complement-confirmed',
            '--validation-episodes', '2', '--test-episodes', '0', '--image-keys', 'wrist_left'],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        dataset = json.loads((output/'dataset.json').read_text())
        self.assertEqual(dataset['image_keys'], ['wrist_left'])
        self.assertEqual(dataset['effective_ranges']['fixture-00'],
                         [dict(start=0, end=5, label='not_inserted')])
        self.assertEqual(sum(v['total_frames'] for v in dataset['counts'].values()), 60)
        self.assertEqual(sum(v['positive_frames'] for v in dataset['counts'].values()), 22)
        # The complement must be clipped AFTER labels are expanded, without editing labels.
        from luoshi_env.training_ranges import SCHEMA, FILENAME
        from luoshi_env.episodes import file_hash
        view = dict(schema=SCHEMA, episodes={'fixture-00': dict(start_step=2,
                    stop_exclusive=5, commit_sha256=file_hash(self.buffers/'commits/fixture-00.json'))})
        (self.buffers/FILENAME).write_text(json.dumps(view))
        annotation_before = {p.name: p.read_bytes() for p in self.store.output.glob('*.json')}
        trimmed_output = self.root/'prepared-trimmed'
        result = subprocess.run([sys.executable, '-B', 'scripts/luoshi_train_visual_reward.py',
            '--annotations', str(self.store.output), '--buffers', str(self.buffers),
            '--output', str(trimmed_output), '--prepare-only', '--negative-source', 'complement-confirmed',
            '--validation-episodes', '2', '--test-episodes', '0', '--image-keys', 'wrist_left'],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        trimmed = json.loads((trimmed_output/'dataset.json').read_text())
        self.assertEqual(trimmed['training_ranges'], view)
        self.assertEqual(trimmed['effective_ranges']['fixture-00'],
                         [dict(start=2, end=5, label='not_inserted')])
        self.assertEqual(sum(v['total_frames'] for v in trimmed['counts'].values()), 58)
        self.assertEqual(sum(v['positive_frames'] for v in trimmed['counts'].values()), 22)
        self.assertEqual(annotation_before, {p.name: p.read_bytes() for p in self.store.output.glob('*.json')})

    def test_v5_single_wrist_http_preview_save_and_reload(self):
        marker = self.episode('demo-v5')
        m = json.loads(marker.read_text())
        episode = Path(m['episode_path'])
        session = json.loads((episode/'session.json').read_text())
        session['contract'] = dict(images={'wrist_left': {}}, data_version='insertion-v5-test')
        (episode/'session.json').write_text(json.dumps(session))
        m['session_sha256'] = hashlib.sha256((episode/'session.json').read_bytes()).hexdigest()
        for i in range(5):
            path = episode/f'step-{i:06d}.npz'
            np.savez(path, obs_wrist_left=np.full((1, 128, 128, 3), i*30, np.uint8))
            m['raw_steps_sha256'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        marker.write_text(json.dumps(m))
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        process = subprocess.Popen([sys.executable, '-B', 'scripts/luoshi_reward_annotate.py',
            '--buffers', str(self.buffers), '--output', str(self.store.output),
            '--port', str(port), '--dataset-name', 'insertion-v5'],
            cwd=Path(__file__).resolve().parents[1], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        base = f'http://127.0.0.1:{port}'
        def get(path):
            with urlopen(base+path, timeout=3) as response:
                return response.read()
        try:
            for _ in range(100):
                try:
                    summary = json.loads(get('/catalog-summary'))
                    break
                except OSError:
                    if process.poll() is not None:
                        self.fail(process.stderr.read().decode())
                    time.sleep(.05)
            else:
                self.fail('Annotation server startup timeout')
            self.assertEqual(summary['dataset_name'], 'insertion-v5')
            # Browser preconnect/half-written HTTP requests must not block other tabs.
            with socket.create_connection(('127.0.0.1', port), timeout=2) as idle:
                idle.sendall(b'GET / HTTP/1.1\r\n')
                self.assertEqual(json.loads(get('/catalog-summary'))['dataset_name'], 'insertion-v5')
            entry = json.loads(get('/episodes'))[0]
            self.assertEqual(entry['image_keys'], ['wrist_left'])
            self.assertEqual(entry['data_version'], 'insertion-v5-test')
            import cv2
            image = cv2.imdecode(np.frombuffer(get('/frame?episode=demo-v5&step=4'), np.uint8), 1)
            self.assertEqual(image.shape, (384, 384, 3))
            payload = dict(episode_id='demo-v5', ranges=[dict(start=3, end=5, label='inserted')],
                           revision=None, complete=True, no_insertions=False)
            with urlopen(Request(base+'/annotations', data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'}), timeout=3) as response:
                saved = json.load(response)
            self.assertTrue(saved['saved'])
            refreshed = json.loads(get('/episodes'))[0]
            self.assertTrue(refreshed['annotated'])
            self.assertEqual(refreshed['revision'], saved['revision'])
            self.assertEqual(json.loads((self.store.output/'demo-v5.json').read_text())['ranges'], payload['ranges'])
            original = (self.store.output/'demo-v5.json').read_bytes()
            # Exercise a saved positive annotation revised to an explicit all-negative one.
            payload.update(ranges=[], no_insertions=True, revision=saved['revision'])
            with urlopen(Request(base+'/annotations', data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'}), timeout=3) as response:
                revised = json.load(response)
            self.assertTrue(revised['saved'])
            refreshed = json.loads(get('/episodes'))[0]
            self.assertTrue(refreshed['annotated'])
            self.assertTrue(refreshed['annotation']['no_insertions'])
            self.assertEqual(refreshed['annotation']['ranges'], [])
            self.assertEqual((self.store.output/'history/demo-v5'/(saved['revision']+'.json')).read_bytes(), original)
        finally:
            process.terminate()
            process.wait(timeout=5)
            process.stderr.close()


if __name__ == '__main__':
    unittest.main()
