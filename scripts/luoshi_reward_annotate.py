#!/usr/bin/env python3
"""Local demo/online visual annotation page. Never connects to hardware."""
import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import RLock
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))
from luoshi_env.episodes import file_hash
from luoshi_env.reward_annotations import AnnotationStore, build_catalog
from luoshi_env.training_ranges import load_ranges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--buffers', type=Path, required=True)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--previous-split', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=39204)
    parser.add_argument('--dataset-name', help='Display the dataset version above the annotation controls')
    args = parser.parse_args()
    state_lock = RLock()
    store = AnnotationStore(args.output)
    catalog, excluded = build_catalog(args.buffers, args.audit, args.previous_split)

    def refresh():
        nonlocal catalog, excluded
        with state_lock:
            catalog, excluded = build_catalog(args.buffers, args.audit, args.previous_split)
            return dict(catalog)

    def get_entry(eid):
        with state_lock:
            return catalog[eid]

    @lru_cache(maxsize=64)
    def frame(run, index, expected_hash, image_keys):
        import cv2
        import numpy as np
        path = Path(run) / 'episode' / f'step-{index:06d}.npz'
        if file_hash(path) != expected_hash:
            raise ValueError('Frame differs from committed data')
        with np.load(path, allow_pickle=False) as data:
            images = []
            for key in image_keys:
                picture = cv2.resize(cv2.cvtColor(data['obs_' + key][0], cv2.COLOR_RGB2BGR), (384, 384))
                cv2.putText(picture, key, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 0), 2)
                images.append(picture)
            return cv2.imencode('.png', np.concatenate(images, axis=1))[1].tobytes()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(15)

        def log_message(self, *args):
            pass

        def reply(self, data, kind='application/json', status=200):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode()
            try:
                self.send_response(status)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                # Navigation/closing a tab cancels requests; never send a second reply.
                self.close_connection = True

        def do_GET(self):
            try:
                url = urlparse(self.path)
                query = parse_qs(url.query)
                if url.path == '/':
                    return self.reply(Path(__file__).with_suffix('.html').read_bytes(), 'text/html; charset=utf-8')
                if url.path == '/episodes':
                    snapshot = refresh()
                    starts = load_ranges(args.buffers).get('episodes', {})
                    data = []
                    for eid, entry in snapshot.items():
                        with state_lock:
                            annotation, revision, error = store.read(entry)
                        done = bool(annotation and (annotation['ranges'] or annotation.get('no_insertions')))
                        data.append(dict(id=eid, name=Path(entry['run']).name, steps=entry['steps'],
                                         training_start_step=starts.get(eid, {}).get('start_step', 0),
                                         outcome=entry['outcome'], mode=entry['mode'],
                                         verification=entry['verification'], previous_split=entry['previous_split'],
                                         image_keys=entry['image_keys'], data_version=entry.get('data_version'),
                                         annotation=annotation, revision=revision, annotation_error=error,
                                         annotated=done))
                    return self.reply(data)
                if url.path == '/catalog-summary':
                    return self.reply(dict(total=len(catalog), excluded=excluded, output=str(args.output.resolve()),
                        buffers=str(args.buffers.resolve()),
                        dataset_name=args.dataset_name or args.buffers.resolve().parent.name))
                if url.path == '/frame':
                    entry = get_entry(query['episode'][0])
                    index = int(query['step'][0])
                    if not 0 <= index < entry['steps']:
                        raise ValueError('Frame out of bounds')
                    return self.reply(frame(entry['run'], index, entry['raw_steps_sha256'][f'step-{index:06d}.npz'],
                                            tuple(entry['image_keys'])), 'image/png')
                self.reply({'error': 'not found'}, status=404)
            except Exception as exc:
                self.reply({'error': str(exc)}, status=400)

        def do_POST(self):
            try:
                if self.path != '/annotations':
                    raise ValueError('Unknown endpoint')
                origin = self.headers.get('Origin')
                if origin and origin != f'http://127.0.0.1:{args.port}':
                    raise ValueError('Origin mismatch')
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size < 100000:
                    raise ValueError('Invalid request size')
                data = json.loads(self.rfile.read(size))
                entry = get_entry(data['episode_id'])
                if file_hash(entry['marker']) != entry['commit_sha256']:
                    raise ValueError('Replay commit changed; refresh the episode list')
                with state_lock:
                    annotation, revision, error = store.save(entry, data['ranges'], revision=data.get('revision'),
                        complete=data.get('complete') is True, no_insertions=data.get('no_insertions') is True)
                self.reply(dict(saved=True, annotation=annotation, revision=revision))
            except Exception as exc:
                self.reply({'error': str(exc)}, status=400)

    print(f'http://127.0.0.1:{args.port}/ ({len(catalog)} demo/online episodes)', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
