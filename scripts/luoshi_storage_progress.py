#!/usr/bin/env python3
"""Read-only localhost progress display for an existing archive job."""
import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
from urllib.parse import urlsplit


def status(audit):
    plan = json.loads((audit / 'plan.json').read_text())
    progress = json.loads((audit / 'progress.json').read_text())
    completed = progress['completed']
    total = progress['total']
    current = plan['runs'][completed] if completed < total else None
    partial_bytes = partial_files = 0
    phase = '校验当前回合'
    if current:
        manifest = audit / (current + '.sha256.jsonl')
        if manifest.exists():
            with manifest.open() as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    partial_bytes += row['bytes']
                    partial_files += 1
        receipt = audit / (current + '.json')
        if receipt.exists():
            item = json.loads(receipt.read_text())
            phase = {'verified_before_switch': '校验完成，正在切换路径',
                     'linked_original_retained': '正在释放已核验的SSD副本',
                     'passed': '回合完成，更新总进度'}.get(item['status'], phase)
    acceptance = audit / 'acceptance.json'
    done = False
    if progress['status'] == 'passed':
        phase = '释放完成，正在最终验收'
        if acceptance.exists() and json.loads(acceptance.read_text()).get('status') == 'passed':
            done = True
            phase = '全部完成，最终验收通过'
    elif progress['status'] not in ('running', 'passed'):
        phase = '任务已停止，请查看错误'
    verified = min(plan['bytes'], progress['verified_bytes'] + partial_bytes)
    return dict(completed=completed, total=total, current=current,
                phase=phase, done=done, job_status=progress['status'],
                error=progress.get('error'), partial_files=partial_files,
                partial_gib=partial_bytes / 2**30,
                verified_gib=verified / 2**30, total_gib=plan['bytes'] / 2**30,
                percent=100 * verified / plan['bytes'] if plan['bytes'] else 100,
                released_gib=progress['released_allocated_bytes'] / 2**30,
                ssd_free_gib=shutil.disk_usage(plan['source']).free / 2**30,
                archive_free_gib=shutil.disk_usage(plan['destination']).free / 2**30,
                last_run=progress.get('last_run'),
                updated_at=datetime.now().astimezone().isoformat(timespec='seconds'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    args.audit = args.audit.resolve()
    if args.once:
        print(json.dumps(status(args.audit), ensure_ascii=False, indent=2))
        return
    page = Path(__file__).with_name('luoshi_storage_progress.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/':
                payload, content_type = page, 'text/html; charset=utf-8'
            elif path == '/status':
                try:
                    payload = json.dumps(status(args.audit), ensure_ascii=False).encode()
                except Exception as exc:
                    self.send_error(503, str(exc))
                    return
                content_type = 'application/json; charset=utf-8'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'http://127.0.0.1:{server.server_port}/', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
