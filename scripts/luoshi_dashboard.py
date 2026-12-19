#!/usr/bin/env python3
"""Serve read-only SAC and v5 collection dashboards on localhost; no device access."""
import argparse
import csv
import io
import json
import hashlib
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'serl_robot_infra'))
from luoshi_env.dashboard import Dashboard


def framewise_catalog(root):
    """Only explicit evaluation locations; don't recurse through checkpoint trees."""
    experiments = Path(root)/'experiments'
    paths = set()
    for pattern in ('*/framewise.npz', '*/framewise/step_*/framewise.npz',
                    '*/training/framewise/step_*/framewise.npz'):
        paths.update(experiments.glob(pattern))
    return {hashlib.sha256(str(p.parent.relative_to(experiments)).encode()).hexdigest()[:20]:p.parent
            for p in sorted(paths) if (p.parent/'report.json').is_file()}


def make_server(dashboard, port):
    html = (ROOT/'scripts/luoshi_dashboard.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            try:
                if route in ('/', '/training', '/data', '/my-metrics'):
                    body, mime = html, 'text/html; charset=utf-8'
                elif route == '/api/my-metrics':
                    reports = []
                    for ident, parent in framewise_catalog(dashboard.root).items():
                        report_path = parent/'report.json'
                        if not report_path.exists():
                            continue
                        report = json.loads(report_path.read_text())
                        if (parent/'actor_mse.png').is_file():
                            reports.append(dict(id=ident, name=str(parent.relative_to(dashboard.root/'experiments')), **report))
                    body = json.dumps(dict(reports=reports, as_of=datetime.now().astimezone().isoformat(),
                                           refresh_seconds=15, scan_seconds=0), ensure_ascii=False).encode()
                    mime = 'application/json; charset=utf-8'
                elif route.startswith('/my-metrics-assets/'):
                    parts = route.split('/')
                    allowed = {'online_gap.png','target_gap.png','actor_mse.png','actor_nll.png','frames.csv','report.json'}
                    if len(parts)!=4 or parts[2] in ('','.','..') or parts[3] not in allowed:
                        self.send_error(404); return
                    parent = framewise_catalog(dashboard.root).get(parts[2])
                    if parent is None:
                        self.send_error(404); return
                    file = parent/parts[3]
                    if not file.is_file():
                        self.send_error(404); return
                    body = file.read_bytes()
                    mime = ('image/png' if file.suffix=='.png' else
                            'text/csv; charset=utf-8' if file.suffix=='.csv' else 'application/json')
                elif route == '/health':
                    body, mime = json.dumps(dict(service='luoshi-dashboard-v1', read_only=True,
                        root=str(dashboard.root), experiment=str(dashboard.experiment))).encode(), 'application/json'
                elif route in ('/api/training', '/api/data'):
                    result = dashboard.snapshot(route.rsplit('/', 1)[1])
                    body, mime = json.dumps(result, ensure_ascii=False, allow_nan=False).encode(), 'application/json; charset=utf-8'
                elif route == '/data.csv':
                    rows = dashboard.snapshot('data')['rows']
                    stream = io.StringIO()
                    fields = ['id','mode','status','outcome','committed','complete','steps','annotation',
                              'positive_label_steps','negative_label_steps','learner','learner_error',
                              'policy_kind','policy_step','policy_started','autonomous_success','path']
                    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
                    writer.writeheader()
                    writer.writerows(rows)
                    body, mime = ('\ufeff'+stream.getvalue()).encode(), 'text/csv; charset=utf-8'
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', mime)
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
                if route.endswith('.csv'):
                    self.send_header('Content-Disposition', 'attachment; filename="v5-data.csv"')
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                self.log_error('%s: %s', type(exc).__name__, exc)
                self.send_error(500, 'Snapshot unavailable; check dashboard log')

        def log_message(self, fmt, *args):
            if len(args)>1 and str(args[1])=='200':
                return
            super().log_message(fmt, *args)

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'runs/luoshi_hil/insertion-v5')
    parser.add_argument('--experiment', type=Path)
    parser.add_argument('--port', type=int, default=39207)
    args = parser.parse_args()
    experiment = args.experiment or args.root/'experiments/sac-currentframe-20261119'
    if not args.root.is_dir() or not (experiment/'training').is_dir():
        parser.error('Data root and experiment/training must exist')
    server = make_server(Dashboard(args.root, experiment), args.port)
    print(f'SAC: http://127.0.0.1:{server.server_port}/training\n数据: http://127.0.0.1:{server.server_port}/data', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
