"""Read-only dashboard semantics with synthetic metadata; no hardware/GPU."""
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

from luoshi_env.dashboard import Dashboard, MetricTail, series

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class DashboardTests(unittest.TestCase):
    def test_tail_handles_partial_and_replaced_log(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'metrics.jsonl'
            p.write_bytes(b'{"step":1}\n{"step":')
            tail = MetricTail()
            self.assertEqual([r['step'] for r in tail.read(p)], [1])
            with p.open('ab') as f:
                f.write(b'2}\ninvalid\n')
            self.assertEqual([r['step'] for r in tail.read(p)], [1,2])
            self.assertEqual(tail.bad_lines, 1)
            self.assertEqual(len(tail.read(p)), 2)
            replacement = p.with_suffix('.new')
            replacement.write_text('{"step":3}\n')
            replacement.replace(p)
            self.assertEqual([r['step'] for r in tail.read(p)], [3])

    def test_reduction_keeps_spike_endpoints_and_fraction_scale(self):
        rows = [dict(step=i, value=(900 if i==513 else i % 10)) for i in range(3000)]
        points = series(rows, 'value', limit=100)
        self.assertLessEqual(len(points), 100)
        self.assertIn([513,900], points)
        self.assertEqual(points[0][0], 0)
        self.assertEqual(points[-1][0],2999)
        self.assertEqual(series([dict(step=1,value=.12)],'value',scale=100), [[1,12.]])

    def fixture(self, root):
        experiment = root/'experiments/sac'
        (experiment/'training').mkdir(parents=True)
        dashboard = Dashboard(root, experiment, refresh=0, data_refresh=0)
        for eid,mode,outcome in [('demo-20261119-1','demo','success'),('online-20261119-2','online','unlabelled')]:
            run=root/eid
            write(run/'session.json',dict(episode_id=eid,backend='live',mode=mode,contract={'policy_hz':20}))
            write(run/'report.json',dict(status='passed',outcome=outcome,steps=10,backend='live',mode=mode))
            write(root/'replay/commits'/(eid+'.json'),dict(episode_path=str(run/'episode'),final={'outcome':outcome,'steps':10},buffers={'buffer':{'count':10},'demo_buffer':{'count':10 if mode=='demo' else 0},'intervention_buffer':{'count':2 if mode=='online' else 0}}))
        eid='demo-20261119-1'
        marker=root/'replay/commits'/(eid+'.json')
        write(root/'experiments/visual-reward-labels'/(eid+'.json'),dict(episode_id=eid,commit_sha256=dashboard.cache.digest(marker),inserted_intervals_complete=True,no_insertions=False,ranges=[dict(start=8,end=10,label='inserted')]))
        return dashboard

    def test_labels_results_overlap_and_no_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);d=self.fixture(root)
            before={str(p):p.read_bytes() for p in root.rglob('*.json')}
            a=d.snapshot('data')
            self.assertEqual(a['commits'],2)
            self.assertEqual(a['groups']['demo']['complete'],1)
            self.assertEqual(a['groups']['online']['complete'],0)
            self.assertEqual(a['groups']['demo']['annotations'],{'positive':1})
            self.assertEqual(a['buffer_totals']['buffer']['steps'],20)
            self.assertEqual(a['label_files'],1)
            self.assertEqual(before,{str(p):p.read_bytes() for p in root.rglob('*.json')})
            # Commit review invalidates the pinned annotation and is visible as such.
            marker=root/'replay/commits/demo-20261119-1.json'
            m=json.loads(marker.read_text());m['final']['outcome']='failure';write(marker,m)
            b=d.snapshot('data')
            self.assertEqual(b['groups']['demo']['annotations'],{'stale':1})
            self.assertEqual(b['groups']['demo']['committed_outcomes'],{'failure':1})

    def test_source_change_missing_final_and_invalid_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);d=self.fixture(root)
            write(d.training/'incoming/one-result.json',dict(episode_id='online-20261119-2',status='rejected',commit_sha256='old',error='not complete'))
            (root/'online-20261119-pending').mkdir()
            (root/'replay/commits/broken.json').write_text('{')
            a=d.snapshot('data')
            self.assertEqual(len(a['unfinished_paths']),1)
            self.assertTrue(a['read_errors'])
            r=next(r for r in a['rows'] if r['mode']=='online')
            self.assertEqual(r['learner'],'source_changed')

    def test_http_routes_read_only(self):
        spec=importlib.util.spec_from_file_location('dashboard_server',ROOT/'scripts/luoshi_dashboard.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            d=self.fixture(Path(directory));server=module.make_server(d,0)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            base=f'http://127.0.0.1:{server.server_port}'
            try:
                for path in ('/training','/data','/my-metrics','/api/my-metrics','/api/training','/api/data','/data.csv','/health'):
                    with urlopen(base+path,timeout=5) as response:
                        self.assertEqual(response.status,200)
                        self.assertTrue(response.read())
                with self.assertRaises(HTTPError):urlopen(base+'/../../etc/passwd')
                with self.assertRaises(HTTPError):urlopen(base+'/api/data',data=b'{}')
                artifact=d.root/'experiments/example/training/framewise/step_00000001'
                artifact.mkdir(parents=True)
                (artifact/'framewise.npz').write_bytes(b'test')
                (artifact/'actor_mse.png').write_bytes(b'png fixture')
                write(artifact/'report.json',dict(frames=3,metrics={'actor_mse':{'mean':.1}}))
                with urlopen(base+'/api/my-metrics') as response:
                    report=json.load(response)['reports'][0]
                self.assertIn('example/training/framewise',report['name'])
                with urlopen(base+'/my-metrics-assets/'+report['id']+'/actor_mse.png') as response:
                    self.assertEqual(response.read(),b'png fixture')
                with self.assertRaises(HTTPError):urlopen(base+'/my-metrics-assets/../report.json')
                with self.assertRaises(HTTPError):urlopen(base+'/my-metrics-assets/'+report['id']+'/state.msgpack')
            finally:
                server.shutdown();server.server_close();thread.join()


if __name__ == '__main__':
    unittest.main()
