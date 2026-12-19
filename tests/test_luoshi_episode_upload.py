"""Upload selection, real verifier, failure isolation and reset ordering, no hardware."""
import argparse
from contextlib import redirect_stderr
import io
import json
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from luoshi_env import episode_upload as upload
from luoshi_env.rollout_reset import record_with_reset


class EpisodeUploadTests(unittest.TestCase):
    def make_run(self, root, name='online-20261124-120000-123456'):
        run = root / name
        run.mkdir()
        (run / 'report.json').write_text(json.dumps(dict(status='passed', outcome='success',
            export_committed=True, purpose='task')))
        (run / 'frame.bin').write_bytes(b'camera-data\x00\xff')
        return run

    def test_persistent_upload_waits_for_last_disk_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.make_run(Path(tmp))
            report = json.loads((run/'report.json').read_text())
            (run/'report.json').write_text(json.dumps(dict(report, persistent_capture=True)))
            self.assertFalse(upload.eligible(run))
            (run/'persistence.json').write_text('{"status":"passed"}')
            self.assertTrue(upload.eligible(run))
            (run/'post-trial-reset.json').write_text('{"status":"resetting"}')
            self.assertFalse(upload.eligible(run))
            (run/'post-trial-reset.json').write_text('{"status":"completed"}')
            self.assertTrue(upload.eligible(run))

    def test_opt_in_and_destination_validation(self):
        parser = argparse.ArgumentParser()
        upload.add_upload_arguments(parser)
        self.assertFalse(parser.parse_args([]).upload_success)
        self.assertFalse(parser.parse_args(['--upload-success', '--no-upload-success']).upload_success)
        for host, root in [('user@host;touch', '/data'), ('-flag', '/data'),
                           ('user@host', 'relative'), ('user@host', '/data/../other')]:
            with self.assertRaises(ValueError):
                upload.validate_destination(host, root)
        with patch.object(upload, 'enqueue') as enqueue:
            upload.maybe_enqueue(SimpleNamespace())
            enqueue.assert_not_called()

    def test_upload_routes_choose_separate_destinations_and_enable_upload(self):
        environment = dict(LUOSHI_UPLOAD_SSH_HOST='user@lan-host',
                           LUOSHI_UPLOAD_ETHERNET_HOST='user@cable-host',
                           LUOSHI_UPLOAD_HOST='user@legacy-host', LUOSHI_UPLOAD_ROOT='/data')
        with patch.dict(upload.os.environ, environment, clear=True):
            parser = argparse.ArgumentParser()
            upload.add_upload_arguments(parser)
            cases = [([], False, None), (['--upload-ssh'], True, 'user@lan-host'),
                     (['--upload-ethernet'], True, 'user@cable-host'),
                     (['--upload-success'], True, 'user@legacy-host'),
                     (['--upload-ssh', '--upload-host', 'user@custom'], True, 'user@custom'),
                     (['--no-upload-success'], False, None)]
            for argv, enabled, host in cases:
                with self.subTest(argv=argv):
                    args = parser.parse_args(argv)
                    upload.validate_upload_arguments(parser, args)
                    self.assertEqual(args.upload_success, enabled)
                    self.assertEqual(args.upload_host, host)
                    self.assertEqual(args.upload_root, '/data')

    def test_conflicting_routes_and_unconfigured_route_fail_before_recording(self):
        with patch.dict(upload.os.environ, {'LUOSHI_UPLOAD_HOST': 'user@legacy-host',
                                           'LUOSHI_UPLOAD_ROOT': '/data'}, clear=True):
            parser = argparse.ArgumentParser()
            upload.add_upload_arguments(parser)
            for argv in [ ['--upload-ssh', '--upload-ethernet'],
                          ['--upload-ssh', '--no-upload-success'],
                          ['--upload-ethernet', '--no-upload-success'],
                          ['--upload-ssh'], ['--upload-ethernet'] ]:
                with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    args = parser.parse_args(argv)
                    upload.validate_upload_arguments(parser, args)

    def test_only_committed_success_and_completed_compression(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.make_run(Path(tmp))
            self.assertTrue(upload.eligible(run))
            report = json.loads((run / 'report.json').read_text())
            for change in [dict(outcome='failure'), dict(outcome='aborted'),
                           dict(status='failed'), dict(export_committed=False), dict(purpose='reset')]:
                (run / 'report.json').write_text(json.dumps(dict(report, **change)))
                self.assertFalse(upload.eligible(run))
            (run / 'report.json').write_text(json.dumps(report))
            (run / 'session.json').write_text(json.dumps(dict(raw_storage=dict(post_run_compression_requested=True))))
            self.assertFalse(upload.eligible(run))
            (run / 'storage').mkdir()
            (run / 'storage/compression-latest.json').write_text('{"status":"passed"}')
            self.assertTrue(upload.eligible(run))
            (run / 'post-trial-reset.json').write_text('{"status":"resetting"}')
            self.assertFalse(upload.eligible(run))

    def verify(self, stage, final, manifest, *extra):
        return subprocess.run([sys.executable, '-c', upload.REMOTE_VERIFY, str(stage), str(final), *extra],
                              input=json.dumps(manifest), text=True, capture_output=True)

    def test_real_sha256_verification_atomic_publish_and_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = self.make_run(root, 'staging')
            final = root / 'published'
            manifest = upload.inventory(stage, hashes=True)
            self.assertEqual(self.verify(stage, final, manifest, '--existing').returncode, 3)
            (stage / 'frame.bin').write_bytes(b'corrupt')
            self.assertNotEqual(self.verify(stage, final, manifest).returncode, 0)
            self.assertFalse(final.exists())
            (stage / 'frame.bin').write_bytes(b'camera-data\x00\xff')
            result = self.verify(stage, final, manifest)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(final.is_dir())
            self.assertFalse(stage.exists())
            self.assertEqual(self.verify(stage, final, manifest, '--existing').returncode, 0)
            (final / 'extra').write_text('unexpected')
            self.assertNotEqual(self.verify(stage, final, manifest, '--existing').returncode, 0)

    def test_conflicting_final_and_symlinks_are_preserved_or_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = self.make_run(root, 'staging')
            final = self.make_run(root, 'published')
            (final / 'frame.bin').write_bytes(b'original destination')
            manifest = upload.inventory(stage, hashes=True)
            self.assertNotEqual(self.verify(stage, final, manifest).returncode, 0)
            self.assertEqual((final / 'frame.bin').read_bytes(), b'original destination')
            (stage / 'link').symlink_to(final / 'frame.bin')
            with self.assertRaises(ValueError):
                upload.inventory(stage, hashes=True)

    def test_network_failure_is_recorded_and_local_data_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.make_run(Path(tmp))
            before = upload.inventory(run, hashes=True)
            with patch.object(upload.subprocess, 'Popen') as spawn:
                job = upload.enqueue(run, 'user@example.test', '/data')
                self.assertTrue(spawn.call_args.kwargs['start_new_session'])
            with patch.object(upload.subprocess, 'run', side_effect=subprocess.TimeoutExpired('ssh', 10)):
                self.assertEqual(upload.transfer(job), 1)
            self.assertEqual(json.loads((job / 'status.json').read_text())['status'], 'failed')
            self.assertEqual(upload.inventory(run, hashes=True), before)
            with patch.object(upload, 'enqueue', side_effect=OSError('full disk')):
                upload.maybe_enqueue(SimpleNamespace(upload_success=True, output=run,
                    upload_host='user@example.test', upload_root='/data'))

    def test_rollout_upload_waits_for_final_reset_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(output=root/'online-one', mode='online', policy='checkpoint',
                buffers=root/'replay', checkpoint=root/'model', reward_acceptance=None,
                purpose='task', reset_seconds=15, upload_success=True,
                upload_host='user@example.test', upload_root='/data')
            def recorder(a, config):
                a.output.mkdir(parents=True)
                reset = a.purpose == 'reset'
                if reset:
                    self.assertFalse(a.upload_success)
                report = dict(status='passed', outcome='unlabelled' if reset else 'success',
                    export_committed=not reset, termination_key='y' if not reset else None,
                    termination_reason='automatic_retreat_complete',
                    children={'robot:left': dict(cleanup_confirmed=True)})
                (a.output / 'report.json').write_text(json.dumps(report))
                return 0
            def enqueue(run, host, destination):
                self.assertEqual(json.loads((run/'post-trial-reset.json').read_text())['status'], 'completed')
                return root/'job'
            with patch.object(upload, 'enqueue', side_effect=enqueue) as queued:
                self.assertEqual(record_with_reset(args, dict(task_objective='insertion_only',
                    arm_order=['left']), recorder=recorder), 0)
                self.assertEqual(queued.call_count, 1)

    def test_real_rsync_retry_and_existing_destination(self):
        real_run = subprocess.run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.make_run(root)
            destination = root / 'remote'
            with patch.object(upload.subprocess, 'Popen'):
                job = upload.enqueue(run, 'user@example.test', str(destination))
            fail = True
            rsync_calls = []
            def local_transport(command, **kwargs):
                nonlocal fail
                if command[0] == 'ssh':
                    return real_run(['bash', '-c', command[-1]], **kwargs)
                self.assertEqual(command[0], 'rsync')
                rsync_calls.append(command)
                if fail:
                    fail = False
                    raise subprocess.CalledProcessError(12, command)
                # Exercise actual rsync locally; only transport is replaced.
                return real_run(['rsync', '-rt', '--checksum', '--partial', command[-2],
                                 command[-1].split(':', 1)[1]], **kwargs)
            with patch.object(upload.subprocess, 'run', side_effect=local_transport):
                self.assertEqual(upload.transfer(job), 1)
                self.assertFalse((destination / run.name).exists())
                self.assertEqual(upload.transfer(job), 0)
                self.assertEqual(upload.transfer(job), 0)
                self.assertEqual(len(rsync_calls), 2)
            self.assertEqual(upload.inventory(run, hashes=True),
                             upload.inventory(destination / run.name, hashes=True))
            state = json.loads((job / 'status.json').read_text())
            self.assertEqual(state['verification'], 'sha256_each_file')

    def test_batch_selects_only_the_requested_day_and_success(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/upload_luoshi_episodes.py'
        spec = importlib.util.spec_from_file_location('upload_batch', script)
        batch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(batch)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wanted = self.make_run(root)
            self.make_run(root, 'online-20261123-120000-123456')
            failed = self.make_run(root, 'demo-20261124-120000-123456')
            (failed/'report.json').write_text('{"status":"passed", "outcome":"failure"}')
            (root/'online-20261124-unfinished').mkdir()
            self.assertEqual(batch.select_runs(root, batch.date(2026, 11, 24)), [wanted])


if __name__ == '__main__':
    unittest.main()
