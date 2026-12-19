#!/usr/bin/env python3
"""Camera-only capture, fixed-ROI previews and offline 128px exports. No robot IO."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
from threading import Lock
import time

import cv2
import numpy as np

from luoshi_env.images import camera_preprocess, policy_image
from luoshi_env.session_config import load
from luoshi_env.workers import camera_process
from usb_insertion.recording import atomic_json
from usb_insertion.session_lock import hardware_session


def frame_rows(run, name):
    rows = [json.loads(line) for line in (run/name/'frames.jsonl').read_text().splitlines()]
    if not rows:
        raise ValueError(f'No saved frames for {name}')
    return rows


def raw_path(run, reference):
    path = (run/reference['file']).resolve()
    if run.resolve() not in path.parents:
        raise ValueError('Raw frame path outside input run')
    return path


def write_rgb(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f'Image write failed: {path}')


def preview(config, run, output, sample_index=None):
    output.mkdir(parents=True, exist_ok=False)
    panels = []
    references = {}
    for name, spec in config['cameras'].items():
        rows = frame_rows(run, name)
        row = rows[len(rows)//2 if sample_index is None else sample_index]
        with np.load(raw_path(run, row), allow_pickle=False) as data:
            rgb = data['rgb'].copy()
        transform = camera_preprocess(spec)
        small = policy_image(rgb, transform)
        x0, y0, x1, y1 = transform['crop_xyxy']
        crop = rgb[y0:y1, x0:x1]
        marked = rgb.copy()
        cv2.rectangle(marked, (x0,y0), (x1-1,y1-1), (255,80,30), 3)
        write_rgb(output/f'{name}-raw.png', rgb)
        write_rgb(output/f'{name}-crop.png', crop)
        write_rgb(output/f'{name}-128.png', small)
        canvas = np.full((520,1152,3),24,np.uint8)
        width, height = rgb.shape[1], rgb.shape[0]
        factor = min(640/width,480/height)
        scaled = cv2.resize(marked,(round(width*factor),round(height*factor)))
        canvas[40:40+scaled.shape[0],:scaled.shape[1]] = scaled
        factor = min(256/crop.shape[1],256/crop.shape[0])
        enlarged = cv2.resize(crop,(round(crop.shape[1]*factor),round(crop.shape[0]*factor)))
        canvas[100:100+enlarged.shape[0],640:640+enlarged.shape[1]] = enlarged
        canvas[100:356,896:1152] = cv2.resize(small,(256,256),interpolation=cv2.INTER_NEAREST)
        for label, origin in [(f'{name}: raw + ROI',(8,25)),('ROI',(648,25)),('128px (2x view)',(904,25))]:
            cv2.putText(canvas,label,origin,cv2.FONT_HERSHEY_SIMPLEX,.6,(240,240,240),1)
        panels.append(canvas)
        references[name] = dict(raw_file=row['file'],preprocess=transform,
            actual_image_settings=row.get('camera_extra',{}).get('calibration',{}).get('image_settings'),
            host_received_monotonic_ns=row['host_received_monotonic_ns'])
    write_rgb(output/'comparison.png', np.concatenate(panels,axis=0))
    atomic_json(output/'preview.json',dict(source_run=str(run),references=references,
                note='Static fixed-ROI preview; motion coverage requires a recorded full cycle'))
    atomic_json(output/'effective-config.json',config)


def capture(config, output, seconds):
    output.mkdir(parents=True, exist_ok=False)
    context = mp.get_context('spawn')
    channel, stop = context.Queue(2048), context.Event()
    processes, completed, counts = {}, {}, Counter()
    specs = {}
    for name, spec in config['cameras'].items():
        serial = os.environ.get(spec['serial_env'])
        if not serial:
            raise ValueError('Missing camera serial environment variable: '+spec['serial_env'])
        specs[name] = dict(spec, serial=serial)
    if len({s['serial'] for s in specs.values()}) != len(specs):
        raise ValueError('Duplicate camera serial')
    def drain():
        for _ in range(4096):
            try:
                event = channel.get_nowait()
            except Empty:
                break
            if event['kind'] == 'camera':
                counts[event['source']] += 1
            elif event['kind'] == 'done':
                completed[event['source']] = event
    error = None
    began = time.monotonic()
    with ExitStack() as locks:
        for serial in sorted(s['serial'] for s in specs.values()):
            token = hashlib.sha256(serial.encode()).hexdigest()[:24]
            locks.enter_context(hardware_session(Path('/tmp')/('luoshi-capture-'+token+'.lock')))
        try:
            for name, spec in specs.items():
                process = context.Process(target=camera_process,
                    args=(str(output),name,spec['serial'],channel,stop,spec['kind']),
                    kwargs=dict(image_transform=camera_preprocess(spec) or {},image_settings=spec.get('image_settings'),
                                defer_sync=True))
                process.start()
                processes[name] = process
            while time.monotonic()-began < seconds and not stop.is_set():
                drain()
                if any(p.exitcode is not None for p in processes.values()):
                    break
                time.sleep(.003)
        except BaseException as exc:
            error = f'{type(exc).__name__}: {exc}'
        finally:
            stop.set()
            deadline = time.monotonic()+90
            while any(p.is_alive() for p in processes.values()) and time.monotonic()<deadline:
                drain()
                time.sleep(.005)
            for p in processes.values():
                p.join(timeout=.1)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=2)
                    error = 'Camera shutdown timeout'
            drain()
    passed = (not error and len(completed)==len(specs)
              and all(not d.get('error') for d in completed.values())
              and all(counts[name]>1 for name in specs))
    metrics = {}
    if passed:
        for name in specs:
            rows = frame_rows(output,name)
            times = np.array([r['host_received_monotonic_ns'] for r in rows],np.int64)
            intervals = np.diff(times)/1e6
            metrics[name] = dict(frames=len(rows),fps=(len(rows)-1)*1e9/float(times[-1]-times[0]),
                receipt_interval_ms=dict(zip(('p50','p95','max'),map(float,np.percentile(intervals,[50,95,100])))),
                missing_device_frame_ids=sum(r.get('missing_device_frame_ids') or 0 for r in rows),
                image_settings=rows[-1].get('camera_extra',{}).get('calibration',{}).get('image_settings'))
    report = dict(status='passed' if passed else 'failed',robot_connected=False,
                  seconds=time.monotonic()-began,frames=dict(counts),metrics=metrics,error=error,children=completed)
    atomic_json(output/'report.json',report)
    atomic_json(output/'effective-config.json',config)
    if passed:
        preview(config,output,output/'preview')
    print(json.dumps(report,indent=2),flush=True)
    return 0 if passed else 1


class LatestSample:
    """Camera preview keeps one SDK-owned-copy sample in RAM, never a disk stream."""

    def __init__(self):
        self.lock = Lock()
        self.sample = None
        self.count = 0

    def append(self, sample):
        with self.lock:
            self.sample = sample
            self.count += 1

    def get(self):
        with self.lock:
            return self.sample, self.count


def live(config, name='scene', seconds=None, resolution='configured'):
    """Display one camera in bounded RAM; max mode can save explicit PNG snapshots."""
    from usb_insertion.sources import realsense_worker, zed_worker

    spec = config['cameras'][name]
    serial = os.environ.get(spec['serial_env'])
    if not serial:
        raise ValueError('Set '+spec['serial_env'])
    maximum = resolution == 'max'
    transform = None if maximum else camera_preprocess(spec)
    token = hashlib.sha256(serial.encode()).hexdigest()[:24]
    sink = LatestSample()
    window = name+' live | raw + fixed ROI | policy 128 (2x) | q/Esc exit'
    if maximum:
        window = name+' MAX raw | s save full PNG | 1 native size | f fit | q exit'
    with hardware_session(Path('/tmp')/('luoshi-capture-'+token+'.lock')):
        worker = None
        try:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 1216, 580)
            if spec['kind'] == 'zed':
                options = dict(resolution='HD2K', fps=15) if maximum else {}
                worker = zed_worker(sink, serial, image_settings=spec.get('image_settings'), **options)
            elif spec['kind'] == 'realsense':
                options = dict(resolution=(1280, 720), fps=30) if maximum else {}
                worker = realsense_worker(sink, serial, source=name,
                                         image_settings=spec.get('image_settings'), **options)
            else:
                raise ValueError('Unsupported camera kind: '+spec['kind'])
            began = changed = time.monotonic()
            displayed = 0
            print('Live preview only; no robot, no continuous recording. '
                  'q/Esc or close window to exit.', flush=True)
            if maximum:
                print('MAX mode: full raw image, no old ROI. s saves one lossless PNG; '
                      '1 native window size; f fit. Recording configuration unchanged.', flush=True)
            while True:
                worker.check()
                sample, count = sink.get()
                now = time.monotonic()
                if sample is not None and count != displayed:
                    rgb = sample.data['rgb']
                    if maximum:
                        height, width = rgb.shape[:2]
                        expected = (2208, 1242) if spec['kind'] == 'zed' else (1280, 720)
                        if (width, height) != expected:
                            raise ValueError(f'Requested max {expected}, received {(width, height)}')
                        if displayed == 0:
                            print(f'{name}: actual RGB {width}x{height}; requested '
                                  f'{options["fps"]} FPS', flush=True)
                            cv2.resizeWindow(window, 960, round(height*960/width))
                        cv2.imshow(window, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                        displayed, changed = count, now
                    else:
                        _show_configured_live(window, rgb, transform)
                        displayed, changed = count, now
                if now-changed > (20 if displayed == 0 else 2):
                    raise TimeoutError('No fresh camera frames for live preview')
                key = cv2.waitKey(10) & 0xff
                if maximum and sample is not None:
                    height, width = sample.data['rgb'].shape[:2]
                    if key == ord('1'):
                        cv2.resizeWindow(window, width, height)
                    elif key == ord('f'):
                        cv2.resizeWindow(window, 960, round(height*960/width))
                    elif key == ord('s'):
                        output = Path(__file__).resolve().parents[1]/'runs/camera-preview-max'
                        output.mkdir(parents=True, exist_ok=True)
                        path = output/f'{name}-{time.time_ns()}-{width}x{height}.png'
                        write_rgb(path, sample.data['rgb'])
                        print(f'Saved full-resolution PNG: {path}', flush=True)
                if key in (27, ord('q')) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if seconds is not None and now-began >= seconds:
                    break
        finally:
            try:
                if worker is not None:
                    worker.close()
                    worker.check()
            finally:
                cv2.destroyAllWindows()
    return 0


def _show_configured_live(window, rgb, transform):
    small = policy_image(rgb, transform)
    marked = rgb.copy()
    x0, y0, x1, y1 = transform['crop_xyxy']
    cv2.rectangle(marked, (x0, y0), (x1-1, y1-1), (255,80,30), 3)
    height, width = rgb.shape[:2]
    factor = min(960/width, 540/height)
    scaled = cv2.resize(marked, (round(width*factor), round(height*factor)))
    canvas = np.full((580,1216,3),24,np.uint8)
    canvas[40:40+scaled.shape[0], :scaled.shape[1]] = scaled
    canvas[40:296, 960:1216] = cv2.resize(small,(256,256),interpolation=cv2.INTER_NEAREST)
    cv2.putText(canvas, 'LIVE: raw + fixed ROI | policy 128px (2x)', (8,25),
                cv2.FONT_HERSHEY_SIMPLEX,.6,(240,240,240),1)
    cv2.imshow(window, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def snapshot(config, output, timeout=20):
    """Save one warmed-up frame per camera; no robot IO or continuous raw writes."""
    from usb_insertion.sources import realsense_worker, zed_worker

    output.mkdir(parents=True, exist_ok=False)
    workers, sinks, errors = {}, {}, []
    serials = {name: os.environ.get(spec['serial_env'])
               for name, spec in config['cameras'].items()}
    try:
        if not all(serials.values()) or len(set(serials.values())) != len(serials):
            raise ValueError('Set distinct camera serial environment variables')
        with ExitStack() as locks:
            for serial in sorted(serials.values()):
                token = hashlib.sha256(serial.encode()).hexdigest()[:24]
                locks.enter_context(hardware_session(Path('/tmp')/('luoshi-capture-'+token+'.lock')))
            try:
                for name, spec in config['cameras'].items():
                    sinks[name] = LatestSample()
                    if spec['kind'] == 'realsense':
                        workers[name] = realsense_worker(sinks[name], serials[name], source=name,
                                                       image_settings=spec.get('image_settings'))
                    elif spec['kind'] == 'zed':
                        workers[name] = zed_worker(sinks[name], serials[name],
                                                  image_settings=spec.get('image_settings'))
                    else:
                        raise ValueError('Unsupported camera kind: '+spec['kind'])
                deadline = time.monotonic()+timeout
                while True:
                    for worker in workers.values():
                        worker.check()
                    if all(sink.get()[1] >= 15 for sink in sinks.values()):
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Camera snapshot warmup timed out')
                    time.sleep(.01)
            finally:
                for name, worker in workers.items():
                    try:
                        worker.close()
                        worker.check()
                    except Exception as exc:
                        errors.append(name+': '+str(exc))
            if errors:
                raise RuntimeError('; '.join(errors))
            for name, spec in config['cameras'].items():
                sample, count = sinks[name].get()
                arrays = {key: sample.data[key] for key in ('rgb', 'depth_raw') if key in sample.data}
                transform = camera_preprocess(spec)
                arrays['policy_rgb'] = policy_image(arrays['rgb'], transform)
                meta = dict(sample.metadata(), source=name, file=name+'/frame-000000.npz',
                            image_preprocess=transform,
                            camera_extra={key: value for key, value in sample.data.items()
                                          if key not in ('rgb', 'depth_raw')})
                directory = output/name
                directory.mkdir()
                np.savez_compressed(directory/'frame-000000.npz', **arrays,
                                    metadata_json=np.asarray(json.dumps(meta)))
                (directory/'frames.jsonl').write_text(json.dumps(meta)+'\n')
                atomic_json(directory/'summary.json', dict(status='passed', frames=1,
                            observed_frames=count, snapshot_only=True))
        preview(config, output, output/'preview')
    except Exception as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
    report = dict(status='failed' if errors else 'passed', robot_connected=False,
                  snapshot_only=True, frames_saved_per_camera=1 if not errors else None,
                  error='; '.join(errors) if errors else None)
    atomic_json(output/'report.json', report)
    atomic_json(output/'effective-config.json', config)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 1 if errors else 0


def process_frames(config, run, output, video=False):
    output.mkdir(parents=True,exist_ok=False)
    manifest = dict(schema='luoshi-derived-policy-images-v1',source_run=str(run),cameras={},
                    training_replay_rebuilt=False,raw_images_modified=False)
    for name,spec in config['cameras'].items():
        transform = camera_preprocess(spec)
        directory = output/name
        directory.mkdir()
        rows = frame_rows(run,name)
        writer = None
        try:
            if video:
                writer = cv2.VideoWriter(str(output/f'{name}-128.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30.,(128,128))
                if not writer.isOpened():
                    raise RuntimeError('Could not open deferred video writer')
            with (directory/'frames.jsonl').open('x') as index:
                for i,row in enumerate(rows):
                    path = raw_path(run,row)
                    with np.load(path,allow_pickle=False) as frame:
                        small = policy_image(frame['rgb'],transform)
                    filename = f'frame-{i:06d}.npz'
                    ref = dict(source_file=row['file'],source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        host_received_monotonic_ns=row['host_received_monotonic_ns'],device_time=row['device_time'],
                        device_clock=row['device_clock'],image_preprocess=transform,file=f'{name}/{filename}')
                    np.savez_compressed(directory/filename,policy_rgb=small,metadata_json=json.dumps(ref))
                    index.write(json.dumps(ref)+'\n')
                    if writer:
                        writer.write(cv2.cvtColor(small,cv2.COLOR_RGB2BGR))
        finally:
            if writer:
                writer.release()
        actual_settings = {json.dumps(row.get('camera_extra',{}).get('calibration',{}).get('image_settings'),sort_keys=True)
                           for row in rows}
        manifest['cameras'][name] = dict(frames=len(rows),preprocess=transform,
            source_image_settings=[json.loads(s) for s in sorted(actual_settings)],
            note='Only crop/resize applied offline; exposure, brightness and gamma are not changed')
    atomic_json(output/'manifest.json',manifest)
    atomic_json(output/'effective-config.json',config)
    print(json.dumps(manifest,indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    p = sub.add_parser('live', help='Live camera window; no robot or frame recording')
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--camera',default='scene')
    p.add_argument('--resolution', choices=('configured', 'max'), default='configured',
                   help='max: full raw preview, D405 1280x720@30 or ZED Mini 2208x1242@15; no ROI changes')
    p.add_argument('--seconds',type=float,help='Optional auto-close duration')
    for name in ('capture','snapshot','preview','process'):
        p = sub.add_parser(name)
        p.add_argument('--config',type=Path,required=True)
        p.add_argument('--output',type=Path,required=True)
        p.add_argument('--roi',action='append',default=[],metavar='CAMERA=x0,y0,x1,y1')
        if name=='capture':
            p.add_argument('--seconds',type=float,default=15)
        elif name=='snapshot':
            p.add_argument('--timeout',type=float,default=20)
        else:
            p.add_argument('--run',type=Path,required=True)
        if name=='preview':
            p.add_argument('--sample-index',type=int)
        if name=='process':
            p.add_argument('--video',action='store_true')
    args = parser.parse_args(argv)
    config = load(args.config)
    if args.command=='live':
        if args.camera not in config['cameras']:
            parser.error('--camera needs a configured camera name')
        if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds <= 0):
            parser.error('--seconds must be positive and finite')
        return live(config,args.camera,args.seconds,args.resolution)
    for item in args.roi:
        name,sep,coords = item.partition('=')
        if not sep or name not in config['cameras']:
            parser.error('--roi needs a configured camera name')
        config['cameras'][name]['crop_xyxy'] = [int(v) for v in coords.split(',')]
        camera_preprocess(config['cameras'][name])
    args.output = args.output.resolve()
    repo = Path(__file__).resolve().parents[1]
    if args.output == repo/'xcore' or repo/'xcore' in args.output.parents:
        parser.error('Output must be outside xcore')
    if args.command=='capture':
        if not np.isfinite(args.seconds) or args.seconds<=0:
            parser.error('--seconds must be positive and finite')
        return capture(config,args.output,args.seconds)
    if args.command=='snapshot':
        if not np.isfinite(args.timeout) or args.timeout <= 0:
            parser.error('--timeout must be positive and finite')
        return snapshot(config,args.output,args.timeout)
    args.run = args.run.resolve()
    if args.output==args.run or args.output in args.run.parents:
        parser.error('Output must not replace or contain the source run')
    if args.command=='preview':
        preview(config,args.run,args.output,args.sample_index)
    else:
        process_frames(config,args.run,args.output,args.video)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
