#!/usr/bin/env python3
"""Plot saved FR3 motion only; never connect to or command hardware.

Prefer the 1 kHz binary trace; recover older runs from committed NPZ metadata
and pre-fault native feedback. Missing data is kept missing, never interpolated.
"""

import argparse
import base64
import html
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))
from usb_insertion.recording import read_steps
from usb_insertion.sources import native_environment

FIELDS = {**{k: 7 for k in ('q_target', 'dq_target', 'ddq_target', 'q', 'dq', 'q_d',
                           'dq_d', 'ddq_d', 'tau_J', 'tau_J_d', 'tau_ext_hat_filtered')},
          'O_T_EE': 16, 'K_F_ext_hat_K': 6, 'O_F_ext_hat_K': 6,
          'control_command_success_rate': 1}
COLORS = ('#cb762b', '#7560a9', '#157c98')


def read_trace(path):
    with Path(path).open('rb') as stream:
        if stream.read(8) != b'FR3TRC1\n':
            raise ValueError('Unknown motion trace magic')
        size_bytes = stream.read(8)
        if len(size_bytes) != 8:
            raise ValueError('Truncated trace header')
        size = struct.unpack('<Q', size_bytes)[0]
        if not 0 < size < 4_000_000:
            raise ValueError('Invalid trace header length')
        header = json.loads(stream.read(size))
        offset = stream.tell()
    dtype = np.dtype([(name, kind) if count == 1 else (name, kind, (count,))
                      for name, kind, count in header['fields']])
    if dtype.itemsize != header['record_bytes'] or dtype.hasobject:
        raise ValueError('Trace layout mismatch')
    count, remainder = divmod(Path(path).stat().st_size-offset, dtype.itemsize)
    data = (np.memmap(path, mode='r', offset=offset, dtype=dtype, shape=(count,))
            if count else np.empty(0, dtype=dtype))
    return header, data, remainder


def native_log(directory):
    rows = []
    path = directory / 'native.log'
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.startswith('{'):
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # A crash may leave a partially written final log line.
    return rows


def legacy_states(directory, logs):
    states = {}

    def add(row):
        if row and 'robot_time_ms' in row and 'q' in row:
            stamp = row['robot_time_ms']
            states[stamp] = {**states.get(stamp, {}), **row}

    inputs = []
    for arrays, metadata in read_steps(directory, array_keys=('selected_action',)):
        add(metadata.get('robot_raw'))
        for camera in metadata.get('timing', {}).get('cameras', {}).values():
            add(camera.get('before_raw'))
            add(camera.get('after_raw'))
        if 'selected_action' in arrays and metadata.get('robot_raw'):
            inputs.append((metadata['robot_raw']['robot_time_ms'], arrays['selected_action']))
    for row in logs:
        if row.get('type') in ('pre_fault_state', 'last_callback_state', 'fault_state'):
            add(row)
    ordered = [states[key] for key in sorted(states)]
    data = {name: np.asarray([row.get(name, [np.nan]*count if count > 1 else np.nan)
                             for row in ordered], dtype=float) for name, count in FIELDS.items()}
    data['robot_ms'] = np.asarray(sorted(states), dtype=np.int64)
    data['host_ns'] = np.asarray([r['host_received_monotonic_ns'] for r in ordered], dtype=np.int64)
    return data, ordered, inputs


def matrices(flat):
    """Franka arrays are COLUMN-major; do not silently transpose translations."""
    return np.asarray(flat).reshape(-1, 4, 4).transpose(0, 2, 1)


def derivative(values, t, gap):
    # Adjacent difference at interval midpoint. No smoothing or interpolation;
    # across missing observations the derivative is unknown, not a spike.
    dt = np.diff(t)
    out = np.diff(values, axis=0) / dt[:, None]
    out[(dt <= 0) | (dt > gap)] = np.nan
    return (t[:-1]+t[1:])*.5, out


def break_gaps(t, y, gap):
    # Insert NaN rows, retaining both observations on either side of the gap.
    breaks = np.flatnonzero(np.diff(t) > gap)+1
    return np.insert(t, breaks, np.nan), np.insert(np.asarray(y, float), breaks, np.nan, axis=0)


def enrich_kinematics(data, metadata, binary, native_dir):
    if not metadata or not binary or not Path(binary).is_file():
        return {}
    keys = ('q_target', 'dq_target', 'q_d', 'dq_d', 'q', 'dq')
    valid = np.logical_and.reduce([np.isfinite(data[k]).all(axis=1) for k in keys])
    indices = np.flatnonzero(valid)
    with tempfile.TemporaryDirectory(prefix='fr3-motion-fk-') as temporary:
        root = Path(temporary)
        (root/'model.json').write_text(json.dumps(metadata))
        with (root/'input.jsonl').open('w') as stream:
            for i in indices:
                stream.write(json.dumps({key: data[key][i].tolist() for key in keys})+'\n')
        subprocess.run([str(Path(binary).resolve()), '--offline-kinematics', str(root/'model.json'),
                        str(root/'input.jsonl'), str(root/'output.jsonl')], check=True,
                       env=native_environment(native_dir), timeout=300)
        result = {}
        with (root/'output.jsonl').open() as stream:
            count = 0
            for i, line in zip(indices, stream):
                for key, value in json.loads(line).items():
                    if key not in result:
                        result[key] = np.full((len(valid), len(value)), np.nan)
                    result[key][i] = value
                count += 1
        if count != len(indices):
            raise ValueError('Incomplete offline kinematics output')
    return result


def finite_max(value):
    value = np.asarray(value)
    return float(np.nanmax(value)) if np.isfinite(value).any() else None


def plot_recording(directory, output=None, *, model=None, binary=None,
                   native_dir=ROOT/'runs/fr3_usb_insert', start=None, end=None, max_points=60000):
    directory = Path(directory).resolve()
    if (directory/'recording').is_dir():
        directory /= 'recording'
    acquisition_session = (json.loads((directory/'session.json').read_text())
                           if (directory/'session.json').exists() else {})
    output = Path(output or directory/'diagnostics').resolve()
    output.mkdir(parents=True, exist_ok=True)
    logs = native_log(directory)
    header, inputs, remainder = {}, [], 0
    if (directory/'motion-trace.bin').exists():
        header, source, remainder = read_trace(directory/'motion-trace.bin')
        count = len(source)
        metadata = header
        source_name = '1 kHz callback trace (pre-SDK reference + robot feedback)'
        for arrays, item in read_steps(directory, array_keys=('selected_action',)):
            if 'selected_action' in arrays and item.get('robot_raw'):
                inputs.append((item['robot_raw']['robot_time_ms'], arrays['selected_action']))
    else:
        source, states, inputs = legacy_states(directory, logs)
        count = len(source['robot_ms'])
        source_name = 'Recovered real feedback; irregular legacy samples, NOT a 1 kHz trace'
        metadata = None
        if model and count:
            saved = json.loads(Path(model).read_text())
            session = json.loads((directory/'session.json').read_text())
            metadata = dict(model_description=saved['model_description'], F_T_EE=states[0]['F_T_EE'],
                            EE_T_K=states[0]['EE_T_K'],
                            EE_T_TCP=session['acquisition_config']['EE_T_TCP'])
    if count < 2:
        raise ValueError('Need at least two saved robot samples to plot')
    simulated = bool(header.get('simulation') or acquisition_session.get('simulated'))
    full_t = (source['robot_ms']-source['robot_ms'][0])*.001
    if np.any(np.diff(full_t) <= 0):
        raise ValueError('Non-increasing robot timestamps')
    indices = np.flatnonzero((full_t >= (start if start is not None else 0)) &
                            (full_t <= (end if end is not None else full_t[-1])))
    if len(indices) < 2:
        raise ValueError('Requested time window has fewer than two samples')
    window_count = len(indices)
    # Bound rendering/FK memory. Raw binary stays intact. Retain force, torque
    # and tracking maxima per bucket as well as uniformly spaced positions.
    if len(indices) > max_points:
        stride = int(np.ceil(len(indices)/(max_points/4)))
        chosen = []
        for begin in range(0, len(indices), stride):
            block = indices[begin:begin+stride]
            scores = [np.linalg.norm(source['K_F_ext_hat_K'][block, :3], axis=1),
                      np.linalg.norm(source['K_F_ext_hat_K'][block, 3:], axis=1),
                      np.max(np.abs(source['q_target'][block]-source['q'][block]), axis=1)]
            chosen.append(block[0])
            for score in scores:
                if np.isfinite(score).any():
                    chosen.append(block[np.nanargmax(score)])
        indices = np.unique([*chosen, indices[-1]])
    data = {name: np.asarray(source[name][indices]).copy() for name in FIELDS}
    t = full_t[indices]
    interval = float(np.median(np.diff(full_t)))
    gap = max(.003, 2.5*float(np.median(np.diff(t))))
    # Draw data gaps using actual sample gaps, not a resampled uniform clock.
    data.update(enrich_kinematics(data, metadata, binary or directory.parent/'fr3_wide_usb_bridge', native_dir))
    session_path = directory/'control-session.json'
    session = json.loads(session_path.read_text()) if session_path.exists() else {}
    limits = session.get('resolved_limits', {})
    tcp_offset = (metadata or {}).get('EE_T_TCP', limits.get('EE_T_TCP', np.eye(4).ravel(order='F')))
    actual_tcp = matrices(data['O_T_EE']) @ np.asarray(tcp_offset).reshape(4, 4, order='F')
    data['tcp_measured_feedback'] = actual_tcp.transpose(0, 2, 1).reshape(-1, 16)
    trace_summary = next((r for r in reversed(logs) if r.get('type') == 'motion_trace_summary'), None)
    summary = dict(source=str(directory), simulated=simulated, data_source=source_name, source_samples=count,
                   window_samples=window_count, plotted_samples=len(t),
                   observed_median_hz=1/interval, time_window_s=[float(t[0]), float(t[-1])],
                   max_source_gap_ms=float(np.diff(full_t).max()*1000), trace_summary=trace_summary,
                   truncated_trace_bytes_ignored=remainder,
                   planner_revision=header.get('planner_revision', session.get('planner_revision', 'unknown')),
                   max_target_minus_measured_rad=finite_max(np.abs(data['q_target']-data['q'])),
                   max_target_minus_internal_rad=finite_max(np.abs(data['q_target']-data['q_d'])),
                   max_internal_minus_measured_rad=finite_max(np.abs(data['q_d']-data['q'])),
                   max_estimated_force_N=finite_max(np.linalg.norm(data['K_F_ext_hat_K'][:, :3], axis=1)),
                   max_estimated_torque_Nm=finite_max(np.linalg.norm(data['K_F_ext_hat_K'][:, 3:], axis=1)),
                   torque_desired_all_zero=bool(np.all(data['tau_J_d'] == 0)),
                   notes=['Actual TCP is robot encoder/model feedback, not external metrology.',
                          'q_target is returned to libfranka; q_d is internal desired feedback, time-delayed.',
                          'Wrench/ external joint torque are model estimates, without extra bias removal.',
                          'tau_J_d is logged as returned; all zeros do not mean the arm produces no torque.',
                          'Jerk is adjacent acceleration difference; gaps are omitted; no visual smoothing.',
                          'Paused diagnostic samples are not extra training frames.',
                          'Large traces retain bucket extrema; replot a short --start/--end window for detail.'])
    (output/'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    columns = {'time_s': t}
    for key, values in data.items():
        if values.ndim == 1:
            columns[key] = values
        else:
            for j in range(values.shape[1]):
                columns[f'{key}_{j+1}'] = values[:, j]
    np.savetxt(output/'curves.csv', np.column_stack(list(columns.values())), delimiter=',',
               header=','.join(columns), comments='', fmt='%.10g')
    figures = []
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .18, 'savefig.dpi': 150})
    pdf = PdfPages(output/'motion-report.pdf')

    def save(fig, name, title):
        if simulated:
            title = 'SYNTHETIC TEST DATA — '+title.replace('REAL ', '')
        fig.suptitle(title+'\n'+summary['planner_revision'], fontsize=12)
        fig.savefig(output/f'{name}.png', bbox_inches='tight')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
        figures.append((name, title))

    def line(ax, y, label, color=None, style='-', scale=1):
        x, values = break_gaps(t, y*scale, gap)
        ax.plot(x, values, style, label=label, color=color, linewidth=.9)

    fig, axes = plt.subplots(7, 3, figsize=(16, 15), sharex=True, layout='constrained')
    for j in range(7):
        for suffix, label, color in zip(('target', 'd', ''), ('Program reference', 'Internal desired', 'Measured'), COLORS):
            line(axes[j, 0], data['q'+('_'+suffix if suffix else '')][:, j], label, color)
            line(axes[j, 1], data['dq'+('_'+suffix if suffix else '')][:, j], label, color)
        line(axes[j, 2], data['q_target'][:, j]-data['q'][:, j], 'Reference - measured', COLORS[0])
        line(axes[j, 2], data['q_d'][:, j]-data['q'][:, j], 'Internal - measured', COLORS[2])
        if limits.get('tracking_error_rad'):
            for sign in (-1, 1):
                axes[j, 2].axhline(sign*limits['tracking_error_rad'], color='red', ls='--', lw=.6)
        for k, unit in enumerate(('position [rad]', 'velocity [rad/s]', 'error [rad]')):
            axes[j, k].set_ylabel(f'J{j+1} {unit}')
    for ax in axes[0]:
        ax.legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel('Robot elapsed time [s]')
    save(fig, '01-joints', 'REAL RECORDING: commanded / internal / measured joint motion')

    fig, axes = plt.subplots(7, 2, figsize=(13, 14), sharex=True, layout='constrained')
    jt, jerk = derivative(data['ddq_target'], t, gap)
    for j in range(7):
        line(axes[j, 0], data['ddq_target'][:, j], 'Reference acceleration', COLORS[0])
        line(axes[j, 0], data['ddq_d'][:, j], 'Internal desired acceleration', COLORS[1])
        axes[j, 1].plot(jt, jerk[:, j], color=COLORS[0], lw=.7)
        axes[j, 0].set_ylabel(f'J{j+1} [rad/s2]')
        axes[j, 1].set_ylabel(f'J{j+1} jerk [rad/s3]')
    axes[0, 0].legend();axes[0, 1].set_title('Finite difference; unavailable across gaps')
    for ax in axes[-1]:
        ax.set_xlabel('Robot elapsed time [s]')
    save(fig, '02-smoothness', 'Acceleration and jerk: sampled data, no plot smoothing')

    fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=True, layout='constrained')
    origin = actual_tcp[0, :3, 3]
    for j, name in enumerate('XYZ'):
        for key, label, color in (('tcp_target', 'Program reference FK', COLORS[0]),
                                  ('tcp_internal', 'Internal desired FK', COLORS[1])):
            if key in data:
                line(axes[j, 0], matrices(data[key])[:, j, 3]-origin[j], label, color, scale=1000)
        line(axes[j, 0], actual_tcp[:, j, 3]-origin[j], 'Measured TCP feedback', COLORS[2], scale=1000)
        for key, label, color in (('twist_target', 'Program reference J*dq', COLORS[0]),
                                  ('twist_internal', 'Internal desired J*dq', COLORS[1]),
                                  ('twist_measured', 'Measured J*dq', COLORS[2])):
            if key in data:
                line(axes[j, 1], data[key][:, j], label, color, scale=1000)
        axes[j, 0].set_ylabel(f'{name} from first sample [mm]')
        axes[j, 1].set_ylabel(f'Base {name} TCP velocity [mm/s]')
    for ax in axes[0]:
        if ax.lines:
            ax.legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel('Robot elapsed time [s]')
    save(fig, '03-tcp', 'REAL TCP translation and velocity in robot base coordinates')

    fig = plt.figure(figsize=(14, 10), layout='constrained')
    xyz = (actual_tcp[:, :3, 3]-origin)*1000
    ax = fig.add_subplot(221, projection='3d')
    _, xyz_gaps = break_gaps(t, xyz, gap)
    ax.plot(*xyz_gaps.T, color=COLORS[2], lw=.9)
    ax.scatter(*xyz[0], c='green', label='Start');ax.scatter(*xyz[-1], c='red', label='End')
    ax.set(xlabel='X [mm]', ylabel='Y [mm]', zlabel='Z [mm]');ax.legend()
    for panel, (a, b) in enumerate(((0, 1), (0, 2), (1, 2)), 2):
        ax = fig.add_subplot(2, 2, panel)
        ax.plot(xyz_gaps[:, a], xyz_gaps[:, b], color=COLORS[2], label='Measured feedback')
        if 'tcp_target' in data:
            target = (matrices(data['tcp_target'])[:, :3, 3]-origin)*1000
            _, target = break_gaps(t, target, gap)
            ax.plot(target[:, a], target[:, b], color=COLORS[0], lw=.8, ls='--', label='Reference FK')
        ax.set(xlabel='XYZ'[a]+' [mm]', ylabel='XYZ'[b]+' [mm]');ax.set_aspect('equal', adjustable='datalim')
        ax.legend(fontsize=8)
    save(fig, '04-path', 'REAL TCP path: relative to first recorded sample')

    fig, axes = plt.subplots(4, 2, figsize=(13, 10), sharex=True, layout='constrained')
    wrench = data['K_F_ext_hat_K']
    for j, name in enumerate('XYZ'):
        line(axes[j, 0], wrench[:, j], f'F{name}', COLORS[2]);axes[j, 0].set_ylabel(f'K frame F{name} [N]')
        line(axes[j, 1], wrench[:, j+3], f'M{name}', COLORS[1]);axes[j, 1].set_ylabel(f'K frame M{name} [Nm]')
    for col, (offset, unit, key) in enumerate(((0, 'N', 'force_limit_N'), (3, 'Nm', 'torque_limit_Nm'))):
        line(axes[3, col], np.linalg.norm(wrench[:, offset:offset+3], axis=1), 'Norm', COLORS[0])
        if key in limits:
            axes[3, col].axhline(limits[key], ls='--', color='red', label='Configured software limit')
        axes[3, col].set(ylabel=f'Norm [{unit}]', xlabel='Robot elapsed time [s]');axes[3, col].legend(fontsize=8)
    save(fig, '05-wrench', 'Estimated external wrench at K frame (raw model estimate)')

    fig, axes = plt.subplots(7, 2, figsize=(13, 14), sharex=True, layout='constrained')
    for j in range(7):
        line(axes[j, 0], data['tau_J'][:, j], 'Measured tau_J', COLORS[2])
        line(axes[j, 0], data['tau_J_d'][:, j], 'SDK tau_J_d field', COLORS[1])
        line(axes[j, 1], data['tau_ext_hat_filtered'][:, j], 'Estimated external joint torque', COLORS[0])
        for ax in axes[j]:
            ax.set_ylabel(f'J{j+1} torque [Nm]')
    for ax in axes[0]:
        ax.legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel('Robot elapsed time [s]')
    save(fig, '06-torques', 'Joint torques (tau_J_d may be zero in this control mode; see notes)')

    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True, layout='constrained')
    quat = Rotation.from_matrix(actual_tcp[:, :3, :3]).as_quat()
    for i in range(1, len(quat)):
        if quat[i] @ quat[i-1] < 0:
            quat[i] *= -1
    for j, label in enumerate(('qx', 'qy', 'qz', 'qw')):
        line(axes[0], quat[:, j], label)
    axes[0].set_ylabel('TCP orientation quaternion');axes[0].legend(ncol=4)
    if 'twist_measured' in data:
        for j, name in enumerate('XYZ'):
            line(axes[1], data['twist_measured'][:, j+3], name+' measured')
            line(axes[1], data['twist_target'][:, j+3], name+' reference', style='--')
    axes[1].set_ylabel('Base angular speed [rad/s]')
    if axes[1].lines:
        axes[1].legend(ncol=3, fontsize=7)
    plans = [r for r in logs if r.get('type') in ('quintic_plan', 'quintic_fallback')]
    if plans:
        pt = (np.array([r['start_robot_ms'] for r in plans])-source['robot_ms'][0])*.001
        axes[2].plot(pt, [r['planning_ms'] for r in plans], '.', ms=2, label='Planning time')
        for p, row in zip(pt, plans):
            if row.get('limited') or row['type'] == 'quintic_fallback':
                axes[2].axvline(p, color='#cb762b', alpha=.12)
    axes[2].set_ylabel('Planning [ms]; amber = limited/fallback')
    line(axes[3], data['control_command_success_rate'], 'Robot command success rate', COLORS[2])
    axes[3].set(ylabel='Reported success rate', xlabel='Robot elapsed time [s]')
    save(fig, '07-rotation-timing', 'TCP rotation and planning / communication diagnostics')

    if inputs:
        fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True, layout='constrained')
        it = (np.array([row[0] for row in inputs])-source['robot_ms'][0])*.001
        ia = np.stack([row[1] for row in inputs])
        for axis in range(3):
            for panel, offset in enumerate((0, 3)):
                ix, iy = break_gaps(it, ia[:, axis+offset], .125)
                axes[panel].plot(ix, iy, label='XYZ'[axis], lw=.8)
        axes[0].set_ylabel('Selected translation input [-1, 1]')
        axes[1].set(ylabel='Selected rotation input [-1, 1]', xlabel='Robot elapsed time [s]')
        for ax in axes:
            ax.legend(ncol=3);ax.set_xlim(t[0], t[-1])
        save(fig, '08-input', 'Recorded SpaceMouse commands after gating / deadzone')

    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True, layout='constrained')
    tracking = np.abs(data['q_target']-data['q'])
    worst = int(np.argmax(np.nan_to_num(tracking, nan=-1.).max(axis=0)))
    for suffix, label, color in zip(('target', 'd', ''), ('Program reference', 'Internal desired', 'Measured'), COLORS):
        line(axes[0], data['q'+('_'+suffix if suffix else '')][:, worst], label, color)
        line(axes[1], data['dq'+('_'+suffix if suffix else '')][:, worst], label, color)
    line(axes[2], data['q_target'][:, worst]-data['q'][:, worst], 'Reference - measured', COLORS[0])
    line(axes[2], data['q_d'][:, worst]-data['q'][:, worst], 'Internal - measured', COLORS[2])
    for ax, unit in zip(axes, ('q [rad]', 'dq [rad/s]', 'error [rad]')):
        ax.set(ylabel=f'J{worst+1} '+unit, xlim=(max(t[0], t[-1]-3), t[-1]));ax.legend(fontsize=8)
    if limits.get('tracking_error_rad'):
        for sign in (-1, 1):
            axes[2].axhline(sign*limits['tracking_error_rad'], color='red', ls='--', lw=.7)
    axes[-1].set_xlabel('Robot elapsed time [s]')
    save(fig, '09-tracking-zoom', 'Last 3 seconds: joint with largest saved tracking error')
    pdf.close()
    notes = '\n'.join('<li>'+html.escape(note)+'</li>' for note in summary['notes'])
    sections = []
    for name, title in figures:
        encoded = base64.b64encode((output/f'{name}.png').read_bytes()).decode()
        sections.append(f'<h2>{html.escape(title)}</h2><img src="data:image/png;base64,{encoded}">')
    page = ('<!doctype html><html lang="zh"><meta charset="utf-8"><title>FR3 运动诊断</title>'
            '<style>body{max-width:1500px;margin:30px auto;padding:0 20px;font:16px system-ui;color:#203047}'
            'img{width:100%;height:auto}pre{white-space:pre-wrap;background:#f3f6f8;padding:16px}'
            'li{margin:8px 0}h2{margin-top:50px}</style><h1>FR3 运动诊断：'
            +('合成测试数据' if simulated else '真实采集记录')+'</h1>'
            '<p>橙色：程序下发的关节位置目标 / 对应 FK。紫色：机器人内部期望反馈。蓝色：实测反馈。'
            '图中未补点、未为了视觉效果平滑曲线。旧记录无法恢复未保存的 1 kHz 细节。</p>'
            '<p>文件：motion-report.pdf（全部曲线）、curves.csv（图示样本）、summary.json（统计）。</p>'
            '<pre>'+html.escape(json.dumps(summary, indent=2, ensure_ascii=False))+'</pre><ul>'+notes+'</ul>'
            +''.join(sections)+'</html>')
    (output/'index.html').write_text(page, encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path, help='Run directory or recording directory')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--model', type=Path, help='Saved model JSON for legacy logs without a trace header')
    parser.add_argument('--native-binary', type=Path, help='New wide backend for offline FK only')
    parser.add_argument('--native-dir', type=Path, default=ROOT/'runs/fr3_usb_insert')
    parser.add_argument('--start', type=float, help='Robot elapsed seconds')
    parser.add_argument('--end', type=float)
    parser.add_argument('--max-points', type=int, default=60000)
    args = parser.parse_args()
    if args.max_points < 100:
        parser.error('--max-points must be >= 100')
    summary = plot_recording(args.recording, args.output, model=args.model, binary=args.native_binary,
                             native_dir=args.native_dir, start=args.start, end=args.end, max_points=args.max_points)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
