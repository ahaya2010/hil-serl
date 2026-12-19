#!/usr/bin/env python3
"""B-arm commissioning launcher. Defaults to read-only; uses local deployment files."""

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import ssl
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def robot_get(host, fingerprint, path):
    if path not in ('/api/system', '/api/fci', '/api/configuration/arm-mounting',
                    '/api/safety/recovery'):
        raise ValueError('Only commissioning GET endpoints are permitted')
    connection = http.client.HTTPSConnection(
        host, timeout=5, context=ssl._create_unverified_context())
    try:
        connection.connect()
        actual = hashlib.sha256(connection.sock.getpeercert(binary_form=True)).hexdigest()
        if actual != fingerprint:
            raise ValueError('Robot certificate changed; recheck deployment identity')
        connection.request('GET', path)
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f'{path}: HTTP {response.status}')
        body = response.read(2_000_001)
        if len(body) > 2_000_000:
            raise ValueError('Unexpectedly large robot response')
        return json.loads(body)
    finally:
        connection.close()


def validate_identity(job, system, mounting, fci, recovery):
    if system.get('controlSerialNumber') != job['control_serial']:
        raise ValueError('Wrong robot: control serial does not match B-arm deployment')
    if system.get('status') != 'Started':
        raise ValueError('Robot is not started')
    if system.get('operatingMode', {}).get('status') != 'Execution' or fci.get('status') != 'Active':
        raise ValueError('B arm needs Execution mode and active FCI; no automatic activation')
    if recovery:
        raise ValueError('Robot needs recovery; no automatic recovery is performed')
    expected = job['mounting_rpy_rad']
    actual = mounting.get('orientation', {})
    if any(not np.isfinite(actual.get(k, np.nan)) or
           abs(actual[k] - expected[k]) > 1e-6 for k in ('roll', 'pitch', 'yaw')):
        raise ValueError('Mounting orientation differs from reviewed right-arm mounting')


def validate_state(state, limits):
    if state['server_version'] != 10 or state['model_description'] != limits['expected_robot_model']:
        raise ValueError('Robot protocol/model changed; revalidate the deployment')
    if state['has_errors'] or state['robot_mode'] != 1:
        raise ValueError('Robot must be error-free and Idle before starting')
    for source, target in (('m_ee_kg', 'expected_m_ee_kg'), ('m_load_kg', 'expected_m_load_kg'),
                           ('F_T_EE', 'F_T_EE'), ('EE_T_K', 'EE_T_K'),
                           ('F_x_Cee', 'F_x_Cee'), ('F_x_Cload', 'F_x_Cload'),
                           ('I_ee', 'I_ee'), ('I_load', 'I_load')):
        if not np.allclose(state[source], limits[target], atol=1e-6, rtol=0):
            raise ValueError(f'Payload/TCP changed: {source}')
    q, dq = np.asarray(state['q']), np.asarray(state['dq'])
    if (not np.isfinite(q).all() or not np.isfinite(dq).all() or
            np.max(np.abs(dq)) > .01 or np.any(q < limits['q_min']) or
            np.any(q > limits['q_max'])):
        raise ValueError('Robot moving or outside reviewed joint bounds')
    wrench = np.asarray(state['K_F_ext_hat_K'])
    if (not np.isfinite(wrench).all() or
            np.linalg.norm(wrench[:3]) > limits['force_limit_N'] / 2 or
            np.linalg.norm(wrench[3:]) > limits['torque_limit_Nm'] / 2):
        raise ValueError('Static wrench baseline too large; inspect payload/mounting/contact')
    pose = np.asarray(state['O_T_EE']).reshape(4, 4, order='F')
    tcp = pose @ np.asarray(limits['EE_T_TCP']).reshape(4, 4, order='F')
    reference = np.asarray(limits['reviewed_reference_pose']).reshape(4, 4, order='F')
    angle = np.arccos(np.clip((np.trace(reference[:3, :3].T @ tcp[:3, :3]) - 1) / 2, -1, 1))
    if (not np.isfinite(tcp).all() or
            np.linalg.norm(tcp[:3, 3] - reference[:3, 3]) > limits['reviewed_workspace_radius_m'] or
            angle > limits['reviewed_workspace_angle_rad'] or
            np.any(tcp[:3, 3] < limits['workspace_low']) or
            np.any(tcp[:3, 3] > limits['workspace_high'])):
        raise ValueError('Outside the fixed reviewed workspace; restarting does not recenter it')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, default=ROOT/'configs/local/franka_b_teleop.json')
    parser.add_argument('--seconds', type=float, default=60)
    parser.add_argument('--motion-mode', choices=('translation', 'rotation', 'all'), default='translation')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--hold-only', action='store_true')
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or not 0 < args.seconds <= 600:
        parser.error('--seconds must be in (0, 600]')
    if args.hold_only and not args.execute:
        parser.error('--hold-only requires --execute')
    job = json.loads(args.job.read_text())
    host = (ROOT/job['host_file']).read_text().strip()
    if not host or any(c in host for c in '/@\r\n'):
        raise ValueError('Invalid deployment host')
    if os.environ.get('FR3_ROBOT_HOST', host) != host:
        raise ValueError('FR3_ROBOT_HOST conflicts with the B-arm host file')
    limits_path, config_path = ROOT/job['limits'], ROOT/job['acquisition']
    limits = json.loads(limits_path.read_text())
    config = json.loads(config_path.read_text())
    if args.execute:
        if not (limits.get('reviewed') and job.get('gravity_checked') and job.get('workspace_reviewed')):
            raise ValueError('B-arm limits, gravity and workspace need onsite review')
        if not args.hold_only and not job.get('commissioning_ready'):
            raise ValueError('Complete the zero-input commissioning check first')
    fingerprint = job['tls_certificate_sha256']
    reads = [robot_get(host, fingerprint, path) for path in
             ('/api/system', '/api/configuration/arm-mounting', '/api/fci', '/api/safety/recovery')]
    validate_identity(job, *reads)
    environment = os.environ.copy()
    environment['FR3_ROBOT_HOST'] = host
    runtime = ROOT/job['native_dir']
    probe = subprocess.run([str(runtime/'native/fr3_usb_bridge'), '--inspect'], env=environment,
                           capture_output=True, text=True, timeout=15)
    if probe.returncode:
        raise RuntimeError(probe.stderr.strip())
    state = json.loads(probe.stdout)
    validate_state(state, limits)
    import pylibfranka
    gripper = pylibfranka.Gripper(host)
    width = gripper.read_once().width
    del gripper
    if not np.isfinite(width) or abs(width - config['gripper_width_m']) > .002:
        raise ValueError('Gripper width changed; recheck envelope and fixed-width configuration')
    # No side effects were issued to either arm. Only B receives control below.
    output = ROOT/'runs/franka_b_commissioning'/f'teleop-{time.time_ns()}'
    output.mkdir()
    (output/'preflight.json').write_text(json.dumps(dict(
        state=state, gripper_width_m=width, control_serial=job['control_serial'],
        source_note='A-arm camera is an auxiliary view, not B-arm wrist imagery.'), indent=2)+'\n')
    print('B臂身份、安装角度、载荷、固定工作空间和静态力矩检查通过。', flush=True)
    print('相机：A臂末端相机借用画面 + ZED Mini；仅调试，不能作为B臂腕部训练数据。', flush=True)
    print('限速5 mm/s、0.005 rad/s；固定验收区域半径20 mm、姿态范围3°；力5 N、力矩2 Nm。', flush=True)
    command = [sys.executable, str(ROOT/'scripts/record_fr3_usb.py'), '--config', str(config_path),
               '--limits', str(limits_path), '--native-dir', str(runtime), '--output', str(output/'recording'),
               '--seconds', str(args.seconds), '--motion-mode', args.motion_mode]
    if args.execute:
        command.append('--execute')
    if args.hold_only:
        command.append('--hold-only')
    return subprocess.run(command, env=environment).returncode


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (Exception, KeyboardInterrupt) as error:
        print(f'B臂启动/运行终止：{error}', file=sys.stderr)
        raise SystemExit(1)
