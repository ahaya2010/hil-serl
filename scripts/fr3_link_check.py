#!/usr/bin/env python3
"""Bounded ICMP/counter check. No FCI, cameras, robot motion or NIC changes."""

import argparse
from datetime import datetime
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))

from usb_insertion.recording import atomic_json
from usb_insertion.session_lock import hardware_session
from usb_insertion.sources import network_report, network_snapshot


def assess_ping(output, returncode, network):
    """Persist numeric summaries only; raw ping output can include deployment IPs."""
    summary = re.search(r'(\d+) packets transmitted, (\d+) (?:packets )?received,.*?'
                        r'([\d.]+)% packet loss', output)
    rtt = re.search(r'(?:rtt|round-trip) min/avg/max/(?:mdev|stddev) = '
                    r'([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms', output)
    reasons = []
    transmission = None
    if summary:
        sent, received = int(summary[1]), int(summary[2])
        transmission = dict(transmitted=sent, received=received,
                            loss_percent_reported=float(summary[3]))
        if sent <= 0 or received != sent or transmission['loss_percent_reported'] != 0:
            reasons.append('packet_loss_or_invalid_counts')
    else:
        reasons.append('missing_ping_summary')
    timing = dict(zip(('min', 'avg', 'max', 'mdev'), map(float, rtt.groups()))) if rtt else None
    if timing is None:
        reasons.append('missing_rtt_summary')
    elif timing['max'] >= 1.:
        reasons.append('observed_icmp_rtt_at_least_1_ms')
    if returncode != 0:
        reasons.append('ping_nonzero_exit')
    if not network.get('comparable'):
        reasons.append('interface_counters_unverified')
    else:
        for key, value in network['delta'].items():
            if key != 'rx_packets' and value > 0:
                reasons.append(f'{key}_increased')
    return dict(basic_link_check_passed=not reasons, reasons=reasons,
                transmission=transmission, rtt_ms=timing,
                fci_control_validated=False, robot_control_opened=False,
                network_settings_changed=False, network=network,
                note='50 Hz ICMP baseline only; a pass does not certify 1 kHz FCI control.')


def check_link(host, seconds):
    before = network_snapshot()
    if not before.get('available'):
        raise RuntimeError('Cannot determine robot interface/counters; check local host configuration')
    started = time.monotonic()
    # Keep probe traffic on the interface whose counters are being compared.
    command = ['/usr/bin/ping', '-4', '-n', '-q', '-I', before['interface'],
               '-c', str(int(seconds*50)), '-i', '.02', '-W', '1',
               '-w', str(math.ceil(seconds)+2), str(host)]
    try:
        process = subprocess.run(command, capture_output=True, text=True,
                                 env={**os.environ, 'LC_ALL': 'C'}, timeout=seconds+5)
        output, returncode = process.stdout, process.returncode
    except subprocess.TimeoutExpired:
        output, returncode = '', -1
    after = network_snapshot()
    result = assess_ping(output, returncode, network_report(before, after))
    result.update(duration_s=time.monotonic()-started, interface=before['interface'],
                  checked_at=datetime.now().astimezone().isoformat())
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=20., help='1..60 seconds, default 20')
    parser.add_argument('--output', type=Path, help='New result directory; never overwrites')
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or not 1 <= args.seconds <= 60:
        parser.error('--seconds must be finite and between 1 and 60')
    host_text = os.environ.get('FR3_ROBOT_HOST')
    if not host_text:
        host_file = ROOT/'configs/local/fr3_usb_host.txt'
        host_text = host_file.read_text().strip() if host_file.is_file() else ''
    try:
        host = ipaddress.IPv4Address(host_text)
    except ipaddress.AddressValueError:
        parser.error('Set numeric IPv4 FR3_ROBOT_HOST or configs/local/fr3_usb_host.txt')
    os.environ['FR3_ROBOT_HOST'] = str(host)
    output = args.output or ROOT/'runs/fr3_link_check'/f'{datetime.now():%Y%m%d-%H%M%S}-{time.time_ns()}'
    # Share the recorder lock: do not add probe traffic to a live demonstration.
    with hardware_session(ROOT/'runs/.fr3-acquisition.lock'):
        output.mkdir(parents=True, exist_ok=False)
        print(f'正在检查机器人网口，约 {args.seconds:g} 秒；不启动机械臂或相机。', flush=True)
        report = check_link(host, args.seconds)
        atomic_json(output/'report.json', report)
    print(json.dumps(report, indent=2))
    print(f'结果: {output.resolve()}/report.json', flush=True)
    print('基础链路检查通过；尚未验证 1 kHz 控制。' if report['basic_link_check_passed'] else
          '基础链路检查未通过；先处理丢包、网口错误或延迟，再做遥操作验收。', flush=True)
    return 0 if report['basic_link_check_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
