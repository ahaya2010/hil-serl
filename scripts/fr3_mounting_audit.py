#!/usr/bin/env python3
"""Read-only administrator audit. Password is prompted locally, never persisted.

Use a deployment-local job with host, pinned TLS certificate SHA256 and output
directory. Every network request is an explicitly allowlisted GET. This script
cannot take control, upgrade, reset, configure the arm or start movement.
"""

import argparse
import base64
from datetime import datetime, timezone
import getpass
import hashlib
import http.client
import json
from pathlib import Path
import ssl
import sys


ENDPOINTS = {
    'software': '/api/system/software',
    'pending_update': '/api/system/software/update',
    'mounting': '/api/configuration/arm-mounting',
    'system': '/api/system',
    'control_token_state': '/api/system/control-token',
}


def get_json(host, fingerprint, authorization, endpoint):
    if endpoint not in ENDPOINTS.values():
        raise ValueError('Endpoint is not in the read-only allowlist')
    connection = http.client.HTTPSConnection(host, timeout=10,
                                             context=ssl._create_unverified_context())
    try:
        connection.connect()
        actual = hashlib.sha256(connection.sock.getpeercert(binary_form=True)).hexdigest()
        if actual != fingerprint:
            raise ValueError('Robot TLS certificate changed; credentials were not sent')
        connection.request('GET', endpoint,
                           headers={'Authorization': authorization, 'Accept': 'application/json'})
        response = connection.getresponse()
        if response.status != 200:
            # Do not echo a response body that could contain account details.
            raise RuntimeError(f'GET {endpoint} returned HTTP {response.status}')
        body = response.read(2_000_001)
        if len(body) > 2_000_000:
            raise ValueError('Unexpectedly large JSON response')
        result = json.loads(body)
        if not isinstance(result, dict):
            raise ValueError('Expected a JSON object')
        return result
    finally:
        connection.close()


def sanitized(name, result):
    if name == 'system':
        return {'status': result.get('status'), 'operatingMode': result.get('operatingMode'),
                'cloud_connection': result.get('cloud', {}).get('connection')}
    if name == 'control_token_state':
        return {'owner_present': bool(result.get('owner')),
                'requester_present': bool(result.get('requester')),
                'note': 'Read-only state; this audit did not request a control token.'}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    host = job['host']
    fingerprint = job['tls_certificate_sha256'].lower()
    if not host or any(c in host for c in '/@\r\n'):
        raise ValueError('Job host must be a hostname/IP, without credentials or path')
    if len(fingerprint) != 64 or any(c not in '0123456789abcdef' for c in fingerprint):
        raise ValueError('Job must contain a pinned SHA256 certificate fingerprint')
    output = Path(job['output_directory'])
    output.mkdir(parents=True, exist_ok=True)
    if not sys.stdin.isatty():
        raise ValueError('Run interactively in a local terminal; do not pipe passwords')
    print('Only GET requests will be sent. No updates, configuration writes or motion.')
    username = input('Franka Desk administrator username: ').strip()
    if not username or ':' in username:
        raise ValueError('Invalid administrator username')
    password = getpass.getpass('Franka Desk password (hidden; not saved): ')
    authorization = 'Basic ' + base64.b64encode(f'{username}:{password}'.encode()).decode()
    del password
    summary = {'time_utc': datetime.now(timezone.utc).isoformat(), 'read_only': True,
               'motion_sent': False, 'configuration_written': False, 'results': {}}
    try:
        for name, endpoint in ENDPOINTS.items():
            try:
                value = sanitized(name, get_json(host, fingerprint, authorization, endpoint))
                (output / f'{name}.json').write_text(json.dumps(value, indent=2) + '\n')
                summary['results'][name] = {'ok': True}
                print(f'{name}: read successfully')
            except (OSError, ValueError, RuntimeError, http.client.HTTPException) as error:
                summary['results'][name] = {'ok': False, 'error': str(error)}
                print(str(error))
                if name == 'software':
                    break  # Do not retry credentials or repeatedly hit authenticated endpoints.
    finally:
        del authorization
        summary['ok'] = len(summary['results']) == len(ENDPOINTS) and all(
            item['ok'] for item in summary['results'].values())
        (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Audit saved: {output / "summary.json"}')
    return 0 if summary['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
