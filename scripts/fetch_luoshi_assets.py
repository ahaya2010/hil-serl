#!/usr/bin/env python3
"""Download pinned official AR5, gripper and camera assets; verify every hash."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

ASSETS = Path(__file__).resolve().parents[1] / 'serl_robot_infra/luoshi_sim/assets'


def verify_assets(download=False):
    manifest = json.loads((ASSETS / 'source.json').read_text())

    def fetch(item):
        name, entry = item
        path = ASSETS / 'cache' / name
        def valid(data):
            return len(data) == entry['bytes'] and hashlib.sha256(data).hexdigest() == entry['sha256']
        if path.exists() and valid(path.read_bytes()):
            return
        if not download:
            raise ValueError(f'Missing/changed asset: {path}; run scripts/fetch_luoshi_assets.py')
        url = entry.get('url') or f"https://raw.githubusercontent.com/RokaeRobot/rokae_ros2/{manifest['commit']}/{name}"
        data = urllib.request.urlopen(url, timeout=120).read()
        if data.startswith(b'version https://git-lfs'):
            url = url.replace('raw.githubusercontent.com', 'media.githubusercontent.com/media')
            data = urllib.request.urlopen(url, timeout=120).read()
        if not valid(data):
            raise ValueError(f'Checksum mismatch: {name}')
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.download')
        temporary.write_bytes(data)
        temporary.replace(path)

    files = dict(manifest['files'])
    peripherals = ASSETS / 'peripherals_source.json'
    if peripherals.exists():
        files.update(json.loads(peripherals.read_text())['files'])
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, files.items()))
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    manifest = verify_assets(download=not args.check_only)
    peripheral_count = len(json.loads((ASSETS / 'peripherals_source.json').read_text())['files'])
    print(f"Verified {len(manifest['files'])} AR5 + {peripheral_count} peripheral files; "
          f"versions pinned in source.json and peripherals_source.json")
