#!/usr/bin/env python3
"""Fetch only the pinned FR3 assets and verify every file against source.json."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'serl_robot_infra/nubelax_sim/assets'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((ASSETS / 'source.json').read_text())

    def fetch(item):
        name, entry = item
        path = ASSETS / manifest['model'] / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256']:
            return
        if args.check_only:
            raise ValueError(f'Missing or changed asset: {path}')
        url = (f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/"
               f"{manifest['commit']}/{manifest['model']}/{name}")
        with urllib.request.urlopen(url, timeout=90) as response:
            data = response.read()
        if len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError(f'Asset checksum mismatch: {name}')
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.download')
        temporary.write_bytes(data)
        temporary.replace(path)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, manifest['files'].items()))
    print(f"Verified {len(manifest['files'])} assets at {manifest['commit']}")


if __name__ == '__main__':
    main()
