"""Import committed episodes by hard link, preserving labels and file identities."""
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path

from .episodes import FOLDERS, SCHEMAS, check_buffer_contract, file_hash
from usb_insertion.recording import _sync_directory


def import_pool(source, destination, *, execute=False):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or not (source / 'commits').is_dir():
        raise ValueError('Require a distinct committed source pool')
    if not destination.is_dir():
        raise ValueError('Destination pool must already exist')
    if (destination / 'view.json').exists():
        raise ValueError('Cannot import into a frozen training view')
    planned, skipped, created = [], [], []
    with ExitStack() as stack:
        # Same lock used by recording exports; fail promptly if a writer is active.
        for directory in sorted((source, destination)):
            lock = stack.enter_context((directory / '.writer.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contracts = set()
        for marker in sorted((source / 'commits').glob('*.json')):
            raw = marker.read_bytes()
            manifest = json.loads(raw)
            eid = manifest['episode_id']
            if (marker.stem != eid or Path(eid).name != eid
                    or manifest['schema'] not in SCHEMAS):
                raise ValueError('Invalid commit identity')
            contracts.add(manifest['contract_sha256'])
            target_marker = destination / 'commits' / marker.name
            if target_marker.exists() and target_marker.read_bytes() != raw:
                raise ValueError('Conflicting existing episode: ' + eid)
            files = []
            for folder in FOLDERS:
                record = manifest['buffers'][folder]
                relative = Path(record['file'])
                if (relative.is_absolute() or '..' in relative.parts
                        or len(relative.parts) != 2 or relative.parts[0] != folder):
                    raise ValueError('Unsafe buffer file path')
                original = (source / relative).resolve(strict=True)
                target = destination / relative
                if file_hash(original) != record['sha256']:
                    raise ValueError('Source buffer hash mismatch: ' + eid)
                if target.exists():
                    if file_hash(target) != record['sha256']:
                        raise ValueError('Destination buffer hash mismatch: ' + eid)
                elif target_marker.exists():
                    raise ValueError('Existing commit has missing buffer: ' + eid)
                elif original.stat().st_dev != destination.stat().st_dev:
                    raise ValueError('Hard-link import requires the same filesystem')
                files.append((original, target))
            if target_marker.exists():
                skipped.append(eid)
            else:
                planned.append((eid, marker, target_marker, files))
        if len(contracts) != 1:
            raise ValueError('Source must have exactly one data contract')
        check_buffer_contract(destination, next(iter(contracts)))
        if execute:
            (destination / 'commits').mkdir(exist_ok=True)
            for eid, marker, target_marker, files in planned:
                for original, target in files:
                    target.parent.mkdir(exist_ok=True)
                    if not target.exists():
                        os.link(original, target)
                    _sync_directory(target.parent)
                # Publish exact commit bytes only after all data files are present.
                temp = target_marker.with_suffix('.importing')
                with temp.open('xb') as stream:
                    stream.write(marker.read_bytes())
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp, target_marker)
                _sync_directory(target_marker.parent)
                created.append(eid)
    return dict(source=str(source), destination=str(destination), executed=execute,
                planned=[e[0] for e in planned], imported=created, unchanged=skipped,
                data_storage='hard_links_no_image_copy', source_removed=False)
