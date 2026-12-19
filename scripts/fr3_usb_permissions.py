#!/usr/bin/env python3
"""Grant local access to attached D405, ZED Mini and SpaceMouse devices.

Run explicitly with sudo and --user. Does not edit groups, networking
or unrelated HID devices. --install-rules additionally installs narrow uaccess
rules for future plugs; otherwise unplugging removes the device-node ACLs.
"""

import argparse
import os
from pathlib import Path
import pwd
import stat
import subprocess


def targets():
    found = set()
    for node in Path('/sys/class/hidraw').glob('hidraw*'):
        uevent = (node / 'device/uevent').read_text()
        if any(value in uevent for value in (
                'HID_ID=0003:0000256F:0000C63A',
                'HID_ID=0003:0000256F:0000C652',
                'HID_ID=0003:00002B03:0000F681')):
            found.add(Path('/dev') / node.name)
    for device in Path('/sys/bus/usb/devices').glob('*'):
        if not (device / 'idVendor').is_file():
            continue
        if ((device / 'idVendor').read_text().strip(),
                (device / 'idProduct').read_text().strip()) in (
                    ('8086','0b5b'),('2b03','f681'),('2b03','f682')):
            bus, number = (int((device / name).read_text()) for name in ('busnum', 'devnum'))
            found.add(Path(f'/dev/bus/usb/{bus:03d}/{number:03d}'))
    return sorted(found)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--user', required=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--install-rules', action='store_true', help='Also persist uaccess rules for these exact device IDs')
    args = parser.parse_args()
    uid = pwd.getpwnam(args.user).pw_uid
    if uid == 0:
        parser.error('Select a non-root user')
    if not args.dry_run and os.geteuid() != 0:
        parser.error('Run with sudo, or use --dry-run to list exact devices')
    if args.install_rules:
        rules = '# FR3 camera/SpaceMouse access for the active local desktop session.\n'
        for subsystem,vendor,product in [('usb','8086','0b5b'),('usb','2b03','f681'),
                ('usb','2b03','f682'),('hidraw','2b03','f681'),('hidraw','256f','c63a'),
                ('hidraw','256f','c652')]:
            attribute = 'ATTR' if subsystem=='usb' else 'ATTRS'
            rules += (f'SUBSYSTEM=="{subsystem}", {attribute}{{idVendor}}=="{vendor}", '
                      f'{attribute}{{idProduct}}=="{product}", TAG+="uaccess"\n')
        target=Path('/etc/udev/rules.d/70-fr3-usb-access.rules')
        if target.exists() and target.read_text()!=rules:
            raise RuntimeError(f'Refusing to overwrite different rules: {target}')
        print(f'Install {target}')
        if not args.dry_run:
            target.write_text(rules)
            target.chmod(0o644)
            subprocess.run(['udevadm','control','--reload-rules'],check=True)
    for target in targets():
        if target.is_symlink() or not stat.S_ISCHR(target.stat().st_mode):
            raise RuntimeError(f'Unexpected device node: {target}')
        command = ['setfacl', '-m', f'u:{uid}:rw', str(target)]
        print(' '.join(command))
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
