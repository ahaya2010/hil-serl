#!/usr/bin/env python3
"""Compile against project-local official libfranka/dependency packages."""

import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def build(directory, source, output):
    directory = directory.resolve()
    include = [directory/'libfranka-root/usr/include', directory/'deps-root/usr/include',
               directory/'deps-root/usr/include/eigen3']
    if not all(path.is_dir() for path in include):
        raise RuntimeError('Extract pinned libfranka, Eigen and nlohmann-json development packages first')
    library = [directory/'libfranka-root/usr/lib',directory/'deps-root/usr/lib/x86_64-linux-gnu',
               directory/'deps-root/lib/x86_64-linux-gnu']
    output.parent.mkdir(parents=True,exist_ok=True)
    command=['g++','-std=c++17','-O2','-pthread','-Wall','-Wextra','-Wpedantic',
             *['-I'+str(path) for path in include],str(source),'-o',str(output),'-Wl,--disable-new-dtags']
    for path in library:
        command += ['-L'+str(path),'-Wl,-rpath,'+str(path),'-Wl,-rpath-link,'+str(path)]
    subprocess.run([*command,'-lfranka'],check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=ROOT/'runs/fr3_usb_insert')
    parser.add_argument('--test',action='store_true')
    args=parser.parse_args()
    source=ROOT/('tests/test_fr3_usb_native.cpp' if args.test else 'serl_robot_infra/usb_insertion/native_bridge.cpp')
    output=args.directory/'native'/('test_fr3_usb_native' if args.test else 'fr3_usb_bridge')
    build(args.directory,source,output)
    if args.test:
        subprocess.run([str(output.resolve())],check=True)
