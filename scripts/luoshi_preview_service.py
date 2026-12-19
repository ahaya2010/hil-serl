#!/usr/bin/env python3
"""Camera-only persistent preview. Never connects to a robot."""
import argparse
import os
from pathlib import Path
from luoshi_env.session_config import load
from luoshi_env.preview_service import serve

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--camera', default='wrist_left')
    parser.add_argument('--port', type=int, default=39206)
    args = parser.parse_args()
    spec = load(args.config)['cameras'][args.camera]
    if spec['kind'] != 'realsense':
        raise ValueError('Persistent idle preview currently supports RealSense only')
    serve(spec, os.environ[spec['serial_env']], args.port)
