#!/usr/bin/env python3
"""Validate the shared offline policy contract in an isolated process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-policy', action='store_true', help='Also build existing SAC on CUDA from both backend specs')
    parser.add_argument('--schema', type=Path, required=True)
    parser.add_argument('--fixtures', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(FR3_POLICY_SCHEMA=str(args.schema.resolve()), FR3_CONTRACT_FIXTURES=str(args.fixtures.resolve()),
               PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests',
                             '-p', 'test_policy_contract.py', '-v'], cwd=ROOT, env=env,
                            capture_output=True, text=True)
    (args.run_dir / 'tests.log').write_text(result.stdout + result.stderr)
    report = {'status': 'passed' if result.returncode == 0 else 'failed',
              'timestamp_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'Offline shared conversion only, no hardware validation',
              'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.schema,args.fixtures)}}
    if args.check_policy and result.returncode == 0:
        try:
            os.environ['JAX_PLATFORMS'] = 'cuda'
            os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
            from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
            configure_tensorflow_cpu()
            import jax
            import numpy as np
            from serl_launcher.utils.launcher import make_sac_pixel_agent
            sys.path.insert(0, str(ROOT / 'examples'))
            from experiments.mappings import CONFIG_MAPPING
            from nubelax.fr3_env import FR3PreheldEnv
            fixture = json.loads(args.fixtures.read_text())
            raw = fixture['raw']
            raw['images'] = {k: np.full((128,128,3),v,np.uint8) for k,v in fixture['raw_image_colors'].items()}
            observation, _ = FR3PreheldEnv.convert_observation(raw)
            report['policy_checks'] = {}
            for name in ('nubelax_sim','fr3_preheld'):
                config = CONFIG_MAPPING[name]()
                env_spec = config.get_environment(fake_env=True)
                agent = make_sac_pixel_agent(seed=42,sample_obs=env_spec.observation_space.sample(),
                                            sample_action=env_spec.action_space.sample(),
                                            image_keys=config.image_keys,encoder_type=config.encoder_type)
                action = np.asarray(agent.sample_actions(observation,seed=jax.random.PRNGKey(42)))
                assert env_spec.action_space.contains(action) and np.isfinite(action).all()
                report['policy_checks'][name] = {'action':action.tolist(),'factory':'make_sac_pixel_agent'}
                env_spec.close()
            report['devices'] = [d.device_kind for d in jax.devices()]
        except Exception:
            report['status'] = 'failed'
            report['traceback'] = traceback.format_exc()
            traceback.print_exc()
    (args.run_dir / 'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(result.stdout + result.stderr)
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
