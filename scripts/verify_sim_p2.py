"""P2 implementation behind verify_sim.py: frozen task and independent seeds."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    args.run_dir.mkdir(parents=True, exist_ok=False)
    out = args.run_dir.resolve()
    os.environ['MUJOCO_GL'] = args.render_backend
    from nubelax_sim.insertion_env import NubelaXSimEnv, DEFAULT_CONFIG
    from nubelax_sim.expert import oracle_action
    from nubelax.policy_schema import ACTION_SCALE, fixture_transform, transform_point
    from scipy.spatial.transform import Rotation
    from PIL import Image
    import imageio.v2 as imageio

    report = {'phase':'P2','status':'failed','started_utc':datetime.now(timezone.utc).isoformat(),
              'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'checks':{},'episodes':[], 'negative_cases':[],
              'expert':'Privileged geometric controller; not a learned policy or demonstration dataset'}
    started = time.monotonic()
    env = None

    def summarize(info, steps, reward, terminated, truncated):
        return {'steps':steps, 'reward':reward,'terminated':terminated,'truncated':truncated,
                **{k:info[k] for k in ('seed','episode_id','succeed','termination_reason','geometry',
                                       'success_hold_s','peak_force','randomization','masks','dones')}}

    def action_to(target, speed=.2):
        p,r = env.physics.controller.pose()
        target_r = fixture_transform(env.config)[:3,:3] @ Rotation.from_euler('x',np.pi).as_matrix()
        return np.r_[np.clip((target-p)/ACTION_SCALE[:3],-speed,speed),
                     np.clip(Rotation.from_matrix(target_r @ r.T).as_rotvec()/ACTION_SCALE[3:],-.2,.2)]

    try:
        subprocess.run([sys.executable,str(ROOT/'scripts/fetch_sim_assets.py'),'--check-only'],check=True)
        env = NubelaXSimEnv(render_backend=args.render_backend,
                           render_mode='human' if args.render_backend == 'glfw' else 'rgb_array')
        report['config'] = env.config
        report['mujoco_version'] = env.physics.mj.__version__
        report['config_sha256'] = env.config_sha256
        (out/'config.json').write_text(DEFAULT_CONFIG.read_text())
        (out/'scene.xml').write_text(env.physics.scene_xml)
        a, ai = env.reset(seed=123)
        b, bi = env.reset(seed=123)
        np.testing.assert_array_equal(a['state'], b['state'])
        assert ai['randomization'] == bi['randomization']
        pixel_delta = max(int(np.abs(a[k].astype(int)-b[k].astype(int)).max()) for k in ('wrist_1','wrist_2'))
        assert pixel_delta <= 1
        report['checks']['reset_reproducibility'] = {'state_exact':True,'max_rgb_lsb_difference':pixel_delta}
        initial_calibration = env.camera_calibration()
        (out/'camera_calibration.json').write_text(json.dumps(initial_calibration,indent=2)+'\n')
        # Single correction, same clipped action as the actual controller command.
        env.set_intervention([2,0,0,0,0,0],source='scripted')
        _,_,_,_,info = env.step(np.zeros(6))
        np.testing.assert_array_equal(info['intervene_action'], info['executed_action'])
        _,_,_,_,info = env.step(np.zeros(6))
        assert 'intervene_action' not in info
        report['checks']['intervention_one_shot'] = True
        count, physical_steps = 0, 0
        rows = []
        with imageio.get_writer(out/'l1-seed0.mp4',fps=20,codec='libx264',quality=7) as video:
            for seed in range(args.episodes):
                obs,info = env.reset(seed=seed)
                if seed == 0:
                    for key in ('wrist_1','wrist_2'):
                        Image.fromarray(env.physics.render_camera(key)).save(out/f'{key}-reset.png')
                for step in range(200):
                    proposed = oracle_action(env)
                    obs,reward,terminated,truncated,info = env.step(proposed)
                    assert env.observation_space.contains(obs)
                    assert all(np.isfinite(value).all() for value in obs.values())
                    assert np.all(np.abs(info['executed_action']) <= 1)
                    assert info['action_timestamp_ns'] < info['observation_timestamp_ns']
                    assert info['camera_timestamp_ns']['wrist_1'] == info['observation_timestamp_ns']
                    count += 1; physical_steps += info['substeps']
                    rows.append(np.r_[seed,step,info['simulation_time'],obs['state'][0],
                                      info['executed_action'],reward,int(terminated),int(truncated)])
                    if seed == 0:
                        video.append_data(np.concatenate([env.physics.render_camera(k) for k in ('wrist_1','wrist_2')],axis=1))
                    if terminated or truncated: break
                report['episodes'].append(summarize(info,step+1,reward,terminated,truncated))
                print(f"seed={seed} steps={step+1} reason={info['termination_reason']} depth={info['geometry']['depth_m']:.6f}",flush=True)
                if seed == 0:
                    for key in ('wrist_1','wrist_2'):
                        Image.fromarray(env.physics.render_camera(key)).save(out/f'{key}-end.png')
        rate = sum(e['succeed'] for e in report['episodes']) / args.episodes
        report['checks']['l1_expert'] = {'seeds':list(range(args.episodes)),'success_rate':rate,
                                       'policy_steps':count,'physics_substeps':physical_steps}
        assert count >= args.steps, 'Insufficient transitions for requested stability minimum'
        assert rate >= .90, 'L1 diagnostic expert below required 90%'
        np.savez_compressed(out/'rollouts.npz', transitions=np.asarray(rows))
        for case in ('above','shallow','outside','through_wall','over_force','stagnation'):
            offset = .014 if case in ('outside','through_wall','over_force','stagnation') else 0.
            env.reset(seed=100, options={'tip_offset':[offset,0,0],'orientation_offset':[0,0,0]})
            wall_ids = [env.physics.model.geom(f'hole_wall_{i}').id for i in range(env.config['wall_segments'])]
            types = env.physics.model.geom_contype.copy()
            affinity = env.physics.model.geom_conaffinity.copy()
            if case == 'through_wall':
                # Isolated fault injection: verify geometric rejection with collision disabled.
                env.physics.model.geom_contype[wall_ids] = 0
                env.physics.model.geom_conaffinity[wall_ids] = 0
            try:
                for step in range(200):
                    target = np.array(env.config['hole_center']) + [offset,0,.01 if case=='shallow' else .0045]
                    action = np.zeros(6) if case=='above' else action_to(target)
                    if case=='over_force': action[2] = -1.
                    if case=='stagnation' and step >= 110: action[2] = -.8
                    _,reward,terminated,truncated,info = env.step(action)
                    assert reward == 0 and not info['succeed'], (case,info)
                    if terminated or truncated: break
                result = summarize(info,step+1,reward,terminated,truncated)
                result['case'] = case
                result['fault_injected'] = case=='through_wall'
                report['negative_cases'].append(result)
                if case in ('above','shallow'): assert truncated and info['masks'] == 1.
                if case=='through_wall': assert info['termination_reason']=='invalid_geometry'
                if case=='over_force': assert info['termination_reason']=='force_limit'
                if case=='stagnation': assert info['termination_reason']=='stagnation', info
                print('negative',case,info['termination_reason'],flush=True)
            finally:
                env.physics.model.geom_contype[:] = types
                env.physics.model.geom_conaffinity[:] = affinity
        report['checks']['negative_cases'] = True
        env.close(); env=None
        for _ in range(3):
            reopened=NubelaXSimEnv(render_backend=args.render_backend)
            try: reopened.reset(seed=0)
            finally: reopened.close()
            assert not reopened.physics._renderers
        report['checks']['resource_reopen_cycles'] = 3
        report['status']='passed'
    except Exception:
        report['traceback']=traceback.format_exc();traceback.print_exc()
    finally:
        if env is not None: env.close()
        report['seconds']=time.monotonic()-started
        report['finished_utc']=datetime.now(timezone.utc).isoformat()
        report['artifact_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='report.json'}
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return 0 if report['status']=='passed' else 1
