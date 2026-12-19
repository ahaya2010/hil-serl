#!/usr/bin/env python3
"""Show continuous known-fixture approach -> checkpoint policy, without hardware."""

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from luoshi_mujoco import configure_jax, load_policy, policy_action, simulation
from luoshi_sim.approach import FixtureApproach, handoff_measurements, initialize_ready
from luoshi_sim.data import digest
from luoshi_sim.env import identity


def frame(env, observation, phase):
    top = np.concatenate([env.render('overview',640,480), env.render('closeup',640,480)],axis=1)
    panels = []
    for key, width in zip(env.image_keys, (426,426,428)):
        panel = cv2.resize(observation[key][0], (width,240), interpolation=cv2.INTER_NEAREST)
        cv2.putText(panel, key+' / POLICY RGB', (8,23), cv2.FONT_HERSHEY_SIMPLEX,.5,(255,210,20),1)
        panels.append(panel)
    picture = np.concatenate([top,np.concatenate(panels,axis=1)],axis=0)
    g=env.geometry()
    cv2.putText(picture, f'{phase} | tip gap {-g["depth_m"]*1000:.1f} mm | lateral {g["lateral_m"]*1000:.2f} mm',
                (12,26),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,200,30),2)
    cv2.putText(picture, 'SIM ONLY | approach: known fixture, not visual servo | overview/closeup: display only',
                (12,51),cv2.FONT_HERSHEY_SIMPLEX,.5,(230,230,230),1)
    return picture


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=9000)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    configure_jax()
    env=simulation('table72',max_steps=500)
    try:
        agent=load_policy(args.checkpoint,env)
        obs=initialize_ready(env,args.seed)
        approach=FixtureApproach()
        records, states, actions, joints = [], [obs['state']], [], [env.data.qpos.copy()]
        gate, switch_step=None,None
        with imageio.get_writer(args.output/'staged-rollout.mp4',fps=20,codec='libx264',quality=8) as writer:
            for step in range(env.max_steps):
                if not approach.complete:
                    action=approach.action(env)
                    if approach.complete:
                        gate=handoff_measurements(env)
                        assert gate['passed']
                        switch_step=step
                        imageio.imwrite(args.output/'handoff.png',frame(env,obs,'HANDOFF'))
                phase='policy' if approach.complete else 'fixture_approach'
                if approach.complete:
                    action=policy_action(agent,obs,env)
                picture=frame(env,obs,phase)
                if step==0:
                    imageio.imwrite(args.output/'ready.png',picture)
                writer.append_data(picture)
                obs,reward,term,trunc,info=env.step(action)
                states.append(obs['state']);actions.append(info['executed_action']);joints.append(env.data.qpos.copy())
                records.append(dict(step=step,phase=phase,reward=float(reward),geometry=info['geometry'],
                                    force_n=info['peak_contact_force_n'],failure=info['failure']))
                if term or trunc:
                    break
            picture=frame(env,obs,'SUCCESS' if info['success'] else 'FAILED')
            imageio.imwrite(args.output/'final.png',picture)
            for _ in range(20):writer.append_data(picture)
        np.savez_compressed(args.output/'diagnostic-trace.npz',obs_state=np.asarray(states),
                            actions=np.asarray(actions),qpos=np.asarray(joints),
                            phases=np.asarray([r['phase'] for r in records]))
        report=dict(status='passed' if info['success'] and gate else 'failed',identity=identity('table72'),
                    checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=digest(args.checkpoint/'state.msgpack'),
                    seed=args.seed,approach_source='known fixed fixture pose / simulation truth',
                    human_participated=False,scripted_insertion_corrections=False,
                    policy_switch_step=switch_step,handoff=gate,total_steps=len(records),
                    policy_steps=sum(r['phase']=='policy' for r in records),success=info['success'],
                    failure=info['failure'],records=records,
                    archive_role='diagnostic full process; approach is NOT a training demonstration')
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ('identity','records')},indent=2))
        if report['status']!='passed':raise RuntimeError('Staged rollout failed; see report')
    finally:
        env.close()


if __name__=='__main__':
    main()
