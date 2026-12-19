#!/usr/bin/env python3
"""Plan or execute one small B-arm world-vertical waypoint; no camera, retry or recovery."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from franka_b_teleop import ROOT, robot_get, validate_identity, validate_state


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--distance-mm',type=float,default=2)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not np.isfinite(args.distance_mm) or not 1<=args.distance_mm<=30:
        parser.error('Distance must be 1–30 mm')
    job=json.loads((ROOT/'configs/local/franka_b_teleop.json').read_text())
    host=(ROOT/job['host_file']).read_text().strip()
    env=os.environ.copy();env['FR3_ROBOT_HOST']=host
    reads=[robot_get(host,job['tls_certificate_sha256'],p) for p in
           ['/api/system','/api/configuration/arm-mounting','/api/fci','/api/safety/recovery']]
    validate_identity(job,*reads)
    runtime=ROOT/'runs/franka_b_commissioning/runtime-0.21.3/native'
    inspection=subprocess.run([str(runtime/'fr3_usb_bridge'),'--inspect'],env=env,
                              capture_output=True,text=True,timeout=15,check=True)
    before=json.loads(inspection.stdout)
    legacy=json.loads((ROOT/job['limits']).read_text())
    validate_state(before,legacy)
    rpy=job['mounting_rpy_rad']
    up=Rotation.from_euler('xyz',[rpy[k] for k in ['roll','pitch','yaw']]).as_matrix().T@np.array([0.,0.,1.])
    delta=up*args.distance_mm/1000
    folder=ROOT/'runs/franka_b_commissioning'/f'point-{args.distance_mm:g}mm-{time.time_ns()}'
    folder.mkdir();save(folder/'before.json',before)
    native=runtime/'franka_b_point_probe'
    planned=subprocess.run([str(native),'--plan',str(folder/'before.json'),*[str(v) for v in delta]],
                           capture_output=True,text=True,timeout=15,check=True)
    plan=json.loads(planned.stdout)
    limits=dict(legacy)
    start=np.array(before['O_T_EE']).reshape(4,4,order='F');center=start.copy();center[:3,3]+=delta/2
    limits.update(reviewed_reference_pose=center.flatten(order='F').tolist(),
                  reviewed_workspace_radius_m=args.distance_mm/2000+.002,
                  session_radius_m=min(.03,args.distance_mm/1000+.0005),
                  workspace_low=(np.minimum(start[:3,3],start[:3,3]+delta)-.0015).tolist(),
                  workspace_high=(np.maximum(start[:3,3],start[:3,3]+delta)+.0015).tolist(),
                  q_min=(np.minimum(plan['q_start'],plan['q_goal'])-.01).tolist(),
                  q_max=(np.maximum(plan['q_start'],plan['q_goal'])+.01).tolist(),
                  review_notes='Single world-vertical point requested by onsite user; empty original gripper, clear space. Not a general teleoperation profile.')
    validate_state(before,limits)
    save(folder/'limits.json',limits)
    plan['reviewed']=bool(args.execute)
    save(folder/'plan.json',plan)
    print(json.dumps({'folder':str(folder),'distance_mm':args.distance_mm,
                      'world_up_in_base':up.tolist(),'predicted_lateral_mm':plan['predicted_max_lateral_m']*1000,
                      'predicted_orientation_change_deg':np.rad2deg(plan['predicted_max_angle_rad']),
                      'max_joint_velocity_rad_s':plan['maximum_joint_velocity_rad_s'],'execute':args.execute}),flush=True)
    if not args.execute:return 0
    if not job['gravity_checked'] or not job['workspace_reviewed']:
        raise RuntimeError('Gravity/workspace prerequisite missing')
    parent,child=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET);parent.settimeout(.01)
    log=(folder/'native.log').open('x')
    process=subprocess.Popen([str(native),'--execute',str(child.fileno()),str(folder/'limits.json'),str(folder/'plan.json')],
                             pass_fds=(child.fileno(),),env=env,stdout=log,stderr=log);child.close()
    states=[];heartbeats=[];completed=False;due=None;error=None;deadline=time.monotonic()+100;last_print=time.monotonic()
    try:
        while time.monotonic()<deadline:
            now=time.monotonic()
            if due is not None and now>=due:
                hb=dict(sequence=len(heartbeats),sent_monotonic_ns=time.monotonic_ns(),action=[0.]*6,enabled=False)
                parent.send(json.dumps(hb).encode());heartbeats.append(hb);due=now+.05
            try:raw=parent.recv(65536)
            except socket.timeout:
                if process.poll() is not None:raise RuntimeError('Native exited before completion')
                continue
            if not raw:raise RuntimeError('Native closed before completion')
            packet=json.loads(raw)
            if packet['type']=='prepared':due=time.monotonic()
            elif packet['type']=='completed':completed=packet['target_reached'];break
            else:
                states.append(packet)
                if now-last_print>=5:
                    delta_actual=np.array(packet['O_T_EE'][12:15])-start[:3,3]
                    print(f'Upward {delta_actual@up*1000:.3f} mm / {args.distance_mm:g} mm',flush=True);last_print=now
        if not completed:raise TimeoutError('Point did not complete')
    except (Exception,KeyboardInterrupt) as ex:error=repr(ex)
    finally:
        if not completed:
            try:parent.send(b'{"stop":true}')
            except OSError:pass
        try:process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            process.terminate();process.wait(timeout=4);error='Native needed termination'
        parent.close();log.close()
        save(folder/'states.json',states);save(folder/'heartbeats.json',heartbeats)
        save(folder/'execution.json',dict(completed=completed,native_exit=process.returncode,error=error))
    after_read=subprocess.run([str(runtime/'fr3_usb_bridge'),'--inspect'],env=env,
                              capture_output=True,text=True,timeout=15,check=True)
    after=json.loads(after_read.stdout);save(folder/'after.json',after)
    native_lines=(folder/'native.log').read_text().splitlines()
    stop_reason=native_lines[-1] if process.returncode and native_lines else error
    actual=np.array(after['O_T_EE'][12:15])-start[:3,3]
    orientation=Rotation.from_matrix(start[:3,:3].T@np.array(after['O_T_EE']).reshape(4,4,order='F')[:3,:3]).magnitude()
    report=dict(passed=bool(completed and error is None and process.returncode==0 and
                after['robot_mode']==1 and not after['has_errors'] and np.linalg.norm(actual-delta)<.0005),
                requested_mm=args.distance_mm,upward_mm=float(actual@up*1000),
                lateral_mm=float(np.linalg.norm(actual-(actual@up)*up)*1000),
                orientation_change_deg=float(np.rad2deg(orientation)),native_exit=process.returncode,
                error=error,stop_reason=stop_reason,after_mode=after['robot_mode'],after_errors=after['has_errors'],folder=str(folder))
    save(folder/'report.json',report);print(json.dumps(report,indent=2))
    if process.returncode:print('Native:',stop_reason)
    return 0 if report['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
