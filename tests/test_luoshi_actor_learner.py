"""Real Agentlace IPC and deferred model swaps, using synthetic parameters only."""
from dataclasses import dataclass, replace
import json
import multiprocessing as mp
from pathlib import Path
import socket
import tempfile
import time
from types import SimpleNamespace
import unittest

import numpy as np

from luoshi_env.actor_learner import ActorClient,LearnerService


IDENTITY=dict(schema='fixture',model_sha256='model',contract_sha256='camera',classifier_sha256='reward')


def learner_fixture(output,port,broadcast,ready,stop):
    output=Path(output)
    def loader(entry):
        time.sleep(.1)
        if entry['episode_id']=='bad':raise ValueError('fixture rejection')
        return [dict(actions=[1.],rewards=1.)]
    with LearnerService(output,IDENTITY,loader,port,broadcast) as service:
        step=0;received=[]
        service.publish(dict(weight=np.array([0.],np.float32)),step)
        ready.set()
        while not stop.is_set():
            step+=1
            service.publish(dict(weight=np.array([step],np.float32)),step,learner_step=step//2)
            received.extend(entry['episode_id'] for entry,_ in service.drain())
            (output/'fixture-progress.json').write_text(json.dumps(dict(step=step,received=received)))
            time.sleep(.02)


@dataclass(frozen=True)
class State:
    params: object
    def replace(self,**kwargs):return replace(self,**kwargs)


@dataclass(frozen=True)
class Agent:
    state: State
    def replace(self,**kwargs):return replace(self,**kwargs)


class AsyncTests(unittest.TestCase):
    def test_two_process_collection_updates_dedup_and_deferred_policy(self):
        sockets=[socket.socket(),socket.socket()]
        for s in sockets:s.bind(('127.0.0.1',0))
        ports=[s.getsockname()[1] for s in sockets]
        for s in sockets:s.close()
        context=mp.get_context('spawn')
        ready,stop=context.Event(),context.Event()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);learner=root/'learner';learner.mkdir()
            process=context.Process(target=learner_fixture,args=(str(learner),*ports,ready,stop))
            process.start();client=None
            try:
                self.assertTrue(ready.wait(30),'Learner failed to start')
                client=ActorClient(IDENTITY,root/'actor',port=ports[0],broadcast_port=ports[1])
                policy=SimpleNamespace(agent=Agent(State(dict(modules_actor=dict(weight=np.array([-1.],np.float32))))),
                    info={},warmup_loaded=lambda:None)
                start=None
                for eid in ('one','one','two','bad'):
                    response=client.client.request('send-stats',dict(identity=IDENTITY,operation='commit',
                        entry=dict(episode_id=eid,commit_sha256='a'*64)))
                    self.assertTrue(response['success'])
                # Simulate an active episode: received weights must not touch the actor.
                time.sleep(.3)
                np.testing.assert_array_equal(policy.agent.state.params['modules_actor']['weight'],[-1.])
                client.fetch()
                self.assertTrue(client.apply_pending(policy))
                first=client.last_step
                self.assertEqual(policy.info['learner_step'], first//2)
                deadline=time.monotonic()+10
                while time.monotonic()<deadline:
                    try:
                        progress=json.loads((learner/'fixture-progress.json').read_text())
                        rejected=json.loads((learner/'incoming/bad-result.json').read_text())
                    except (FileNotFoundError,json.JSONDecodeError):
                        time.sleep(.05);continue
                    if len(progress['received'])==2:break
                    time.sleep(.05)
                self.assertEqual(sorted(progress['received']),['one','two'])
                self.assertEqual(rejected['status'],'rejected')
                time.sleep(.1);client.fetch();self.assertTrue(client.apply_pending(policy))
                self.assertGreater(client.last_step,first)
                np.testing.assert_array_equal(policy.agent.state.params['modules_actor']['weight'],[client.last_step])
                publications = [json.loads(line) for line in
                                (learner/'published-policies.jsonl').read_text().splitlines()]
                self.assertTrue(any(item['learner_step'] is not None for item in publications))
                mismatch=client.client.request('send-stats',dict(identity=dict(IDENTITY,classifier_sha256='wrong'),operation='hello'))
                self.assertFalse(mismatch['success'])
            finally:
                if client:client.close()
                stop.set();process.join(10)
                if process.is_alive():process.terminate();process.join(3)
            self.assertEqual(process.exitcode,0)


if __name__=='__main__':unittest.main()
