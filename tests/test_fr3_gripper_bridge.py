"""Actual asynchronous gripper IPC with delayed ACKs; no hardware."""

import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

from usb_insertion.teleop_controls import GripperBridge


HELPER = '''
import json, os, select, socket, sys, time
channel=socket.socket(fileno=int(sys.argv[2]))
mode=os.environ['GRIPPER_TEST_MODE']
pending=[]
active=False
last_state=0
feedback_after=0
while True:
    now=time.monotonic()
    if now-last_state>=.01 and now>=feedback_after:
        channel.send(json.dumps(dict(type='gripper_state',received_ns=time.monotonic_ns(),
            width_m=.04,max_width_m=.08,busy=active)).encode())
        last_state=now
    for item in list(pending):
        due, packet=item
        if now>=due:
            if packet['type']=='gripper_result':packet['completed_ns']=time.monotonic_ns()
            channel.send(json.dumps(packet).encode())
            if packet['type']=='gripper_result':
                active=False
                if mode=='final_feedback_delay':feedback_after=now+.08
            pending.remove(item)
    if not select.select([channel],[],[],.002)[0]:continue
    request=json.loads(channel.recv(8192))
    command=request['command']
    if command=='shutdown':break
    if command=='heartbeat':continue
    print(json.dumps(request),flush=True)
    if mode=='silent':continue
    accepted=mode!='reject'
    active=accepted
    delay=.086
    pending.append((now+delay,dict(type='gripper_ack',sequence=request['sequence'],
        command=command,accepted=accepted,accepted_ns=time.monotonic_ns())))
    if accepted:
        pending.append((now+delay+.1,dict(type='gripper_result',sequence=request['sequence'],
            command=command,success=True,completed_ns=time.monotonic_ns())))
'''


class GripperBridgeTests(unittest.TestCase):
    def start(self, mode='delay'):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        binary = root/'backend'
        binary.write_text(f'#!{sys.executable}\n'+HELPER)
        binary.chmod(0o755)
        bridge = GripperBridge(binary, root/'config.json', root, dict(os.environ, GRIPPER_TEST_MODE=mode))
        self.addCleanup(bridge.close)
        self.wait_for(lambda: bool(bridge.history))
        return bridge, root

    def wait_for(self, predicate):
        deadline = time.monotonic()+2
        while time.monotonic()<deadline:
            value = predicate()
            if value:
                return value
            time.sleep(.005)
        self.fail('Condition not reached')

    def test_86ms_ack_does_not_block_submit_or_lose_feedback_or_duplicate_action(self):
        bridge, root = self.start()
        began = time.monotonic()
        request = bridge.submit('close')
        self.assertLess(time.monotonic()-began, .025)
        self.assertFalse(request['accepted'])
        self.assertTrue(bridge.busy)
        time.sleep(.045)  # The old implementation would already have aborted.
        bridge.check()
        bridge.sample(time.monotonic_ns())
        self.assertIsNone(bridge.poll_acknowledgement())
        ack = self.wait_for(bridge.poll_acknowledgement)
        self.assertTrue(ack['accepted'])
        self.assertGreater(ack['ack_latency_ms'], 80)
        self.assertEqual(ack['sequence'], request['sequence'])
        self.assertIsNone(bridge.poll_acknowledgement())
        self.wait_for(lambda: not bridge.busy)
        self.assertEqual(len((root/'gripper.log').read_text().splitlines()), 1)

    def test_missing_ack_has_bounded_failure_and_is_never_retried(self):
        bridge, root = self.start('silent')
        bridge.submit('open')
        time.sleep(.55)
        with self.assertRaisesRegex(TimeoutError, 'execution unknown, no automatic retry'):
            bridge.check()
        self.assertEqual(len((root/'gripper.log').read_text().splitlines()), 1)

    def test_rejection_is_a_result_not_a_disconnect_or_stuck_busy_state(self):
        bridge, _ = self.start('reject')
        bridge.submit('close')
        ack = self.wait_for(bridge.poll_acknowledgement)
        self.assertFalse(ack['accepted'])
        self.wait_for(lambda: not bridge.busy)
        bridge.check()

    def test_completion_waits_for_fresh_measured_width_before_releasing_busy(self):
        bridge, _ = self.start('final_feedback_delay')
        request = bridge.submit('open')
        self.wait_for(bridge.poll_acknowledgement)
        self.wait_for(lambda: bridge.last_result)
        self.assertTrue(bridge.busy)
        self.wait_for(lambda: not bridge.busy)
        state = bridge.sample(time.monotonic_ns())
        self.assertEqual(state['last_result']['sequence'], request['sequence'])
        self.assertGreaterEqual(state['received_ns'], state['last_result']['completed_ns'])

    def test_busy_close_is_not_queued_and_repeated_stop_is_not_replayed(self):
        bridge, root = self.start()
        bridge.submit('close')
        with self.assertRaisesRegex(RuntimeError, 'busy'):
            bridge.submit('open')
        bridge.submit('stop')
        self.assertTrue(bridge.submit('stop')['duplicate'])
        acknowledgements = [self.wait_for(bridge.poll_acknowledgement) for _ in range(2)]
        self.assertEqual([a['command'] for a in acknowledgements], ['close', 'stop'])
        self.wait_for(lambda: not bridge.busy)
        self.assertEqual(len((root/'gripper.log').read_text().splitlines()), 2)


if __name__ == '__main__':
    unittest.main()
