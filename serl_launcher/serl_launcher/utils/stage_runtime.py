"""Run bookkeeping shared by the actor/learner and development checks."""

import json
import pickle
from pathlib import Path


def last_buffer_step(directory):
    steps = []
    for path in Path(directory).glob("transitions_*.pkl"):
        try:
            steps.append(int(path.stem.removeprefix("transitions_")))
        except ValueError:
            continue
    return max(steps, default=-1)


def save_summary(directory, role, payload):
    if directory:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / f"{role}_summary.json").write_text(json.dumps(payload, indent=2) + "\n")


def flush_transitions(directory, pending, interrupted=False):
    if not pending["online"]:
        return
    if interrupted:
        # A restarted actor begins a new episode; never join frames across the restart.
        pending["online"][-1]["dones"] = True
        if pending["demo"]:
            pending["demo"][-1]["dones"] = True
    for folder, key in (("buffer", "online"), ("demo_buffer", "demo")):
        parent = Path(directory) / folder
        parent.mkdir(parents=True, exist_ok=True)
        destination = parent / f"transitions_{pending['step']}.pkl"
        temporary = destination.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            pickle.dump(pending[key], handle)
        temporary.replace(destination)
        pending[key].clear()


def confirmed_update(client):
    """Check each store; pinned agentlace.update ignores per-store failures."""
    for name in client.data_stores_map:
        from_id = client.get_server_last_update_id(name)
        if from_id is None or not client.update_datastore(name, from_id, confirm_update=True):
            return False
    return True


def close_trainer_client(client):
    client.stop()
    transport = client.req_rep_client
    transport.socket.close(linger=0)
    transport.context.term()
    if client.broadcast_client:
        client.broadcast_client.context.term()


def close_trainer_server(server):
    # Let the receive loop finish before destroying its socket on this thread.
    server.req_rep_server.is_kill = True
    server.thread.join(timeout=3)
    server.stop()
    server.broadcast_server.socket.close(linger=0)
    server.broadcast_server.context.term()
