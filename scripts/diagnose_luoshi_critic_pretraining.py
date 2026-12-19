#!/usr/bin/env python3
"""Offline expert-only critic pretraining; never connects to robot hardware.

Reuse a hash-verified experiment snapshot and its candidate-ranking audit. Online
episodes are evaluation probes only. All snapshots are diagnostic, not deployable.
"""
import argparse
import json
import os
import pickle
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import freeze

from luoshi_env.bc_evaluation import evaluate
from luoshi_env.episodes import file_hash
from luoshi_env.insertion_task import project_prefix
from luoshi_env.learning import batch
from luoshi_env.model_inputs import InputAgent, actionable_records, transform_observation
from luoshi_env.policies import create_agent
from luoshi_env.training_ranges import apply_ranges
from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.utils.offline_training import (
    parameter_delta, restore_snapshot, save_snapshot, tree_equal, write_json,
)


class FrozenActorSAC(SACAgent):
    """Diagnostic-local freeze, including optimizer state, not just gradients."""

    @jax.jit
    def update(self, data):
        updated, metrics = super().update(data, networks_to_update=frozenset({"critic"}))
        opts = dict(updated.state.opt_states)
        params = dict(updated.state.params)
        for name in ("actor", "temperature"):
            opts[name] = self.state.opt_states[name]
            params["modules_" + name] = self.state.params["modules_" + name]
        if isinstance(updated.state.params, dict):
            kept_params = params
        else:
            kept_params = freeze(params)
        return updated.replace(state=updated.state.replace(
            params=kept_params, opt_states=opts)), metrics


def load_data(source, metadata):
    root = source.parents[1]
    split = metadata["training_data"]
    prefixes = json.loads((source / "inputs/prefixes.json").read_text())["episodes"]
    groups, selected, terminals, audit = {}, {}, {}, []
    for group in ("demo_train", "online_train", "demo_validation", "online_validation"):
        groups[group], terminals[group] = [], []
        for eid in split[group]:
            marker = root / "replay/commits" / (eid + ".json")
            assert file_hash(marker) == split["commit_sha256"][eid], eid
            commit = json.loads(marker.read_text())
            entry = commit["buffers"]["buffer"]
            path = root / "replay" / entry["file"]
            assert file_hash(path) == entry["sha256"], eid
            with path.open("rb") as stream:
                raw = pickle.load(stream)  # Trusted local data after SHA256 check.
            rows = actionable_records(apply_ranges(
                project_prefix(raw, prefixes[eid]), split.get("training_ranges", {})))
            assert sum(bool(r["dones"]) for r in rows) == 1
            assert sum(r["rewards"] > 0 for r in rows) <= 1
            assert all(r["masks"] == float(not r["dones"]) for r in rows)
            if group == "demo_train":
                assert commit["final"]["outcome"] == "success"
                assert all(r["infos"]["action_source"] == "human" for r in rows)
                assert rows[-1]["rewards"] == 1
            groups[group].extend(rows)
            terminals[group].extend(r for r in rows if r["dones"])
            for i in np.unique(np.linspace(0, len(rows)-1, min(5, len(rows)), dtype=int)):
                r = rows[i]
                selected[(eid, r["infos"]["step"])] = r
            audit.append(dict(episode=eid, group=group, rows=len(rows),
                              training=group == "demo_train", terminal_reward=float(rows[-1]["rewards"])))
        print("loaded", group, len(groups[group]), flush=True)
    assert not set(split["demo_train"]) & set(split["demo_validation"] + split["demo_test"])
    # Same 320 expert-validation observations as previous diagnostics.
    validation = []
    for eid in split["demo_validation"]:
        rows = [r for r in groups["demo_validation"] if r["infos"]["episode_id"] == eid]
        validation.extend(rows[i] for i in np.linspace(0, len(rows)-1, min(32, len(rows)), dtype=int))
    ranking = source / "critic-ranking-20261121"
    info = json.loads((ranking / "samples.json").read_text())
    observations, recorded = [], []
    for item in info:
        if item["group"] == "live_policy":
            # Resolve sequence numbers from metadata rather than assume filename format.
            key = (item["episode"], item["step"])
            if key not in selected:
                for path in sorted((root / item["episode"] / "episode").glob("step-*.npz")):
                    with np.load(path, allow_pickle=False) as z:
                        m = json.loads(str(z["metadata_json"]))
                        if m["command"]["source"] == "policy":
                            selected[(item["episode"], m["command"]["sequence"])] = dict(
                                observations={k: z["obs_"+k].copy() for k in ("state", "wrist_left")},
                                actions=z["action"].copy())
        row = selected[(item["episode"], item["step"])]
        observations.append(row["observations"])
        recorded.append(row["actions"])
    obs = {k: np.stack([o[k] for o in observations]) for k in ("state", "wrist_left")}
    old = json.loads((ranking / "report.json").read_text())
    with np.load(ranking / "scores.npz", allow_pickle=False) as z:
        candidates = z["candidate_actions"].copy()
    assert np.array_equal(candidates[old["candidates"].index("recorded")], recorded)
    return groups, terminals, validation, obs, candidates, old["candidates"], info, audit


class ExpertSampler:
    def __init__(self, rows):
        self.rows = rows
        self.terminal = np.array([i for i, r in enumerate(rows) if r["dones"]])
        self.process = np.array([i for i, r in enumerate(rows) if not r["dones"]])
        assert len(self.terminal) and len(self.process)

    def sample(self, rng):
        ids = np.concatenate([rng.choice(self.terminal, 4), rng.choice(self.process, 12)])
        rng.shuffle(ids)
        return batch([self.rows[i] for i in ids])


@jax.jit
def score(core, obs, actions):
    return jax.vmap(lambda a: core.forward_critic(obs, a, None, train=False))(actions)


@jax.jit
def action_gradient(core, obs, actions):
    return jax.grad(lambda a: core.forward_critic(obs, a, None, train=False).mean(axis=0).sum())(actions)


def ranking_metrics(model, obs, candidates, names, info):
    parts, grads = [], []
    bc = names.index("bc5500")
    for start in range(0, len(info), 32):
        ids = np.minimum(np.arange(start, start+32), len(info)-1)
        count = min(32, len(info)-start)
        o = transform_observation({k: v[ids] for k, v in obs.items()}, model.inputs, model.image_keys)
        parts.append(np.asarray(score(model.agent, o, candidates[:, ids]))[:, :, :count])
        grads.append(np.asarray(action_gradient(model.agent, o, candidates[bc, ids]))[:count])
    q, gradient = np.concatenate(parts, axis=2), np.concatenate(grads)
    assert np.isfinite(q).all() and np.isfinite(gradient).all()
    output = {}
    for group in ("demo_validation", "online_train", "online_validation", "live_policy"):
        mask = np.array([s["group"] == group and not s["terminal"] for s in info])
        output[group] = dict(observations=int(mask.sum()), candidates={})
        for j, name in enumerate(names):
            gap = q[j].mean(0)[mask] - q[bc].mean(0)[mask]
            mingap = q[j].min(0)[mask] - q[bc].min(0)[mask]
            dot = (gradient * (candidates[j]-candidates[bc])).sum(1)[mask]
            output[group]["candidates"][name] = dict(
                q_mean=float(q[j, :, mask].mean()), gap_vs_bc=float(gap.mean()),
                above_bc=float((gap > 1e-4).mean()), min_q_above_bc=float((mingap > 1e-4).mean()),
                gradient_dot_mean=float(dot.mean()), gradient_positive=float((dot > 1e-6).mean()))
    return output, q, gradient


def terminal_metrics(model, groups):
    output = {}
    for group, rows in groups.items():
        for reward in (0, 1):
            subset = [r for r in rows if r["rewards"] == reward]
            if not subset:
                continue
            values = []
            for start in range(0, len(subset), 32):
                chunk = subset[start:start+32]
                data = batch(chunk + [chunk[-1]] * (32-len(chunk)))
                obs = transform_observation(data["observations"], model.inputs, model.image_keys)
                q = np.asarray(score(model.agent, obs, data["actions"][None]))[0, :, :len(chunk)]
                values.append(q)
            q = np.concatenate(values, axis=1)
            output[group + ("_success" if reward else "_failure")] = dict(
                n=len(subset), q_mean=float(q.mean()), mse=float(np.mean((q-reward)**2)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cp = source / "training/checkpoints/step_00000000"
    metadata = json.loads((cp / "metadata.json").read_text())
    groups, terminals, validation, obs, candidates, names, info, audit = load_data(source, metadata)
    write_json(out / "data-audit.json", audit)
    wrapper = create_agent(metadata["contract"], metadata["model"])
    initial, _ = restore_snapshot(cp, wrapper.state)
    assert int(initial.step) == 0
    model = InputAgent(FrozenActorSAC(state=initial, config=wrapper.config), wrapper.inputs, wrapper.image_keys)
    sampler = ExpertSampler(groups["demo_train"])
    rng = np.random.default_rng(43)
    config = dict(source=str(cp), expert_episodes=len(metadata["training_data"]["demo_train"]),
                  expert_rows=len(groups["demo_train"]), batch_size=16, terminal_fraction=.25,
                  critic_steps=20000, probe_steps=500, milestones=[500, 2000, 5000, 10000, 20000],
                  reward="previous frozen visual insertion prefixes", online_training=False,
                  candidate_scores_sha256=file_hash(source / "critic-ranking-20261121/scores.npz"),
                  deployable=False, script_sha256=file_hash(Path(__file__)))
    write_json(out / "config.json", config)
    records, probes = [], []

    def inspect(step):
        assert parameter_delta(initial.params["modules_actor"], model.state.params["modules_actor"]) == 0
        for name in ("actor", "temperature"):
            assert tree_equal(initial.opt_states[name], model.state.opt_states[name])
            assert tree_equal(initial.params["modules_"+name], model.state.params["modules_"+name])
        ranked, q, grad = ranking_metrics(model, obs, candidates, names, info)
        result = dict(step=step, validation=evaluate(model, validation, 16),
                      terminal=terminal_metrics(model, terminals), ranking=ranked,
                      actor_parameters_and_optimizer_unchanged=True)
        records.append(result)
        np.savez_compressed(out / f"scores-{step}.npz", q=q, gradient=grad)
        write_json(out / "evaluation.json", records)
        save_snapshot(out / "critic-checkpoints", model.state, dict(
            model=metadata["model"], contract=metadata["contract"], parent=str(cp),
            diagnostic_only=True, deployable=False, data_rng=rng.bit_generator.state,
            training_config=config, evaluation=result))
        print("CRITIC", step, result["terminal"], flush=True)

    def probe(step):
        # Every probe starts with identical BC actor/optimizer and random streams.
        core = SACAgent(state=model.state.replace(rng=jax.random.PRNGKey(9876)), config=model.config)
        branch = InputAgent(core, model.inputs, model.image_keys)
        branch_rng = np.random.default_rng(765)
        for n in range(1, 501):
            branch, metrics = branch.update(sampler.sample(branch_rng))
            jax.block_until_ready(metrics)
            if n in (1, 50, 100, 250, 500):
                result = dict(critic_pretrain_steps=step, actor_updates=n,
                              validation=evaluate(branch, validation, 16),
                              actor_parameter_delta=parameter_delta(initial.params["modules_actor"], branch.state.params["modules_actor"]))
                probes.append(result)
                write_json(out / "unfreeze.json", probes)
                print("PROBE", step, n, result["validation"]["normalized_action_mse"], flush=True)
        save_snapshot(out / f"unfreeze-{step}-checkpoints", branch.state, dict(
            model=metadata["model"], contract=metadata["contract"], parent=str(cp),
            diagnostic_only=True, deployable=False, critic_pretrain_steps=step,
            actor_updates=500, data_rng=branch_rng.bit_generator.state, evaluation=probes[-1]))

    inspect(0)
    with (out / "metrics.jsonl").open("w") as log:
        for step in range(1, 20001):
            model, metrics = model.update(sampler.sample(rng))
            jax.block_until_ready(metrics)
            if step % 100 == 0:
                # Full metrics include nested loss dicts; preserve through the shared converter.
                from serl_launcher.utils.offline_training import json_value
                log.write(json.dumps(dict(step=step, metrics=json_value(metrics))) + "\n")
                log.flush()
                write_json(out / "progress.json", dict(phase="critic", step=step, target=20000))
            if step in config["milestones"]:
                inspect(step)
                write_json(out / "progress.json", dict(phase="short_unfreeze", critic_step=step))
                probe(step)
    write_json(out / "report.json", dict(status="completed", config=config,
        critic_evaluation=records, unfreeze=probes, hardware_used=False,
        limitations="Single seed; successful expert training only, online evaluation only. Q candidate outcomes are not known ground truth. No deployed policy."))
    write_json(out / "progress.json", dict(phase="completed", step=20000))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
