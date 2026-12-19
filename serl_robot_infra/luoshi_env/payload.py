"""Read an existing payload profile without importing a hardware control script."""

import ast
import hashlib
import json
import math
from pathlib import Path
import time


def read_reference(path, prefix, host=None):
    if not isinstance(prefix, str) or not prefix.isidentifier():
        raise ValueError('Payload prefix must name a set of literal parameters')
    source = Path(path).read_bytes()
    names = {prefix + suffix for suffix in ('_IP', '_MASS_KG', '_COG_M', '_INERTIA_KGM2')}
    values = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in names:
                values[name] = ast.literal_eval(node.value)
    if set(values) != names:
        raise ValueError('Missing literal payload parameters for ' + prefix)
    if host is not None and values[prefix + '_IP'] != host:
        raise ValueError('Payload reference selects a different robot; check deployment configuration')
    load = dict(mass_kg=values[prefix + '_MASS_KG'], cog_m=values[prefix + '_COG_M'],
                inertia_kg_m2=values[prefix + '_INERTIA_KGM2'])
    validate_load(load)
    return dict(load=load, prefix=prefix, source_sha256=hashlib.sha256(source).hexdigest())


def validate_load(load):
    mass, cog, inertia = load['mass_kg'], load['cog_m'], load['inertia_kg_m2']
    if isinstance(mass, bool) or not math.isfinite(mass) or mass <= 0:
        raise ValueError('Configured payload mass must be positive and finite, in kg')
    if len(cog) != 3 or not all(math.isfinite(x) for x in cog):
        raise ValueError('Payload CoG must contain three finite flange-frame coordinates, in m')
    if len(inertia) != 3 or not all(math.isfinite(x) and x >= 0 for x in inertia):
        raise ValueError('Payload inertia must contain three nonnegative finite values, in kg m^2')
    if any(inertia[i] > sum(inertia[j] for j in range(3) if j != i) + 1e-12 for i in range(3)):
        raise ValueError('Payload inertia violates the triangle inequality')


def read_runtime_reference(path, arm, training_reference):
    """Explicit confirmed deployment load; keep the checkpoint's training reference.

    This is not automatic acceptance of whatever the controller reports. The
    live controller must still match this pinned load before RT setup/enable.
    """
    source = Path(path).read_bytes()
    profile = json.loads(source)
    if (profile.get('schema') != 'luoshi-confirmed-runtime-payload-v1'
            or profile.get('arm') != arm or profile.get('operator_confirmed') is not True):
        raise ValueError('Runtime payload requires an arm-specific confirmed profile')
    validate_load(profile['load'])
    validate_load(profile['training_reference_load'])
    verify_load(profile['training_reference_load'], training_reference['load'])
    return dict(load=profile['load'], source_sha256=hashlib.sha256(source).hexdigest(),
                source_path=str(Path(path).resolve()), operator_confirmed=True,
                confirmed_on=profile.get('confirmed_on'),
                training_reference=training_reference)


def snapshot(toolset):
    result = dict(load=dict(mass_kg=float(toolset.load.mass), cog_m=list(toolset.load.cog),
                            inertia_kg_m2=list(toolset.load.inertia)))
    for name in ('end', 'ref'):
        frame = getattr(toolset, name)
        result[name] = dict(trans=list(frame.trans), rpy=list(frame.rpy))
        if any(len(result[name][key]) != 3 or not all(math.isfinite(x) for x in result[name][key])
               for key in ('trans', 'rpy')):
            raise ValueError('Invalid toolset frame: ' + name)
    return result


def verify_load(actual, expected):
    for key, tolerance in (('mass_kg', 1e-6), ('cog_m', 1e-6), ('inertia_kg_m2', 1e-8)):
        a, b = actual[key], expected[key]
        if key == 'mass_kg':
            a, b = [a], [b]
        if len(a) != len(b) or not all(math.isclose(x, y, rel_tol=1e-5, abs_tol=tolerance) for x, y in zip(a, b)):
            raise ValueError(f'Controller payload differs from the configured reference: {key}, '
                             f'actual={actual[key]}, expected={expected[key]}. '
                             'Configure the delivered tool payload before collection; no power-on requested.')


def verify_frames(actual, expected):
    for name in ('end', 'ref'):
        for key in ('trans', 'rpy'):
            a, b = actual[name][key], expected[name][key]
            differences = [x - y for x, y in zip(a, b)]
            if key == 'rpy':
                differences = [math.remainder(x, 2 * math.pi) for x in differences]
            if any(abs(x) > 1e-6 for x in differences):
                raise ValueError('Toolset frame changed while preparing RT: ' + name)


def configure_rt(probe):
    """Use verified existing tool load for RT, without rewriting toolset or frames."""
    toolset = probe.call(probe.robot.toolset)
    before = snapshot(toolset)
    verify_load(before['load'], probe.payload_reference['load'])
    verify_frames(before, probe.toolset_snapshot)
    requested = time.monotonic_ns()
    probe.call(probe.rt.setLoad, toolset.load)
    acknowledged = time.monotonic_ns()
    after = snapshot(probe.call(probe.robot.toolset))
    verify_load(after['load'], probe.payload_reference['load'])
    verify_frames(after, before)
    return dict(before=before, after=after, rt_set_load_acknowledged=True,
                requested_monotonic_ns=requested, acknowledged_monotonic_ns=acknowledged,
                readback_monotonic_ns=time.monotonic_ns())
