"""Explicit maintenance of a confirmed tool load; never enable or move an arm."""

from .payload import snapshot, validate_load, verify_frames, verify_load


def checked_call(method, *args):
    ec = {}
    value = method(*args, ec)
    if ec.get('ec') != 0:
        raise RuntimeError(f'{method.__name__}: {ec}')
    return value


def inspect_payload(sdk, robot):
    return dict(
        power_state=str(checked_call(robot.powerState)),
        operation_state=str(checked_call(robot.operationState)),
        toolset=snapshot(checked_call(robot.toolset)),
    )


def restore_payload(sdk, robot, load, report):
    """Require idle/off; replace only load on the existing toolset, then verify."""
    validate_load(load)
    if checked_call(robot.operationState) != sdk.OperationState.idle:
        raise RuntimeError('Payload restore requires idle; exit control programs first')
    if checked_call(robot.powerState) != sdk.PowerState.off:
        raise RuntimeError('Payload restore requires power off; no automatic power change')
    tool = checked_call(robot.toolset)
    before = snapshot(tool)
    report.update(before=before, requested_load=load, write_attempted=False)
    try:
        verify_load(before['load'], load)
    except ValueError:
        tool.load = sdk.Load(float(load['mass_kg']), list(load['cog_m']),
                             list(load['inertia_kg_m2']))
        # Recheck immediately before the write; never stop another controller.
        if (checked_call(robot.operationState) != sdk.OperationState.idle
                or checked_call(robot.powerState) != sdk.PowerState.off):
            raise RuntimeError('Robot state changed before payload write')
        report['write_attempted'] = True
        checked_call(robot.setToolset, tool)
    after = snapshot(checked_call(robot.toolset))
    report['after'] = after
    verify_load(after['load'], load)
    verify_frames(after, before)
    report['final_state'] = inspect_payload(sdk, robot)
    verify_load(report['final_state']['toolset']['load'], load)
    verify_frames(report['final_state']['toolset'], before)
    if (report['final_state']['power_state'] != str(sdk.PowerState.off)
            or report['final_state']['operation_state'] != str(sdk.OperationState.idle)):
        raise RuntimeError('Robot state changed during payload verification')
    report['status'] = 'restored' if report['write_attempted'] else 'already_matches'
