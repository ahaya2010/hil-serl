"""Episodic A/B USB training, separate from continuous demonstration playback."""

from .dual_usb import DualUSBEnv


class DualUSBTrainingEnv(DualUSBEnv):
    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = int(self.np_random.integers(2**31))
        # Consecutive actor seeds alternate stations; recovery reproduces selection.
        self.reset_port = 'A' if int(seed) % 2 == 0 else 'B'
        return super().reset(seed=seed, options=options)


class USBScriptedProvider:
    """Privileged correction source, explicitly labeled scripted in replay."""

    def __init__(self):
        self.inserting = False

    def action(self, env):
        geometry = env.geometry()
        if (geometry['lateral_m'] < .00012 and geometry['tilt_rad'] < .004
                and geometry['depth_m'] >= -.011):
            self.inserting = True
        return env.expert_action(-.009 if self.inserting else .01)
