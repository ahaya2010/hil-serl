"""Single SpaceMouse adapter reusing HIL-SERL's HID parser and axis convention."""

from dataclasses import dataclass
import time

import numpy as np


@dataclass(frozen=True)
class MouseSample:
    action: np.ndarray
    buttons: tuple
    motion_received_ns: int
    packet_received_ns: int
    button_press_counts: tuple = None


class MouseGate:
    """Release-to-arm with explicit device button indices and expiring axes.

    A stop/fault latches until a release is observed. This is a software input
    gate, not the robot's safety-rated enabling device or backend watchdog.
    """

    def __init__(self, deadzone=.08, max_age_ms=150, hold_button_index=0, stop_button_index=1,
                 enable_mode='hold', deadzone_mode='hard'):
        if not 0 <= deadzone < 1 or not np.isfinite(max_age_ms) or max_age_ms <= 0:
            raise ValueError('Invalid input limits')
        self.deadzone = deadzone
        if deadzone_mode not in ('hard', 'continuous'):
            raise ValueError('Invalid deadzone mode')
        self.deadzone_mode = deadzone_mode
        self.max_age_ns = int(max_age_ms * 1e6)
        if (type(hold_button_index) is not int or type(stop_button_index) is not int
                or {hold_button_index, stop_button_index} != {0, 1}):
            raise ValueError('Two-button mouse needs distinct hold/stop indices 0 and 1')
        self.hold_button_index = hold_button_index
        self.stop_button_index = stop_button_index
        if enable_mode not in ('hold', 'toggle'):
            raise ValueError('Invalid mouse enable mode')
        self.enable_mode = enable_mode
        self.enabled = False
        self.released = False
        self._buttons = (False, False)
        self._press_counts = (0, 0)

    def pause(self):
        """Require a release and a new press after any external inhibition."""
        self.enabled = self.released = False

    def prime(self, sample, now_ns):
        """Consume pre-READY events; the first fresh post-READY click may start.

        A stationary HID may not yet have sent a packet. In toggle mode its
        zero snapshot cannot enable motion: a new, fresh press is still required.
        A button already held at READY must first be released.
        """
        self.select(sample, now_ns)
        self.enabled = False
        if self.enable_mode == 'toggle':
            self.released = (not any(sample.buttons)
                             and max(sample.motion_received_ns, sample.packet_received_ns) <= now_ns)

    def select(self, sample, now_ns):
        action = np.asarray(sample.action, dtype=np.float64)
        if action.shape != (6,) or not np.isfinite(action).all():
            self.pause()
            raise ValueError('Invalid SpaceMouse axes')
        proposed = np.clip(action, -1, 1)
        if self.deadzone_mode == 'continuous':
            proposed = np.sign(proposed) * np.maximum(np.abs(proposed)-self.deadzone, 0.) / (1.-self.deadzone)
        else:
            proposed[np.abs(proposed) < self.deadzone] = 0
        if len(sample.buttons) != 2:
            self.pause()
            raise ValueError('Expected exactly two SpaceMouse buttons')
        # HID press counters preserve taps that begin AND end between 20 Hz ticks.
        if sample.button_press_counts is not None:
            counts = sample.button_press_counts
            if (len(counts) != 2 or any(type(x) is not int or x < old
                                      for x, old in zip(counts, self._press_counts))):
                self.pause()
                raise ValueError('Invalid SpaceMouse button counters')
            edges = tuple(x-old for x, old in zip(counts, self._press_counts))
            self._press_counts = counts
        else:
            edges = tuple(int(bool(x) and not old) for x, old in zip(sample.buttons, self._buttons))
        self._buttons = tuple(bool(x) for x in sample.buttons)
        pressed = bool(sample.buttons[self.hold_button_index])
        stop = bool(sample.buttons[self.stop_button_index]) or bool(edges[self.stop_button_index])
        age = now_ns - sample.motion_received_ns
        packet_age = now_ns - sample.packet_received_ns
        if stop or age < 0 or packet_age < 0:
            self.pause()
            reason = 'stop_button' if stop else 'invalid_input_time'
        elif self.enable_mode == 'toggle':
            if not self.released:
                if not pressed and sample.packet_received_ns > 0 and packet_age <= self.max_age_ns:
                    self.released = True
                return proposed, np.zeros(6), 'release_button_to_arm'
            if edges[self.hold_button_index]:
                if packet_age > self.max_age_ns:
                    self.pause()
                    return proposed, np.zeros(6), 'stale_motion'
                if edges[self.hold_button_index] % 2:
                    self.enabled = not self.enabled
            if self.enabled and np.any(proposed) and (
                    sample.motion_received_ns <= 0 or age > self.max_age_ns):
                self.pause()
                reason = 'stale_motion'
            elif self.enabled:
                return proposed, proposed.copy(), 'toggle_enabled'
            else:
                reason = 'toggle_paused'
        elif not pressed:
            # Do not accept the default all-zero state as a physical release.
            if sample.packet_received_ns > 0 and packet_age <= self.max_age_ns:
                self.released = True
            reason = 'button_released'
        elif not self.released:
            reason = 'release_button_to_arm'
        elif np.any(proposed) and (sample.motion_received_ns <= 0 or age > self.max_age_ns):
            self.pause()
            reason = 'stale_motion'
        else:
            return proposed, proposed.copy(), 'held'
        return proposed, np.zeros(6), reason


class SpaceMouseInput:
    """Poll on an acquisition worker, not on the 20 Hz recording thread.

    Only actual motion packets refresh the motion timestamp. A button packet
    must not make old nonzero axes appear fresh after a disconnect.
    """

    def __init__(self, device_path=None):
        from franka_env.spacemouse import pyspacemouse
        import copy
        from easyhid import Enumeration
        # Upstream PySpaceMouse devices.toml: the 0xC63A (Wireless BT/new)
        # model has the same report layout as 0xC62E. Keep the legacy parser.
        spec = copy.deepcopy(pyspacemouse.device_specs['SpaceMouse Wireless'])
        spec.name, spec.hid_id = 'SpaceMouse Wireless BT', [0x256F, 0xC63A]
        devices = Enumeration().find(vid=0x256f)
        selected = []
        # Prefer a direct BT device. Receiver support is specifically for this
        # workstation's two-button Wireless mouse, not a SpaceMouse Pro button map.
        for product in (0xc63a, 0xc62e, 0xc652):
            selected = list({d.path:d for d in devices if d.product_id==product
                             and d.usage_page==1 and d.usage==8}.values())
            if device_path is not None:
                selected = [d for d in selected if d.path == device_path
                            or (d.path.decode() if isinstance(d.path, bytes) else str(d.path)) == device_path]
            if selected:
                break
        if len(selected)!=1:
            raise RuntimeError('Connect exactly one two-button Wireless SpaceMouse/receiver')
        self.device = spec
        self.device.device = selected[0]
        self.device.open()
        self.device.device.set_nonblocking(True)
        self.motion_ns = self.packet_ns = 0
        self.button_press_counts = [0, 0]
        self._buttons = (False, False)
        self._process = self.device.process
        motion_channels = {mapping.channel for mapping in self.device.mappings.values()}

        def process(packet):
            self._process(packet)
            self.packet_ns = time.monotonic_ns()
            buttons = tuple(bool(x) for x in self.device.tuple_state.buttons)
            for index, (pressed, previous) in enumerate(zip(buttons, self._buttons)):
                if pressed and not previous:
                    self.button_press_counts[index] += 1
            self._buttons = buttons
            if packet[0] in motion_channels:
                self.motion_ns = self.packet_ns

        self.device.process = process

    def poll(self):
        # Bounded drain of pending HID reports; stationary devices may send none.
        state = None
        for _ in range(32):
            previous = self.packet_ns
            state = self.device.read()
            if self.packet_ns == previous:
                break
        if state is None:
            raise RuntimeError('SpaceMouse disconnected')
        action = np.array([-state.y, state.x, state.z,
                           -state.roll, -state.pitch, -state.yaw])
        return MouseSample(action, tuple(state.buttons), self.motion_ns, self.packet_ns,
                           tuple(self.button_press_counts))

    def close(self):
        self.device.close()
