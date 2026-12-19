"""Load only the requested experiment; simulator learners need no HID or ROS."""

from collections.abc import Mapping
from importlib import import_module


class ExperimentMapping(Mapping):
    names = ('ram_insertion', 'usb_pickup_insertion', 'object_handover',
             'egg_flip', 'nubelax_mock', 'nubelax_sim', 'fr3_preheld', 'usb_sim',
             'usb_dual_a', 'usb_dual_b', 'usb_dual_online', 'fr3_tabletop_pick', 'hil_preheld',
             'luoshi_dual_hil')

    def __getitem__(self, name):
        if name not in self.names:
            raise KeyError(name)
        return import_module(f'experiments.{name}.config').TrainConfig

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)


CONFIG_MAPPING = ExperimentMapping()
