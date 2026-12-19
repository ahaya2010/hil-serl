"""Horizontal station B, with both USB sockets present in camera images."""

from experiments.usb_dual_a.config import TrainConfig as AConfig


class TrainConfig(AConfig):
    target_port = 'B'
