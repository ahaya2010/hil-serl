"""Keep one CUDA device moderately busy for a bounded amount of time.

The workload is intentionally bounded by a deadline and handles termination so
it can be stopped with ``kill`` without leaving a CUDA process behind.
"""

import logging
import os
import signal
import time

import torch


DURATION_HOURS = float(os.environ.get("GPU_LOAD_HOURS", "70"))
MATRIX_SIZE = int(os.environ.get("GPU_LOAD_MATRIX", "4096"))
BUSY_SECONDS = float(os.environ.get("GPU_LOAD_BUSY_SECONDS", "0.05"))
REST_SECONDS = float(os.environ.get("GPU_LOAD_REST_SECONDS", "0.05"))
HEARTBEAT_SECONDS = float(os.environ.get("GPU_LOAD_HEARTBEAT_SECONDS", "300"))

stop_requested = False


def request_stop(signum, _frame):
    global stop_requested
    stop_requested = True
    logging.info("received signal %s; stopping after the current CUDA operation", signum)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if MATRIX_SIZE < 512:
        raise ValueError("GPU_LOAD_MATRIX must be at least 512")
    if BUSY_SECONDS <= 0 or REST_SECONDS < 0:
        raise ValueError("busy time must be positive and rest time cannot be negative")

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")

    # Three fp16 matrices at 4096x4096 use about 96 MiB of device memory.
    left = torch.randn((MATRIX_SIZE, MATRIX_SIZE), device=device, dtype=torch.float16)
    right = torch.randn((MATRIX_SIZE, MATRIX_SIZE), device=device, dtype=torch.float16)
    result = torch.empty((MATRIX_SIZE, MATRIX_SIZE), device=device, dtype=torch.float16)
    torch.cuda.synchronize(device)

    started = time.monotonic()
    deadline = started + DURATION_HOURS * 3600
    next_heartbeat = started
    logging.info(
        "started: device=%s matrix=%d busy=%.3fs rest=%.3fs duration=%.2fh",
        torch.cuda.get_device_name(device),
        MATRIX_SIZE,
        BUSY_SECONDS,
        REST_SECONDS,
        DURATION_HOURS,
    )

    while not stop_requested and time.monotonic() < deadline:
        cycle_end = min(time.monotonic() + BUSY_SECONDS, deadline)
        while not stop_requested and time.monotonic() < cycle_end:
            torch.mm(left, right, out=result)
            # Keep the queue bounded and measure actual GPU work before sleeping.
            torch.cuda.synchronize(device)
        if stop_requested or time.monotonic() >= deadline:
            break
        time.sleep(REST_SECONDS)

        now = time.monotonic()
        if now >= next_heartbeat:
            elapsed_hours = (now - started) / 3600
            logging.info("heartbeat: elapsed=%.2fh remaining=%.2fh", elapsed_hours, max(0, (deadline - now) / 3600))
            next_heartbeat = now + HEARTBEAT_SECONDS

    torch.cuda.synchronize(device)
    logging.info("finished normally" if not stop_requested else "stopped by signal")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    main()
