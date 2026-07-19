import os
import signal
import subprocess
import sys
import time

import torch


TARGET_UTILIZATION = int(os.getenv("GPU_BURNER_TARGET_UTILIZATION", "80"))
POLL_SECONDS = float(os.getenv("GPU_BURNER_POLL_SECONDS", "2.0"))
DEFAULT_MATRIX_SIZE = int(os.getenv("GPU_BURNER_MATRIX_SIZE", "6144"))
DEFAULT_STREAMS = int(os.getenv("GPU_BURNER_STREAMS", "2"))
DEFAULT_WARMUP_STEPS = int(os.getenv("GPU_BURNER_WARMUP_STEPS", "4"))
MAX_CYCLE_STEPS = int(os.getenv("GPU_BURNER_MAX_CYCLE_STEPS", "16"))
MAX_THROTTLE_SECONDS = float(os.getenv("GPU_BURNER_MAX_THROTTLE_SECONDS", "1.5"))


def write_pid_file(pid_file_path):
    current_pid = os.getpid()
    with open(pid_file_path, "w", encoding="utf-8") as pid_file:
        pid_file.write(str(current_pid))
    return current_pid


def cleanup_pid_file(pid_file_path):
    if pid_file_path and os.path.exists(pid_file_path):
        try:
            os.remove(pid_file_path)
        except OSError:
            pass


def build_workload(device, stream_count, matrix_size):
    dtype = torch.float16
    streams = [torch.cuda.Stream(device=device) for _ in range(stream_count)]
    workers = []

    for _ in streams:
        left = torch.randn((matrix_size, matrix_size), device=device, dtype=dtype)
        right = torch.randn((matrix_size, matrix_size), device=device, dtype=dtype)
        out = torch.empty((matrix_size, matrix_size), device=device, dtype=dtype)
        workers.append((left, right, out))

    return streams, workers


def run_compute_burst(streams, workers, steps):
    for _ in range(steps):
        for stream, tensors in zip(streams, workers):
            left, right, out = tensors
            with torch.cuda.stream(stream):
                torch.mm(left, right, out=out)
    torch.cuda.synchronize()


def query_gpu_utilization(device_id):
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None

    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            index = int(parts[0])
            utilization = int(parts[1])
        except ValueError:
            continue
        if index == device_id:
            return utilization

    return None


def run_gpu_burner(device_id, pid_file_path=None):
    if not torch.cuda.is_available():
        print("CUDA is not available. Exiting GPU burner.")
        return 1

    device = torch.device(f"cuda:{device_id}")
    torch.cuda.set_device(device)
    device_name = torch.cuda.get_device_name(device_id)

    if "H200" not in device_name.upper():
        print(f"Warning: tuned for NVIDIA H200, detected '{device_name}'. Continuing anyway.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    running = True

    def handle_exit(signum, _frame):
        nonlocal running
        print(f"Received signal {signum}, stopping burner.")
        running = False

    signal.signal(signal.SIGINT, handle_exit)
    signal.signal(signal.SIGTERM, handle_exit)

    if pid_file_path:
        pid = write_pid_file(pid_file_path)
        print(f"GPU burner PID ({pid}) written to {pid_file_path}")

    try:
        print(
            f"Starting GPU burner on device {device_id} ({device_name}) "
            f"with target utilization {TARGET_UTILIZATION}%."
        )

        stream_count = max(1, DEFAULT_STREAMS)
        matrix_size = max(2048, DEFAULT_MATRIX_SIZE)
        warmup_steps = max(1, DEFAULT_WARMUP_STEPS)
        cycle_steps = warmup_steps
        throttle_sleep = 0.1
        last_reported_util = None

        streams, workers = build_workload(device, stream_count, matrix_size)
        run_compute_burst(streams, workers, warmup_steps)

        while running:
            run_compute_burst(streams, workers, cycle_steps)
            observed_util = query_gpu_utilization(device_id)
            if observed_util is None:
                observed_util = last_reported_util if last_reported_util is not None else TARGET_UTILIZATION
            else:
                last_reported_util = observed_util

            error = TARGET_UTILIZATION - observed_util

            if error >= 12:
                cycle_steps = min(MAX_CYCLE_STEPS, cycle_steps + 2)
                throttle_sleep = max(0.0, throttle_sleep - 0.08)
            elif error >= 5:
                cycle_steps = min(MAX_CYCLE_STEPS, cycle_steps + 1)
                throttle_sleep = max(0.0, throttle_sleep - 0.04)
            elif error <= -12:
                cycle_steps = max(1, cycle_steps - 2)
                throttle_sleep = min(MAX_THROTTLE_SECONDS, throttle_sleep + 0.12)
            elif error <= -5:
                cycle_steps = max(1, cycle_steps - 1)
                throttle_sleep = min(MAX_THROTTLE_SECONDS, throttle_sleep + 0.05)
            else:
                throttle_sleep = min(
                    MAX_THROTTLE_SECONDS,
                    max(0.0, throttle_sleep - (error * 0.0025)),
                )

            if throttle_sleep > 0:
                time.sleep(throttle_sleep)

            if POLL_SECONDS > 0:
                time.sleep(POLL_SECONDS)

    except KeyboardInterrupt:
        print(f"GPU burner on device {device_id} stopped manually.")
    except Exception as exc:
        print(f"An error occurred in GPU burner on device {device_id}: {exc}")
        return 1
    finally:
        cleanup_pid_file(pid_file_path)

    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3:
        exit_code = run_gpu_burner(int(sys.argv[1]), sys.argv[2])
    elif len(sys.argv) == 2:
        exit_code = run_gpu_burner(int(sys.argv[1]))
    elif len(sys.argv) == 1:
        print("No device ID provided. Defaulting to device 0.")
        exit_code = run_gpu_burner(0)
    else:
        print("Usage: python gpu_burner.py <device_id> <pid_file_path>")
        exit_code = 1

    sys.exit(exit_code)
