"""Optional pacing for long training runs on a laptop."""

import subprocess
import time

import torch


class LaptopPacing:
    def __init__(self, device, delay=0.0, temperature_limit=None):
        self.device = device
        self.delay = delay
        self.temperature_limit = temperature_limit
        self.next_check = 0.0

    def temperature(self):
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10)
        return max(int(value) for value in result.stdout.splitlines())

    def wait(self):
        if self.device.type == "cuda" and (self.delay or self.temperature_limit):
            torch.cuda.synchronize(self.device)
        if self.delay:
            time.sleep(self.delay)
        if self.temperature_limit is None or time.monotonic() < self.next_check:
            return
        temperature = self.temperature()
        if temperature >= self.temperature_limit:
            target = self.temperature_limit - 10
            print(f"Cooling pause: GPU {temperature} C. Waiting for {target} C.", flush=True)
            while temperature > target:
                time.sleep(5)
                temperature = self.temperature()
            print(f"GPU {temperature} C. Continuing.", flush=True)
        self.next_check = time.monotonic() + 10
