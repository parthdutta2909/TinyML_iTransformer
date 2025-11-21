import time
import psutil
import torch


class PerformanceTracker:
    """
    Measures time and RAM usage between enter and exit.
    Used as:
        with PerformanceTracker(device, "test_normal"):
            ...
    """

    def __init__(self, device="cpu", label="run"):
        self.device = device
        self.label = label

    def __enter__(self):
        self.start_time = time.time()
        self.process = psutil.Process()
        self.start_mem = self.process.memory_info().rss / (1024 * 1024)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        end_time = time.time()
        end_mem = self.process.memory_info().rss / (1024 * 1024)

        print("\n=========== PERFORMANCE REPORT ===========")
        print(f"Label       : {self.label}")
        print(f"Time (sec)  : {end_time - self.start_time:.2f}")
        print(f"RAM Change  : {end_mem - self.start_mem:.2f} MB")
        print("===========================================\n")


def model_size_report(model):
    total_params = sum(p.numel() for p in model.parameters())
    size_mb = total_params * 4 / 1024 / 1024
    print("\n=========== MODEL SIZE REPORT ===========")
    print(f"Parameters : {total_params:,}")
    print(f"Approx RAM : {size_mb:.2f} MB")
    print("=========================================\n")
