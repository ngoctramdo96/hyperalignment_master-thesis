import psutil
from pynvml import *

def print_cpu_memory():
    mem = psutil.virtual_memory()
    print("=== CPU Memory (RAM) ===")
    print(f"Total RAM:     {mem.total / 1024**3:.2f} GB")
    print(f"Available RAM: {mem.available / 1024**3:.2f} GB")
    print(f"Used RAM:      {mem.used / 1024**3:.2f} GB")
    print(f"RAM Usage:     {mem.percent:.2f}%")
    print()

def print_gpu_memory():
    nvmlInit()
    handle = nvmlDeviceGetHandleByIndex(0)  # Change if you have multiple GPUs
    mem_info = nvmlDeviceGetMemoryInfo(handle)
    print("=== GPU Memory ===")
    print(f"Total GPU memory: {mem_info.total / 1024**3:.2f} GB")
    print(f"Free GPU memory:  {mem_info.free / 1024**3:.2f} GB")
    print(f"Used GPU memory:  {mem_info.used / 1024**3:.2f} GB")

if __name__ == "__main__":
    print_cpu_memory()
    print_gpu_memory()