#%%
import cupy as cp
print("CUDA available:", cp.is_available())
print("Number of GPUs:", cp.cuda.runtime.getDeviceCount())
print("Current device name:", cp.cuda.runtime.getDeviceProperties(0)['name'].decode())

#%%
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA device count:", torch.cuda.device_count())
    print("Current CUDA device:", torch.cuda.current_device())
    print("CUDA device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
