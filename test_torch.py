import torch

print("PyTorch version:", torch.__version__)
print("CUDA available :", torch.cuda.is_available())
print("MPS available  :", torch.backends.mps.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

x = torch.rand(2, 3, device=device)
print(f"Tensor on {device}:\n", x)