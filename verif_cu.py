import time
import torch

print("torch       :", torch.__version__)
print("CUDA build  :", torch.version.cuda)
print("cuDNN       :", torch.backends.cudnn.version())
print("CUDA dispo  :", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU         :", p.name, f"| {p.total_memory/1024**3:.1f} Go | compute {p.major}.{p.minor}")
    for dev in ("cpu", "cuda"):
        a = torch.randn(4096, 4096, device=dev); b = torch.randn(4096, 4096, device=dev)
        a @ b
        if dev == "cuda": torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(10): a @ b
        if dev == "cuda": torch.cuda.synchronize()
        dt = (time.perf_counter() - t) / 10
        print(f"matmul 4096 {dev:4}: {dt*1000:7.1f} ms  ({2*4096**3/dt/1e12:.2f} TFLOPS)")
