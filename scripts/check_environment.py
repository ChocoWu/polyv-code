import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version

import torch

packages = {}
for name in ["torch", "torchvision", "transformers", "accelerate", "numpy", "pillow", "qwen-vl-utils", "av"]:
    try:
        packages[name] = version(name)
    except PackageNotFoundError:
        packages[name] = None
report = {"python": sys.version, "platform": platform.platform(), "architecture": platform.machine(),
          "packages": packages, "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
if torch.cuda.is_available():
    report["gpus"] = [{"name": torch.cuda.get_device_name(i),
                       "memory_gib": round(torch.cuda.get_device_properties(i).total_memory/2**30, 1),
                       "capability": torch.cuda.get_device_capability(i)} for i in range(torch.cuda.device_count())]
    report["bf16_supported"] = torch.cuda.is_bf16_supported()
    tensor = torch.randn(32, 32, device="cuda")
    report["cuda_matmul_finite"] = bool(torch.isfinite(tensor@tensor).all())
print(json.dumps(report, indent=2))
