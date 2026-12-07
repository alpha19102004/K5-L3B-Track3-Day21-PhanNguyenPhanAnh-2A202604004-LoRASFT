"""Record package versions and the real outcome of importing PyTorch / probing CUDA."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", help="JSON path relative to the repo; defaults to environment/runtime_check by outcome")
args = parser.parse_args()
result = {"platform": platform.platform(), "python": sys.version, "executable": sys.executable, "packages": {}}
for name in ("torch", "transformers", "peft", "accelerate", "numpy", "tokenizers", "gguf", "pytest"):
    try:
        result["packages"][name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        result["packages"][name] = None
try:
    import torch
    result.update(torch_import=True, cuda_available=torch.cuda.is_available())
    if result["cuda_available"]:
        result.update(gpu=torch.cuda.get_device_name(0), gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                      capability=list(torch.cuda.get_device_capability(0)), cuda_version=torch.version.cuda)
except Exception as error:
    result.update(torch_import=False, error_type=type(error).__name__, error=str(error))
path = ROOT / args.out if args.out else ROOT / "results" / ("environment.json" if result["torch_import"] else "runtime_check.json")
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
