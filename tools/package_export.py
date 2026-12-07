"""Bundle only the code, benchmark, HF reference and trained adapter needed to finish CP4 on Colab."""
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
adapter = ROOT / "adapters/n21-lora"
required = [adapter / "adapter_config.json", adapter / "adapter_model.safetensors",
            ROOT / "results/adapted-tool-zero.json"]
for path in required:
    if not path.is_file():
        raise SystemExit(f"missing input: {path.relative_to(ROOT)}")
files = [ROOT / "requirements.txt", ROOT / "verify.py"]
for directory in ("labkit", "logix", "steps"):
    files += list((ROOT / directory).glob("*.py"))
files += list((ROOT / "data").glob("*.jsonl"))
files += list((ROOT / "results").glob("*.json"))
files += [p for p in adapter.iterdir() if p.is_file()]
out = ROOT / "out/lab21-export-input.zip"
out.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
    for path in sorted(set(files)):
        archive.write(path, path.relative_to(ROOT).as_posix())
print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")
