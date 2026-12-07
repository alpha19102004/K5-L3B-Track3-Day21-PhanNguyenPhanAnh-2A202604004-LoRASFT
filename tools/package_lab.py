"""Create a reviewable source/data bundle for Colab, excluding credentials, caches and large models."""
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
files = [p for p in ROOT.iterdir() if p.is_file() and (p.suffix in (".md", ".txt", ".py") or p.name == ".gitignore")]
for name in ("labkit", "logix", "steps", "tests", "tools", "data", "submission", "results", "notebooks"):
    files += [p for p in (ROOT / name).rglob("*") if p.is_file() and p.suffix in (".py", ".ps1", ".json", ".jsonl", ".md", ".ipynb")]
out = ROOT / "out/lab21-colab-input.zip"
out.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(set(files)):
        archive.write(path, path.relative_to(ROOT).as_posix())
print(f"{out} ({out.stat().st_size / 1e6:.2f} MB; {len(set(files))} files)")
