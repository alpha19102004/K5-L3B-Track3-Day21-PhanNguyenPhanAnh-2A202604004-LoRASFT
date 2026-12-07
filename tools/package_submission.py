"""Package the measured submission, trained adapter and Q4 GGUF into one local ZIP."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    subprocess.run([sys.executable, str(ROOT / "tools/check_results.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "tools/write_report.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "verify.py")], check=True)
    adapter = ROOT / "adapters/n21-lora"
    primary = ROOT / "out/n21-Q4_K_M.gguf"
    if not (adapter / "adapter_model.safetensors").is_file() or not primary.is_file():
        raise SystemExit("adapter and Q4_K_M GGUF must exist before packaging")
    source = ROOT / ".runtime/model_metadata.json"
    if source.exists():
        if not (ROOT / "results/model_source.json").exists():
            shutil.copy2(source, ROOT / "results/model_source.json")
        revision = json.loads(source.read_text(encoding="utf-8"))["revision"]
        license_path = ROOT / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots" / revision / "LICENSE"
        if license_path.exists():
            shutil.copy2(license_path, adapter / "LICENSE")
    meta = json.loads((ROOT / "results/train_meta.json").read_text(encoding="utf-8"))
    compare = json.loads((ROOT / "results/compare.json").read_text(encoding="utf-8"))
    c = meta["config"]
    card = f"""# Qwen3-0.6B · LogiX LoRA SFT

Base: `{c['model_id']}`. Adapter trained live for the individual LAB 21 submission of Phan Nguyen Phan Anh (2A202604004).
Training: {meta['dataset']['rows']} held-out-safe tool decision rows, rank {c['r']}, alpha {c['alpha']}, target {c['target_modules']}, learning rate {c['lr']}, epochs {c['epochs']}, seed {c['seed']}.
Loss supervises only the final assistant decision, including EOS; tool observations remain context.

Measured tool pass^{compare['k']}: best base prompt ({compare['best_base_prompt']}) {compare['pass_k']['base_best']:.4f}; adapted zero-shot {compare['pass_k']['adapted']:.4f}.
SQL regression: {compare['regression']['base']:.4f} to {compare['regression']['adapted']:.4f}.
See results/ for task IDs, per-trial verdicts/token counts and GGUF round-trip results. These results describe the measured LogiX slice only.

The base model is Apache-2.0; its license is included when available. Training data is the synthetic course-provided LogiX pool; no separate public dataset license is asserted.
"""
    (adapter / "README.md").write_text(card, encoding="utf-8")
    artifacts = [p for p in adapter.iterdir() if p.is_file()] + list((ROOT / "out").glob("*.gguf"))
    manifest = [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)}
                for p in sorted(artifacts)]
    (ROOT / "results/artifacts.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    paths = [p for p in ROOT.iterdir() if p.is_file() and (p.suffix in (".md", ".txt", ".py") or p.name == ".gitignore")]
    suffixes = {".py", ".ps1", ".json", ".jsonl", ".md", ".txt", ".ipynb", ".xml", ".svg", ".png", ".html"}
    for folder in ("labkit", "logix", "steps", "tests", "tools", "data", "submission", "results", "notebooks", "assets", "examples"):
        paths += [p for p in (ROOT / folder).rglob("*") if p.is_file() and p.suffix in suffixes]
    paths += [p for p in adapter.iterdir() if p.is_file()] + [primary]
    out = ROOT / "out/Lab21-PhanNguyenPhanAnh-2A202604004.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(set(paths)):
            archive.write(path, path.relative_to(ROOT).as_posix())
    print(f"Submission ZIP: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
