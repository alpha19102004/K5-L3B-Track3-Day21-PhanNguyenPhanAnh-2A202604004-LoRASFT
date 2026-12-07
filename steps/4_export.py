#!/usr/bin/env python3
"""Step 4 · Merge → GGUF → quantise → serve → re-run the dev slice (20′).

    python steps/4_export.py --adapter adapters/n21-lora                 # f16 + Q8_0 + Q4_K_M
    python steps/4_export.py --adapter adapters/n21-lora --limit 20 --quants Q4_K_M

Needs llama.cpp: macOS `brew install llama.cpp`; Linux/Colab: the script downloads the pinned prebuilt
build. The converter (convert_hf_to_gguf.py) is fetched from the same tag.
Compares every exported file against the pre-export score in results/adapted-<contract>-zero.json.
Free track: --bench <same benchmark as step 3> [--model <base>] compares against results/adapted-custom-zero.json.
"""
import argparse
import json
import os
import platform

from _common import ROOT, banner

from labkit import data, evaluate, export
from labkit.generate import ServerBackend

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--contract", default="tool", choices=["tool", "sql"])
ap.add_argument("--quants", nargs="+", default=["Q8_0", "Q4_K_M"])
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--limit", type=int)
ap.add_argument("--port", type=int, default=8090, help="llama-server port (Colab already uses 8080)")
ap.add_argument("--ctx", type=int, default=32768, help="total server context across four slots; 16384 fits a 6 GB GPU for zero-shot")
ap.add_argument("--no-template-kwargs", action="store_true",
                help="experiment: do NOT send enable_thinking=false to the server (what changes?)")
ap.add_argument("--bench", help="free track: re-run YOUR benchmark on the GGUF (same file as step 3)")
ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="free track: the base model of the adapter")
ap.add_argument("--scorer", default="exact")
ap.add_argument("--threshold", type=float)
ap.add_argument("--max-new", type=int, default=160)
a = ap.parse_args()

# Validate the comparison before spending time merging and converting weights.
if a.bench:
    from labkit import custom
    bench = custom.Bench(a.bench, default_scorer=a.scorer, threshold=a.threshold)
    dev = bench.items[: a.limit or None]
    reference = ROOT / "results" / "adapted-custom-zero.json"
    ids = [t["id"] for t in dev]
else:
    dev = [t for t in data.load_tasks() if t["split"] == "dev" and t["contract"] == a.contract][: a.limit or None]
    reference = ROOT / "results" / f"adapted-{a.contract}-zero.json"
    ids = [t["task_id"] for t in dev]
before = json.loads(reference.read_text(encoding="utf-8"))
for key, value in (("k", a.k), ("temperature", a.temperature), ("max_new_tokens", a.max_new)):
    if before.get(key, value) != value:
        raise SystemExit(f"export {key}={value} differs from the HF reference ({before[key]})")
before = evaluate.subset_result(before, ids)

banner("merge")
merged = export.merge(a.adapter, "out/merged", model_id=a.model)
tools = export.llama_tools()
if not tools["quantize"] or not tools["server"]:
    tools.update(export.fetch_binaries())
from pathlib import Path
src = Path(tools["src"]) if tools["convert"] else export.fetch_converter()

banner("convert → GGUF f16")
f16 = export.convert(merged, ROOT / "out" / ("custom-f16.gguf" if a.bench else "n21-f16.gguf"), src)
files = [f16] + [export.quantize(tools["quantize"], f16, q) for q in a.quants]
tpl = export.gguf_template(files[-1], src)
print(f"chat template stored in GGUF: {'yes' if tpl else 'NO'} ({len(tpl or '')} chars)")

if a.no_template_kwargs:
    import labkit.prompts as P
    P.chat_kwargs = lambda: {}

rows = [before | {"name": "adapted (HF, trước export)"}]
gpu = 99 if platform.system() == "Darwin" or os.environ.get("N21_GPU_LAYERS") else 0
for f in files:
    banner(f"serve {f.name}")
    with export.Server(tools["server"], f, port=a.port, ctx=a.ctx,
                       gpu_layers=int(os.environ.get("N21_GPU_LAYERS", gpu))) as srv:
        be = ServerBackend(srv.url, label=f.name)
        r = (custom.evaluate(be, bench, dev, mode="zero", k=a.k, temperature=a.temperature,
                             max_new_tokens=a.max_new, batch_size=a.batch, label="live") if a.bench
             else evaluate.run(be, dev, a.contract, mode="zero", k=a.k, temperature=a.temperature,
                               max_new_tokens=a.max_new, batch_size=a.batch, label="live"))
    r["name"] = f.name
    r["size_mb"] = round(f.stat().st_size / 1e6, 1)
    evaluate.save(r, "export-" + f.stem)
    rows.append(r)

ids_ok = all(r["task_ids"] == rows[0]["task_ids"] for r in rows[1:])
out = {"files": [{"file": r["name"], "size_mb": r.get("size_mb"), "pass_k": r["pass_k"], "pass1": r["pass1"],
                  "format": r["format"]} for r in rows],
       "template_in_gguf": bool(tpl), "same_task_ids": bool(ids_ok), "template_kwargs_sent": not a.no_template_kwargs,
       "task_ids": before["task_ids"], "k": a.k, "temperature": a.temperature, "max_new_tokens": a.max_new,
       "server_context": a.ctx,
       "track": "free" if a.bench else "logix", "bench": a.bench}
(ROOT / "results" / "export.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("\n" + evaluate.table(rows))
print(json.dumps(out, indent=1))
