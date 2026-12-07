#!/usr/bin/env python3
"""Step 3 · Base (best prompt) vs adapted on the SAME dev task IDs (25′).

    python steps/3_compare.py --adapter adapters/n21-lora              # default plan below, k = 3
    python steps/3_compare.py --adapter adapters/n21-lora --limit 20   # first 20 dev tasks per contract (faster)
    python steps/3_compare.py --adapter <instructor adapter> --label recorded
                                    # "recorded" = the ADAPTER was trained by the instructor (no GPU / out of
                                    # time); the evaluation itself still runs live on your machine.

Default plan (trained contract = tool):
  tool  base·zero   base·few   [base·many with --many]   adapted·zero      ← the comparison
  sql   base·few    adapted·few                                           ← regression check: same prompt,
                                                                            only the adapter differs
The base gets every prompt mode and keeps its best one: that is "the strongest prompting baseline".
Writes results/<run>.json and results/summary.md.

Free track (your benchmark; see labkit/custom.py for the formats):
    python steps/3_compare.py --adapter adapters/my-lora --bench data/custom/dev.jsonl --scorer json
    python steps/3_compare.py --adapter adapters/my-lora --bench my_bench.py --regress none
"""
import argparse
import gc
import json

from _common import ROOT, banner

from labkit import data, evaluate
from labkit.generate import HFBackend

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--trained", default="tool", choices=["tool", "sql"])
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--limit", type=int, help="first N dev tasks per contract")
ap.add_argument("--many", action="store_true", help="also run many-shot (3 × examples): slower, longer prompts")
ap.add_argument("--label", default="live", choices=["live", "recorded"])
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--merge-eval", action="store_true", help="merge LoRA into the evaluation model to avoid per-token adapter overhead")
ap.add_argument("--resume", action="store_true", help="reuse completed runs only when model, IDs and decoding settings match")
# free track
ap.add_argument("--bench", help="free track: your benchmark (JSONL / .py / hf:…) → compare on it instead of LogiX")
ap.add_argument("--data", help="free track: training data, for the base's few-shot examples (default data/custom/train.jsonl)")
ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="free track: the base model your adapter was trained on")
ap.add_argument("--scorer", default="exact", help="free track: default scorer for items without one")
ap.add_argument("--threshold", type=float, help="free track: score ≥ threshold counts as PASS (default 1, chrf 0.5)")
ap.add_argument("--shots", type=int, default=4, help="free track: few-shot examples for the base")
ap.add_argument("--max-new", type=int, default=160)
ap.add_argument("--regress", default="logix-sql", help='free track: "logix-sql" | a second benchmark | "none"')
a = ap.parse_args()
if a.bench:
    import _free_compare
    _free_compare.run(a)
    raise SystemExit(0)

other = "sql" if a.trained == "tool" else "tool"
dev = [t for t in data.load_tasks() if t["split"] == "dev"]
pick = lambda c: [t for t in dev if t["contract"] == c][: a.limit] if a.limit else [t for t in dev if t["contract"] == c]

runs = []
base = HFBackend(model_id=a.model)
for mode in ["zero", "few"] + (["many"] if a.many else []):
    runs.append(("base", a.trained, mode, base))
runs.append(("base", other, "few", base))
results = []
def run_or_resume(name, backend, tasks, contract, mode, label):
    path = ROOT / "results" / f"{name}.json"
    if a.resume and path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        wanted = {"task_ids": sorted(t["task_id"] for t in tasks), "model": backend.label,
                  "k": a.k, "temperature": a.temperature, "mode": mode, "label": label,
                  "max_new_tokens": a.max_new, "batch_size": a.batch}
        different = [key for key, value in wanted.items() if cached.get(key) != value]
        if different:
            raise SystemExit(f"cannot resume {name}: different {different}")
        print(f"  reuse completed run: {name}", flush=True)
        return cached
    return evaluate.run(backend, tasks, contract, mode=mode, k=a.k, temperature=a.temperature,
                        batch_size=a.batch, label=label, max_new_tokens=a.max_new)

for who, c, mode, be in runs:
    banner(f"{who} · {c} · {mode}")
    r = run_or_resume(f"{who}-{c}-{mode}", be, pick(c), c, mode, "live")
    r["name"] = f"{who}-{c}-{mode}"
    evaluate.save(r, r["name"])
    results.append(r)
# free the base model completely before loading the adapted one (runs/be still pointed at it)
runs.clear()
be = None
del base
gc.collect()
try:
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
except ImportError:
    pass

adapted = HFBackend(model_id=a.model, adapter=str(ROOT / a.adapter), merge_adapter=a.merge_eval)
for c, mode in ((a.trained, "zero"), (other, "few")):
    banner(f"adapted · {c} · {mode}")
    r = run_or_resume(f"adapted-{c}-{mode}", adapted, pick(c), c, mode, a.label)
    r["name"] = f"adapted-{c}-{mode}"
    r["adapter"] = a.adapter
    r["adapter_origin"] = "instructor" if a.label == "recorded" else "student"
    r["evaluation"] = "live"
    r["adapter_merged_for_evaluation"] = a.merge_eval
    evaluate.save(r, r["name"])
    results.append(r)

best = max((r for r in results if r["name"].startswith("base") and r["contract"] == a.trained), key=lambda r: r["pass_k"])
ad = next(r for r in results if r["name"] == f"adapted-{a.trained}-zero")
reg_b = next(r for r in results if r["name"] == f"base-{other}-few")
reg_a = next(r for r in results if r["name"] == f"adapted-{other}-few")
assert ad["task_ids"] == best["task_ids"], "base and adapted must be scored on the same task IDs"
verdict = {
    "trained_contract": a.trained, "best_base_prompt": best["mode"], "k": a.k,
    "adapter_merged_for_evaluation": a.merge_eval,
    "pass_k": {"base_best": best["pass_k"], "adapted": ad["pass_k"]},
    "tokens_per_solved": {"base_best": best["tokens_per_solved"], "adapted": ad["tokens_per_solved"]},
    "regression": {"contract": other, "base": reg_b["pass_k"], "adapted": reg_a["pass_k"],
                   "delta": round(reg_a["pass_k"] - reg_b["pass_k"], 4)},
}
(ROOT / "results" / "compare.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
md = "# Kết quả bước 3\n\n" + evaluate.table(results) + "\n\n```json\n" + json.dumps(verdict, indent=1) + "\n```\n"
(ROOT / "results" / "summary.md").write_text(md, encoding="utf-8")
print("\n" + evaluate.table(results))
print(json.dumps(verdict, indent=1))
