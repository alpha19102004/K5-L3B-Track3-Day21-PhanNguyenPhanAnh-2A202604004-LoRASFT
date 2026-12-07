"""Recheck the bundled pool and write measured data/split evidence (no model inference)."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from labkit import data
from logix.tasks import build_db, check_sql, check_tool_episode
from logix.world import call_tool, clone


def audit(tokenize=False, model="Qwen/Qwen3-0.6B"):
    pool, report = data.load_pool()
    tasks = data.load_tasks()
    by_id = {t["task_id"]: t for t in tasks}
    rows = [r for trajectory in pool for r in data.decision_rows(trajectory)]
    data.assert_no_leak(rows, tasks)
    world = build_db()
    failed = []
    for trajectory in pool:
        task = by_id[trajectory["task_id"]]
        if trajectory["contract"] == "tool":
            db = clone(world)
            for message in trajectory["messages"]:
                for call in message.get("tool_calls", []):
                    fn = call["function"]
                    call_tool(db, fn["name"], fn["arguments"])
            verdict = check_tool_episode(world, task, trajectory["messages"], db)
            db.close()
        else:
            verdict = check_sql(world, task, trajectory["messages"][-1]["content"])
        if not verdict.ok:
            failed.append({"task_id": task["task_id"], "reason": verdict.reason})
    train_ids = {t["task_id"] for t in tasks if t["split"] == "train"}
    dev_ids = {t["task_id"] for t in tasks if t["split"] == "dev"}
    sql_groups = {split: {t["gold_sql"] for t in tasks if t["split"] == split and t["contract"] == "sql"}
                  for split in ("train", "dev")}
    sample = random.Random(21).sample(pool, 10)
    report.update(
        track="logix", seed=21,
        files={name: {"sha256": hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest()}
               for name in ("tasks.jsonl", "trajectories.jsonl")},
        splits={contract: dict(Counter(t["split"] for t in tasks if t["contract"] == contract))
                for contract in ("tool", "sql")},
        trajectories_by_contract=dict(Counter(t["contract"] for t in pool)),
        rows_by_contract=dict(Counter(r["contract"] for r in rows)),
        train_dev_task_overlap=len(train_ids & dev_ids),
        training_rows_outside_train=len({r["task_id"] for r in rows} - train_ids),
        sql_answer_groups=len(sql_groups["train"] | sql_groups["dev"]),
        sql_answer_group_overlap=len(sql_groups["train"] & sql_groups["dev"]),
        rechecked_trajectories=len(pool), checker_failures=failed,
        sampled_pass_trajectories=[{"task_id": t["task_id"], "contract": t["contract"],
                                    "family": t["family"], "source": t["source"],
                                    "user": t["user"], "messages": t["messages"]} for t in sample],
    )
    if tokenize:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model)
        report["tokenizer"] = model
        report["token_stats"] = {}
        for contract in ("tool", "sql"):
            examples = [data.build_example(tok, row, max_length=1536) for row in rows if row["contract"] == contract]
            total = sum(len(ex.input_ids) for ex in examples)
            supervised = sum(ex.n_supervised for ex in examples)
            report["token_stats"][contract] = {
                **data.token_stats([len(ex.input_ids) for ex in examples]),
                "tokens": total, "supervised_tokens": supervised, "supervised_share": round(supervised / total, 4),
            }
    path = ROOT / "results/data_audit.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sampled_pass_trajectories"}, ensure_ascii=False, indent=2))
    if failed:
        raise SystemExit("stored PASS trajectories failed rechecking; inspect results/data_audit.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenize", action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    args = parser.parse_args()
    audit(args.tokenize, args.model)
