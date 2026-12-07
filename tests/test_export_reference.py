import pytest

from labkit import evaluate
from test_data_and_eval import ReplayBackend, dev


def test_export_slice_recomputes_metrics_from_its_trials():
    class OneWrong(ReplayBackend):
        def chat(self, batch, contract, **kwargs):
            replies = super().chat(batch, contract, **kwargs)
            for messages, reply in zip(batch, replies):
                if messages[1]["content"] == dev("sql", 2)[1]["user"]:
                    reply.text = "```sql\nSELECT 0\n```"
                    reply.prompt_tokens = 1000
            return replies

    result = evaluate.run(OneWrong(), dev("sql", 3), "sql", k=3, progress=False)
    ids = [t["task_id"] for t in dev("sql", 2)]
    sliced = evaluate.subset_result(result, ids)
    assert sliced["task_ids"] == sorted(ids)
    assert len(sliced["trials"]) == 6
    assert sliced["pass1"] == sliced["pass_k"] == 0.5
    assert sliced["tokens_per_solved"] == 1140  # includes all three failed trials
    assert sliced["prompt_tokens_per_call"] == 550


def test_export_slice_rejects_unknown_tasks_and_incomplete_trials():
    result = evaluate.run(ReplayBackend(), dev("sql", 2), "sql", k=3, progress=False)
    with pytest.raises(ValueError):
        evaluate.subset_result(result, ["not-in-reference"])
    with pytest.raises(ValueError):
        evaluate.subset_result(result, [])
    result["trials"].pop()
    with pytest.raises(ValueError):
        evaluate.subset_result(result, result["task_ids"])
