"""Recompute submission scores and comparison invariants from the saved raw trials."""
from collections import defaultdict
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
def load(name):
    return json.loads((root / 'results' / name).read_text(encoding='utf-8'))

checks = {}
for path in sorted((root / 'results').glob('*.json')):
    if not path.stem.startswith(('base-', 'adapted-', 'export-n21-')):
        continue
    result = json.loads(path.read_text(encoding='utf-8'))
    trials = result['trials']
    grouped = defaultdict(list)
    for trial in trials:
        grouped[trial['task_id']].append(trial)
    assert sorted(grouped) == result['task_ids'], path.name
    assert len(grouped) == result['n_tasks'], path.name
    for values in grouped.values():
        assert sorted(t['trial'] for t in values) == list(range(result['k'])), path.name
    passed = sum(t['ok'] for t in trials)
    pass_k = round(sum(all(t['ok'] for t in v) for v in grouped.values()) / len(grouped), 4)
    total_tokens = sum(t['prompt_tokens'] + t['completion_tokens'] for t in trials)
    assert result['pass_k'] == pass_k, path.name
    assert result['pass1'] == round(passed / len(trials), 4), path.name
    assert result['tokens_per_solved'] == (round(total_tokens / passed) if passed else None), path.name
    assert result['per_task'] == {tid:sum(t['ok'] for t in v) for tid,v in grouped.items()}, path.name
    checks[path.name] = {'trials':len(trials), 'passed':passed, 'total_tokens':total_tokens, 'pass_k':pass_k}

compare = load('compare.json')
base = [load(f'base-tool-{m}.json') for m in ('zero','few')]
adapted = load('adapted-tool-zero.json')
assert all(r['task_ids'] == adapted['task_ids'] and r['k'] == adapted['k'] for r in base)
assert max(r['pass_k'] for r in base) == compare['pass_k']['base_best']
assert adapted['pass_k'] == compare['pass_k']['adapted']
reg_base, reg_ad = load('base-sql-few.json'), load('adapted-sql-few.json')
assert reg_base['task_ids'] == reg_ad['task_ids'] and reg_base['k'] == reg_ad['k']
assert compare['regression']['base'] == reg_base['pass_k']
assert compare['regression']['adapted'] == reg_ad['pass_k']
exported = load('export.json')
assert exported['same_task_ids'] and exported['template_in_gguf']
assert exported['task_ids'] == adapted['task_ids'] and exported['k'] == adapted['k']
assert exported['files'][0]['pass_k'] == adapted['pass_k']
for entry in exported['files'][1:]:
    measured = load('export-' + Path(entry['file']).stem + '.json')
    assert measured['task_ids'] == adapted['task_ids']
    for key in ('k', 'temperature', 'max_new_tokens'):
        assert measured[key] == adapted[key]
    for key in ('pass_k', 'pass1', 'format'):
        assert entry[key] == measured[key]
output = {'status':'PASS', 'recomputed_from_raw_trials':checks,
          'same_tool_ids_and_k':True, 'same_regression_ids_and_k':True,
          'strongest_base_selected':True, 'export_same_ids_and_k':True}
(root / 'results/integrity_check.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
print(json.dumps(output,indent=2))
