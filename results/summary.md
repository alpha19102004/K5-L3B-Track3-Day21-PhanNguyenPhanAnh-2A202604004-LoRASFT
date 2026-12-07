# Kết quả bước 3

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| base-tool-zero | tool | zero | 0.18 | 0.15 | 1.00 | 946 | 9489 | live |
| base-tool-few | tool | few | 0.38 | 0.35 | 1.00 | 1921 | 10341 | live |
| base-sql-few | sql | few | 0.30 | 0.10 | 0.63 | 471 | 1679 | live |
| adapted-tool-zero | tool | zero | 0.97 | 0.95 | 1.00 | 1037 | 3154 | live |
| adapted-sql-few | sql | few | 0.35 | 0.35 | 1.00 | 471 | 1457 | live |

```json
{
 "trained_contract": "tool",
 "best_base_prompt": "few",
 "k": 3,
 "adapter_merged_for_evaluation": true,
 "pass_k": {
  "base_best": 0.35,
  "adapted": 0.95
 },
 "tokens_per_solved": {
  "base_best": 10341,
  "adapted": 3154
 },
 "regression": {
  "contract": "sql",
  "base": 0.1,
  "adapted": 0.35,
  "delta": 0.25
 }
}
```
