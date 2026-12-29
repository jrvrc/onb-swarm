# EXP-010 Final Frozen Test Pre-Flight Context Audit (`test.jsonl`, n=102)

- `test.jsonl` SHA256 `f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61` verified before parsing; `dev.jsonl` SHA256 `10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2` unchanged.
- Selector: frozen `phase3a.build_rich_task_row` (caps extra=1500, prompt=3200); no logic/cap changes.
- Zero-leak proof: `selector(stub) == selector(gold)` **102/102 PASS**; target-body leaks **0** across 102 tasks; output rows contain no gold fields.
- Modes: `{'compile': 87, 'test': 15}`; packages: **7**.

## Prompt token stats (exact Qwen2.5-Coder-1.5B-Instruct tokenizer)

| Field | mean | p50 | p90 | max |
| :--- | ---: | ---: | ---: | ---: |
| Base prompt | 1470.7 | 1682.0 | 1741.9 | 1790 |
| Rich prompt | 2745.5 | 3117.0 | 3153.9 | 3169 |
| Helper section only | 1274.9 | 1432.5 | 1443.0 | 1464 |

- Helper declarations selected/task: mean 78.74, p50 91.0, p90 110.0, max 110.
- Std-only symbol index: **7,674** entries (no test files, `source=std` only; task-local package siblings indexed per lookup only); cache `/home/vm/.cache/exp010_blood/symbol_index/std_v0.0.25.json` sha256 `02d1f39d7f812b7069aa115832ae1bb223244d74185f227550f77ffd556ca206`.
