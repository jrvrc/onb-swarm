# EXP-010 Phase 3a — Non-Cheating Helper-Signature Context Audit (dev, n=40)

- Selector never inspects/parses/references `gold_body`; `dev_rich_ctx.jsonl` contains no gold fields.
- Caps: max extra `1500` tokens, max total rich prompt `3200` tokens.
- `dev.jsonl` SHA256 `10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2` unchanged; `test.jsonl` SHA256 `f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61` whole-file check only (never parsed/loaded/evaluated).

## Prompt token counts (Qwen2.5-Coder tokenizer, prompt only)

| Metric | Base prompt | Rich prompt | Extra helper section |
| :--- | ---: | ---: | ---: |
| p50 | 988.5 | 2358.0 | 1433.0 |
| p90 | 1560.1 | 2993.2 | 1438.0 |
| max | 1634 | 3071 | 1438 |

## Post-hoc helper coverage (previously missing gold-referenced helpers, Phase 2.5 baseline 28/40 tasks)

- Tasks with >=1 missing helper before: **28/40**
- Tasks with >=1 previously missing helper now visible: **28/28** (100.0%)
- Tasks with ALL previously missing helpers now visible: **27/28** (96.4%)
- Missing helper symbols before: **60**; now visible: **59** (98.3%)
- Tasks still missing a previously missing helper: **1**
- Target-body leak audit: **0 tasks with leaks** (normalized gold body / >=24-char gold lines checked post-hoc).

## Sibling file inclusion (task counts)

| File | Tasks |
| :--- | ---: |
| `src/text_util.blood` | 34 |
| `src/spec.blood` | 29 |
| `src/runner.blood` | 5 |
| `src/project.blood` | 5 |
| `src/main.blood` | 5 |
| `src/verdict.blood` | 4 |
| `src/locals.blood` | 4 |

## Tasks still missing any previously missing helper

- `tools/binsec::src/spec.blood::parse_mem_range::1274`: still missing ['U64_MAX'] (covered ['parse_c_uint']; rich 2917 tok)
