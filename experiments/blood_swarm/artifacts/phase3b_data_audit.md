# EXP-010 Phase 3b — CPU Data Prep Audit (rich-context SFT + std.* refresh)

- `dev.jsonl` SHA256 `10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2` unchanged; `test.jsonl` SHA256 `f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61` whole-file check only (never parsed/loaded/trained/evaluated).
- Zero-leak gate: **PASS** (dev direct body-substring/long-line hits = 0; train packages disjoint from frozen devtest package list; no dev/test body hashes; no package-prefix mentions in text). `test.jsonl` was not parsed; test package disjointness uses the frozen Phase 1.5 excluded package list.
- Selector invariance probe (train task `apps/bawk2::main.blood::cli_parse_args::2212`): `selector(stub) == selector(gold)` = **True**; selector never reads `gold_body`.

## Rich-context SFT (`train_tasks_rich_p3b.jsonl`)

- Rows: **1500** (unique tasks 1478; compile+test 11 unique × 3 = 33 rows; non-test 1467)
- Candidate stream 5556, tested 1584, skipped overlong `>4096` tokens: 117; parser fallback calls: 205
- Selection tiers (0=compile+test, 1=multi-file helper+std, 2=helper or std, 3=other): `{'0': 33, '1': 1153, '2': 235, '3': 79}`
- Multi-file helper-call rows: **1292**; std-using rows: **1369**; packages covered: **135**
- Rich prompt tokens p50/p90/max: **3162.0 / 3176.0 / 3195** (base p50 2120.5, extra helper p50 972.5)
- SFT total tokens (chat template + target + EOS) p50/p90/max/sum: **3489.0 / 3877.2 / 4088 / 5,105,404**

## std.* refresh (`train_std_refresh_p3b.jsonl`)

- Rows: **824** ({'api_signatures': 205, 'usage_prod': 420, 'usage_test': 199}); chunk tokens 1,119,971; tokens per epoch incl EOS **1,120,795**; truncated 0
- Pre-dedup usage 984 chunks/1,461,147 tok; API 222 chunks/231,035 tok; dedupe `{'usage': {'near_duplicate_dropped': 3, 'kept': 981}, 'api': {'kept': 222}}`
- Selected files: 157; module group weights `{'path': 0.1, 'text': 0.16, 'collections': 0.21, 'fs_io': 0.14, 'format': 0.16, 'os_sys': 0.12, 'core': 0.11}`

## Projected arm_b_full training hours (Phase 2 measured throughput, no overhead)

- std refresh: 0.457h; rich SFT: 2.482h; sum 2.939h

## File hashes

- rich: `ecf9b9d2c209cbb5154a40a5c7520f3fce3e9469f58ba1083e20936a831d1b39`
- std: `e055222f598b093c638dfea8a4e3b4eaa04ecf889358b6e9d40746e34a5fd945`
