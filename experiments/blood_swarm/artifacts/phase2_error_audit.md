# EXP-010 Phase 2.5 — CPU Diagnostic Audit (`dev`, n=40; `test.jsonl` sealed)

- Worktree branch `exp/exp010-blood` @ `39234c0352978d0e2627ee9b74e7c69c62f10f04`; pinned Blood `v0.0.25` `427981f4d5a53da52eaa1f70b75170bd23c2de46`.
- Read-only CPU audit; **`test.jsonl` was not loaded/parsed/trained/evaluated** (only whole-file SHA256 integrity check); no Kaggle/Modal job launched.
- `dev.jsonl` SHA256 `10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2`.

## 1. Stage A vs Stage B timing and budget

| Arm | Stage | Wall | Steps | Tokens processed | tok/s | Loss curve first → last (min) | Microstep first/last |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm_a_fork` | A CPT (2 ep) | 4,831.6s (1.342h) | 387 | 4,796,888 | 992.82 | 1.323 → 0.880 (0.683) | 1.212 / 1.054 |
| `arm_a_fork` | B SFT (1 ep) | 16,457.8s (4.572h) | 695 | 13,641,301 | 828.86 | 0.851 → 0.772 (0.384) | 0.558 / 0.493 |
| `arm_b_full` | A CPT (2 ep) | 7,038.6s (1.955h) | 387 | 4,796,888 | 681.51 | 1.323 → 0.786 (0.624) | 1.212 / 0.887 |
| `arm_b_full` | B SFT (1 ep) | 23,875.6s (6.632h) | 695 | 13,641,301 | 571.35 | 0.804 → 0.712 (0.350) | 0.537 / 0.458 |

- `arm_a_fork` dev generation: **584.2s (0.162h)** for 40 tasks / 11,032 tokens (mean 275.80 tok/task; 14.61s/task; 18.88 gen tok/s); peak VRAM **9.73 GB** (reserved 12.66 GB); AMP skips **0**, NaN/Inf hits **0**, floor hits **0**; total arm wall **21931.2s (6.092h)**, `wall_clock_stopped=False`.
- `arm_b_full` dev generation: **788.1s (0.219h)** for 40 tasks / 11,722 tokens (mean 293.05 tok/task; 19.70s/task; 14.87 gen tok/s); peak VRAM **10.40 GB** (reserved 13.16 GB); AMP skips **0**, NaN/Inf hits **0**, floor hits **0**; total arm wall **31761.6s (8.823h)**, `wall_clock_stopped=False`.

Notes: stage losses are optimizer-step window means from `loss_curve.jsonl`; summary `first_loss`/`last_loss` are first/last **microstep** losses. SFT `tokens_processed` includes the unflushed final 7-microbatch window (13,641,301 total vs 13,622,634 in logged optimizer steps). `tokens_per_sec` is measured wall-clock throughput from the run summary.

### Realistic T4 ETAs against 13.18h remaining quota

All ETA rows use measured single-T4 throughput (`arm_a_fork` CPT 992.82 tok/s, SFT 828.86 tok/s; `arm_b_full` CPT 681.51 tok/s, SFT 571.35 tok/s). Concurrent T4×2 reduces wall, not per-device GPU-hour consumption.

**Stage A CPT scaling (unique corpus tokens → processed tokens):**

| Unique tokens | Epochs | Processed | `arm_a_fork` CPT | `arm_b_full` CPT | `arm_b_full` full cycle (CPT+SFT+dev gen) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6M | 1 | 6M | 1.68h | 2.45h | 9.30h |
| 6M | 2 | 12M | 3.36h | 4.89h | 11.74h |
| 10M | 1 | 10M | 2.80h | 4.08h | 10.93h |
| 10M | 2 | 20M | 5.60h | 8.15h | 15.00h |

Current 2.4M-token corpus × 2 epochs = 4.8M processed tokens took 1.34h (`arm_a_fork`) / 1.96h (`arm_b_full`) CPT; full current cycle 6.08h / 8.81h. 6M×2 epochs on `arm_b_full` (11.74h full cycle) fits the 13.18h quota but **exceeds the 9.5h per-arm deadline** and leaves almost no margin; 10M×2 (15.00h) exceeds the quota. On `arm_a_fork`, 6M×2 (8.09h) and 10M×1 (7.53h) fit 9.5h; 10M×2 (10.33h) does not. If both arms run concurrently on T4×2, wall is the max arm time plus ~0.3h setup/Gate, but GPU-hour/quota consumption is not reduced.

**On-policy Repairer training (~1k–2k failures, SFT-like training throughput):**

| Failures | Avg seq tokens | Epochs | Processed | `arm_a_fork` train | `arm_b_full` train |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1,000 | 1 | 1.00M | 0.34h | 0.49h |
| 1,000 | 1,000 | 2 | 2.00M | 0.67h | 0.97h |
| 1,000 | 1,500 | 1 | 1.50M | 0.50h | 0.73h |
| 1,000 | 1,500 | 2 | 3.00M | 1.00h | 1.46h |
| 1,000 | 2,450 | 1 | 2.45M | 0.82h | 1.19h |
| 1,000 | 2,450 | 2 | 4.90M | 1.64h | 2.38h |
| 2,000 | 1,000 | 1 | 2.00M | 0.67h | 0.97h |
| 2,000 | 1,000 | 2 | 4.00M | 1.34h | 1.95h |
| 2,000 | 1,500 | 1 | 3.00M | 1.00h | 1.46h |
| 2,000 | 1,500 | 2 | 6.00M | 2.01h | 2.92h |
| 2,000 | 2,450 | 1 | 4.90M | 1.64h | 2.38h |
| 2,000 | 2,450 | 2 | 9.80M | 3.28h | 4.76h |

Representative Repairer training budget: ~0.5–2.4h (`arm_b_full`, 1 epoch, 1k–2k failures at 1k–2.45k-token sequences; double for 2 epochs). Rollout/inference cost can dominate: measured greedy dev generation was 19.70s/task (`arm_b_full`, 293 mean tokens; 14.87 gen tok/s) and 14.61s/task (`arm_a_fork`), so collecting 1k / 2k fresh failures with one ~293-token candidate each costs **5.47h / 10.95h** on one T4 for `arm_b_full` (4.06h / 8.11h for `arm_a_fork`). Batched decoding or T4×2 is needed if doing full on-policy rollouts; training alone is cheap.

## 2. Error diagnostics (`dev`, n=40)

### 2.1 Diagnostic-code histogram (raw occurrences / tasks affected)

| Code | `arm_a_fork` occ / tasks | `arm_b_full` occ / tasks |
| :--- | ---: | ---: |
| `argument_arity_mismatch` | 1 / 1 | 2 / 2 |
| `dot_call` | 2 / 2 | 2 / 2 |
| `moved_read_param` | 1 / 1 | 1 / 1 |
| `non_exhaustive_match` | 0 / 0 | 1 / 1 |
| `syntax_error` | 2 / 2 | 2 / 2 |
| `trait_impl` | 1 / 1 | 0 / 0 |
| `type_mismatch` | 4 / 4 | 2 / 2 |
| `unbound_name` | 36 / 21 | 39 / 14 |
| `unclosed_delimiter` | 1 / 1 | 1 / 1 |
| `unhandled_failure` | 3 / 3 | 1 / 1 |
| `unknown_field` | 0 / 0 | 3 / 3 |
| `unsupported_pattern` | 1 / 1 | 1 / 1 |
| `unterminated_string` | 0 / 0 | 1 / 1 |
| `view_escapes` | 0 / 0 | 1 / 1 |
| `test:assertion_failed` (test failure) | 1 / 1 | 1 / 1 |
| `test:bounds_check` (test failure) | 0 / 0 | 1 / 1 |

Raw diagnostic occurrences include load-stage cascades from malformed/truncated files (e.g. `arm_b_full` `unbound_name` = 39 occurrences across 14 tasks, of which 10 are isolated rank-0.25 tasks and the rest come from 4 rank-0.00 malformed/truncated files). Check/lint/test diagnostics: no `lint_error` rows occurred (lint only runs after clean check; test-mode tasks fail at test stage).

### 2.2 Errors per failing task

| Slice | `arm_a_fork` | `arm_b_full` |
| :--- | :--- | :--- |
| Rank 0.25 — 1 error | 31 / 31 (100%) | 24 / 24 (100%) |
| Rank 0.25 — 2–3 errors | 0 | 0 |
| Rank 0.25 — 4+ errors | 0 | 0 |
| Rank 0.00 — diagnostic counts | {'5': 1, '8': 2} | {'5': 2, '11': 1, '12': 1} |
| Rank 0.60 — test-only errors | 1 tasks | 2 tasks |

All 24 `arm_b_full` rank-0.25 failures have **exactly one blocking diagnostic** (also 31/31 for `arm_a_fork`), which is high repair tractability.

### 2.3 `arm_b_full` actionability buckets (mutually exclusive primary bucket)

| Bucket | Count | % of 30 failing | Tasks |
| :--- | ---: | ---: | --- |
| A — local / 1–2 line syntax/type/mode/effect fix | 5 | 16.7% | `generate_env_ini::12666`, `is_reserved_stub_assign::11164`, `validate_common_ini::8112`, `extract_yaml_block_kv::16375`, `empty_verdict::604` |
| B — missing/hallucinated API/field/method/cross-module symbol | 15 | 50.0% | `copy_tree_clean::279`, `resolve_blood_binary::1321`, `extract_leak_pcs::14061`, `find_enclosing_symbol::14869`, `has_elf_section::515`, `query_binsec_version::6585`, `render_summary_json::1864`, `check_named_selftest::6675`, `collect_harness_blood_files::9255`, `parse_mem_range::1274`, `normalize_toml_segment::2496`, `locate::1398`, `render::507`, `suggest::4064`, `test_evidence::875` |
| C — structural / semantic / signature mismatch | 3 | 10.0% | `disassemble_leak_pc::16556`, `render_summary_md::4069`, `verify_summary_invariants::5439` |
| D — truncation / max_tokens=640 cutoff | 5 | 16.7% | `format_objdump_window::15525`, `extract_main_body::8024`, `sanitize_yaml_line::10956`, `parse_check_triple::7347`, `locals::3118` |
| E — compile-clean test failure (`Rank 0.60`) | 2 | 6.7% | `is_hex_toml_array::6517`, `decide::2140` |

**Prompt-context-missing check (critical B sub-check):** **23/30 (76.7%)** of `arm_b_full` failing tasks have gold bodies referencing at least one Blood package declaration (helper fn/const/type) **absent from the prompt**; across all 40 dev tasks this is **28/40 (70.0%)** (5/10 passing dev tasks also reference a missing declaration, so it is a strong risk factor, not deterministic). Missing-context counts by bucket: A 4/5, B 10/15, C 3/3, D 4/5, E 2/2. This is **not token-cap truncation**: max dev prompt is **1634 tokens** vs cap **1800**, and zero dev prompts were dropped for length. The dataset prompt builder only selects supporting cross-file declarations whose names appear in the visible target-file context/tests; the target body is elided first, so helpers referenced only by the gold body (mostly `src/text_util.blood`: `split_ws`, `trim_ascii`, `parse_prefixed_hex_u64`, `is_ascii_ws`, `json_escape`, `md_escape`, etc.) are never selected. Separately, for the **10** isolated rank-0.25 `unbound_name` tasks, the *generated* unbound symbols (e.g. `split_lines`, `trim_newlines`, `serde_json.Value`, `std.path.resolve_in`) are NOT in the prompt or gold; those are model hallucinations, while the gold body often needs an omitted `text_util` helper instead.

Bucket notes: A = local diagnostic with direct compiler hint/one-line mode/effect/borrow/arity fix on a compile-only task (`empty_verdict`, `is_reserved_stub_assign`, `extract_yaml_block_kv`, `generate_env_ini`, `validate_common_ini`); C = locally-looking diagnostic but semantically/structurally wrong on a test task (`render_summary_md`, `verify_summary_invariants`) or wrong API signature/control flow (`disassemble_leak_pc`); B = unknown/unbound field/method/API (`unknown_field`, `dot_call`, `unbound_name`).

### 2.4 Dev `compile+test` slice (`mode=test`, n=11)

| Task | `arm_a_fork` | Reason (A) | `arm_b_full` | Reason (B) |
| :--- | ---: | :--- | ---: | :--- |
| `tools/binsec::src/elf_model.blood::extract_leak_pcs::14061` | 0.25 (check_error) | unhandled_failure@358:`std.text.parse_u64` raises `std.Overflow`, `std.Malformed`, which are not handled here — write `try ...`, or handle the | 0.25 (check_error) | unbound_name@354:split_lines (src/elf_model.blood) at src/elf_model.blood:354:23 |
| `tools/binsec::src/elf_model.blood::format_objdump_window::15525` | 0.25 (check_error) | type_mismatch@406:found `str`; `str` does not support `[]` indexing; `s.byte(i)` is the byte at `i`, `s[a..b]` the text between two byte o | 0.25 (check_error) | type_mismatch@434:expected `u64`, found `i64`: convert it with `.to_u64()` (blood_binsec.format_objdump_window) at src/elf_model.blood:434 |
| `tools/binsec::src/runner.blood::render_summary_json::1864` | 0.25 (check_error) | trait_impl@87:no impl of `std.Json` for `blood_binsec.Summary` (blood_binsec.render_summary_json) at src/runner.blood:87:12 (expr 2) | 0.25 (check_error) | unbound_name@87:serde_json.Value is not bound; did you mean cli.Value or std.json.Value? (src/runner.blood) at src/runner.blood:87:15 |
| `tools/binsec::src/runner.blood::render_summary_md::4069` | 0.25 (check_error) | argument_arity_mismatch@138:expected 11 arguments, got 10: match the signature — a parameter's default (`= value`) counts only if `blood check` acce | 0.25 (check_error) | unsupported_pattern@142:a bare `Pass` is no variant of the matched type; a lowercase name binds, or `_` matches anything (blood_binsec.render_su |
| `tools/binsec::src/runner.blood::verify_summary_invariants::5439` | 0.25 (check_error) | unbound_name@162:format_verdict (src/runner.blood) at src/runner.blood:162:65 | 0.25 (check_error) | type_mismatch@162:.Pass is not a variant: this type is a struct, and its value is 'Name { field: .. }' (blood_binsec.verify_summary_invari |
| `tools/binsec::src/spec_scan.blood::extract_main_body::8024` | 0.00 (syntax_error) | unbound_name@563:validate_workflow_image_text (src/spec.blood) at src/spec.blood:563:5; unbound_name@601:scan_blood_code (src/spec.blood) at src/spec.blood:601:17; unclosed_delimiter@182:unclosed delimiter (missing `}` before `priv`) (src/spec_scan.blood) at src/spec_scan.blood:182:52; unbound_name@27:scan_blood_code (src/spec_validator_tests.blood) at src/spec_validator_tests.blood:27:13; unbound_name@56:validate_workflow_image_text (src/spec_validator_tests.blood) at src/spec_validator_tests.blood:56:17 | 0.00 (syntax_error) | unbound_name@563:validate_workflow_image_text (src/spec.blood) at src/spec.blood:563:5; unbound_name@601:scan_blood_code (src/spec.blood) at src/spec.blood:601:17; syntax_error@210:expected `{`, found `}` (src/spec_scan.blood) at src/spec_scan.blood:210:1; unbound_name@27:scan_blood_code (src/spec_validator_tests.blood) at src/spec_validator_tests.blood:27:13; unbound_name@56:validate_workflow_image_text (src/spec_validator_tests.blood) at src/spec_validator_tests.blood:56:17 |
| `tools/binsec::src/verdict.blood::is_hex_toml_array::6517` | 0.60 (test_failed) | test:assertion_failed (blood_binsec.TOML unique lookup and hex array validation) | 0.60 (test_failed) | test:assertion_failed (blood_binsec.TOML unique lookup and hex array validation) |
| `tools/blood-suggest::src/locals.blood::locals::3118` | 0.25 (check_error) | unbound_name@92:std.text.scalar (src/locals.blood) at src/locals.blood:92:17 | 0.00 (syntax_error) | unterminated_string@136:unterminated string (src/locals.blood) at src/locals.blood:136:25; unbound_name@31:`$LIMIT` in a string interpolates `LIMIT`: write `$$` for a literal `$` (src/main.blood) at src/main.blood:31:46; unbound_name@46:Problem (src/main.blood) at src/main.blood:46:9; unbound_name@6:Problem (src/project.blood) at src/project.blood:6:41; unbound_name@17:Problem (src/project.blood) at src/project.blood:17:86; unbound_name@32:Problem (src/project.blood) at src/project.blood:32:102; unbound_name@42:Problem (src/project.blood) at src/project.blood:42:83; unbound_name@65:Check (src/project.blood) at src/project.blood:65:35; unbound_name@76:Problem (src/project.blood) at src/project.blood:76:106; unbound_name@90:HoleSpan (src/project.blood) at src/project.blood:90:11; unbound_name@97:Problem (src/project.blood) at src/project.blood:97:45; unbound_name@3:Check (src/suggest_tests.blood) at src/suggest_tests.blood:3:28 |
| `tools/blood-suggest::src/locals.blood::locate::1398` | 0.25 (check_error) | type_mismatch@52:expected `blood_suggest.Hole`, found `()` (blood_suggest.locate) at src/locals.blood:52:103 (expr 21) | 0.25 (check_error) | unknown_field@61:no `line` field on blood_suggest.Span: did you mean `file`? it has `file`, `byte_lo`, `byte_hi`, ... (4 fields) (blood_s |
| `tools/blood-suggest::src/verdict.blood::decide::2140` | 0.25 (check_error) | dot_call@85:no method `.to_u64` on `u64` (blood_suggest.decide) at src/verdict.blood:85:67 (expr 51) | 0.60 (test_failed) | test:bounds_check (blood_suggest.a winning edit does not break a tie or outrank missing evidence) |
| `tools/blood-suggest::src/verdict.blood::test_evidence::875` | 0.25 (check_error) | unbound_name@48:parse_plan (src/verdict.blood) at src/verdict.blood:48:22 | 0.25 (check_error) | unbound_name@54:parse_json_case (src/verdict.blood) at src/verdict.blood:54:29 |

Test-mode rank breakdown: `arm_a_fork` `{'0.25': 9, '0.00': 1, '0.60': 1}`; `arm_b_full` `{'0.25': 7, '0.00': 2, '0.60': 2}`; **0/11 full passes both arms**. Compile-only mode (n=29): `arm_a_fork` 5/29 rank 1.00 (plus 22 rank 0.25, 2 rank 0.00); `arm_b_full` 10/29 rank 1.00 (plus 17 rank 0.25, 2 rank 0.00).

### 2.5 Truncation and Rust-relics

| Metric | `arm_a_fork` | `arm_b_full` |
| :--- | ---: | ---: |
| Generations hitting `max_tokens=640` | 4 / 40 | 6 / 40 |
| Clean EOS-stopped | 36 / 40 | 34 / 40 |
| `let mut` occurrences (tasks) | 0 (0) | 0 (0) |
| `lifetime <'a>` occurrences (tasks) | 0 (0) | 0 (0) |
| `Vec::` occurrences (tasks) | 0 (0) | 0 (0) |
| `unwrap()` occurrences (tasks) | 0 (0) | 0 (0) |
| `bare Ok(` occurrences (tasks) | 0 (0) | 0 (0) |
| `bare Err(` occurrences (tasks) | 0 (0) | 0 (0) |
| `.split_whitespace` occurrences (tasks) | 1 (1) | 1 (1) |

Truncation-hit tasks (`640`): `arm_a_fork` — `emit_tls_init::1642` (rank 0.25), `generate_env_ini::12666` (rank 0.25), `push_memmove_stub::6097` (rank 0.00), `extract_main_body::8024` (rank 0.00); `arm_b_full` — `emit_tls_init::1642` (rank 1.00), `format_objdump_window::15525` (rank 0.25), `extract_main_body::8024` (rank 0.00), `sanitize_yaml_line::10956` (rank 0.00), `parse_check_triple::7347` (rank 0.00), `locals::3118` (rank 0.00).

Rust-relic comparison vs Phase 1 CPU base (20-task slice): Phase 1 base Q4 had `let mut` in **4 tasks** (6 occurrences), `Vec::` 1 task, `unwrap()` 2 tasks, bare `Ok(` 1 task; base+SKILL had `let mut` in **10 tasks** (192 occurrences), `Vec::` 3 tasks, `unwrap()` 3 tasks; lifetimes/`impl Trait`/bare `Err(` 0. Both Phase 2 LoRA arms have **0 `let mut`, 0 lifetimes, 0 `Vec::`, 0 `unwrap()`, 0 bare `Ok(`/`Err(`** across all 40 dev generations. Only residual Rust-style `.split_whitespace` appears in 1 task each arm.

### 2.6 Paired statistics (`arm_b_full` vs `arm_a_fork`, n=40)

- **Full pass (`rank == 1.00`)**: `arm_a_fork` 5/40 (12.5%), `arm_b_full` 10/40 (25.0%); both 4, `arm_b` only 6, `arm_a` only 1, neither 29. Exact two-sided McNemar **p = 0.125000** (discordant 6 vs 1).
- **Compile rate (`rank >= 0.60`)**: `arm_a_fork` 6/40 (15.0%), `arm_b_full` 12/40 (30.0%); both 5, `arm_b` only 7, `arm_a` only 1, neither 27. Exact two-sided McNemar **p = 0.070312** (discordant 7 vs 1).
- **Paired rank wins** (the earlier "8 vs 4" count; not the binary full-pass table): `arm_b_full` wins **8**, `arm_a_fork` wins **4**, ties **28**; exact two-sided sign/McNemar-style p on 8 vs 4 = **0.387695**.
- **Rank 0.25 overlap**: shared **22**, `arm_a_fork`-only **9**, `arm_b_full`-only **2**. Rank-pair counts: `{'0.00->0.00': 1, '0.00->0.25': 1, '0.00->1.00': 1, '0.25->0.00': 3, '0.25->0.25': 22, '0.25->0.60': 1, '0.25->1.00': 5, '0.60->0.60': 1, '1.00->0.25': 1, '1.00->1.00': 4}`.
- On the 20-task Phase 1 CPU baseline subset: full pass base Q4 10% / base+SKILL 5% / `arm_a_fork` 15% / `arm_b_full` 20%; compile 15% / 10% / 20% / 30%.

## 3. Rank 0.60 (compile-clean test failures) — all rows

- `arm_a_fork` `tools/binsec::src/verdict.blood::is_hex_toml_array::6517` — status `test_failed`, blame `['test:blood_binsec.TOML unique lookup and hex array validation:assertion_failed']`, failures `[{'test': 'blood_binsec.TOML unique lookup and hex array validation', 'code': 'assertion_failed', 'detail': 'assertion_failed', 'stop': 'Failed', 'steps': 0}]`.
- `arm_b_full` `tools/binsec::src/verdict.blood::is_hex_toml_array::6517` — status `test_failed`, blame `['test:blood_binsec.TOML unique lookup and hex array validation:assertion_failed']`, failures `[{'test': 'blood_binsec.TOML unique lookup and hex array validation', 'code': 'assertion_failed', 'detail': 'assertion_failed', 'stop': 'Failed', 'steps': 0}]`.
- `arm_b_full` `tools/blood-suggest::src/verdict.blood::decide::2140` — status `test_failed`, blame `['test:blood_suggest.a winning edit does not break a tie or outrank missing evidence:bounds_check']`, failures `[{'test': 'blood_suggest.a winning edit does not break a tie or outrank missing evidence', 'code': 'bounds_check', 'detail': 'bounds_check', 'stop': 'Failed', 'steps': 0}]`.

## 4. Five representative `arm_b_full` examples

### `tools/binsec::src/verdict.blood::empty_verdict::604` — rank 0.25, mode `compile`, gen 145 tok

**A — likely 1-shot Repairer win (Rank 0.25, compile)**. Generated struct literal ends with `note,` (moves read parameter). Exact diagnostic/hint below; fix is `note: note.clone()` (or `move note` parameter). One error only.

- Prompt tokens: 924; target lines: 20; missing gold decls: []
- Exact diagnostic: stage `access`, code `moved_read_param`, `src/verdict.blood:47:9` — cannot move out of read parameter `note`; parameter 1 is a read borrow; its value is moved into an owned result here — write `move` on that parameter, or `.clone()` it (blood_binsec:blood_binsec.empty_verdict) at src/verdict.blood:47:9 (expr 9)
  - `hint: change parameter `note` to `move note: T` (and pass `move` at call sites), or pass `note.clone()` here`
- Generated head: `Verdict {
        verdict: "FAIL",
        passed: false,
        time_s: "",
        instructions: 0u64,
        unique_instructions: 0u64,
        paths: 0u64,
        halt_paths: 0u64,
        cf_pass: 0u64,
        cf_total: 0u64,
        mem_pass: 0u64,
        mem_total: 0u`

### `tools/binsec::src/spec_scan.blood::extract_yaml_block_kv::16375` — rank 0.25, mode `compile`, gen 208 tok

**A — likely 1-shot Repairer win (Rank 0.25, compile)**. `rest.find(":")` returns fallible result; exact `unhandled_failure` diagnostic + compiler hint to use `??`/`try ... catch` or `?`. One error only.

- Prompt tokens: 1007; target lines: 25; missing gold decls: ['is_ascii_ws', 'trim_ascii']
- Exact diagnostic: stage `check`, code `unhandled_failure`, `src/spec_scan.blood:420:17` — `std.text.find` raises `std.NotFound`, which is not handled here — write `try ...`, or handle them with `catch` (blood_binsec.extract_yaml_block_kv) at src/spec_scan.blood:420:17 (expr 73)
  - `hint: propagate it with `expr?` (and name it in the signature's `fails { ... }` row), or handle it here: `try { expr? } catch { std.NotFound { .. } => ... }` (or `expr ?? fallback` for a default). Inside a `test "..." { ... }` block no `fails` row is needed: a `?` there fails the test with that error`
- Generated head: `let trimmed = entry.trim()
    if trimmed.len == 0 || trimmed.starts_with(" ") || trimmed.starts_with("\t") {
        return .None
    }
    let col = yaml_entry_col(trimmed)
    if col > 1 {
        return .Some((trimmed[0..col].clone(), trimmed[col + 1..trimmed.len].trim().clon`

### `tools/binsec::src/elf_model.blood::extract_leak_pcs::14061` — rank 0.25, mode `test`, gen 244 tok

**B — unbound / missing-context example (Rank 0.25, test)**. Generated calls nonexistent `split_lines`; diagnostic `unbound_name: split_lines` has no hint. The prompt lacks `split_lines` **and** the gold body's actual helpers `split_ws` + `parse_prefixed_hex_u64` (both in `src/text_util.blood`, never selected into prompt). Flag: gold context was missing, not token-cap truncation.

- Prompt tokens: 1375; target lines: 26; missing gold decls: ['parse_prefixed_hex_u64', 'split_ws']
- Exact diagnostic: stage `load`, code `unbound_name`, `src/elf_model.blood:354:23` — split_lines (src/elf_model.blood) at src/elf_model.blood:354:23
- Generated head: `let lines: Vec<str> = split_lines(log)
    let seen: Set<u64> = Set.new()
    let pcs: Vec<u64> = []
    for line in lines {
        if !line.starts_with("[checkct:result]") || !line.contains("Instruction ") { continue }
        let m: regex.Regex = regex.compile("(?i)(?:control|`

### `tools/blood-suggest::src/verdict.blood::decide::2140` — rank 0.60, mode `test`, gen 254 tok

**E — compile-clean test failure (Rank 0.60, test)**. Exact failure: test `blood_suggest.a winning edit does not break a tie or outrank missing evidence`, code `bounds_check`; generated indexes `attempts[best]` with `best: Option<u64>`/out-of-range index and has wrong decision logic.

- Prompt tokens: 573; target lines: 16; missing gold decls: ['LIMIT']
- Exact failure: `{"test": "blood_suggest.a winning edit does not break a tie or outrank missing evidence", "code": "bounds_check", "detail": "bounds_check", "stop": "Failed", "steps": 0}`
- Generated head: `if attempts.len() == 0u64 { return .NoTests }
    let best: Option<u64> = .None
    for i in 0..attempts.len() {
        match attempts[i].evidence {
            .Tested { passed, .. } => {
                if best is .Some(prev) && prev > passed { continue }
                best `

### `tools/binsec::src/verdict.blood::parse_check_triple::7347` — rank 0.00, mode `compile`, gen 640 tok

**D — Rank 0.00 syntax/truncation example (compile)**. Generation hit 640 tokens mid-statement (`total = std` tail) causing `unclosed_delimiter` at `src/verdict.blood:299:25` plus 10 cascading load `unbound_name` errors; gold is a 35-line function.

- Prompt tokens: 925; target lines: 35; missing gold decls: ['parse_canon_u64']
- Exact diagnostic: stage `load`, code `unbound_name`, `src/binsec_tests.blood:56:12` — toml_get (src/binsec_tests.blood) at src/binsec_tests.blood:56:12
- Exact diagnostic: stage `load`, code `unbound_name`, `src/binsec_tests.blood:97:18` — evaluate_verdict (src/binsec_tests.blood) at src/binsec_tests.blood:97:18
- Exact diagnostic: stage `load`, code `unbound_name`, `src/binsec_tests.blood:337:13` — evaluate_verdict (src/binsec_tests.blood) at src/binsec_tests.blood:337:13
- Exact diagnostic: stage `load`, code `unbound_name`, `src/binsec_tests.blood:401:12` — toml_get (src/binsec_tests.blood) at src/binsec_tests.blood:401:12
- Exact diagnostic: stage `load`, code `unbound_name`, `src/binsec_tests.blood:413:13` — evaluate_verdict (src/binsec_tests.blood) at src/binsec_tests.blood:413:13
- Exact diagnostic: stage `load`, code `unbound_name`, `src/binsec_tests.blood:494:12` — toml_get (src/binsec_tests.blood) at src/binsec_tests.blood:494:12
- Exact diagnostic: stage `load`, code `unbound_name`, `src/binsec_tests.blood:527:12` — toml_get (src/binsec_tests.blood) at src/binsec_tests.blood:527:12
- Exact diagnostic: stage `load`, code `unbound_name`, `src/main.blood:525:17` — feature_enabled (src/main.blood) at src/main.blood:525:17
- Exact diagnostic: stage `load`, code `unbound_name`, `src/runner.blood:21:18` — Verdict (src/runner.blood) at src/runner.blood:21:18
- Exact diagnostic: stage `load`, code `unbound_name`, `src/runner.blood:313:13` — evaluate_verdict (src/runner.blood) at src/runner.blood:313:13
- Exact diagnostic: stage `load`, code `unclosed_delimiter`, `src/verdict.blood:299:25` — unclosed delimiter (missing `}` before `priv`) (src/verdict.blood) at src/verdict.blood:299:25
- Generated head: `let n: u64 = log.len()
    if n == 0u64 || !log.starts_with("check ") { return .None }
    let start: u64 = "check ".len()
    let i: u64 = start
    while i < n && log.byte(i) != ' ' { i += 1u64 }
    if i >= n || log.byte(i) != '=' { return .Invalid }
    i += 1u64
    let j: u`
- Truncated tail at token 640: `...          continue
        }
        if c == '"' || c == '\'' {
            let q: u8 = c
            k += 1u64
            while k < n {
                let b: u8 = log.byte(k)
                if b == q {
                    p = std.num.parse_u64(label[p..k]) ?? 0u64
                    total = std`

## 5. Sharp Phase 3 recommendation

**Pick (2) richer prompt context with imported signatures — first, before more CPT or a large on-policy Repairer run.** Rationale tied directly to the audit: **23/30 (76.7%)** `arm_b_full` failing tasks have gold bodies referencing package helpers missing from the prompt, and the deficit hits **B 10/15 (50% bucket)**, C 3/3, A 4/5, D 4/5, E 2/2; max dev prompt is only 1,634 tokens vs the 1,800 cap, so this is a prompt-construction omission (target-body-only references never enter support-declaration selection), not budget truncation. The current adapter can be re-evaluated on dev with an enriched compact helper-signature section in ~**0.22h** (`arm_b_full` dev-gen measured 788s), a cheap go/no-go gate. The runner-up is (1) on-policy Repairer + `blood check` loop: attractive because **24/24 (100%)** rank-0.25 failures have exactly **1** blocking diagnostic with hints, and training it is cheap (~0.5–2.4h for 1k–2k failures, 1 epoch), but 15/30 failures are B/API hallucinations where the compiler often has no hint (e.g. `split_lines`, `split_by`, `is_space_or_quote`) and on-policy rollouts on a single T4 cost ~5.5–10.9h for 1k–2k failures; without fixing the missing helper context a Repairer would still lack the right symbol names. Scaling CPT beyond 2.4M is third: `arm_b_full` CPT is only 1.96h at 2.4M×2, but 6M×2/10M×2 full-cycle ETAs are 11.74h/15.00h, the latter exceeding the 13.18h quota and the former exceeding a 9.5h session deadline; CPT also does not directly supply omitted helper signatures. A 7B host is not viable on T4×2/remaining quota (model memory/throughput). Also cheaply address D truncation (**5/30 = 16.7%** all hit `max_tokens=640`, 4 mid-file): raise decode budget / add continuation for long tasks (e.g. `max_new_tokens=1024–1536`) and keep enriched helper context compact so prompt+target stays within the 3,328 max_seq_len. Then use on-policy Repairer for residual A/C/E failures after the prompt-context fix.

## 6. Safety / constraint confirmation

- CPU only; **0** Kaggle GPU jobs launched, **0** Modal jobs launched (`Modal spend $0.00`).
- **`test.jsonl` strictly sealed**: not loaded/parsed/trained/evaluated; hash remains `f04ae148…`. This audit script only reads `dev.jsonl`, scored dev outputs, summaries, loss curves, and pinned Blood package source.
- `dev.jsonl` unchanged (`10c263b1…`); no adapters or data modified; EXP-009 and `main` untouched.
- New committed artifacts only: `phase2_error_audit.json`, `phase2_error_audit.md`, and this audit script.
