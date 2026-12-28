# EXP-010 Phase 3a — Rich Helper-Signature Context + Zero-Training BloodOracle Repair (`dev`, n=40; `test.jsonl` sealed)

- **Result:** `COMPLETED` · commit `b82c214b470b332b2a709b8dc0b70eb057dc363d` · kernel `jrvrc123/onb-swarm-exp010-phase3a-dev` · wall **0.997h** (`3588.2s`)
- Zero training; exact Phase 2 Stage-B adapters reused (verified SHA256); Modal spend **$0.00**; `test.jsonl` never uploaded/loaded/parsed/evaluated (SHA256 remains `f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61`; only whole-file hash checked).
- `dev.jsonl` SHA256 `10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2` unchanged.
- Local pinned BloodOracle re-scoring: gold sanity **40/40 rank 1.00**; in-kernel vs local diagnostic mismatches **0**.

## 1. Zero-leak proof + rich-context audit

- `selector(stub_body) == selector(gold_body)` invariance test: **PASS**; selector air-gaps the target body region in the source file before parsing, and `dev_rich_ctx.jsonl` contains no `gold_body`/`gold_body_sha256` fields.
- Target-body leak audit: **0 tasks with leaks** (normalized gold body and >=24-char gold lines checked post-hoc over 40/40).
- Post-hoc helper coverage jump: previously missing gold-referenced helpers in **28/40** tasks -> **28/28** tasks now show at least one previously missing helper; **27/28** show ALL previously missing helpers; symbols **59/60** (98.3%).
- Prompt tokens (Qwen tokenizer, prompt only): **rich p50 2358.0 / p90 2993.2 / max 3071** (base p50 988.5, p90 1560.1, max 1634; extra helper section cap 1500 -> p50 1433.0, p90 1438.0, max 1438).

## 2. Main comparison (`dev`, n=40)

| Setting | 0.00 | 0.25 | 0.60 | 1.00 | Compile >=0.60 | Full pass 1.00 | Full pass compile-only (29) | Full pass compile+test (11) | Truncation hit max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm_a_fork` — Phase 2 old prompt (640 tok) | 3 | 31 | 1 | 5 | 6/40 (15.0%) | 5/40 (12.5%) | 5/29 | 0/11 | 4 |
| `arm_b_full` — Phase 2 old prompt (640 tok) | 4 | 24 | 2 | 10 | 12/40 (30.0%) | 10/40 (25.0%) | 10/29 | 0/11 | 6 |
| `arm_a_fork` — Rich context single pass (1024 tok, greedy) | 10 | 19 | 3 | 8 | 11/40 (27.5%) | 8/40 (20.0%) | 8/29 | 0/11 | 8 |
| `arm_b_full` — Rich context single pass (1024 tok, greedy) | 6 | 25 | 2 | 7 | 9/40 (22.5%) | 7/40 (17.5%) | 7/29 | 0/11 | 4 |
| `arm_a_fork` — Rich context + BloodOracle loop (<=2 retries, T=0.3) | 1 | 25 | 4 | 10 | 14/40 (35.0%) | 10/40 (25.0%) | 10/29 | 0/11 | 2 |
| `arm_b_full` — Rich context + BloodOracle loop (<=2 retries, T=0.3) | 1 | 24 | 3 | 12 | 15/40 (37.5%) | 12/40 (30.0%) | 12/29 | 0/11 | 1 |
| `arm_b_full` — CONTROL old prompt (1024 tok, no repair) | 5 | 23 | 2 | 10 | 12/40 (30.0%) | 10/40 (25.0%) | 10/29 | 0/11 | 5 |

Truncation counts for old prompt are hit max_tokens=640; for Phase 3a rows they are final/pass-1 generations hit max_new_tokens=1024 (phase2 old hit counts: arm_a 4, arm_b 6).

## 3. Paired exact two-sided McNemar

| Comparison | Metric | Left | Right | Left-only | Right-only | Exact p |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rich_single_vs_phase2_old__arm_a_fork` | full_pass | 8/40 | 5/40 | 6 | 3 | **0.507812** |
| `rich_single_vs_phase2_old__arm_a_fork` | compile_ge_060 | 11/40 | 6/40 | 8 | 3 | **0.226562** |
| `repair_loop_vs_rich_single__arm_a_fork` | full_pass | 10/40 | 8/40 | 2 | 0 | **0.500000** |
| `repair_loop_vs_rich_single__arm_a_fork` | compile_ge_060 | 14/40 | 11/40 | 3 | 0 | **0.250000** |
| `rich_single_vs_phase2_old__arm_b_full` | full_pass | 7/40 | 10/40 | 2 | 5 | **0.453125** |
| `rich_single_vs_phase2_old__arm_b_full` | compile_ge_060 | 9/40 | 12/40 | 3 | 6 | **0.507812** |
| `repair_loop_vs_rich_single__arm_b_full` | full_pass | 12/40 | 7/40 | 5 | 0 | **0.062500** |
| `repair_loop_vs_rich_single__arm_b_full` | compile_ge_060 | 15/40 | 9/40 | 6 | 0 | **0.031250** |
| `arm_b_vs_arm_a__rich_single` | full_pass | 7/40 | 8/40 | 3 | 4 | **1.000000** |
| `arm_b_vs_arm_a__rich_single` | compile_ge_060 | 9/40 | 11/40 | 4 | 6 | **0.753906** |
| `arm_b_vs_arm_a__rich_repair` | full_pass | 12/40 | 10/40 | 5 | 3 | **0.726562** |
| `arm_b_vs_arm_a__rich_repair` | compile_ge_060 | 15/40 | 14/40 | 6 | 5 | **1.000000** |
| `control_arm_b_old1024_vs_phase2_old640` | full_pass | 10/40 | 10/40 | 1 | 1 | **1.000000** |
| `control_arm_b_old1024_vs_phase2_old640` | compile_ge_060 | 12/40 | 12/40 | 1 | 1 | **1.000000** |
| `rich_single_vs_control_arm_b` | full_pass | 7/40 | 10/40 | 2 | 5 | **0.453125** |
| `rich_single_vs_control_arm_b` | compile_ge_060 | 9/40 | 12/40 | 3 | 6 | **0.507812** |

## 4. Repair-loop internals

| Metric | `arm_a_fork` | `arm_b_full` |
| :--- | ---: | ---: |
| Retries triggered (pass1 rank < 1.00) | 32 | 33 |
| Retry generation calls | 63 | 65 |
| Duplicate patch % | 0.0 | 0.0 |
| Fixed to compile (0.25 -> >=0.60/1.00) | 2 | 6 |
| Fixed to full pass (-> 1.00) | 2 | 5 |
| Any rank improvement | 11 | 11 |
| Rollbacks fired (rank regressed) | 7 | 4 |
| Final < pass1 regressions (must be 0) | 0 | 0 |
| Remaining failures after repair | 30 | 28 |

Rank transitions (pass1 -> final): `arm_a_fork` `{'0.00->0.00': 1, '0.00->0.25': 8, '0.00->1.00': 1, '0.25->0.25': 17, '0.25->0.60': 1, '0.25->1.00': 1, '0.60->0.60': 3, '1.00->1.00': 8}`; `arm_b_full` `{'0.00->0.00': 1, '0.00->0.25': 5, '0.25->0.25': 19, '0.25->0.60': 1, '0.25->1.00': 5, '0.60->0.60': 2, '1.00->1.00': 7}`.
Per-retry-index stats: `arm_a_fork` `{'retry_1': {'calls': 32, 'improved': 6, 'candidate_compile_or_better': 3, 'candidate_full_pass': 1, 'rollback_fired': 1}, 'retry_2': {'calls': 31, 'rollback_fired': 6, 'improved': 5, 'candidate_compile_or_better': 3, 'candidate_full_pass': 1}}`; `arm_b_full` `{'retry_1': {'calls': 33, 'improved': 5, 'candidate_compile_or_better': 2, 'candidate_full_pass': 1, 'rollback_fired': 1}, 'retry_2': {'calls': 32, 'rollback_fired': 3, 'improved': 6, 'candidate_compile_or_better': 6, 'candidate_full_pass': 4}}`.

## 5. Remaining error buckets (A/B/C/D/E) after rich context + repair

| Arm | Failing | A local | B API/symbol | C structural/semantic | D truncation | E compile-clean test fail |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm_a_fork` | 30 | 3 (10.0%) | 17 (56.7%) | 4 (13.3%) | 2 (6.7%) | 4 (13.3%) |
| `arm_b_full` | 28 | 3 (10.7%) | 17 (60.7%) | 4 (14.3%) | 1 (3.6%) | 3 (10.7%) |

Bucket rule (heuristic, continuity with Phase 2.5 map): E compile-clean test/lint failure; D hit max_new_tokens=1024; B unbound/unknown/dot-call/unsupported symbol/field diagnostics; A <=2 local one-line mode/borrow/effect/failure fix (or single hinted diagnostic); C residual structural/semantic/signature mismatch.

**`arm_a_fork` remaining failures:**
- A (3): `query_binsec_version::6585`(r=0.25,codes=['trait_impl'],old=B), `extract_main_body::8024`(r=0.25,codes=['unhandled_failure'],old=D), `extract_yaml_block_kv::16375`(r=0.25,codes=['unhandled_failure'],old=A)
- B (17): `copy_tree_clean::279`(r=0.25,codes=['unbound_name'],old=B), `disassemble_leak_pc::16556`(r=0.25,codes=['unbound_name'],old=C), `extract_leak_pcs::14061`(r=0.25,codes=['non_exhaustive_match'],old=B), `format_objdump_window::15525`(r=0.25,codes=['dot_call'],old=D), `generate_env_ini::12666`(r=0.25,codes=['unbound_name'],old=A), `has_elf_section::515`(r=0.25,codes=['unbound_name'],old=B), `render_summary_json::1864`(r=0.25,codes=['unbound_name'],old=B), `render_summary_md::4069`(r=0.25,codes=['unbound_name'],old=C), `check_named_selftest::6675`(r=0.25,codes=['unbound_name'],old=B), `collect_harness_blood_files::9255`(r=0.25,codes=['dot_call'],old=B), `parse_mem_range::1274`(r=0.25,codes=['dot_call'],old=B), `validate_common_ini::8112`(r=0.25,codes=['unbound_name'],old=A), `parse_check_triple::7347`(r=0.25,codes=['dot_call'],old=D), `parse_program_status::8873`(r=0.25,codes=['unbound_name'],old=None), `locals::3118`(r=0.25,codes=['unbound_name'],old=D), `locate::1398`(r=0.25,codes=['unbound_name'],old=B), `suggest::4064`(r=0.25,codes=['unknown_field'],old=B)
- C (4): `resolve_blood_binary::1321`(r=0.25,codes=['type_mismatch'],old=B), `decode_yaml_dq::14367`(r=0.25,codes=['type_mismatch'],old=None), `empty_verdict::604`(r=0.25,codes=['missing_struct_field'],old=A), `normalize_toml_segment::2496`(r=0.25,codes=['type_mismatch'],old=B)
- D (2): `emit_tls_init::1642`(r=0.00,codes=['unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unclosed_delimiter', 'unbound_name', 'unbound_name', 'unbound_name'],old=None), `sanitize_yaml_line::10956`(r=0.25,codes=['type_mismatch'],old=D)
- E (4): `verify_summary_invariants::5439`(r=0.60,codes=['assertion_failed'],old=C), `is_hex_toml_array::6517`(r=0.60,codes=['assertion_failed'],old=E), `decide::2140`(r=0.60,codes=['assertion_failed'],old=E), `test_evidence::875`(r=0.60,codes=['assertion_failed'],old=B)

**`arm_b_full` remaining failures:**
- A (3): `is_reserved_stub_assign::11164`(r=0.25,codes=['unhandled_failure'],old=A), `extract_main_body::8024`(r=0.25,codes=['view_escapes', 'view_escapes'],old=D), `empty_verdict::604`(r=0.25,codes=['moved_read_param'],old=A)
- B (17): `copy_tree_clean::279`(r=0.25,codes=['unbound_name'],old=B), `resolve_blood_binary::1321`(r=0.25,codes=['unbound_name'],old=B), `disassemble_leak_pc::16556`(r=0.25,codes=['unbound_name'],old=C), `extract_leak_pcs::14061`(r=0.25,codes=['unbound_name'],old=B), `find_enclosing_symbol::14869`(r=0.25,codes=['unbound_name'],old=B), `generate_env_ini::12666`(r=0.25,codes=['unbound_name'],old=A), `query_binsec_version::6585`(r=0.25,codes=['unbound_name'],old=B), `render_summary_json::1864`(r=0.25,codes=['unbound_name'],old=B), `render_summary_md::4069`(r=0.25,codes=['unknown_field'],old=C), `check_named_selftest::6675`(r=0.25,codes=['dot_call'],old=B), `validate_common_ini::8112`(r=0.25,codes=['unbound_name'],old=A), `sanitize_yaml_line::10956`(r=0.25,codes=['unbound_name'],old=D), `normalize_toml_segment::2496`(r=0.25,codes=['dot_call'],old=B), `parse_program_status::8873`(r=0.25,codes=['unbound_name'],old=None), `locate::1398`(r=0.25,codes=['unbound_name'],old=B), `suggest::4064`(r=0.25,codes=['unbound_name'],old=B), `test_evidence::875`(r=0.25,codes=['unknown_field'],old=B)
- C (4): `format_objdump_window::15525`(r=0.25,codes=['type_mismatch'],old=D), `verify_summary_invariants::5439`(r=0.25,codes=['invalid_operator'],old=C), `normalize_toml_path::3284`(r=0.25,codes=['type_mismatch'],old=None), `parse_check_triple::7347`(r=0.25,codes=['type_mismatch'],old=D)
- D (1): `emit_tls_init::1642`(r=0.00,codes=['unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'syntax_error', 'unbound_name', 'unbound_name', 'unbound_name'],old=None)
- E (3): `is_hex_toml_array::6517`(r=0.60,codes=['assertion_failed'],old=E), `locals::3118`(r=0.60,codes=['assertion_failed', 'assertion_failed'],old=D), `decide::2140`(r=0.60,codes=['assertion_failed'],old=E)

## 6. Three concrete examples

### Helper-signature fix win
- Task `tools/binsec::src/elf_model.blood::has_elf_section::515` (arm `arm_b_full`, mode `compile`)
- Phase 2 old rank **0.25** -> rich pass1 rank **1.00** (repair final 1.00); old blame `['unbound_name:src/elf_model.blood:19:23']`
- Previously missing gold helpers covered: `['is_digit', 'split_ws', 'trim_ascii']` (missing before: `['is_digit', 'split_ws', 'trim_ascii']`); rich prompt 2227 tok, gen 88 tok.
- Generated head: `let lines: Vec<str> = split_ws(shdrs)
    for line in lines {
        if !line.starts_with("[") || !line.ends_with(want) { continue }
        let s: str = line[1..line.len() - want.len()]
        if s == "" || s.contains("[") || s.contains("]") { return false }
        retur`

### BloodOracle retry win
- Task `tools/binsec::src/runner.blood::format_table_line::1072` (arm `arm_b_full`, mode `compile`)
- Pass1 rank **0.25** (`check_error`, blame `['dot_call:src/runner.blood:69:27']`) -> final rank **1.00** (`verified`) on retry #1; final gen 142 tok.
- Retry cycle: `[{"retry_index": 1, "rank_before": 0.25, "rank_candidate": 1.0, "status_candidate": "verified", "blame_ids_candidate": [], "improved": true, "regression": false, "rollback_fired": false, "duplicate_patch": false, "generated_tokens": 142, "hit_max_new_tokens": false, "wall_s": 11.846659595000006, "seed": 20261399}]`
- Final generated head: `let s: str = ""
    if res.len() > 0u64 { s.push(res) }
    s.push(" | ")
    s.push(target)
    s.push(" | ")
    s.push(expect)
    s.push(" | ")
    s.push(verdict)
    s.push(" | ")
    s.push(time_s)
    s.push(" | ")
    s.push(insns)
    s.push(" | ")
    s.push(cf)`

### Stubborn failure
- Task `tools/binsec::src/build.blood::copy_tree_clean::279` (arm `arm_b_full`, mode `compile`)
- Pass1 rank **0.25** -> final rank **0.25** (`check_error`); retries_attempted=2, best_retry_index=0, rollbacks=0, duplicate_patches=0, hit_max_1024=False, old_bucket=B.
- Exact diagnostic: `unbound_name` at `src/build.blood:14:5` — std.path.is_absolute is not bound; did you mean std.path.OsPath.is_absolute? (src/build.blood) at src/build.blood:14:5
- Missing helpers before: `[]`; covered after rich: `[]`; blame `['unbound_name:src/build.blood:14:5']`.

## 7. Phase 3b recommendation

**DO NOT unlock sealed test.jsonl yet: best arm `arm_b_full` reaches 12/40 (30.0%) full pass, 8 passes short of 50%. Recommend a short SFT refresh on the richer prompt-context format (train-time helper-signature context) and/or an on-policy `Repairer` cartridge trained on the remaining failures (buckets: arm_b A=3, B=17, C=4, D=1, E=3); keep zero-training repair loop for cheap residual fixes.**

- Best repaired arm full pass: `arm_b_full` **12/40 (30.0%)**; threshold to unlock sealed test eval: **20/40 (50%)**.

## 8. Safety / budget / sealed-test confirmation

- Kaggle GPU quota: before used **16.82h**, remaining **13.18h** -> after used **17.82h**, remaining **12.18h**; delta used **1.000h** (kernel wall 0.997h, T4x2).
- Modal spend **$0.00**; zero training; adapters untouched (SHA256 verified in kernel).
- **`test.jsonl` sealed**: never uploaded/loaded/parsed/trained/evaluated; SHA256 `f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61` unchanged. `dev.jsonl` unchanged `10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2`; EXP-009 and `main` untouched.
