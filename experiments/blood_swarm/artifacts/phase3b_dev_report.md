# EXP-010 Phase 3b — Warm-Start Rich-Context + std.* Refresh (`dev`, n=40; `test.jsonl` sealed)

- **Result:** `COMPLETED` · commit `f15f38a5497d8190b5032237362b74d8b3a998f8` · kernel `jrvrc123/onb-swarm-exp010-phase3b` · wall **4.933h** (`17758.3s`)
- Warm-start FROM copies of Phase 2 adapters (verified SHA256; originals untouched); Modal spend **$0.00**; `test.jsonl` never uploaded/loaded/parsed/trained/evaluated (SHA256 remains `f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61`; whole-file hash only).
- `dev.jsonl` SHA256 `10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2` unchanged.
- Local pinned BloodOracle re-scoring: gold sanity **40/40 rank 1.00**; in-kernel vs local diagnostic mismatches **0**.

## 1. Training health (parallel T4×2 warm-start)

- Gate 0 (`arm_a_fork_p3b`, GPU0, 40 steps): `ok` · tok/s **959.7** · peak VRAM **11.32 GB** · dtypes `['float16']` · scope_ok `True` · warm-start verified `True` · AMP hits `0` / floor `0` · SFT probe seq_len `4088` ok `True`
- Calibration B (`arm_b_full_p3b`, GPU1, 8 steps): `ok` · tok/s **674.5** · peak VRAM **7.91 GB** · scope_ok `True` · AMP hits `0`
- Projection: all rows projected **4.78h**; selected **4.78h**; trimmed `False`

### `arm_a_fork_p3b` — warm-start from `/tmp/exp010_phase3b_dataset_recon/phase2_adapters/arm_a_fork/stage_b_sft/adapter_model.safetensors`

- Source adapter SHA256 `3f0fdb48dd6f67af0af56038a9da62af697257e11f45e54dac7a1839354570b0`; loaded weights verified **True** (max abs diff 0.0).
- Status `completed` · wall `9149.051800315`s · scope_ok `True` · idle_drift `0.0` · base dtypes `['float16']`, adapter dtypes `['float32']` · AMP nan/inf `0`, floor `0`, skipped `0`, scale `128.0..128.0` · peak VRAM **11.73 GB** (reserved 14.35 GB)
- **stage_rich_sft**: `completed` · steps 187 · tokens 5,105,404 · wall 7927.7s · **644.0 tok/s** · loss window 0.6421 → 0.6093 (min 0.3295) · peak VRAM 11.73 GB · adapter SHA256 `6dc5e9323a2fb3a9dadde2ed850fb0eba56e7b3ad1ecf77f0e54435ae7880df1` (147744416 bytes) · loss_curve points 187
- **stage_std_refresh**: `completed` · steps 103 · tokens 1,120,795 · wall 1186.6s · **944.6 tok/s** · loss window 1.0505 → 0.8847 (min 0.7067) · peak VRAM 7.30 GB · adapter SHA256 `5367e2758b427935af6ab47758b1743b944b82c71834336c193be75fdd931c92` (147744416 bytes) · loss_curve points 103


### `arm_b_full_p3b` — warm-start from `/tmp/exp010_phase3b_dataset_recon/phase2_adapters/arm_b_full/stage_b_sft/adapter_model.safetensors`

- Source adapter SHA256 `99e84ac4d18781a6016ef9e33258f8016c1508a3a9332c5bd57a61ee91d488a4`; loaded weights verified **True** (max abs diff 0.0).
- Status `completed` · wall `13522.773883096`s · scope_ok `True` · idle_drift `0.0` · base dtypes `['float16']`, adapter dtypes `['float32']` · AMP nan/inf `0`, floor `0`, skipped `0`, scale `128.0..128.0` · peak VRAM **12.45 GB** (reserved 14.42 GB)
- **stage_rich_sft**: `completed` · steps 187 · tokens 5,105,404 · wall 11763.1s · **434.0 tok/s** · loss window 0.5543 → 0.5200 (min 0.2787) · peak VRAM 12.45 GB · adapter SHA256 `f224295b8267dd1ef133dc8aad7fc2defbe320601eb1516a2c7e6896b3f31b5e` (295488936 bytes) · loss_curve points 187
- **stage_std_refresh**: `completed` · steps 103 · tokens 1,120,795 · wall 1721.5s · **651.1 tok/s** · loss window 0.9902 → 0.8258 (min 0.6619) · peak VRAM 7.92 GB · adapter SHA256 `d2171ebcc53ffd440396803b8783352370ec7557ad10368e7a93a4dcdfeec697` (295488936 bytes) · loss_curve points 103

## 2. Side-by-side dev comparison (`dev`, n=40)

| Setting | 0.00 | 0.25 | 0.60 | 1.00 | Compile ≥0.60 | Full pass 1.00 | Compile-only (29) | Compile+test (11) | Truncation |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm_a_fork` Phase 2 old prompt 640 | 3 | 31 | 1 | 5 | 6/40 (15.0%) | 5/40 (12.5%) | 5/29 | 0/11 | 4 |
| `arm_a_fork` Phase 3a rich single 1024 | 10 | 19 | 3 | 8 | 11/40 (27.5%) | 8/40 (20.0%) | 8/29 | 0/11 | n/a |
| `arm_a_fork` Phase 3a rich + BloodOracle ≤2 | 1 | 25 | 4 | 10 | 14/40 (35.0%) | 10/40 (25.0%) | 10/29 | 0/11 | n/a |
| `arm_a_fork_p3b` Phase 3b rich single 1024 | 6 | 24 | 3 | 7 | 10/40 (25.0%) | 7/40 (17.5%) | 7/29 | 0/11 | 6 |
| `arm_a_fork_p3b` Phase 3b rich + BloodOracle ≤3 | 0 | 26 | 3 | 11 | 14/40 (35.0%) | 11/40 (27.5%) | 11/29 | 0/11 | 3 |
| `arm_b_full` Phase 2 old prompt 640 | 4 | 24 | 2 | 10 | 12/40 (30.0%) | 10/40 (25.0%) | 10/29 | 0/11 | 6 |
| `arm_b_full` Phase 3a rich single 1024 | 6 | 25 | 2 | 7 | 9/40 (22.5%) | 7/40 (17.5%) | 7/29 | 0/11 | n/a |
| `arm_b_full` Phase 3a rich + BloodOracle ≤2 | 1 | 24 | 3 | 12 | 15/40 (37.5%) | 12/40 (30.0%) | 12/29 | 0/11 | n/a |
| `arm_b_full_p3b` Phase 3b rich single 1024 | 6 | 24 | 2 | 8 | 10/40 (25.0%) | 8/40 (20.0%) | 8/29 | 0/11 | 5 |
| `arm_b_full_p3b` Phase 3b rich + BloodOracle ≤3 | 0 | 22 | 4 | 14 | 18/40 (45.0%) | 14/40 (35.0%) | 14/29 | 0/11 | 1 |

## 3. Paired exact two-sided McNemar

| Comparison | Metric | Left | Right | Left-only | Right-only | Exact p |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `p3b_rich_single_vs_p3a_rich_single__arm_a_fork_p3b` | full_pass | 7/40 | 8/40 | 3 | 4 | **1.000000** |
| `p3b_rich_single_vs_p3a_rich_single__arm_a_fork_p3b` | compile_ge_060 | 10/40 | 11/40 | 3 | 4 | **1.000000** |
| `p3b_repair_vs_p3b_rich_single__arm_a_fork_p3b` | full_pass | 11/40 | 7/40 | 4 | 0 | **0.125000** |
| `p3b_repair_vs_p3b_rich_single__arm_a_fork_p3b` | compile_ge_060 | 14/40 | 10/40 | 4 | 0 | **0.125000** |
| `p3b_repair_vs_p3a_repair__arm_a_fork_p3b` | full_pass | 11/40 | 10/40 | 4 | 3 | **1.000000** |
| `p3b_repair_vs_p3a_repair__arm_a_fork_p3b` | compile_ge_060 | 14/40 | 14/40 | 4 | 4 | **1.000000** |
| `p3b_rich_single_vs_phase2_old__arm_a_fork_p3b` | full_pass | 7/40 | 5/40 | 4 | 2 | **0.687500** |
| `p3b_rich_single_vs_phase2_old__arm_a_fork_p3b` | compile_ge_060 | 10/40 | 6/40 | 6 | 2 | **0.289062** |
| `p3b_repair_vs_phase2_old__arm_a_fork_p3b` | full_pass | 11/40 | 5/40 | 6 | 0 | **0.031250** |
| `p3b_repair_vs_phase2_old__arm_a_fork_p3b` | compile_ge_060 | 14/40 | 6/40 | 8 | 0 | **0.007812** |
| `p3b_rich_single_vs_p3a_rich_single__arm_b_full_p3b` | full_pass | 8/40 | 7/40 | 3 | 2 | **1.000000** |
| `p3b_rich_single_vs_p3a_rich_single__arm_b_full_p3b` | compile_ge_060 | 10/40 | 9/40 | 4 | 3 | **1.000000** |
| `p3b_repair_vs_p3b_rich_single__arm_b_full_p3b` | full_pass | 14/40 | 8/40 | 6 | 0 | **0.031250** |
| `p3b_repair_vs_p3b_rich_single__arm_b_full_p3b` | compile_ge_060 | 18/40 | 10/40 | 8 | 0 | **0.007812** |
| `p3b_repair_vs_p3a_repair__arm_b_full_p3b` | full_pass | 14/40 | 12/40 | 4 | 2 | **0.687500** |
| `p3b_repair_vs_p3a_repair__arm_b_full_p3b` | compile_ge_060 | 18/40 | 15/40 | 5 | 2 | **0.453125** |
| `p3b_rich_single_vs_phase2_old__arm_b_full_p3b` | full_pass | 8/40 | 10/40 | 3 | 5 | **0.726562** |
| `p3b_rich_single_vs_phase2_old__arm_b_full_p3b` | compile_ge_060 | 10/40 | 12/40 | 4 | 6 | **0.753906** |
| `p3b_repair_vs_phase2_old__arm_b_full_p3b` | full_pass | 14/40 | 10/40 | 6 | 2 | **0.289062** |
| `p3b_repair_vs_phase2_old__arm_b_full_p3b` | compile_ge_060 | 18/40 | 12/40 | 8 | 2 | **0.109375** |
| `arm_b_full_p3b_vs_arm_a_fork_p3b__rich_single` | full_pass | 8/40 | 7/40 | 6 | 5 | **1.000000** |
| `arm_b_full_p3b_vs_arm_a_fork_p3b__rich_single` | compile_ge_060 | 10/40 | 10/40 | 7 | 7 | **1.000000** |
| `arm_b_full_p3b_vs_arm_a_fork_p3b__rich_repair` | full_pass | 14/40 | 11/40 | 5 | 2 | **0.453125** |
| `arm_b_full_p3b_vs_arm_a_fork_p3b__rich_repair` | compile_ge_060 | 18/40 | 14/40 | 7 | 3 | **0.343750** |

## 4. Repair-loop internals (≤3 retries)

| Metric | `arm_a_fork_p3b` | `arm_b_full_p3b` |
| :--- | ---: | ---: |
| Retries triggered (pass1 rank < 1.00) | 33 | 32 |
| Retry generation calls | 94 | 88 |
| Duplicate patch % | 0.0 | 2.27 |
| Fixed to compile (0.25 -> >=0.60) | 2 | 7 |
| Fixed to full pass (-> 1.00) | 4 | 6 |
| Any rank improvement | 8 | 13 |
| Rollbacks fired (rank regressed) | 15 | 12 |
| Final < pass1 regressions (must be 0) | 0 | 0 |
| Remaining failures after repair | 29 | 26 |

Rank transitions (pass1 -> final): `arm_a_fork_p3b` `{'0.00->0.25': 4, '0.00->1.00': 2, '0.25->0.25': 22, '0.25->1.00': 2, '0.60->0.60': 3, '1.00->1.00': 7}`; `arm_b_full_p3b` `{'0.00->0.25': 5, '0.00->1.00': 1, '0.25->0.25': 17, '0.25->0.60': 2, '0.25->1.00': 5, '0.60->0.60': 2, '1.00->1.00': 8}`.
Per-retry-index stats: `arm_a_fork_p3b` `{'retry_1': {'calls': 33, 'rollback_fired': 4, 'improved': 7, 'candidate_compile_or_better': 4, 'candidate_full_pass': 2}, 'retry_2': {'calls': 31, 'rollback_fired': 7, 'improved': 1, 'candidate_compile_or_better': 2, 'candidate_full_pass': 1}, 'retry_3': {'calls': 30, 'improved': 2, 'rollback_fired': 4, 'candidate_compile_or_better': 2, 'candidate_full_pass': 1}}`; `arm_b_full_p3b` `{'retry_1': {'calls': 32, 'improved': 9, 'candidate_compile_or_better': 5, 'rollback_fired': 4, 'candidate_full_pass': 3, 'duplicate_patch': 1}, 'retry_2': {'calls': 29, 'rollback_fired': 6, 'improved': 3, 'candidate_compile_or_better': 3, 'candidate_full_pass': 2}, 'retry_3': {'calls': 27, 'candidate_compile_or_better': 4, 'improved': 2, 'candidate_full_pass': 1, 'rollback_fired': 2, 'duplicate_patch': 1}}`.

## 5. Remaining error buckets + Bucket B std.* comparison

| Arm | Failing | A local | B API/symbol | C structural/semantic | D truncation | E compile-clean test fail |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm_a_fork_p3b` | 29 | 4 (13.8%) | 14 (48.3%) | 5 (17.2%) | 3 (10.3%) | 3 (10.3%) |
| `arm_b_full_p3b` | 26 | 3 (11.5%) | 15 (57.7%) | 4 (15.4%) | 0 (0.0%) | 4 (15.4%) |

**Bucket B (API/symbol) comparison vs Phase 3a:**
- `arm_a_fork_p3b`: **17 → 14** (delta -3); resolved 7: `['tools/binsec::src/elf_model.blood::format_objdump_window::15525', 'tools/binsec::src/elf_model.blood::generate_env_ini::12666', 'tools/binsec::src/runner.blood::render_summary_json::1864', 'tools/binsec::src/spec.blood::collect_harness_blood_files::9255', 'tools/binsec::src/spec.blood::parse_mem_range::1274', 'tools/binsec::src/verdict.blood::parse_program_status::8873', 'tools/blood-suggest::src/locals.blood::locate::1398']`; new: `['tools/binsec::src/build.blood::resolve_blood_binary::1321', 'tools/binsec::src/elf_model.blood::find_enclosing_symbol::14869', 'tools/binsec::src/elf_model.blood::push_memmove_stub::6097', 'tools/binsec::src/runner.blood::query_binsec_version::6585']`; std-related failing diagnostics: 11
- `arm_b_full_p3b`: **17 → 15** (delta -2); resolved 6: `['tools/binsec::src/elf_model.blood::disassemble_leak_pc::16556', 'tools/binsec::src/elf_model.blood::find_enclosing_symbol::14869', 'tools/binsec::src/spec.blood::check_named_selftest::6675', 'tools/binsec::src/verdict.blood::parse_program_status::8873', 'tools/blood-suggest::src/locals.blood::locate::1398', 'tools/blood-suggest::src/project.blood::suggest::4064']`; new: `['tools/binsec::src/elf_model.blood::push_memmove_stub::6097', 'tools/binsec::src/runner.blood::verify_summary_invariants::5439', 'tools/binsec::src/spec_scan.blood::extract_yaml_block_kv::16375', 'tools/binsec::src/verdict.blood::parse_check_triple::7347']`; std-related failing diagnostics: 7

**`arm_a_fork_p3b` remaining failures:**
- A (4): `render_summary_json::1864`(r=0.25,codes=['trait_impl'],retry=0), `collect_harness_blood_files::9255`(r=0.25,codes=['unhandled_failure'],retry=0), `extract_yaml_block_kv::16375`(r=0.25,codes=['unhandled_failure'],retry=0), `empty_verdict::604`(r=0.25,codes=['moved_read_param'],retry=0)
- B (14): `copy_tree_clean::279`(r=0.25,codes=['dot_call'],retry=0), `resolve_blood_binary::1321`(r=0.25,codes=['unbound_name'],retry=0), `disassemble_leak_pc::16556`(r=0.25,codes=['unbound_name'],retry=3), `extract_leak_pcs::14061`(r=0.25,codes=['non_exhaustive_match'],retry=0), `find_enclosing_symbol::14869`(r=0.25,codes=['unbound_name'],retry=0), `has_elf_section::515`(r=0.25,codes=['unbound_name'],retry=0), `push_memmove_stub::6097`(r=0.25,codes=['unbound_name'],retry=0), `query_binsec_version::6585`(r=0.25,codes=['unknown_field'],retry=0), `render_summary_md::4069`(r=0.25,codes=['unbound_name'],retry=1), `check_named_selftest::6675`(r=0.25,codes=['unbound_name'],retry=0), `validate_common_ini::8112`(r=0.25,codes=['unbound_name'],retry=0), `parse_check_triple::7347`(r=0.25,codes=['dot_call'],retry=0), `locals::3118`(r=0.25,codes=['dot_call'],retry=0), `suggest::4064`(r=0.25,codes=['dot_call'],retry=0)
- C (5): `format_objdump_window::15525`(r=0.25,codes=['argument_arity_mismatch'],retry=0), `verify_summary_invariants::5439`(r=0.25,codes=['invalid_operator'],retry=0), `find_eq_outside_quotes::1913`(r=0.25,codes=['invalid_operator'],retry=0), `normalize_toml_segment::2496`(r=0.25,codes=['type_mismatch'],retry=0), `locate::1398`(r=0.25,codes=['type_mismatch'],retry=1)
- D (3): `emit_tls_init::1642`(r=0.25,codes=['unbound_name'],retry=0), `generate_env_ini::12666`(r=0.25,codes=['unbound_name'],retry=1), `extract_main_body::8024`(r=0.25,codes=['type_mismatch'],retry=0)
- E (3): `is_hex_toml_array::6517`(r=0.60,codes=['assertion_failed'],retry=0), `decide::2140`(r=0.60,codes=['assertion_failed'],retry=0), `test_evidence::875`(r=0.60,codes=['assertion_failed'],retry=0)

**`arm_b_full_p3b` remaining failures:**
- A (3): `empty_verdict::604`(r=0.25,codes=['moved_read_param'],retry=0), `parse_program_status::8873`(r=0.25,codes=['convention_mismatch'],retry=0), `locate::1398`(r=0.25,codes=['unhandled_failure'],retry=0)
- B (15): `copy_tree_clean::279`(r=0.25,codes=['unbound_name'],retry=0), `resolve_blood_binary::1321`(r=0.25,codes=['unbound_name'],retry=0), `extract_leak_pcs::14061`(r=0.25,codes=['unbound_name'],retry=0), `generate_env_ini::12666`(r=0.25,codes=['unbound_name'],retry=0), `push_memmove_stub::6097`(r=0.25,codes=['unbound_name'],retry=1), `query_binsec_version::6585`(r=0.25,codes=['unknown_field'],retry=0), `render_summary_json::1864`(r=0.25,codes=['unbound_name'],retry=0), `render_summary_md::4069`(r=0.25,codes=['unbound_name'],retry=0), `verify_summary_invariants::5439`(r=0.25,codes=['unsupported_pattern'],retry=0), `validate_common_ini::8112`(r=0.25,codes=['unbound_name'],retry=0), `extract_yaml_block_kv::16375`(r=0.25,codes=['unbound_name'],retry=0), `sanitize_yaml_line::10956`(r=0.25,codes=['dot_call'],retry=2), `normalize_toml_segment::2496`(r=0.25,codes=['unbound_name'],retry=0), `parse_check_triple::7347`(r=0.25,codes=['unbound_name'],retry=0), `test_evidence::875`(r=0.25,codes=['unknown_field'],retry=1)
- C (4): `disassemble_leak_pc::16556`(r=0.25,codes=['type_mismatch'],retry=1), `find_enclosing_symbol::14869`(r=0.25,codes=['view_escapes', 'view_escapes', 'view_escapes'],retry=0), `extract_main_body::8024`(r=0.25,codes=['type_mismatch'],retry=3), `suggest::4064`(r=0.25,codes=['type_mismatch'],retry=0)
- E (4): `format_objdump_window::15525`(r=0.60,codes=['assertion_failed'],retry=1), `is_hex_toml_array::6517`(r=0.60,codes=['refused'],retry=1), `locals::3118`(r=0.60,codes=['assertion_failed', 'assertion_failed'],retry=0), `decide::2140`(r=0.60,codes=['assertion_failed'],retry=0)

## 6. Three concrete examples

### Warm-start prompt-shift win
- Task `tools/binsec::src/spec.blood::parse_mem_range::1274` (arm `arm_a_fork_p3b`, mode `compile`)
- Phase 3a rich single **0.25** → Phase 3b rich single **1.00** (repair final 1.00; Phase 2 old 0.25); gen 148 tok.
- Generated head: `let bs: [u8] = lhs
    if bs.len() < 2 || bs[0] != '0' || bs[1] != '-' { return .None }
    let start: u64 = 0
    for i in 2..bs.len() {
        if bs[i] == ',' && i > start + 1 {
            return .Some(MemRange { start, end_excl: i })
        }
        if !std.text.is_as`

### BloodOracle retry win (≤3)
- Task `tools/binsec::src/runner.blood::format_table_line::1072` (arm `arm_b_full_p3b`, mode `compile`)
- Pass1 **0.00** (`syntax_error`, blame `['unbound_name:src/binsec_tests.blood:345:15', 'unbound_name:src/main.blood:556:17', 'syntax_error:src/runner.blood:178:17', 'unbound_name:src/spec_validator_tests.blood:184:19']`) → final **1.00** (`verified`) on retry #2; final gen 236 tok.
- Retry cycle: `[{"retry_index": 1, "rank_before": 0.0, "rank_candidate": 0.25, "status_candidate": "check_error", "blame_ids_candidate": ["type_mismatch:src/runner.blood:64:37"], "improved": true, "regression": false, "rollback_fired": false, "duplicate_patch": false, "generated_tokens": 127, "hit_max_new_tokens": false, "wall_s": 10.711558791001153, "seed": 20261399}, {"retry_index": 2, "rank_before": 0.25, "rank_candidate": 1.0, "status_candidate": "verified", "blame_ids_candidate": [], "improved": true, "regression": false, "rollback_fired": false, "duplicate_patch": false, "generated_tokens": 236, "hit_max_new_tokens": false, "wall_s": 18.59398237000096, "seed": 20261400}]`
- Final generated head: `let sep = "|"
    let fmt = "{sep}%-24s{sep}%-16s{sep}%-16s{sep}%-16s{sep}%-16s{sep}%-16s{sep}%-16s{sep}%-16s{sep}"
        .replace("{sep}", sep)
    let row = ""
    if res.len() > 0u64 {
        row.push(fmt.replace("{res}", res))
    } else {
        row.push(fmt.replace`

### Stubborn failure
- Task `tools/binsec::src/build.blood::copy_tree_clean::279` (arm `arm_b_full_p3b`, mode `compile`)
- Pass1 **0.25** → final **0.25** (`check_error`); retries_attempted=3, best_retry_index=0, rollbacks=0, duplicate_patches=0, hit_max_1024=False.
- Exact diagnostic: `unbound_name` at `src/build.blood:14:5` — std.path.is_absolute is not bound; did you mean std.path.OsPath.is_absolute? (src/build.blood) at src/build.blood:14:5
- Blame `['unbound_name:src/build.blood:14:5']`.

## 7. Final decision

**Decision: `ONE_LAST_TARGETED_STEP_NO_UNSEAL` — DO NOT unlock sealed test.jsonl yet: best arm `arm_b_full_p3b` is 14/40 (35.0%) full pass, 6 short of 50%; Bucket B 17 -> 15 (remaining buckets A=3, B=15, C=4, D=0, E=4). Recommend one last targeted step (on-policy Repairer / compiler-hint focused repair) before any sealed test evaluation.**

- Best repaired arm: `arm_b_full_p3b` **14/40 (35.0%)** full pass; threshold 20/40 (50%).

## 8. Safety / budget / sealed-test confirmation

- Kaggle GPU quota: before used **17.82h**, remaining **12.18h** → after used **22.76h**, remaining **7.24h**; delta used **4.940h** (kernel wall 4.933h, T4×2).
- Modal spend **$0.00**; Phase 2 adapters untouched (SHA256 verified); `dev.jsonl` unchanged `10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2`; `test.jsonl` sealed `f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61` (never uploaded/loaded/parsed/trained/evaluated); EXP-009 and `main` untouched.
