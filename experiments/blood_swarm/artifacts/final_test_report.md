# EXP-010 Final Frozen One-Shot Evaluation — Sealed `test.jsonl` (`n=102`)

- **Result:** `COMPLETED` · commit `ba68ff1c17ef0c97d9c350ba48873a063391a5ac` · kernel `jrvrc123/onb-swarm-exp010-final-test` · wall **3.486h** (`12550.2s`)
- Local pinned BloodOracle re-verification: **0 mismatches** across all saved pass1/autofix/retry/final outputs; `test.jsonl` SHA256 `f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61` and `dev.jsonl` SHA256 `10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2` unchanged; Phase 3b adapter SHA256s verified unchanged.
- Zero-leak: `selector(stub) == selector(gold)` **102/102 PASS**; target-body leaks **0**; `test_rich_ctx` contains no gold fields.
- Prompt tokens (Qwen): base p50/p90/max **1682.0/1741.9/1790**; rich p50/p90/max **3117.0/3153.9/3169**; helper section max **1464** (frozen caps unchanged).
- Modal spend **$0.00**; no training; Base conditional: `base_skipped_budget=False`.

## 1. Main table (`n=102`: 87 compile-only / 15 compile+test)

| Arm / point | Ranks 0/0.25/0.60/1.00 | Compile ≥0.60 (Wilson 95% CI) | Full pass 1.00 (Wilson 95% CI) | Compile-only 87 comp · pass | Compile+test 15 comp · pass | Trunc 1024 | Rust relic tasks (let_mut,<'a>,Vec::,unwrap,bareOkErr) | Tok/task | Wall s/task |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :--- | ---: | ---: |
| `base_qwen` rich_single | 70/23/1/8 | 9/102 (8.8%, CI 4.7–15.9) | 8/102 (7.8%, CI 4.0–14.7) | 8/87 · 8/87 | 1/15 · 0/15 | 4 | 45 (let_mut=41,lifetime_a=0,Vec_path=9,unwrap_call=6,bare_Ok_Err=8) | 164.1 | 7.6 |
| `base_qwen` +blood_autofix | 70/23/1/8 | 9/102 (8.8%, CI 4.7–15.9) | 8/102 (7.8%, CI 4.0–14.7) | 8/87 · 8/87 | 1/15 · 0/15 | 4 | 45 (let_mut=41,lifetime_a=0,Vec_path=9,unwrap_call=6,bare_Ok_Err=8) | 164.1 | 7.6 |
| `base_qwen` final (+autofix+SymbolIndex+≤3 retries+autofix) | — | — | — | — | — | — | — | — | — |
| `arm_a_fork_p3b` rich_single | 27/64/1/10 | 11/102 (10.8%, CI 6.1–18.3) | 10/102 (9.8%, CI 5.4–17.1) | 10/87 · 10/87 | 1/15 · 0/15 | 22 | 1 (let_mut=0,lifetime_a=0,Vec_path=0,unwrap_call=1,bare_Ok_Err=0) | 465.7 | 27.3 |
| `arm_a_fork_p3b` +blood_autofix | 27/64/1/10 | 11/102 (10.8%, CI 6.1–18.3) | 10/102 (9.8%, CI 5.4–17.1) | 10/87 · 10/87 | 1/15 · 0/15 | 22 | 1 (let_mut=0,lifetime_a=0,Vec_path=0,unwrap_call=1,bare_Ok_Err=0) | 465.7 | 27.3 |
| `arm_a_fork_p3b` final (+autofix+SymbolIndex+≤3 retries+autofix) | 4/76/4/18 | 22/102 (21.6%, CI 14.7–30.5) | 18/102 (17.6%, CI 11.5–26.2) | 18/87 · 18/87 | 4/15 · 0/15 | 5 | 1 (let_mut=0,lifetime_a=0,Vec_path=0,unwrap_call=1,bare_Ok_Err=0) | 346.0 | 97.9 |
| `arm_b_full_p3b` rich_single | 20/69/1/12 | 13/102 (12.8%, CI 7.6–20.6) | 12/102 (11.8%, CI 6.9–19.4) | 11/87 · 11/87 | 2/15 · 1/15 | 18 | 0 (let_mut=0,lifetime_a=0,Vec_path=0,unwrap_call=0,bare_Ok_Err=0) | 429.9 | 33.2 |
| `arm_b_full_p3b` +blood_autofix | 20/69/1/12 | 13/102 (12.8%, CI 7.6–20.6) | 12/102 (11.8%, CI 6.9–19.4) | 11/87 · 11/87 | 2/15 · 1/15 | 18 | 0 (let_mut=0,lifetime_a=0,Vec_path=0,unwrap_call=0,bare_Ok_Err=0) | 429.9 | 33.2 |
| `arm_b_full_p3b` final (+autofix+SymbolIndex+≤3 retries+autofix) | 3/70/4/25 | 29/102 (28.4%, CI 20.6–37.8) | 25/102 (24.5%, CI 17.2–33.7) | 23/87 · 23/87 | 6/15 · 2/15 | 5 | 0 (let_mut=0,lifetime_a=0,Vec_path=0,unwrap_call=0,bare_Ok_Err=0) | 325.1 | 113.0 |

Notes: Base has no LLM retries; its `final` point is N/A (Base `+autofix` is its best). Wall s/task for `rich_single` and `+autofix` = greedy generation wall; for `final` = total task wall including retries/autofix/oracle. Rust relics counted per task on extracted body.

## 2. Paired exact two-sided McNemar

| Comparison | Metric | Left | Right | Both | Left-only | Right-only | Exact p |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm_a_fork_p3b__final_vs_single` | full_pass | 18/102 | 10/102 | 10 | 8 | 0 | **0.007812** |
| `arm_a_fork_p3b__final_vs_single` | compile_ge_060 | 22/102 | 11/102 | 11 | 11 | 0 | **0.000977** |
| `arm_a_fork_p3b__autofix_vs_single` | full_pass | 10/102 | 10/102 | 10 | 0 | 0 | **1.000000** |
| `arm_a_fork_p3b__autofix_vs_single` | compile_ge_060 | 11/102 | 11/102 | 11 | 0 | 0 | **1.000000** |
| `arm_a_fork_p3b__final_vs_autofix` | full_pass | 18/102 | 10/102 | 10 | 8 | 0 | **0.007812** |
| `arm_a_fork_p3b__final_vs_autofix` | compile_ge_060 | 22/102 | 11/102 | 11 | 11 | 0 | **0.000977** |
| `arm_b_full_p3b__final_vs_single` | full_pass | 25/102 | 12/102 | 12 | 13 | 0 | **0.000244** |
| `arm_b_full_p3b__final_vs_single` | compile_ge_060 | 29/102 | 13/102 | 13 | 16 | 0 | **0.000031** |
| `arm_b_full_p3b__autofix_vs_single` | full_pass | 12/102 | 12/102 | 12 | 0 | 0 | **1.000000** |
| `arm_b_full_p3b__autofix_vs_single` | compile_ge_060 | 13/102 | 13/102 | 13 | 0 | 0 | **1.000000** |
| `arm_b_full_p3b__final_vs_autofix` | full_pass | 25/102 | 12/102 | 12 | 13 | 0 | **0.000244** |
| `arm_b_full_p3b__final_vs_autofix` | compile_ge_060 | 29/102 | 13/102 | 13 | 16 | 0 | **0.000031** |
| `arm_b_full_p3b_vs_arm_a_fork_p3b__single` | full_pass | 12/102 | 10/102 | 2 | 10 | 8 | **0.814529** |
| `arm_b_full_p3b_vs_arm_a_fork_p3b__single` | compile_ge_060 | 13/102 | 11/102 | 2 | 11 | 9 | **0.823803** |
| `arm_b_full_p3b_vs_arm_a_fork_p3b__autofix` | full_pass | 12/102 | 10/102 | 2 | 10 | 8 | **0.814529** |
| `arm_b_full_p3b_vs_arm_a_fork_p3b__autofix` | compile_ge_060 | 13/102 | 11/102 | 2 | 11 | 9 | **0.823803** |
| `arm_b_full_p3b_vs_arm_a_fork_p3b__final` | full_pass | 25/102 | 18/102 | 9 | 16 | 9 | **0.229523** |
| `arm_b_full_p3b_vs_arm_a_fork_p3b__final` | compile_ge_060 | 29/102 | 22/102 | 11 | 18 | 11 | **0.264931** |
| `arm_a_fork_p3b__single_vs_base_single` | full_pass | 10/102 | 8/102 | 0 | 10 | 8 | **0.814529** |
| `arm_a_fork_p3b__single_vs_base_single` | compile_ge_060 | 11/102 | 9/102 | 1 | 10 | 8 | **0.814529** |
| `arm_a_fork_p3b__final_vs_base_best_no_llm_retries` | full_pass | 18/102 | 8/102 | 2 | 16 | 6 | **0.052479** |
| `arm_a_fork_p3b__final_vs_base_best_no_llm_retries` | compile_ge_060 | 22/102 | 9/102 | 3 | 19 | 6 | **0.014633** |
| `arm_b_full_p3b__single_vs_base_single` | full_pass | 12/102 | 8/102 | 0 | 12 | 8 | **0.503445** |
| `arm_b_full_p3b__single_vs_base_single` | compile_ge_060 | 13/102 | 9/102 | 0 | 13 | 9 | **0.523467** |
| `arm_b_full_p3b__final_vs_base_best_no_llm_retries` | full_pass | 25/102 | 8/102 | 1 | 24 | 7 | **0.003327** |
| `arm_b_full_p3b__final_vs_base_best_no_llm_retries` | compile_ge_060 | 29/102 | 9/102 | 1 | 28 | 8 | **0.001193** |

## 3. Tool & loop internals

### `blood_autofix` (0 LLM tokens, strict monotonic rollback)

| Arm | Rules accepted (fired) | Accepted fixes | Attempts | Rollbacks | Regressions | Fixed→compile | Fixed→pass |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_qwen` | `{}` | 0 | 0 | 0 | **0** | 0 | 0 |
| `arm_a_fork_p3b` | `{}` | 0 | 8 | 8 | **0** | 0 | 0 |
| `arm_b_full_p3b` | `{}` | 0 | 3 | 3 | **0** | 0 | 0 |

### `BloodSymbolIndex` retry block

| Arm | Retry calls | Lookups | Injected | Retries injected % | Injected tok mean/p90/max | Returned ≥1 sig % | Hint target Hit@8 |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `base_qwen` | 0 | 0 | 0 | 0.0% | 0.0/0.0/0 | 0.0% | 0/0 (0.0%) |
| `arm_a_fork_p3b` | 266 | 261 | 182 | 68.4% | 199.1/242.0/254 | 69.7% | 49/49 (100.0%) |
| `arm_b_full_p3b` | 250 | 244 | 190 | 76.0% | 206.0/242.0/253 | 77.9% | 31/31 (100.0%) |

### LLM repair loop (`≤3` retries, T=0.3, non-copying, rollback_on_regress)

| Arm | Retries triggered | Retry calls | Duplicate % | Rollbacks fired | Regressions final<pass1 | Regressions final<autofix | Improved from autofix | Improved by retries only |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_qwen` | 0 | 0 | 0.00% | 0 | **0** | **0** | 0 | 0 |
| `arm_a_fork_p3b` | 92 | 266 | 0.00% | 42 | **0** | **0** | 32 | 32 |
| `arm_b_full_p3b` | 90 | 250 | 0.00% | 36 | **0** | **0** | 27 | 27 |

Rank transitions (pass1→final): `base_qwen` `{'0.00->0.00': 70, '0.25->0.25': 23, '0.60->0.60': 1, '1.00->1.00': 8}`; `arm_a_fork_p3b` `{'0.00->0.00': 4, '0.00->0.25': 21, '0.00->0.60': 1, '0.00->1.00': 1, '0.25->0.25': 55, '0.25->0.60': 2, '0.25->1.00': 7, '0.60->0.60': 1, '1.00->1.00': 10}`; `arm_b_full_p3b` `{'0.00->0.00': 3, '0.00->0.25': 11, '0.00->0.60': 1, '0.00->1.00': 5, '0.25->0.25': 59, '0.25->0.60': 2, '0.25->1.00': 8, '0.60->0.60': 1, '1.00->1.00': 12}`.

## 4. Remaining error buckets (`A/B/C/D/E`)

| Arm | Failing | A local | B API/symbol | C structural/semantic | D truncation | E compile-clean test fail |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_qwen` | 94 | 3 (3.2%) | 72 (76.6%) | 14 (14.9%) | 4 (4.3%) | 1 (1.1%) |
| `arm_a_fork_p3b` | 84 | 6 (7.1%) | 53 (63.1%) | 16 (19.0%) | 5 (6.0%) | 4 (4.8%) |
| `arm_b_full_p3b` | 77 | 9 (11.7%) | 45 (58.4%) | 14 (18.2%) | 5 (6.5%) | 4 (5.2%) |

**`base_qwen` remaining failures:**
- A (3): `d_require_sdks::20101`(r=0.25,codes=['unhandled_failure'],retry=0), `push_infallible_result::29231`(r=0.25,codes=['convention_mismatch'],retry=0), `push_quoted::704`(r=0.25,codes=['convention_mismatch'],retry=0)
- B (72): `queries::949`(r=0.00,codes=['syntax_error', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0), `generate::2508`(r=0.00,codes=['unbound_name', 'unbound_name', 'unbound_name', 'syntax_error', 'unbound_name'],retry=0), `synthetic::1308`(r=0.00,codes=['unbound_name', 'unbound_name', 'unbound_name', 'syntax_error', 'unbound_name'],retry=0), `build_field::1142`(r=0.00,codes=['syntax_error', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0), `same_at::3127`(r=0.00,codes=['old_syntax', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0), `search_field::6235`(r=0.00,codes=['syntax_error', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0), `drive::1674`(r=0.25,codes=['unbound_name'],retry=0), `scan_field::168`(r=0.00,codes=['unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'syntax_error'],retry=0), `merge_folded::3937`(r=0.00,codes=['unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'syntax_error'],retry=0), `parse_cube::10578`(r=0.00,codes=['unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0), `Curve.new::1330`(r=0.00,codes=['unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'syntax_error'],retry=0), `scan_float_prefix::2287`(r=0.00,codes=['old_syntax', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0) … (+60 more)
- C (14): `anchors::5537`(r=0.25,codes=['type_mismatch'],retry=0), `run_queries::485`(r=0.00,codes=['syntax_error'],retry=0), `parse_cube_row_var::5911`(r=0.25,codes=['type_mismatch'],retry=0), `parse_f32_tok::4636`(r=0.25,codes=['type_mismatch'],retry=0), `Curve.sample::3481`(r=0.25,codes=['type_mismatch'],retry=0), `Noise.worley2::3025`(r=0.25,codes=['type_mismatch'],retry=0), `fractal_read_t::5729`(r=0.25,codes=['type_mismatch'],retry=0), `periodic_slab5::7101`(r=0.25,codes=['type_mismatch'],retry=0), `sample_finite::7206`(r=0.25,codes=['type_mismatch'],retry=0), `parse_platforms::6641`(r=0.25,codes=['type_mismatch'],retry=0), `validate_headers::528`(r=0.25,codes=['type_mismatch'],retry=0), `reserved_file_value::11656`(r=0.25,codes=['type_mismatch'],retry=0) … (+2 more)
- D (4): `cmp_selector_packed::5800`(r=0.00,codes=['syntax_error', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0), `fractal_read_val0::9167`(r=0.00,codes=['syntax_error', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0), `shade::1498`(r=0.00,codes=['syntax_error', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0), `check_free_names::15572`(r=0.00,codes=['unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'syntax_error', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0)
- E (1): `selector_eq::4591`(r=0.60,codes=['assertion_failed'],retry=0)

**`arm_a_fork_p3b` remaining failures:**
- A (6): `synthetic::1308`(r=0.25,codes=['convention_mismatch'],retry=1), `cmd_derive::28044`(r=0.25,codes=['unhandled_failure'],retry=3), `check_params::14012`(r=0.25,codes=['trait_impl'],retry=0), `push_decls::24931`(r=0.25,codes=['convention_mismatch'],retry=0), `push_infallible_result::29231`(r=0.25,codes=['convention_mismatch'],retry=0), `push_result::27327`(r=0.25,codes=['convention_mismatch'],retry=0)
- B (53): `generate::2508`(r=0.25,codes=['unbound_name'],retry=1), `anchors::5537`(r=0.25,codes=['unbound_name'],retry=0), `build_field::1142`(r=0.25,codes=['unbound_name'],retry=0), `search_field::6235`(r=0.25,codes=['unbound_name'],retry=0), `run_queries::485`(r=0.25,codes=['unbound_name'],retry=1), `scan_field::168`(r=0.25,codes=['unbound_name'],retry=0), `merge_folded::3937`(r=0.25,codes=['unbound_name'],retry=0), `scan_unicode::2634`(r=0.25,codes=['dot_call'],retry=0), `parse_cube::10578`(r=0.25,codes=['unbound_name'],retry=3), `parse_f32_tok::4636`(r=0.25,codes=['unbound_name'],retry=0), `scan_float_prefix::2287`(r=0.00,codes=['unbound_name'],retry=0), `streamed_facet_digest::10512`(r=0.25,codes=['unsupported_pattern'],retry=0) … (+41 more)
- C (16): `parse_cube_row_var::5911`(r=0.25,codes=['missing_struct_field'],retry=0), `Curve.sample::3481`(r=0.25,codes=['type_mismatch'],retry=0), `WorkspacePath.parse::283`(r=0.25,codes=['unreachable_catch_arm'],retry=0), `cmp_selector_packed::5800`(r=0.25,codes=['type_mismatch'],retry=1), `validate_record_into::3251`(r=0.25,codes=['invalid_operator'],retry=0), `d_shim_input::13487`(r=0.25,codes=['type_mismatch'],retry=1), `check_func::16616`(r=0.25,codes=['type_mismatch'],retry=0), `check_no_c_mod_shadow::27415`(r=0.25,codes=['type_mismatch'],retry=0), `check_unique::26156`(r=0.25,codes=['argument_arity_mismatch'],retry=1), `validate_headers::528`(r=0.25,codes=['type_mismatch'],retry=1), `verify_member_headers::6152`(r=0.25,codes=['type_mismatch'],retry=0), `parse_fn::10802`(r=0.25,codes=['argument_arity_mismatch'],retry=0) … (+4 more)
- D (5): `drive::1674`(r=0.25,codes=['unbound_name'],retry=1), `fractal_read::7776`(r=0.00,codes=['unclosed_delimiter', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0), `fractal_read_t::5729`(r=0.25,codes=['unbound_name'],retry=0), `expose::4669`(r=0.00,codes=['unclosed_delimiter', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0), `verify_members::7896`(r=0.00,codes=['unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0)
- E (4): `queries::949`(r=0.60,codes=['assertion_failed'],retry=3), `Curve.new::1330`(r=0.60,codes=['assertion_failed'],retry=2), `selector_eq::4591`(r=0.60,codes=['assertion_failed'],retry=0), `shade::1498`(r=0.60,codes=['assertion_failed'],retry=2)

**`arm_b_full_p3b` remaining failures:**
- A (9): `generate::2508`(r=0.25,codes=['literal_out_of_range_(zoekt.generate)_at_generate.blood'],retry=2), `synthetic::1308`(r=0.25,codes=['convention_mismatch'],retry=0), `cmd_derive::28044`(r=0.25,codes=['unhandled_failure'],retry=0), `strip_comments::1675`(r=0.25,codes=['moved_read_param'],retry=0), `validate_library::3763`(r=0.25,codes=['unhandled_failure'],retry=0), `check_labels::13478`(r=0.25,codes=['trait_impl'],retry=0), `emit_body::30147`(r=0.25,codes=['unhandled_failure'],retry=1), `push_decls::24931`(r=0.25,codes=['convention_mismatch'],retry=0), `push_records::16919`(r=0.25,codes=['convention_mismatch'],retry=0)
- B (45): `build_field::1142`(r=0.25,codes=['unbound_name'],retry=0), `same_at::3127`(r=0.25,codes=['unbound_name'],retry=0), `search_field::6235`(r=0.25,codes=['unbound_name'],retry=0), `drive::1674`(r=0.25,codes=['dot_call'],retry=0), `run_queries::485`(r=0.25,codes=['unbound_name'],retry=0), `scan_unicode::2634`(r=0.25,codes=['unbound_name'],retry=0), `parse_cube::10578`(r=0.25,codes=['unbound_name'],retry=0), `parse_cube_row_var::5911`(r=0.25,codes=['unbound_name'],retry=0), `parse_f32_tok::4636`(r=0.25,codes=['unbound_name'],retry=0), `Curve.sample::3481`(r=0.25,codes=['unbound_name'],retry=0), `scan_float_prefix::2287`(r=0.25,codes=['dot_call'],retry=0), `cmp_selector_packed::5800`(r=0.25,codes=['unknown_field'],retry=0) … (+33 more)
- C (14): `Curve.new::1330`(r=0.25,codes=['type_mismatch'],retry=0), `streamed_facet_digest::10512`(r=0.25,codes=['type_mismatch'],retry=0), `fractal_phase_slow::2779`(r=0.25,codes=['type_mismatch'],retry=0), `expose::4669`(r=0.25,codes=['type_mismatch'],retry=2), `smear::3056`(r=0.25,codes=['type_mismatch'],retry=0), `build_header_index::15050`(r=0.25,codes=['type_mismatch'],retry=0), `check_flat::17560`(r=0.25,codes=['type_mismatch'],retry=0), `check_func::16616`(r=0.25,codes=['invalid_index_type'],retry=1), `check_no_c_mod_shadow::27415`(r=0.25,codes=['type_mismatch'],retry=0), `check_runtime_one::24642`(r=0.25,codes=['type_mismatch'],retry=0), `parse_block_line::13939`(r=0.25,codes=['type_mismatch'],retry=0), `parse_fn::10802`(r=0.25,codes=['type_mismatch'],retry=0) … (+2 more)
- D (5): `fractal_octave::13152`(r=0.00,codes=['unclosed_delimiter', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0), `fractal_read_t::5729`(r=0.25,codes=['unbound_name'],retry=0), `saturn::3966`(r=0.00,codes=['unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unclosed_delimiter', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name'],retry=0), `d_check_layout::6773`(r=0.25,codes=['unbound_name'],retry=0), `push_handle_class::36564`(r=0.00,codes=['unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'unbound_name', 'syntax_error', 'unbound_name', 'unbound_name'],retry=0)
- E (4): `queries::949`(r=0.60,codes=['assertion_failed', 'assertion_failed', 'assertion_failed'],retry=3), `WorkspacePath.parse::283`(r=0.60,codes=['assertion_failed', 'assertion_failed'],retry=0), `sample_finite::7206`(r=0.60,codes=['assertion_failed'],retry=1), `shade::1498`(r=0.60,codes=['assertion_failed'],retry=2)

## 5. Concrete examples

### Autofix win
- (none on test: 0 accepted fixes, 11 attempts all strictly rolled back, 0 regressions; dev Phase 3c had 1 accepted `moved_read_param_field_clone` win. See strict rollback example below.)

### SymbolIndex + retry win
- `arm_a_fork_p3b` `pkg/color::cube.blood::cube_line::6716` (mode `compile`): single 0.25 → autofix 0.25 → pre-final-autofix 1.00 → final **1.00** (retry #1, injected=True).
- SymbolIndex lookup: query `{'primary_tokens': ['parse_cube_title'], 'hint_tokens': [], 'module_tokens': [], 'method_tokens': [], 'needed_symbols': ['parse_cube_title'], 'all_tokens': ['parse_cube_title']}`, top `['std.Uuid.parse', 'std.bigint.BigInt.parse', 'std.bigint.BigInt.parse_radix', 'std.bytes.parse_i64', 'std.bytes.parse_u64', 'std.compress.zstd.Dict.parse', 'std.compress.zstd.parse_block_header']`, tokens 243/256, hint Hit@8 None.
- Final body head: `let n = s.len()
    if line == 1u64 {
        if !header.title { fail CubeError { line, kind: CubeIssue.InvalidTitle } }
        if !header.minimum { fail CubeError { line, kind: CubeIssue.InvalidDomain } }
        if !header.maximum { fail CubeError { line, kind: CubeIssue.Inval`

### Compile+test pass
- `arm_b_full_p3b` `pkg/noise::fractal.blood::Noise.warp4::7694`: single 0.00 → autofix 0.00 → final **1.00** (best retry #3).
- Final body head: `let fx = noise_coord(frequency * x)
    let fy = noise_coord(frequency * y)
    let fz = noise_coord(frequency * z)
    let fw = noise_coord(frequency * w)
    let dx = noise_coord(strength * fx)
    let dy = noise_coord(strength * fy)
    let dz = noise_coord(strength * fz)`

### Stubborn failure
- `arm_b_full_p3b` `bench/zoekt/blood::fixtures.blood::queries::949` (mode `test`): single 0.25 → autofix 0.25 → final **0.60** (`test_failed`); retries=3, best_retry=3, rollbacks=0, duplicates=0.
- Failure: `{"test": "zoekt.fixture records preserve empty content and whitespace", "code": "assertion_failed", "detail": "assertion_failed: 0 != 1", "stop": "Failed", "steps": 0}`
- Blame `['test:zoekt.fixture records preserve empty content and whitespace:assertion_failed', 'test:zoekt.fixtures reject incomplete records and invalid UTF-8:assertion_failed', 'test:zoekt.query fixtures require an explicit field, mode and nonempty pattern:assertion_failed']`.

### Strict autofix rollback (safety)
- `arm_a_fork_p3b` `pkg/color::cube.blood::parse_f32_tok::4636`: rank 0.25 (errors 1) → candidate 0.25 (errors 1), rule `did_you_mean_unbound`, `std.text.trim_ascii` → `std.bytes.trim_ascii`, **ROLLED BACK** (`non_monotonic_rollback`).
- Before: `{ line: 1, kind: CubeIssue.MissingSize } } let token = std.text.trim_ascii(raw, end, n) if token.len() == 0u64 { fail CubeError {`

## 6. Quota / safety / ready-to-merge

- Kaggle GPU quota: before used **22.76h**, remaining **7.24h** → after used **26.28h**, remaining **3.72h**; delta used **3.520h** (kernel wall 3.486h, T4×2 jobs concurrent, Base on GPU0 only).
- Modal spend **$0.00**; no training; `EXP-009` and `main` untouched; `exp/exp010-blood` clean after report commit; ready-to-merge status: **READY** (frozen one-shot eval complete, local re-verification 0 mismatches).

## 7. EXP-010 3-line takeaway

- Base 1.5B pass 8/102 (9/102 compile) -> > L_fork arm_a final 18/102 pass (22/102 compile) -> all-28 arm_b final 25/102 pass (29/102 compile), with a 0-LLM deterministic autofix + SymbolIndex/BloodOracle repair loop.
- All-layer arm_b beats arm_a pointwise (25 vs 18 pass, 29 vs 22 compile) but paired exact McNemar p=0.230 pass / 0.265 compile on n=102; retry+SymbolIndex lifts both arms significantly vs single/autofix (p<=0.0078 arm_a, p<=0.00024 arm_b).
- Frozen one-shot sealed-test eval complete: local pinned BloodOracle re-verification 0 mismatches, 0 final/autofix regressions, zero target-body leaks, Modal $0.00; Kaggle GPU quota 7.24h -> 3.72h remaining.
