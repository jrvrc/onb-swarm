# ZebraLogic 1,000-puzzle four-role stigmergic swarm benchmark

- schema: `onb.logic_swarm_eval.v1`
- model: `Qwen/Qwen2.5-1.5B-Instruct` on 1,000 `grid_mode` puzzles
- utc: 2026-12-24T20:17:15Z
- GPU wall time: 780.7s

## Main table

| Arm | Correct | Accuracy | Small | Medium | Large | X-Large | Pair | Value | Per-clue final | Extra decode tokens | GPU wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Arm 1 v7.1 single cartridge (saved) | 886/1000 | 88.6% | 311/320 (97.2%) | 265/280 (94.6%) | 172/200 (86.0%) | 138/200 (69.0%) | 30/41 (73.2%) | 856/959 (89.3%) | 10209/10388 (98.3%) | 221408 (saved) | 2006.4s (saved) |
| Arm 2 matched best-of-N Parser A (T=0.4) | 898/1000 | 89.8% | 313/320 (97.8%) | 268/280 (95.7%) | 177/200 (88.5%) | 140/200 (70.0%) | 30/41 (73.2%) | 868/959 (90.5%) | 10222/10388 (98.4%) | 36211 | 240.6s |
| Arm 3 4-role pheromone swarm | 917/1000 | 91.7% | 312/320 (97.5%) | 270/280 (96.4%) | 181/200 (90.5%) | 154/200 (77.0%) | 31/41 (75.6%) | 886/959 (92.4%) | 10230/10388 (98.5%) | 36214 | 525.1s |

## Wrong-solution detection and regressions

- Arm 3 wrong_solution caught: **5**; solved regressions: **1**
- Arm 3 fixed from initial failure: **36**

## Role attribution / ablation

- `unique_sat_skipped_untouched`: 789
- `unique_sat_flagged_rollback_preserved`: 67
- `unique_sat_flagged_accepted`: 33
- `nonunique_solved_with_rewritten_parser_b`: 28
- `nonunique_solved_with_original_parser_b`: 3
- `nonunique_unsolved_rounds_exhausted`: 15
- `nonunique_no_changed_candidate`: 14
- `duplicate_patch_rejections`: 55
- `rollback_regress`: 152
- `unique_sat_flagged_no_change`: 2
- `unique_sat_skipped_correct`: 788
- `unique_sat_skipped_wrong_solution_preserved`: 1
- `unique_sat_touched_accepted_correct`: 30
- `nonunique_solved_total`: 31
- `nonunique_unsolved_total`: 78
- `verifier_initial_scored_clues`: 10388
- `verifier_flagged_clues`: 190
- `verifier_forward_calls`: 11338
- `rewriter_calls`: 1229
- `parser_b_calls`: 981
- `accepted_rounds`: 83
- `rollback_rounds`: 152
- `candidate_cids`: 950
- `accepted_cids`: 131

## Swarm trace

- trace schema: `onb.trace.v2`
- spans emitted: 3695 across 1000 puzzles; each span carries `role`, `round`, `pheromone_delta`, `rollback`.

## Token parity

- `arm3_extra_decode_tokens`: 36214
- `arm2_generated_tokens`: 36211
- `arm2_cap_tokens`: 36214
- `arm2_within_cap`: True
- `arm2_minus_arm3_tokens`: -3
- `arm2_budget_utilization`: 0.9999171591097366
- `arm2_remaining_unused`: 3

## Safety

- `model`: Qwen/Qwen2.5-1.5B-Instruct
- `frozen_host`: True
- `lora_merged`: False
- `merged`: False
- `registered_adapters`: ['logic_lora', 'inverse_verifier', 'parser_b']
- `adapter_layer_indices`: [17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
- `kv_cache_policy`: upper_layers_only
- `prefill_disabled_verified`: True
- `lora_wrappers_disabled_after_run`: True
- `idle_drift_zero`: True
- `idle_drift_pct`: 0.0
- `idle_fpr`: 0/500
- `idle_fpr_rate`: 0.0
- `sensor_heldout_positive_recall`: 1.0
- `tau_flag`: 0.679178699175393
- `verifier_validation_path`: onb_frozen_prefill_last_token_lora
- `rho`: 0.2
- `tau_pheromone`: 0.5
- `max_rounds`: 3
- `swarm_trace_schema`: onb.trace.v2
- `checkpoint_path`: /out/logic_copilot_swarm_eval1000/checkpoint.json
- `checkpoint_on_volume_not_tmp`: True
- `zero_leakage`: {'clue_string_overlap_count': 0, 'entity_set_overlap_count': 0, 'prompt_overlap_count': 0, 'value_overlap_count': 4, 'value_overlap_examples': ['feb', 'jan', 'mar', 'may'], 'dev_clue_overlap_count': 0, 'dev_entity_set_overlap_count': 0, 'dev_prompt_overlap_count': 0}
- `adapters`: {'parser_a': {'adapter_dir': 'examples/logic_copilot/adapters/logic_lora', 'rank': 16, 'alpha': 32.0, 'layers_to_transform': [17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27], 'target_modules': ['v_proj', 'q_proj'], 'merged': False}, 'inverse_verifier': {'adapter_dir': 'examples/logic_copilot/adapters/swarm_verifier_lora', 'rank': 8, 'alpha': 16.0, 'layers_to_transform': [17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27], 'target_modules': ['v_proj', 'q_proj'], 'merged': False, 'gate_met': True}, 'parser_b': {'adapter_dir': 'examples/logic_copilot/adapters/swarm_parser_b_lora', 'rank': 8, 'alpha': 16.0, 'layers_to_transform': [17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27], 'target_modules': ['v_proj', 'q_proj'], 'merged': False, 'gate_met': True}}
- `peak_cuda_memory_mb`: 8133.1
- `source_commit`: e8d73e555e9e2358371f8e4ac6b9bcd7990f899c
- `swarm_trace_span_count_total`: 3695
- idle_fpr: 0/500 (rate=0.0), sensor_recall=1.0
- idle_drift: max_loss_diff=0.0, drift_pct=0.0, prefill_disabled_verified=True

## Failure taxonomy (Arm 3)

- correct: 917
- under_constrained: 34
- unsat: 46
- wrong_solution: 3

## Comparison vs saved Arm 1 (v7.1 final) and initial Parser-A baseline

- Arm 3 vs Arm 1: fixed **36** Arm-1 failures, regressed **5** Arm-1 solved puzzles, net **+31** (917 vs 886).
- Arm 3 solved **5/10** Arm-1 `wrong_solution` puzzles to correct; 5 remain non-correct (2 unsat, 2 wrong_solution, 1 under_constrained).
- Arm 3 vs initial Parser-A constraints: fixed **36**, solved regressions **1**, net **+35** (initial correct 882 -> 917).
- Of the 5 Arm-1 regressions, only **1** (`lgp-test-2x5-9`) was an initially-correct puzzle perturbed by an accepted swarm alternative (`unique_sat` -> `unsat` despite strictly higher mean verifier log-odds 3.15 -> 4.075); the other **4** were initial Parser-A failures that Arm 1's v7.1 repair rescued but Arm 3 intentionally starts from saved initial Parser-A constraints per spec.
- Arm 2 vs Arm 1: fixed **13**, regressed **1**, net **+12** (898 vs 886).

## Budget & accounting (actual Modal billing)

- Total actual billed for entire swarm task: **$1.45121** vs `$1.65` cap (remaining **$0.19879**); available Modal balance ~`$3.91` -> **$2.45879** untouched (>= `$2.25`).
- Train/adapters actual billed: **$0.74507** vs `$0.65` train allocation (+$0.09507 honest overage from iterating on deployment-path mismatch/gate); diagnostics/soup actual **$0.06622**; eval actual **$0.63992** vs `$1.00` eval allocation (failed OOM attempt $0.39999 + successful run $0.23993).
- Conservative `$0.05/min` ledger convention (preserved in `.modal_budget.json` `usd_logged_convention`): **$2.94**; budget checks in final report use exact per-app Modal billing report buckets.
- Successful eval wall: `780.73s` (`13.01 min`); Arm 3 `525.1s` + Arm 2 `240.6s`; `tau_flag=0.679179` (deployment ONB frozen-prefill path calibration); verifier gate `92.0%` rejection @ `5.0%` FA (`raw_acc=0.928`); Parser B `97.0%` teacher-forced / `100%` constrained synthetic val.
- Zero-leakage: split clue/entity/prompt overlaps `0/0/0`; verifier + Parser B synthetic overlap_1000 `0/0/0`; only 4 shared month value tokens (`feb,jan,mar,may`) honestly noted.
- Safety: idle drift `0.0` (`0.000000%`), LoRA OFF on prefill/idle, `merged=false`, idle FPR `0/500`, sensor recall `1.000`, `prefill_disabled_verified=true`, explicit Volume checkpoint `/out/logic_copilot_swarm_eval1000/checkpoint.json`, all Modal apps stopped.
- Trace: `3695` `onb.trace.v2` spans across 1,000 puzzles carrying `role`, `round`, `pheromone_delta`, `rollback`.
- Status: local artifacts written; no push/merge performed (`uncommitted on exp/logic-swarm from main e8d73e555e9e2358371f8e4ac6b9bcd7990f899c (no push/merge)`).
