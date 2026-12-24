# FOLIO 4-Role Verification Loop — Results (EXP-002)

**Benchmark:** `tasksource/folio` held-out `validation` split (203 rows / 73 stories; label balance `{'Uncertain': 69, 'True': 72, 'False': 62}`). **Host:** one frozen `Qwen/Qwen2.5-1.5B-Instruct` with unmerged Layer-L LoRAs (`layers 17..27`, `merged=false`, `prefill_disabled_verified=true`).

**Split / leakage discipline:** `story_id`-grouped train/internal-dev (train split 600 rows / 215 stories; dev_val 118 rows / 42 stories), `0` story_id / `0` premise / `0` conclusion / `0` line overlap vs validation; `tau_flag = 0.164516` calibrated only on internal `dev_val` via the ONB frozen-prefill path (never validation).

## Headline accuracy & per-class F1

| Arm | Correct | Accuracy | F1 True | F1 False | F1 Uncertain | Macro F1 | Gen tokens | Wall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm 0 Direct (frozen base) | 92/203 | 45.3% | 0.532 | 0.527 | 0.148 | 0.402 | 232 | 3.9 s |
| Arm 0 CoT (frozen base) | 87/203 | 42.9% | 0.515 | 0.539 | 0.197 | 0.417 | 13531 | 49.3 s |
| Arm 1 single cartridge (Formalizer A + Z3, 0 rounds) | 72/203 | 35.5% | 0.053 | 0.062 | 0.509 | 0.208 | 27856 | 270.9 s |
| Arm 2 matched best-of-N Formalizer A clones (T=0.4) | 72/203 | 35.5% | 0.077 | 0.062 | 0.508 | 0.216 | 82421 | 374.4 s |
| Arm 3 4-role verification loop | 75/203 | 36.9% | 0.146 | 0.062 | 0.515 | 0.241 | 82427 | 495.2 s |

## Exact paired McNemar (recomputed from cases.jsonl)

| Comparison (Arm A vs Arm B) | Correct A vs B | Discordant (fixed / regressed) | Net | Exact two-sided p | Continuity χ² p |
| :--- | :---: | :---: | ---: | ---: | ---: |
| arm3_vs_arm0_direct | 75/203 vs 92/203 | 149 (66 / 83) | -17 | 0.189759 | 0.189935 |
| arm3_vs_arm0_cot | 75/203 vs 87/203 | 126 (57 / 69) | -12 | 0.327123 | 0.327107 |
| arm3_vs_arm1 | 75/203 vs 72/203 | 9 (6 / 3) | +3 | 0.507812 | 0.504985 |
| arm3_vs_arm2 | 75/203 vs 72/203 | 11 (7 / 4) | +3 | 0.548828 | 0.546494 |
| arm2_vs_arm1 | 72/203 vs 72/203 | 2 (1 / 1) | +0 | 1 | 0.4795 |

## Solver outcome breakdown

| Outcome | Arm 1 final | Arm 3 final | Arm 2 candidate draws |
| :--- | ---: | ---: | ---: |
| `consistent` | 16 | 36 | 8 |
| `inconsistent_premises` | 1 | 0 | 12 |
| `solver_unknown` | 0 | 0 | 0 |
| `sanity_rejected` | 186 | 167 | 879 |

- Arm 1 parser fidelity: `op`-first rate **1.000**, AST parse+sanity rate **0.464** (580 items).
- Vocab Extractor: 73 stories, 7931 generated tokens, wall 61.5 s, fallback count 43.

## Honest compute parity (Arm 2 vs Arm 3)

- Extra generated tokens: Arm 2 **82421** vs Arm 3 **82427** (cap `82427`, delta `-6`; rewriter 17782 + Formalizer B 64645).
- **Total compute is not equal:** Arm 3 additionally scored **520** verifier prompts on the ONB frozen-prefill path, taking **10.2 s** (initial 5.2 s + loop rescoring 5.0 s). Arm 3 total wall **495.2 s** vs Arm 2 **374.4 s** (1.32×).
- Additional budgets/diagnostics: Arm 0 Direct 232 tokens / 3.9 s; CoT 13531 tokens / 49.3 s; Arm 1 Formalizer A 27856 tokens / 270.9 s; counterfactual Formalizer-B-alone diagnostic 46745 tokens / 330.0 s.
- Verifier forward accounting: one frozen-prefill forward (all prompt tokens) + one LoRA-active last-token refresh per scored prompt; verifier wall is reported separately from generated decode tokens.

## Role attribution (honest, including failures)

- Rescues (Arm 1 wrong → Arm 3 correct): **6** `[240, 388, 806, 808, 935, 1315]`; regressions (Arm 1 correct → Arm 3 wrong): **3** `[242, 1272, 1273]`.
- Loop activity: accepted rounds **83**, rollback rounds **69**, accepted rounds requiring rewritten-text change **83**; skipped-untouched rows **13**.
- Counterfactual Formalizer B alone (no Rewriter) on the same verifier-selected suspects: **2** rescues `[388, 808]` (5 prediction changes across 190 rows). Rewriter-required rescues ≈ **4** (Arm 3 rescues minus Formalizer-B-alone rescues).
- Verifier is an essential gate: 520 prompts scored; without it Arm 2 (same Formalizer A family, T=0.4, matched tokens) is the control.

## Annotation noise note (explicit)

- FOLIO is human-written; the literature reports roughly **8.4% NLI label errors** and **~39% gold-FOL annotation errors** on FOLIO.  This experiment never tuned `tau_flag`, prompts, or templates on validation; validation labels and FOL fields were used only for final scoring.  The deterministic parser was evaluated on *train* gold annotations only: **727/1001** rows parsed cleanly (skipped 274; 9 parsed rows dropped for strict sentence overlap with validation), and round-trip Z3 label agreement on consistent parsed rows was **502/724 (69.3%)**.
- Parser skip/error codes (train): `{'trailing_tokens': 67, 'depth_exceeded': 138, 'syntax_error': 103, 'free_variable': 118, 'arity_conflict': 14, 'shadowed_binder': 5, 'too_many_binders': 8}`; Z3 statuses on parsed rows: `{'consistent': 724, 'inconsistent_premises': 3}`.

## Training, verifier gate & adapters

| Adapter | Rank | Layers | Merged | Steps | Mean loss | Wall |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: |
| Formalizer A | 16 | 17..27 | False | 260 | 0.08427180188412492 | 116.32 s |
| Formalizer B | 8 | 17..27 | False | 285 | 0.0866465296996594 | 126.14 s |
| Inverse Verifier | 8 | 17..27 | False | 250 | 0.5091401290595532 | 178.85 s |

- Verifier ONB-path gate (internal dev_val, 338 pos / 338 neg): hard-negative rejection **46.4%** at false-alarm rate **4.7%**, `tau_flag=0.164516`, ONB calibration wall 14.1 s.
- Real-model idle drift: `max_abs_diff=0.0` (`0.000000%`), `prefill_disabled_verified=True`, `merged=False`, `merged_seen=False`, ONB layer indices `[17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]`.

## Safety, leakage & spend

- Idle arbitration contract: **0/500** idle fires across 500 neutral probes; positive recall **1.000** across 100 active probes; fork contract `onb.fork.v2`.
- `onb.trace.v2`: valid **True**, 3086 spans `{'vocab_extractor': 203, 'formalizer_a': 203, 'canonical_rewriter': 1264, 'formalizer_b': 1264, 'blackboard': 152}`; blackboard SQLite at `/out/folio_loop/eval/blackboard.sqlite`.
- Zero-leakage vs validation: `{'exact_premises': 0, 'normalized_premises': 0, 'exact_conclusions': 0, 'normalized_conclusions': 0, 'train_story_ids': 0, 'dev_val_story_ids': 0, 'dev_val_conclusions': 0, 'dev_val_rows_any_sentence': 0, 'train_rows_any_sentence': 0, 'dropped_train_rows_due_val_sentence_overlap': 9, 'train_item_val_overlap': 0, 'dev_item_val_overlap': 0, 'verifier_train_val_overlap': 0, 'verifier_dev_val_overlap': 0, 'synth_a_val_overlap': 0, 'synth_b_val_overlap': 0}`; `story_id` overlap train/val `0`, validation rows used for training/calibration `0`.
- Checkpoint path on explicit Modal Volume: `/out/folio_loop/eval` (`checkpoint_on_volume_not_tmp=True`); all Modal apps stopped.
- **Actual Modal spend:** train `$0.15418718` + eval `$0.52281303` = **`$0.67700021`** vs `$1.45` cap; task headroom `$0.77299979`, untouched balance `~$1.78299979` of `~$2.46`.
- Honest eval-allocation note: the first full eval run hit the internal wall deadline during Arm 2 (only 2,623/82,427 matched tokens) and a second Arm-2-only resume run brought Arm 2 to 82,421/82,427 tokens. Eval total `$0.52281303` is `$0.02281303` above the `$0.50` eval allocation; total task spend remains well below the `$1.45` hard cap.

## Lessons / rejected attempts

- See `EXPERIMENTS.md` EXP-002 for the complete pre-registered protocol, failed/rejected attempts (if any), and lessons learned.

