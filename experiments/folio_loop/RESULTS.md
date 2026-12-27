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

---

# FOLIO v2 — EXP-003 Results (Diagnostic Gate, Scoped XGrammar, Non-Repeating Vocab & Stronger Verifier)

**STATUS: HARD PRE-EVAL GATES FAILED — Step 4 validation eval NOT launched (per protocol).** No `validation` accuracy/McNemar/confusion metrics exist for EXP-003 because the training script refused to proceed past failed internal `dev_val` gates. No validation labels or gold FOL were read for training, tuning, or gate decisions.

## Step 0 — Local diagnostic gate on EXP-002 (`$0.00`)


## EXP-003 training and hard dev_val gates (`$0.00` eval due gate stop)

| Gate (internal `dev_val`, never validation) | Result | Threshold | Pass |
| :--- | ---: | :--- | :--- |
| Vocab Extractor fallback | `0/42` (0.0%) | `<= 10%` | PASS |
| Formalizer A `sanity_gate()` pass | `261/339` (77.0%); errors `{'json_parse_error:JSONDecodeError': 78}` | `>= 92%`, 0 arity, 0 unbound | FAIL |
| Verifier ONB-path hard-negative rejection | `47.9%` at FA `4.4%` | `>= 75%` at `<= 5%` FA | FAIL |
| Idle drift / merged / prefill-disabled | `0.0` / `False` / `True` | `0.0` / false / true | PASS |

- **All gates passed:** `False`. Failures: `['formalizer_a_sanity_pass_rate 0.7699 < 0.92', 'verifier_hard_negative_rejection 0.4793 < 0.75']`. Per protocol **Step 4 eval was NOT launched** (eval spend `$0.00`).
- **Vocab fix confirmed:** fallback `43/73` (58.9%) in EXP-002 → **`0/42` (0.0%)** on dev_val; only `2357` generated tokens in `31.99 s` (compact schema `maxItems 16/12`, concise prompt, repetition penalty, closing-quote no-repeat guard).
- **Formalizer A:** grammar structurally removed arity and unbound-variable errors (`0` / `0`, `op`-first rate `1.0`), but `{'json_parse_error:JSONDecodeError': 78}` — **78/339 items did not complete as valid JSON within the 192-token gate cap**. Because XGrammar only emits schema-valid prefixes, these are incomplete/truncated JSON outputs at the cap (per-item raw texts were not persisted by the gate — logging gap to fix). Pass rate `77.0%` missed `>=92%`.
- **Verifier:** expanded to 7,000 balanced pairs (3,500 gold / 3,500 hard negatives) and trained 3 epochs (657 steps, 436.6 s) with LoRA OFF prefill; a 2-checkpoint soup (epochs 3+2) was selected but did **not** improve rejection. ONB-path dev rejection `47.9%` at `4.4%` FA (`tau_flag=0.106691`), only +1.5 pts over EXP-002 `46.4%`; missed the `75%` gate by 27.1 pts.
- **Schema compile benchmark (CPU, Qwen tokenizer, 15 story vocab schemas):** XGrammar mean `13.72 ms`, median `13.3 ms`, max `18.3 ms` (`under_50ms=True`); builtin prefix grammar mean `1.28 ms`.

## Adapters / training summaries (failed gate run, unmerged, explicit Volume path)

| Adapter | Rank | Layers | Merged | Steps | Epochs | Mean loss | Wall |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| Formalizer A | 16 | 17..27 | False | 302 | 1 | 0.07949022436822882 | 147.68 s |
| Formalizer B | 8 | 17..27 | False | 335 | 1 | 0.08407564023387994 | 164.4 s |
| Inverse Verifier | 8 | 17..27 | False | 657 | 3 | 0.4523968009984821 | 436.62 s |

- Training data: FOLIO train re-parsed to `atom1/atom2` (`727/1001` rows clean, round-trip agreement `69.3%`); synthetic `2,000 + 2,400` expanded diverse pool; verifier `7,000` balanced pairs; strict `0` story/premise/conclusion/sentence overlap vs validation.
- Real-model idle drift `max_abs_diff=0.0` (`0.000000%`), `prefill_disabled_verified=True`, `merged=False`, `merged_seen=False`, ONB layers `17..27`; all Modal apps stopped. (Eval-side 0/500 idle-FP & 1.000 sensor-recall probes were not run because Step 4 eval was blocked; training idle-drift check passed.)

## Failed / rejected attempts, spend & lessons

- **Actual Modal spend:** train `$0.34705475` (single gated app, `1142.34 s` elapsed) + eval `$0.0` (not launched) = **`$0.34705475`** vs `$1.00` EXP-003 cap (`<= $0.60` train / `<= $0.40` eval); headroom `$0.65294525`; remaining balance after `~$1.43594504`. All apps stopped.
- **Attempt 1 (this run):** fixed Vocab fallback completely (`0/42`), fixed arity/unbound by grammar (`0/0`), but did not pass Formalizer completion-token cap or Verifier quality gates; hard gate intentionally stopped before any validation evaluation.
- **Next fixes indicated (not run — would exceed gate-stop protocol / new budget):** raise Formalizer generation cap (or cap grammar tree branching/depth) and persist per-item `finished` flags/raw texts; strengthen verifier with more capacity/steps or a harder-balanced training mix and inspect score separation at the 5% FA threshold before re-attempting gates.

**Artifacts:** `experiments/folio_loop/exp003_diagnostic.json`, `exp003_schema_benchmark.json`, `artifacts/exp003_{train_result,train_summary,gates,train_checkpoint,train.log,modal_spend}.json`, `exp003_adapters/` (unmerged failed-gate adapters), prepared `data/exp003_*`; EXP-002 raw artifacts left untouched.

---

---

---

---

---

# FOLIO v2.1 — EXP-004 Results (384-Token Formalizer, Linear FOL Verifier, onb.fork.v2 Active Upper-Layer Prefill)

**STATUS: Arm 1 only (pre-registered branch).** Formalizer A at 384 tokens passed `316/339` (93.2% >= 92%) with `0` arity / `0` unbound errors, so saved EXP-003 Formalizer A/B adapters were kept as-is. The new `onb.fork.v2` active upper-layer Inverse Verifier improved internal `dev_val` rejection to **58.3%** at **4.7%** FA (from `47.9%`), but stayed below the pre-registered `72%` branch; **Arm 2 and Arm 3 were NOT launched**. Only Arm 1 validation accuracy is reported.

**Branch:** `exp/folio-loop` **Commit:** `6f60c27`

## Step 0 — Local structural fixes ($0.00)

- **`ast_to_linear_fol()`** (`src/onb_swarm/fol_compiler.py`): deterministic pretty-printer linearizing decoded `atom1`/`atom2` ASTs to compact symbolic FOL, e.g. `∀x (DrinksCoffee(x) → CaffeineDependent(x))` (16 tokens vs ~60 JSON tokens). No `exec()`; legacy `atom` supported. Verifier prompt re-rendered with linear FOL (mean train prompt 134.8 tokens, max 324; dev mean 144.9, max 251).
- **Raw truncation logging + token cap:** Formalizer gate/eval logs per-item raw decoded text, `generated_tokens`, `finished`, parse/sanity errors; `max_new_tokens` raised `192 -> 384`.
- **`onb.fork.v2` active upper-layer prefill:** layers `0..16` (`0..L_fork`) remain frozen with no LoRA attached; layers `17..27` LoRA ON across the full prompt continuation and final YES/NO step for the ACTIVE verifier, with the exact same path during training; idle bypass remains all-adapters-OFF with `0.0` drift. Unit tests cover `ast_to_linear_fol`, 0..16 frozen / 17..27 active prefill parity, and idle `max_abs_diff == 0.0`.

## Step 1 — Formalizer A 384-token cap check (saved EXP-003 adapter, `$0.08161`)

| Internal `dev_val` check | Result | Threshold | Verdict |
| :--- | ---: | :--- | :--- |
| Vocab Extractor fallback (42 stories) | `0/42` (0.0%) | `<= 10%` | PASS |
| Formalizer A `sanity_gate()` pass (339 items, cap 384) | `316/339` (93.2%), `0` arity, `0` unbound, `23` still truncated | `>= 92%`, 0 arity/unbound | PASS |

- **Raw failures persisted:** `{'json_parse_error:JSONDecodeError': 23}`; all 339 per-item raw strings, token counts, and `finished` flags are in `artifacts/exp004_formalizer_cap.json` (23/339 hit the 384-token cap).
- **Branch decision:** pass `>= 92%`, so EXP-003 Formalizer A/B were reused unchanged (no Formalizer retrain).

## Step 2 — Inverse Verifier (`onb.fork.v2` active upper layers 17..27 + linear FOL)

- Re-rendered **7,000** balanced pairs (3,500 YES / 3,500 hard-negative NO) with strict `0` sentence overlap vs validation (asserted in the training script and in `stats.overlap_vs_validation`).
- Trained unmerged `r=16` / `alpha=32.0` q/v LoRA on layers `17..27`: **657 steps**, 3 epochs, mean loss `0.2836`, wall `407.18 s`; `base_layers_0_16_unchanged=True`, `merged=false`, best epoch 2 (`59.5%` rejection @ `4.7%` FA), soup not used.
- **ONB active-path internal `dev_val` gate (338 pos / 338 neg, extracted-vocab pipeline, 9.42 s for 676 prompts):** hard-negative rejection **58.3%** at FA **4.7%**, `tau_flag=0.140336`, mean p_yes pos `0.794` / neg `0.207`.
- **Gate outcome:** rejection `58.3% < 72%` → **Arm 1 only** branch; Arm 3 (4-role loop) and Arm 2 were intentionally not run on GPU. Verifier improvement `47.9% -> 58.3%` (+10.4 pts) is real but insufficient.

## Step 3 — Held-out FOLIO `validation` (203 rows / 73 stories, Arm 1 only)

| Arm | Correct | Accuracy | F1 True | F1 False | F1 Uncertain | Macro F1 | Gen tokens | Wall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm 0 Direct (frozen base, reused) | 92/203 | 45.3% | 0.532 | 0.527 | 0.148 | 0.402 | 232 | 3.9 s |
| Arm 0 CoT (frozen base, reused) | 87/203 | 42.9% | 0.515 | 0.539 | 0.197 | 0.417 | 13531 | 49.3 s |
| Arm 1 single cartridge (Formalizer A cap 384 + Z3) | 72/203 | 35.5% | 0.310 | 0.128 | 0.462 | 0.300 | 80612 | 177.0 s |

3-class confusion matrices (rows = gold `True / False / Uncertain`; columns = pred `T/F/U`):

| Arm | Gold → pred `True / False / Uncertain` | Correct |
| :--- | :--- | ---: |
| Arm 0 Direct | True: 37/34/1; False: 8/49/5; Uncertain: 22/41/6 | 92/203 |
| Arm 0 CoT | True: 34/14/24; False: 4/41/17; Uncertain: 22/35/12 | 87/203 |
| Arm 1 | True: 18/3/51; False: 14/5/43; Uncertain: 12/8/49 | 72/203 |

### Exact paired McNemar

| Comparison | Correct A vs B | Discordant (fixed / regressed) | Net | Exact two-sided p |
| :--- | :---: | :---: | ---: | ---: |
| Arm 1 vs Arm 0 Direct | 72/203 vs 92/203 | 130 (55 / 75) | -20 | 0.095253 |
| Arm 1 vs Arm 0 CoT | 72/203 vs 87/203 | 115 (50 / 65) | -15 | 0.191496 |

- **Formalizer A (validation):** parse+sanity pass **555/580 (95.7%)**, `op`-first `1.0`, `25` truncated at cap 384 ({'json_parse_error:JSONDecodeError': 25}); Vocab fallback **0/73 (0.0%)**.
- **Solver outcomes (Arm 1, 203 rows):** `{'consistent': 104, 'sanity_rejected': 47, 'inconsistent_premises': 51, 'solver_unknown': 1}`.

## Honest compute parity

- Arm 1 Formalizer A spent **80612** generated tokens (phase A cap128 `46359` + phase B rerun `34253` on 124/580 unfinished items; final unique output `64740`), wall **177.0 s**; Vocab Extractor 4136 tokens / 42.3 s.
- Reused EXP-002 Arm 0: Direct `232` tokens / `3.9 s`; CoT `13531` tokens / `49.3 s` (zero GPU re-spend).
- **Arm 3/Verifier eval wall not applicable:** Arm 3 was not launched, so no loop extra tokens or eval-side verifier loops exist. The Internal-dev verifier active-path calibration scored 676 prompts in **9.42 s**; verifier training wall was **407.18 s**.

## Safety, leakage & checkpoint

- Idle drift `max_abs_diff=0.0` (`0.000000%`), `prefill_disabled_verified=True`, `merged=False`, `merged_seen=False`, frozen trunk layers `0..16`, active upper layers `[17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]`, fork contract `onb.fork.v2` `L_fork=16`.
- ONB idle arbitration: **0/500** idle fires; sensor held-out positive recall **1.000**. `onb.trace.v2` loop spans not emitted because Arm 3 was not run per branch.
- Explicit Modal Volume checkpoints on `/out/folio_loop/exp004/...` (never `/tmp`); `all_apps_stopped=true`; zero-leakage `{'exact_premises': 0, 'normalized_premises': 0, 'exact_conclusions': 0, 'normalized_conclusions': 0, 'train_story_ids': 0, 'dev_val_story_ids': 0, 'dev_val_conclusions': 0, 'dev_val_rows_any_sentence': 0, 'train_rows_any_sentence': 0, 'dropped_train_rows_due_val_sentence_overlap': 9, 'train_item_val_overlap': 0, 'dev_item_val_overlap': 0, 'verifier_train_val_overlap': 0, 'verifier_dev_val_overlap': 0, 'synth_a_val_overlap': 0, 'synth_b_val_overlap': 0}`.

## Failed / rejected attempts, spend & lessons

- **Actual Modal spend:** Step 1 `$0.08161025` (cap `$0.06`; honest overage `+$0.02161025`) + Step 2 `$0.14087876` (cap `$0.30`) + Step 3 Arm 1 `$0.07788761` (cap `$0.12`) = **`$0.30037662`** vs `$0.95` EXP-004 cap (remaining `$0.64962338`); available balance `~$1.13556842` untouched; all apps stopped.
- **Step 1 sub-budget overage:** the 384-token Formalizer check took `258.4 s` total (`211.4 s` decode) and cost `$0.08161`, exceeding the `$0.06` sub-cap by `$0.02161` because the single-pass multi-schema decode kept chunks alive for 23 items that ran to the 384-token cap. Gate result was valid (93.2% >= 92%), so no retry was spent.
- **Verifier still below branch:** active upper-layer prefill + linear FOL + r=16 improved rejection `47.9% -> 58.3%` at ~4.7% FA (+10.4 pts) but missed the 72% branch; 2-checkpoint soup was worse (`57.4%`) and epoch 2 best single (`59.5%`). Per pre-registered branch, Arm 2/3 were not run.
- **Arm 1 accuracy still below frozen Direct:** `72/203 (35.5%)` vs `92/203 (45.3%)` (Macro F1 `0.300` vs `0.402`; McNemar `p=0.0953`). Formalizer completion improved to `95.7%` on validation, but the remaining 25 truncated items plus wrong/over-constrained Z3 outcomes keep `Uncertain` predictions high (`143/203`).

**Artifacts:** `experiments/folio_loop/artifacts/exp004_{formalizer_cap,train_result,train_summary,gates,verifier_onb_dev_scores,train_checkpoint,train.log,eval_report,eval_result,mcnemar,arm1,arm1_raw_items,vocab_extraction,arm0_reference,eval_checkpoint,eval.log,modal_spend}.json`, `exp004_adapters/inverse_verifier/`, scripts `exp004_{formalizer_cap_modal,train_verifier_modal,eval_arm1_modal,report_local}.py`; EXP-002/003 raw artifacts preserved.


---

# EXP-005 — Dory2.0-4B BF16 zero-shot latent recurrence (`k=2` vs `k=4`) on FOLIO `validation`

**STATUS: COMPLETED — zero-shot latent-recurrence comparison; CoT arm cap-truncated and not a valid reasoning evaluation.**

**Date:** 2026-12-25
**Branch:** `exp/folio-dory2` **Commit:** `cb1c1cd`
**Model:** `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (`4,116,202,816` parameters; vocab `131,072`; hidden `3,072`; 52 layers = 14 input + 24 recurrent + 14 output; default recurrence loops `4`). Standalone BF16 inference on Modal NVIDIA L4 using FLA Triton kernels with torch GDP CPU fallback; fresh cache per batch and per loop count, with a loop-count mismatch guard rejecting cache reuse across `k`.
**License attribution:** Dory2.0 model weights are licensed **`OpenMDW-1.1`**, distinct from the repository core code's Apache-2.0/MIT. The standalone inference wrapper is adapted from NVIDIA NeMo Automodel (Apache-2.0).
**Benchmark:** held-out `tasksource/folio` `validation`: 203 rows / 73 stories; label balance `True 72 / False 62 / Uncertain 69`. Labels used only for scoring and deterministic CoT subset stratification, never as model input or tuning signal.
**Protocol:** zero LoRA training; greedy decoding (`temperature=0.0`); ChatML with `enable_thinking=False` for Vocab Extractor / Direct / Formalizer and `enable_thinking=True` only for CoT. Formalizer reuses `fol_compiler.py` (`atom1`/`atom2` arity-split + quantifier-scoped XGrammar + Z3 3-way entailment via `solve_fol` with explicit policy SQLite path).

## Verified results — 203 rows / 73 stories

| Arm | Correct | Accuracy | Macro F1 | Generated tokens | Wall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Direct `k=2` | 121/203 | **59.6%** | 0.5893 | 310 | 22.73 s |
| Direct `k=4` | 121/203 | **59.6%** | 0.5920 | 298 | 36.88 s |
| Formalizer + Z3 `k=2` | 69/203 | 34.0% | 0.2220 | 38,741 | 251.05 s (solve 0.59 s) |
| Formalizer + Z3 `k=4` | 74/203 | 36.5% | 0.2655 | 36,476 | 493.13 s batch decode across 2 apps (solve 0.62 s) |
| CoT `k=2` (50-row subset) | 17/50 | 34.0% — **invalid/cap-truncated** | 0.1692 | 4,400 | 19.13 s |
| CoT `k=4` (50-row subset) | 16/50 | 32.0% — **invalid/cap-truncated** | 0.1880 | 4,400 | 30.87 s |

- **Direct vs EXP-004 `Qwen2.5-1.5B` Direct (`92/203`, 45.3%, Macro F1 `0.402`):** Dory2 Direct `k=4` is **+29 rows / +14.3 pts**, discordant `83` (`56` fixed / `27` regressed), exact two-sided `p = 0.001931`; `k=2` is also `+29` rows, discordant `87` (`58` fixed / `29` regressed), `p = 0.002479`.
- **Latent-loop comparison `k=2` vs `k=4`:** Direct accuracy identical (`121` vs `121`, discordant `20` = 10/10, `p = 1.0`); Formalizer `k=4` improves `+5` correct rows over `k=2` (`74` vs `69`, discordant `19`; `k=4` fixed 12 / regressed 7, `p = 0.3593`, not significant); CoT is cap-truncated and cannot be interpreted as a capability difference (`17` vs `16`, `p = 1.0`).
- **Formalizer vs controls:** Dory2 Formalizer `k=4` `74/203` is `+2` rows vs EXP-004 Qwen Arm 1 `72/203` (discordant `50` = 26/24, `p = 0.8877`) and `-47` rows vs Dory2 Direct `k=4` (discordant `89` = 21/68, `p = 5.99e-07`); `k=2` is `-3` rows vs Qwen Arm 1 (discordant `43` = 20/23, `p = 0.7608`).

### Confusion matrices (rows = gold `True / False / Uncertain`; columns = predicted `T/F/U`)

| Arm | Gold → pred `True / False / Uncertain` | Correct |
| :--- | :--- | ---: |
| Direct `k=2` | `True`: 44/4/24; `False`: 6/25/31; `Uncertain`: 11/6/52 | 121/203 |
| Direct `k=4` | `True`: 48/4/20; `False`: 6/27/29; `Uncertain`: 12/11/46 | 121/203 |
| Formalizer `k=2` | `True`: 5/1/66; `False`: 4/2/56; `Uncertain`: 5/2/62 | 69/203 |
| Formalizer `k=4` | `True`: 8/2/62; `False`: 8/4/50; `Uncertain`: 5/2/62 | 74/203 |
| CoT `k=2` (50) | `True`: 0/0/18; `False`: 0/0/15; `Uncertain`: 0/0/17 (all Uncertain) | 17/50 |
| CoT `k=4` (50) | `True`: 1/0/17; `False`: 0/0/15; `Uncertain`: 2/0/15 | 16/50 |

### Vocab Extractor, Formalizer, Z3 & truncation details

- **Vocab Extractor (73 stories):** fallback **`0/73`** at both loop counts; `k=2` `3,571` generated tokens in `90.39 s`; `k=4` `2,598` generated tokens in `49.046 s`; `finished_false=0` both.
- **Formalizer `k=2` (580 items, cap 96, batch 37):** parse+sanity gate pass **`410/580` (70.7%)**; all `170` failures are truncated JSON (`json_parse_error:JSONDecodeError`, `finished=False` at cap). Solver outcomes: `consistent 28`, `inconsistent_premises 13`, `sanity_rejected 162`, `solver_unknown 0`. Among rows where Z3 emitted `True` (14 calls), precision was `5/14` (**35.7%**); for `False` (5 calls), `2/5` (**40.0%**). Generated tokens `38,741`; prompt tokens `126,570`; decode wall `251.05 s`; Z3 solve wall `0.59 s`.
- **Formalizer `k=4` (580 items, cap 96, batch 48):** parse+sanity gate pass **`437/580` (75.3%)**; `143` truncated JSON (`finished=False` at cap). Solver outcomes: `consistent 37`, `inconsistent_premises 22`, `sanity_rejected 144`, `solver_unknown 0`. Z3 `True` precision `8/21` (**38.1%**); `False` precision `4/8` (**50.0%**). Generated tokens `36,476`; prompt tokens `121,534`; batch decode wall `493.13 s` across 13 batches (first app completed 576/580 items and persisted batch progress, resume app completed the last 4 items with `86.67 s` elapsed; two-app total wall `566.7 s`); Z3 solve wall `0.62 s`.
- **CoT (deterministic 50-row label-stratified subset, seed `20261225`: `18 True / 17 Uncertain / 15 False`):** full-203 projection exceeded the approved budget so the subset was used. All `50/50` rows at both `k=2` and `k=4` hit `max_new_tokens=88` (`finished_false=50`) before emitting a genuine final answer; the parser matched prompt-echoed instruction text. These numbers are therefore a truncation/parser artifact, **not** a fair CoT reasoning evaluation. `k=2` used `4,400` generated tokens (`prompt 9,097`) in `19.133 s`; `k=4` used `4,400` generated tokens (`prompt 9,097`) in `30.868 s`. On the same 50-row subset, EXP-004 Qwen CoT scored `24/50`: Dory2 CoT `k=4` net `-8` (`p = 0.2430`), `k=2` net `-7` (`p = 0.3105`); CoT `k=4` vs Direct `k=4` same subset (`34/50`) net `-18` (`p = 0.000912`).

### Exact paired McNemar (`onb_swarm.mcnemar.exact_mcnemar`)

| Comparison (A vs B) | Correct A vs B | Discordant (A-fixed / B-fixed) | Net | Exact two-sided p |
| :--- | :---: | :---: | ---: | ---: |
| Direct `k=2` vs Direct `k=4` | 121 vs 121 | 20 (10 / 10) | 0 | 1.0 |
| Direct `k=2` vs Qwen Direct | 121 vs 92 | 87 (58 / 29) | +29 | 0.002479 |
| Direct `k=4` vs Qwen Direct | 121 vs 92 | 83 (56 / 27) | +29 | **0.001931** |
| Formalizer `k=2` vs Formalizer `k=4` | 69 vs 74 | 19 (7 / 12) | -5 | 0.359283 |
| Formalizer `k=2` vs Qwen Arm 1 | 69 vs 72 | 43 (20 / 23) | -3 | 0.760792 |
| Formalizer `k=4` vs Qwen Arm 1 | 74 vs 72 | 50 (26 / 24) | +2 | 0.887725 |
| Formalizer `k=4` vs Dory2 Direct `k=4` | 74 vs 121 | 89 (21 / 68) | -47 | 5.9867e-07 |
| Formalizer `k=4` vs Dory2 Direct `k=2` | 74 vs 121 | 81 (17 / 64) | -47 | 1.4266e-07 |
| CoT `k=4` vs Qwen CoT (50 subset) | 16 vs 24 | 36 (14 / 22) | -8 | 0.242985 |
| CoT `k=2` vs Qwen CoT (50 subset) | 17 vs 24 | 35 (14 / 21) | -7 | 0.310505 |
| CoT `k=4` vs Direct `k=4` (same 50) | 16 vs 34 | 28 (5 / 23) | -18 | 0.000912 |
| CoT `k=2` vs Direct `k=2` (same 50) | 17 vs 34 | 23 (2 / 21) | -19 | 6.604e-05 |
| CoT `k=2` vs CoT `k=4` (same 50) | 17 vs 16 | 3 (2 / 1) | +1 | 1.0 |

## Honest compute parity

- Zero LoRA training and no verifier roles; all arms are zero-shot inference on the same frozen Dory2 host, differing only in prompt/arm and recurrence loop count (`k=2` vs `k=4`).
- More loops do not uniformly reduce tokens: Direct `310 -> 298` (`-3.9%`) with unchanged accuracy `121/203` but wall `22.73 -> 36.88 s`; Vocab `3,571 -> 2,598` (`-27.3%`) with wall `90.39 -> 49.05 s`; Formalizer `38,741 -> 36,476` (`-5.8%`) with parse+sanity `410 -> 437` items (`+27`), accuracy `69 -> 74` rows (`+5`), and batch decode wall `251.05 -> 493.13 s` (slower per token at `k=4`); CoT uses the same 4,400-token cap but wall `19.13 -> 30.87 s` (`+61%`).
- Full-203 CoT was not run; only the deterministic 50-row subset was run and every CoT row is cap-truncated, so no cost-matched CoT capability claim is made.

## Failed / rejected attempts, recovery & actual Modal spend

- **Original single eval app** (`ap-BVfzQoDdXwwWNZKVagn4iK`, stopped) completed Vocab `k=2/k=4`, Direct `k=2/k=4`, and Formalizer `k=2`, then hit its internal `840 s` deadline during Formalizer `k=4` (`TimeoutError: dory2 constrained decode deadline`); completed artifacts and checkpoints were preserved.
- **CoT early-stop bug:** the first recovery run's early-stop regex fired on the prompt-echoed phrase `"Final answer: True"`, stopping generation immediately. Those invalid artifacts are preserved as `exp005_dory2_cot_earlystop_bad_k{2,4}.json` and `exp005_dory2_cot_earlystop_bad_summary.json`. The regex was fixed to require a start-of-line marker, and CoT was rerun with `early_stop_final_answer=False`; all 50 rows still hit the 88-token cap before finishing.
- **Formalizer `k=4` recovery:** an intermediate recovery app (`ap-gMROE005j7dqiP0HsnpJxK`, stopped) still hit its reserved decode deadline with no `k=4` rows. A batch-level run (`ap-pvy7UNr0tfWiXFGPGDYjXN`, stopped) completed 576/580 items and persisted per-item progress on the explicit Volume; the resume app (`ap-XrIUZACfwiV1V3MhoI77z0`, stopped) finished the final 4 items. All checkpoints/artifacts live under explicit `/out/folio_loop/exp005/...` paths (never `/tmp`).
- **Actual Modal spend (2026-12-25 per-app billing report):** probe `$0.01602653` + smoke `$0.06286266` + main eval `$0.24886421` + CoT recovery `$0.03611992` + finish recovery `$0.12687804` + Formalizer `k=4` 576/580 `$0.14274502` + Formalizer `k=4` resume `$0.02006349` = **`$0.65355987`**.
- **Budget note:** original cap `$0.35`; the user approved recovery extensions (~`+$0.15` to ~`$0.50`, then ~`+$0.11` to finish Formalizer `k=4`, ~`$0.60–$0.61` target). Actual spend is `$0.30355987` over the original cap and `$0.04355987` over the rounded `$0.61` extension target. Prior available balance `$1.13556842`; remaining balance after EXP-005 **`$0.48200855`**. All Modal apps stopped.
- **Local tests:** `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest -q tests/` → **22 passed**.
- **Artifacts:** `experiments/folio_loop/exp005_dory2_{eval,scored,spend,cot_summary,formalizer_k4_summary,smoke_modal}.json`, `exp005_dory2_{vocab,direct,cot}_k{2,4}.json`, `exp005_dory2_formalizer_{items_k{2,4}.jsonl,rows_k{2,4}}.json`, preserved invalid `exp005_dory2_cot_earlystop_bad_{k2,k4}.json` / `..._bad_summary.json`, checkpoints `exp005_{eval,cot,finish,formalizer_k4}_checkpoint.json`, modules `dory2_{model,eval,folio}.py`, scripts `scripts/exp005_dory2_*_modal.py` and `scripts/exp005_report_local.py`; raw Modal logs at `/out/folio_loop/exp005/eval/`.

---

# EXP-006 — CPU `WordNet` bridge ablation + Dory2.0 `coda` LoRA / `GDP` fork hook (`$0.00`)

**Date:** 2026-12-25
**Branch:** `exp/dory2-cpu-prep` **Commit:** `ad4d2bc`
**Spend:** **`$0.00`** (CPU-only; no Modal jobs/GPU; prior EXP-001..005 raw artifacts untouched; no weight download). Dory2.0 weights are **`OpenMDW-1.1`**, distinct from repo core Apache-2.0/MIT; reference layout/cache notes from NVIDIA NeMo Automodel `dory2` (Apache-2.0).

## Verified CPU ablation on saved EXP-005 Dory2.0-4B (`k=4`)

| Variant | Correct | Accuracy | Macro F1 | F1 `T/F/U` | Z3 precision `True / False` | Notes |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| **A** Saved ASTs + WordNet bridges + filter → Z3 | 74/203 | **36.5%** | 0.2655 | 0.1720 / 0.1143 / 0.5103 | `8/21` (38.1%) / `4/8` (50.0%) | `7` candidates, `4` added, `3` rejected, `0` capped; identical to saved Formalizer `k=4` |
| **B** Hybrid (saved Z3 `True`/`False`, else Direct `k=4`) | 112/203 | **55.2%** | 0.5446 | 0.6216 / 0.4762 / 0.5359 | `8/21` (38.1%) / `4/8` (50.0%) | `29` Z3 calls, `174` Direct fallbacks |
| **C** Hybrid + WordNet (Z3+WordNet `True`/`False`, else Direct) | 112/203 | **55.2%** | 0.5446 | 0.6216 / 0.4762 / 0.5359 | `8/21` (38.1%) / `4/8` (50.0%) | identical to B; WordNet neutral |
| Reference: Dory2 Direct `k=4` | 121/203 | **59.6%** | 0.5920 | 0.6957 / 0.5192 / 0.5610 | — | EXP-005 baseline |
| Reference: saved Formalizer+Z3 `k=4` | 74/203 | 36.5% | 0.2655 | 0.1720 / 0.1143 / 0.5103 | `8/21` / `4/8` | outcomes `consistent 37`, `inconsistent_premises 22`, `sanity_rejected 144` |

- **Bridges:** `WordNetKnowledgeTool` (`onb.tool.v1`, `nltk.wordnet`, optional SQLite cache, warm avg `0.1418 ms/story`, max `2.1992 ms`, `< 5 ms`) found candidates in `6` stories; `BridgeConsistencyFilter` (`SQLiteGovernor`, `rollback_on_regress=True`, `<= 8/story`) accepted `4` (1 antonym disjointness, 3 IsA), rejected `3` for story `472` whose base premises were already `inconsistent_premises`. Only `1` row received a bridge (story `256`: duplicate of existing `All cats are mammals`), so Variant A has zero label changes (`A vs saved Formalizer p = 1.0`). Rollback itself is covered by a deterministic unit test with a forced `Cat→Mammal` contradiction (`rollback_events >= 1`, accepted `0`).
- **Exact paired McNemar (`onb_swarm.mcnemar.exact_mcnemar`):**

| Comparison (A vs B) | Correct A vs B | Discordant (A-fixed / B-fixed) | Net | Exact two-sided p |
| :--- | :---: | :---: | ---: | ---: |
| A `Z3+WordNet` vs Dory2 Direct `k=4` | 74 vs 121 | 89 (21 / 68) | −47 | `5.9867e-07` |
| B Hybrid vs Dory2 Direct `k=4` | 112 vs 121 | 9 (0 / 9) | −9 | **`0.00390625`** |
| C Hybrid+WordNet vs Dory2 Direct `k=4` | 112 vs 121 | 9 (0 / 9) | −9 | **`0.00390625`** |
| B Hybrid vs saved Formalizer `k=4` | 112 vs 74 | 80 (59 / 21) | +38 | `2.5291e-05` |
| C Hybrid+WordNet vs saved Formalizer `k=4` | 112 vs 74 | 80 (59 / 21) | +38 | `2.5291e-05` |
| C Hybrid+WordNet vs B Hybrid | 112 vs 112 | 0 (0 / 0) | 0 | `1.0` |

- **Takeaway:** WordNet bridges are safe but metric-neutral on the existing `k=4` ASTs; hybrid fallback is significantly worse than Direct (`−9` rows, `p = 0.0039`) because only `29` low-precision Z3 `True`/`False` calls override Direct answers. Full timing: `3.335 s` wall, `322.045 ms` Z3 solve total.

## Dory2.0 `coda` LoRA / `GDP` hook + data prep status

- **Inspection (`exp006_dory2_inspection.json`):** local metadata only, no `*.safetensors`; `52 = 14 prelude + 24 core + 14 coda`; `model.layers[0:14]`, `[14:38]`, `[38:52]`; coda attention slot `42`, coda GDP slots `[39,41,44,46,48,50]`; cache has GDP `conv_states`/`recurrent_states` + Attention `attn_k`/`attn_v` + `tokens`/`num_loops`; reference `last_loop` mode keeps one recurrent-attention KV cache written only by last loop (`DoryPastReader`). Lightweight reference modeling files `7` / `123,433` bytes (Apache-2.0).
- **`Dory2ForkAdapter` (`src/onb_swarm/dory2_fork.py`):** coda-only PEFT LoRA (exact layer/projection regex, `0` LoRA modules / `0` trainable params in prelude/core, frozen base, unmerged); `k ∈ {1..4}` switch for `IDLE`/`ACTIVE`; separated/cloned `(mode,k)` caches (no shared tensor storage) with stale-loop-cache rejection; `IDLE` bypass `max_logits_abs_diff = 0.0` exact; active LoRA changes logits; `k=1→4→2` distinct finite logits; `enable_thinking=False` renders `<think></think>`; `atom1`/`atom2` XGrammar (`sort_keys=False`, `op` first) emits schema-valid JSON on a tiny random-init CPU Dory2 (`torch` GDP kernel).
- **Data prep (`data/exp006_dory2_prepare_stats.json`):** `enable_thinking=False`, EOS `11`, local tokenizer only: Formalizer train `1,619` / dev `339`; Verifier train `7,000` (3,500 YES / 3,500 NO) / dev `676` (338 / 338). Leak checks all `0`: sentence overlap, story-id overlap, prompt overlap, `enable_thinking=False` violations.
- **Tests:** `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest -q tests/` → **29 passed**; `reproduce_metrics.py` → **PASS**.
- **Artifacts:** `experiments/folio_loop/exp006_cpu_ablation.json`, `exp006_dory2_inspection.json`, `data/exp006_dory2_{formalizer,verifier}_{train,dev}.jsonl`, `data/exp006_dory2_prepare_stats.json`, scripts `scripts/exp006_{cpu_ablation,inspect_dory2,prepare_dory2_data}.py`, tests `tests/test_dory2_fork_and_knowledge.py`.

---

# EXP-007 — Dory2.0-4B coda-LoRA Verifier gate recovery + explicit failed-gate FOLIO eval (`$0.00` Modal)

**Benchmark:** held-out `tasksource/folio` `validation` (203 rows / 73 stories; label balance `True 72 / False 62 / Uncertain 69`). **Host:** frozen `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` with unmerged coda-only LoRAs (`formalizer_a r=16/alpha=32, step=405`; `formalizer_b r=8/alpha=16, step=405`; selected `inverse_verifier r=16/alpha=32, step=1778` = r16 Epoch 2). **Code commit:** `f6b92cb` on `exp/dory2-cpu-prep`. **Spend:** `$0.00` Modal (free Kaggle T4 x2 / Colab T4 only).

**License attribution:** Dory2.0 weights are **`OpenMDW-1.1`** (standalone wrapper retains NVIDIA NeMo Automodel Apache-2.0 attribution); `tasksource/folio` is **`CC-BY-SA-4.0`**. Derived FOLIO rows/artifacts here (predictions, arm results, verifier dev scores/audits) are not relicensed under Apache-2.0; no raw/reformatted FOLIO rows were added under Apache-2.0.

## Verifier gate recovery — all candidates failed strict gate

Hard gate: `hard-negative rejection >= 75%` at `FAR <= 5%`, `tau_flag` calibrated only on internal `dev_val` (338 positive / 338 hard-negative pairs). No threshold or tau was tuned on validation.

| Candidate | Rank/alpha | Rejection @FAR<=5% | FAR | ROC-AUC | tau | Gate |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| r8 continuation Epoch 1/2/3 | `8/16` | 67.751% / **74.260%** / 72.781% | 4.734% | 0.942168 / 0.948185 / 0.948903 | 0.060087 / 0.031144 / 0.013637 | fail |
| r16 ablation Epoch 1/2/3 | `16/32` | 68.935% / **72.189%** / 71.302% | 4.734% / 4.734% / 4.438% | 0.941463 / **0.950273** / 0.948304 | 0.050331 / 0.024054 / 0.008711 | fail |
| Mutation-weighted r8 Epoch 1/2/3 | `8/16` | 66.864% / 73.373% / 72.781% | 4.734% | 0.941787 / 0.948277 / 0.948719 | 0.041153 / 0.030215 / 0.009634 | fail |
| Exact LoRA-delta soups (10 candidates incl. sanity) | `16..96` | best 74.260% (sanity r8_e2); best AUC 0.950343 (sanity r16_e2 re-score) | 4.438–4.734% | — | — | fail |

- Mutation-weighted loss used `swapped_args=2.5`, connective/polarity flips `1.75`, quantifier/dropped-not `1.5`, predicate/constant swaps `1.15`, positives/default `1.0`; `weight_sum=7828.6` (55.3% negative share), `0` AMP skips, but did not improve best rejection/AUC.
- Selected **best-AUC checkpoint**: r16 Epoch 2 (`AUC 0.950273`, rejection `72.189%`, FAR `4.734%`, `tau=0.024054`, 16 false alarms / 338, 94 missed hard negatives / 338). Best rejection remained r8 Epoch 2 (`74.260%`, AUC `0.948185`). All 19 logged candidate rows are in `experiments/folio_loop/exp007_dory2/verifier_ablation/exp007_dory2_verifier_leaderboard.json`; `any_candidate_passed_strict_gate=false`.
- Full all-role gates record `gates_passed=false` and failure `verifier_rejection 0.7219 < 0.75 or FAR 0.0473 > 0.05`; Formalizer gates stayed `99.7%/99.1%`, `0` arity/unbound; dev Z3 precision `True 16/25 (64.0%), False 8/12 (66.7%)`, hybrid Direct fallback gate off.

## Full FOLIO validation eval (best-AUC checkpoint, explicit `--eval-allow-failed-gates`)

Eval artifacts record `gates_passed=false`, `gate_override_used=true`, and the exact gate failure list; `tau_flag=0.024053552894426178` from internal `dev_val` only. Run on Kaggle T4 x2 with two parallel story shards + sequential Arm 2 finalize; `total_wall_sec=8225.47`.

| Arm | Correct | Accuracy | Macro F1 | F1 `True/False/Uncertain` | Z3 `True / False` precision |
| :--- | ---: | ---: | ---: | :--- | :--- |
| EXP-005 Direct `k=4` baseline (reused) | 121/203 | **59.61%** | 0.591953 | 0.6957 / 0.5192 / 0.5610 | — |
| Arm 1 — Formalizer A + XGrammar + Z3 | 83/203 | 40.89% | 0.397494 | 0.4603 / 0.3111 / 0.4211 | `29/54 (53.7%)` / `14/28 (50.0%)` |
| Arm 2 — matched extra-token best-of-N (`T=0.4`) | 82/203 | 40.39% | 0.398527 | 0.4823 / 0.3368 / 0.3765 | — |
| Arm 3 — 4-role loop with rollback | 84/203 | 41.38% | 0.410784 | 0.4930 / 0.3636 / 0.3758 | `35/70 (50.0%)` / `18/37 (48.6%)` |
| Arm 4 — Arm 3 + bridge proposer (fallback gate off) | 83/203 | 40.89% | 0.407669 | 0.4828 / 0.3800 / 0.3602 | `35/73 (47.9%)` / `19/38 (50.0%)` |

- **Arm details:** Arm 1 outcomes `consistent 113 / inconsistent_premises 65 / sanity_rejected 25`; Arm 3 extra decode `80,445` tokens (`rewriter 13,627` + `formalizer_b 66,818`), `205` loop rounds, statuses `consistent 139 / inconsistent_premises 42 / sanity_rejected 22`; Arm 2 generated `80,431 / cap 80,445` (`14` unused), wall `4,368.49 s`; Arm 4 bridges `43` stories proposed, `8` accepted, `3` rejected, sources `arm3_loop_z3 107 / arm4_uncertain_no_fallback_gate 92 / bridge_proposer_z3 4`.
- **Exact paired McNemar:** Arm 1/2/3/4 vs Direct: net `−38 / −39 / −37 / −38`, discordant `96/101/97/98`, exact two-sided p `1.3222e-4 / 1.3082e-4 / 2.1891e-4 / 1.5616e-4`; Arm 3 vs Arm 1: net `+1`, 23 (12/11), p `1.0`; Arm 2 vs Arm 1: net `−1`, 15 (7/8), p `1.0`; Arm 4 vs Arm 3: net `−1`, 3 (1/2), p `1.0`; Arm 4 vs Arm 1: net `0`, 26 (13/13), p `1.0`.
- **Lessons:** frozen Direct `k=4` remains significantly stronger than all coda-LoRA formalization/verification arms; the Verifier gate failure (72–74% rejection vs 75% requirement) traces to under-rejection of structural AST mutations and Formalizer AST/Z3 quality, not threshold calibration. Bridge proposals and 4-role loop provide no material gain here.

## Safety, leakage, recovery, tests & artifacts

- **Safety:** idle drift exact `0.0` (`max_logits_abs_diff=0.0`, `exact_zero=true`), idle FPR `0/500`, `trace_v2_valid=true`; Arm 3 trace `2,540` spans, Arm 4 trace `11` spans, independently validated; `merged=false`.
- **Zero-leakage checks:** prepared-data checks remain `0` (`sentence/story_id/prompt_overlap_validation=0`, `enable_thinking_false_violations=0`); validation labels used only for scoring, never model input/tuning.
- **Recovery:** first Colab eval preempted at Arm 3 `115/203` with `/content` lost; Kaggle T4 x2 queue + two pre-eval kernel bugs (dataset mount path layout, read-only work copy) were fixed before the completed run. Free compute only; `$0.00` Modal.
- **Tests:** `pytest -q tests/` → **44 passed** (including committed-artifact schema/McNemar/safety/failed-gate/leaderboard test); `reproduce_metrics.py` → **PASS**.
- **Artifacts:** `experiments/folio_loop/exp007_dory2/{README.md,adapters,artifacts,verifier_ablation}` (selected adapters `~73 MB`, final eval artifacts/traces, all verifier-ablation gates/audits/leaderboard + soup candidates); bundle manifest in `artifacts/exp007_dory2_bundle_manifest.json`; remote bundle/checkpoints remain in Kaggle output.
