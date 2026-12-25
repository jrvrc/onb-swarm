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
