# Experiments

Lab log for `onb-swarm`: stigmergic multi-role verification loops over
`onb.blackboard.v1` on frozen ONB hosts. Every entry records the branch, exact
artifacts, paired significance tests, honest compute parity, safety invariants,
and actual Modal spend (including failed or rejected attempts).

## Summary Table

| ID | Benchmark | Arm / Model | Primary Metric | Control Delta / McNemar p | Wall Time | Actual Modal $ | Status | Commit |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| EXP-001 | ZebraLogicBench `grid_mode` (1,000 puzzles) | 4-role swarm / `Qwen2.5-1.5B-Instruct` (frozen host, unmerged LoRAs) | **91.7%** (917/1,000) vs single 88.6% / best-of-N 89.8% | +3.1 pts vs Arm 2 (`p = 0.001878`); +3.1 pts vs Arm 1 (`p = 7.84e-07`) | 525.1 s (Arm 3) vs 240.6 s (Arm 2) | $1.45121 | verified | `f5122d8` |
| EXP-002 | FOLIO `validation` (203 rows, 73 stories, held-out) | 4-role verification loop / `Qwen2.5-1.5B-Instruct` (frozen host, unmerged LoRAs) | **36.9%** (75/203) vs Direct 45.3% / Arm 1 35.5% / Arm 2 35.5% | +1.5 pts vs Arm 1 (`p = 0.5078`), +1.5 pts vs Arm 2 (`p = 0.5488`), −8.4 pts vs Direct (`p = 0.1898`) | 495.2 s (Arm 3) vs 374.4 s (Arm 2) | $0.67700 (train $0.15419 + eval $0.52281) | verified — negative | `__RUN_COMMIT__` |

---

## EXP-001 — ZebraLogic 4-role stigmergic swarm (`experiments/zebralogic_swarm/`)

**Date:** 2026-12-24
**Branch/commit:** `main` @ `f5122d8` (source swarm run from `open-neural-bus` `exp/logic-swarm` `2ff04d0`)
**Host:** one frozen `Qwen/Qwen2.5-1.5B-Instruct`, unmerged Layer-L LoRAs (`layers 17..27`, `q_proj`/`v_proj`), `merged=false`, `prefill_disabled_verified=true`.

### Verified results (1,000 `ZebraLogicBench grid_mode` puzzles)

| Arm | Correct | Accuracy | Small | Medium | Large | X-Large | Pair | Value | Per-clue final | Extra decode tokens | GPU wall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm 1 single cartridge `v7.1` (saved, zero GPU re-spend) | 886 | 88.6% | 311/320 | 265/280 | 172/200 | **138/200 (69.0%)** | 30/41 | 856/959 | 10,209/10,388 | 221,408 saved | 2006.4 s saved |
| Arm 2 matched-compute best-of-N Parser A clones (`T=0.4`) | 898 | 89.8% | 313/320 | 268/280 | 177/200 | **140/200 (70.0%)** | 30/41 | 868/959 | 10,222/10,388 | 36,211 / cap 36,214 | 240.6 s |
| Arm 3 4-role pheromone swarm | **917** | **91.7%** | 312/320 | 270/280 | 181/200 | **154/200 (77.0%)** | 31/41 | 886/959 | **10,230/10,388 (98.48%)** | **36,214** (rewriter 17,019 + Parser B 19,195) | **525.1 s** |

- Failure taxonomy (`wrong_solution`): `10 → 9 → 3`; `under_constrained`: `54 → 44 → 34`; `unsat`: `50 → 49 → 46`. Arm 3 solved 5/10 Arm-1 `wrong_solution` cases.
- Non-unique rescues: 28/31 newly solved non-unique puzzles came from `Canonical Rewriter + Parser B` (3 from original-text Parser B; 78 non-unique puzzles remain unsolved).
- Unique-sat protection: 789 untouched skips (788 correct), 67 rollback-preserved, 33 accepted alternatives; **3,695 `onb.trace.v2` spans** all carrying `role`, `round`, `pheromone_delta`, `rollback`.

### Exact McNemar significance (discordant fixed / regressed)

| Comparison (Arm A vs Arm B) | Correct A vs B | Discordant (fixed / regressed) | Net | Exact two-sided p | Continuity χ² (df=1) | p (χ²) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| Arm 3 vs Arm 1 — overall (1,000) | 917 vs 886 | 41 (36 / 5) | +31 | **7.84157e-07** | 21.951 | 2.79669e-06 |
| Arm 3 vs Arm 1 — X-Large (200) | 154 vs 138 | 18 (17 / 1) | +16 | **0.000144958** | 12.500 | 0.000406952 |
| Arm 3 vs Arm 2 — overall (1,000) | 917 vs 898 | 35 (27 / 8) | +19 | **0.00187823** | 9.257 | 0.00234579 |
| Arm 3 vs Arm 2 — X-Large (200) | 154 vs 140 | 14 (14 / 0) | +14 | **0.00012207** | 12.071 | 0.000512005 |
| Arm 2 vs Arm 1 — overall (1,000) | 898 vs 886 | 14 (13 / 1) | +12 | **0.00183105** | 8.643 | 0.00328346 |
| Arm 2 vs Arm 1 — X-Large (200) | 140 vs 138 | 4 (3 / 1) | +2 | 0.625 | 0.250 | 0.617075 |

### Honest compute parity

- **Generated tokens matched:** Arm 2 `36,211` vs Arm 3 `36,214` (delta `-3`, `99.9917%` of cap).
- **Total compute NOT matched:** Arm 3 ran the Inverse Verifier scoring pass over all `10,388` clues (`11,338` total forward calls) and took `525.1 s` vs Arm 2 `240.6 s` (**2.18× wall**). This is a quality-per-generated-token comparison, not equal-FLOP.

### Key lessons (including rejected / failed attempts)

1. **Frozen-prefill vs full-sequence verifier mismatch:** full-sequence training looked excellent at `95.4%` hard-negative rejection (`4.8%` FA), but on the required ONB deployment path (frozen-host prefill with LoRA OFF, last-token/decode refresh with LoRA ON) it collapsed to `77.2%` rejection (`4.4%` FA) and `24.4%` FA at its manifest threshold (`4,687/10,388` flags). Retraining on the exact ONB frozen-prefill + last-token path and correcting the binary pair order `[NO, YES]` recovered to `92.0%` rejection at `5.0%` FA (`raw_acc=0.928`, `tau_flag=0.679179`), saved as a single unmerged `r=8` layers `17..27` weight soup `0.625*B + 0.375*C`.
2. **XGrammar property order:** `onb.schema.v2` compilation must preserve schema property order (`sort_keys=False`), so `op`-first (`op,a,b,k`) targets are not reordered alphabetically (`a,b,k,op`).
3. **Post-certification `unique_sat`-only guard:** the certified `917/1,000` run had one initial regression (`lgp-test-2x5-9`: accepted alternative changed `unique_sat → unsat` despite mean verifier log-odds rising `3.15 → 4.075`). `strict_entailment_validator` now requires `candidate.status == "unique_sat"` before replacing a committed `unique_sat` solution. Added after certification with zero GPU re-spend; certified artifacts were not modified.
4. **Failed OOM eval attempt:** initial verifier scoring pass OOMed on full-vocab logits; fixed with `logits_to_keep=1` (failed attempt billed `$0.39999`).

### Safety, leakage & spend

- Idle drift `max_loss_diff=0.0` (`0.000000%`), LoRA OFF on prefill/idle, `prefill_disabled_verified=true`, `merged=false`, idle FPR `0/500`, sensor held-out recall `1.000`; all Modal apps stopped.
- Zero-leakage: training/calibration only on disjoint synthetic pools; split clue/entity/prompt overlap vs 1,000 test puzzles `0/0/0` (verifier and Parser B synthetic pools also `0/0/0`; only 4 shared month value tokens `feb, jan, mar, may` honestly noted).
- Actual Modal spend: **`$1.45121`** vs `$1.65` cap (eval `$0.63992` = failed OOM `$0.39999` + successful `$0.23993`; training/adapters `$0.74507` vs `$0.65` allocation, +`$0.09507` honest overage; diagnostics/soup `$0.06622`). Available balance `~$2.46` untouched by repo launch itself.

**Artifacts:** `experiments/zebralogic_swarm/artifacts/swarm_zebralogic1000_modal.{json,cases.jsonl,md}`, `swarm_zebralogic1000_mcnemar.json`, `swarm_adapters_training_summary.json`; adapters under `experiments/zebralogic_swarm/adapters/` (`3.4 MB` total).

---

## EXP-002 — FOLIO 4-role verification loop (`experiments/folio_loop/`) — NEGATIVE / REJECTED

**Date:** 2026-12-24
**Branch:** `exp/folio-loop` **Commit:** `__RUN_COMMIT__`
**Question:** does the same 4-role loop architecture (single cartridge `88.6%` → matched best-of-N `89.8%` → 4-role swarm `91.7%` on templated ZebraLogic) generalize to human-written, non-templated First-Order Logic (`tasksource/folio`, held-out `validation` split, 203 rows / 73 stories) on one frozen `Qwen/Qwen2.5-1.5B-Instruct` host?
**Verdict:** **No — negative result.** On this frozen 1.5B host with tiny Layer-L LoRAs and a frozen-base Vocab Extractor, the 4-role loop reached **75/203 (36.9%)**, failing to beat the frozen Direct baseline (**92/203, 45.3%**) and showing no statistically reliable gain over single-cartridge Arm 1 (**72/203, 35.5%**, `+3` rows, exact McNemar `p = 0.5078`) or matched-token Arm 2 (**72/203, 35.5%**, `p = 0.5488`). Safety, split hygiene, `0.000000%` idle drift, and matched-token parity all held.

### Verified results — held-out FOLIO validation (203 rows / 73 stories)

Label balance: `True 72 / False 62 / Uncertain 69`.

| Arm | Correct | Accuracy | F1 True | F1 False | F1 Uncertain | Macro F1 | Generated tokens | Wall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm 0 Direct (frozen base) | 92/203 | **45.3%** | 0.532 | 0.527 | 0.148 | 0.402 | 232 | 3.9 s |
| Arm 0 CoT (frozen base) | 87/203 | 42.9% | 0.515 | 0.539 | 0.197 | 0.417 | 13,531 | 49.3 s |
| Arm 1 single cartridge (Formalizer A + Z3, 0 rounds) | 72/203 | 35.5% | 0.053 | 0.062 | 0.509 | 0.208 | 27,856 | 270.9 s |
| Arm 2 matched best-of-N Formalizer A clones (`T=0.4`) | 72/203 | 35.5% | 0.077 | 0.062 | 0.508 | 0.216 | 82,421 / cap 82,427 | 374.4 s |
| Arm 3 4-role verification loop | **75/203** | **36.9%** | 0.146 | 0.062 | 0.515 | 0.241 | **82,427** (rewriter 17,782 + Formalizer B 64,645) | **495.2 s** |

### Exact paired McNemar (recomputed from `artifacts/cases.jsonl`)

| Comparison (Arm A vs Arm B) | Correct A vs B | Discordant (fixed / regressed) | Net | Exact two-sided p |
| :--- | :---: | :---: | ---: | ---: |
| Arm 3 vs Arm 0 Direct | 75 vs 92 | 149 (66 / 83) | −17 | 0.189759 |
| Arm 3 vs Arm 0 CoT | 75 vs 87 | 126 (57 / 69) | −12 | 0.327123 |
| Arm 3 vs Arm 1 | 75 vs 72 | 9 (6 / 3) | +3 | **0.507812** |
| Arm 3 vs Arm 2 | 75 vs 72 | 11 (7 / 4) | +3 | **0.548828** |
| Arm 2 vs Arm 1 | 72 vs 72 | 2 (1 / 1) | 0 | 1.0 |

### Solver outcome breakdown (`consistent / inconsistent_premises / solver_unknown / sanity_rejected`)

| Outcome | Arm 1 final | Arm 3 final | Arm 2 candidate draws |
| :--- | ---: | ---: | ---: |
| `consistent` | 16 | 36 | 8 |
| `inconsistent_premises` | 1 | 0 | 12 |
| `solver_unknown` | 0 | 0 | 0 |
| `sanity_rejected` | 186 | 167 | 879 |

- `solver_unknown` was **0** throughout; `sanity_rejected` dominated because Formalizer A had only **269/580 (46.4%)** items pass variable-binding + exact-arity + vocabulary `sanity_gate` (`op`-first rate **1.000**). Dominant gate failures: `unbound_variable` and `arity_mismatch`.
- Consistency-preserving rollback worked as designed: Arm 1 had 1 `inconsistent_premises` row, Arm 3 final had **0** `inconsistent_premises`; 69 rollback rounds preserved prior consistent facts.
- Vocab Extractor (frozen base, 73 stories, 7,931 generated tokens, 61.5 s) hit its 128-token cap on **43/73 stories** due repeated predicate lists and fell back to `Property/RelatedTo`, collapsing semantics for 59% of stories.

### Honest compute parity (Arm 2 vs Arm 3)

- **Extra generated tokens matched:** Arm 2 **82,421** vs Arm 3 **82,427** (delta **−6**, `99.9927%` of cap; Arm 3 = rewriter 17,782 + Formalizer B 64,645).
- **Verifier forward-pass wall:** Arm 3 scored **520** prompts on the ONB frozen-prefill + last-token LoRA path in **10.2 s** (initial scoring 5.2 s + loop rescoring 5.0 s). Arm 2 uses no verifier.
- **Total wall not matched:** Arm 3 main pipeline **495.2 s** (initial verifier scoring 5.2 s + loop 490.0 s, of which rewriter 40.1 s and Formalizer B 434.6 s) vs Arm 2 **374.4 s** (**1.32×**). The role-attribution counterfactual ("Formalizer B alone") was an additional diagnostic **46,745 tokens / 330.0 s**, reported separately, not part of Arm 3's output.
- Arm 0 Direct `232` tokens / `3.9 s`; CoT `13,531` tokens / `49.3 s`; Arm 1 Formalizer A `27,856` tokens / `270.9 s`.

### Role attribution (including failures)

- Arm 1 wrong → Arm 3 correct **rescues: 6** (`example_id` 240, 388, 806, 808, 935, 1315); Arm 1 correct → Arm 3 wrong **regressions: 3** (242, 1272, 1273); net **+3** rows (`p = 0.508`, not significant).
- Loop activity: accepted rounds **83**, rollback rounds **69**, skipped-untouched rows **13**, **83/83** accepted rounds involved a rewritten-text change.
- Counterfactual Formalizer B alone (no Rewriter) on the same verifier-selected suspects: **2** rescues (388, 808), 5 prediction changes across 190 rows → **Rewriter-required rescues ≈ 4** (6 Arm-3 rescues minus 2 B-alone rescues).
- The loop rescued 6 rows and regressed 3; its gains are small and do not overcome the frozen-base Direct baseline on human-written FOL.

### Training, frozen-prefill gate & adapters (`experiments/folio_loop/adapters/`)

| Adapter | Rank | Layers | Merged | Steps | Mean train loss | Wall |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: |
| Formalizer A (`LoRA`, `q_proj/v_proj`) | 16 | 17..27 | false | 260 | 0.0843 | 116.3 s |
| Formalizer B (diverse synthetic + rewritten variants) | 8 | 17..27 | false | 285 | 0.0866 | 126.1 s |
| Inverse Verifier (ONB frozen-prefill training) | 8 | 17..27 | false | 250 | 0.5091 | 178.9 s |

- **Inverse Verifier was trained `LoRA OFF` on prompt prefill and `LoRA ON` only for the last-token YES/NO prediction**, matching ONB inference. On internal `dev_val` (338 pos / 338 neg), real ONB-path calibration (`max_false_alarm=0.05`) gave **46.4% hard-negative rejection at 4.7% false-alarm rate**, `tau_flag=0.164516` (calibration wall 14.1 s). This gate was weak — an explicit failed quality gate that helps explain the limited loop gains; it was never tuned on validation.
- **Zero-leakage split:** `train` (1,001 rows / 340 stories) grouped by `story_id` → 600 rows / 215 stories train split + 118 rows / 42 stories internal `dev_val`; after parser filtering, 9 parsed train rows were additionally dropped for sharing a generic sentence with validation. Asserted **0** `story_id`, **0** premise (exact/normalized), **0** conclusion, **0** sentence-line overlap; synthetic pools and verifier train/dev pairs also **0** sentence overlap. `τ_flag` selected only on internal `dev_val`.
- **Train-label parser (train only):** **727/1001** rows parsed cleanly (274 skipped: `depth_exceeded` 138, `free_variable` 118, `syntax_error` 103, `trailing_tokens` 67, `arity_conflict` 14, `too_many_binders` 8, `shadowed_binder` 5; row errors include first code). Round-trip Z3 label agreement on consistent parsed rows: **502/724 (69.3%)**; Z3 statuses `consistent 724`, `inconsistent_premises 3`. Consistent with published FOLIO annotation noise (~8.4% NLI label errors, ~39% gold-FOL errors).

### Safety, leakage & spend

- Real-model idle drift `max_abs_diff=0.0` (`0.000000%`), LoRA OFF on prefill/idle, `prefill_disabled_verified=true`, `merged=false`, `merged_seen=false`, ONB layer indices `17..27`, fork contract `onb.fork.v2`.
- ONB idle arbitration contract: **0/500** idle fires across 500 neutral probes; positive recall **1.000** across 100 active probes.
- `onb.trace.v2`: **valid**, **3,086 spans** `{vocab_extractor: 203, formalizer_a: 203, canonical_rewriter: 1264, formalizer_b: 1264, blackboard: 152}`; SQLite blackboard at `/out/folio_loop/eval/blackboard.sqlite`; explicit Modal Volume checkpoints (`/out/folio_loop/...`, never `/tmp`); all Modal apps stopped.
- **Actual Modal spend (billing report per-app buckets):**
  - **Train `$0.15418718`**: startup crash-loop app `$0.00520325` (failed before any GPU work; `Path(__file__).resolve().parents[3]` failed on Modal mounted script path) + successful train `$0.14898393`.
  - **Eval `$0.52281303`**: first full eval `$0.39813965` (hit internal wall deadline during Arm 2, only 2,623/82,427 matched tokens) + Arm-2-only resumed run `$0.12467338` (reached 82,421/82,427 tokens).
  - **Total task `$0.67700021`** vs **`$1.45` cap** → **`$0.77299979` headroom** under the cap; available balance `~$2.46` → **`~$1.7830` untouched** (`> $1.00`). Honest sub-budget note: eval exceeded its `$0.50` allocation by **`+$0.02281303`** solely from the Arm-2 resume fix; all apps stopped.
- **CPU tests:** `18 passed` (`tests/test_onb_swarm.py` + `tests/test_fol_compiler.py`), including safe compiler no-`exec`, `op`-first schema order, parser round-trip, Z3 3-way + unsat core, SQLite policy clamps, consistency-preserving rollback, and `onb.trace.v2` validation.

### Failed / rejected attempts & lessons

1. **Modal remote path crash-loop:** first train app crashed at import (`IndexError` on `Path(__file__).resolve().parents[3]` because Modal mounts the script at `/root/train_modal.py`); fixed by resolving `REPO_ROOT` safely (`/root/onb-swarm` fallback). Cost `$0.00520`, zero GPU.
2. **Vocab Extractor repetition/truncation:** frozen-base vocab JSON repeated `{"name":"city","arity":...}` until the 128-token cap on 43/73 stories, forcing generic fallback vocab and collapsing predicate semantics. A compact schema (`maxItems<=16`, `no repeats`, longer token cap) is the clear next fix; not re-evaluated here to keep within task budget.
3. **Formalizer AST validity wall:** even with `op`-first schema at 1.000, Formalizer A generated unbound `x/y/z` variables and wrong predicate arities; `sanity_gate` correctly rejected 309/580 items instead of silently passing them to Z3. Arm 1 ended with 186/203 `sanity_rejected` rows. This is the dominant bottleneck, not Z3 (which had 0 `solver_unknown`).
4. **Arm 2 deadline truncation & resume:** the first eval run ran out of its internal 1,300 s wall budget during Arm 2 after only 2,623/82,427 tokens (because Arm 3's extra-token budget was inflated by 190 suspect rows with many sanity-rejected items). Arm 2 was re-run story-batched (`batch<=24`, 3 passes, 129 calls) to **82,421/82,427 tokens** (`−6`) in 374.4 s; the first eval's Arm 0/1/3 artifacts were reused unchanged.
5. **Derived wall-time bug fixed locally:** raw `arm3.json` shows `loop_wall=490.0 s` already includes rewriter/Formalizer-B/loop-rescore; an earlier report formula double-counted those and printed `974.9 s`. Corrected Arm 3 main wall = `490.0 + 5.2 = 495.2 s` (1.32× Arm 2) using only raw phase fields; no GPU re-spend.
6. **Interpretation:** a frozen 1.5B host + 2k–3k training items + tiny LoRAs is far from sufficient for human-written FOL: frozen Direct (`45.3%`) beats every learning arm; the 4-role loop provides a small, non-significant rescue signal (+3 rows, 6 rescues vs 3 regressions) and demonstrates rollback safety (`inconsistent_premises` 1→0) but does not generalize the ZebraLogic result yet.

**Artifacts:** `experiments/folio_loop/RESULTS.md`, `artifacts/{report.json,cases.jsonl,mcnemar.json,arm0.json,arm1.json,arm2.json,arm3.json,role_counterfactual.json,vocab_extraction.json,blackboard.sqlite,train_result.json,train_summary.json,modal_spend.json,eval_result.json}`, adapters under `experiments/folio_loop/adapters/` (`6.7 MB` total), prepared data/policy under `experiments/folio_loop/{data,policy}/`.
