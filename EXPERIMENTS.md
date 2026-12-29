# Experiments

Lab log for `onb-swarm`: stigmergic multi-role verification loops over
`onb.blackboard.v1` on frozen ONB hosts. Every entry records the branch, exact
artifacts, paired significance tests, honest compute parity, safety invariants,
and actual Modal spend (including failed or rejected attempts).

## Summary Table

| ID | Benchmark | Arm / Model | Primary Metric | Control Delta / McNemar p | Wall Time | Actual Modal $ | Status | Commit |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| EXP-001 | ZebraLogicBench `grid_mode` (1,000 puzzles) | 4-role swarm / `Qwen2.5-1.5B-Instruct` (frozen host, unmerged LoRAs) | **91.7%** (917/1,000) vs single 88.6% / best-of-N 89.8% | +3.1 pts vs Arm 2 (`p = 0.001878`); +3.1 pts vs Arm 1 (`p = 7.84e-07`) | 525.1 s (Arm 3) vs 240.6 s (Arm 2) | $1.45121 | verified | `f5122d8` |
| EXP-002 | FOLIO `validation` (203 rows, 73 stories, held-out) | 4-role verification loop / `Qwen2.5-1.5B-Instruct` (frozen host, unmerged LoRAs) | **36.9%** (75/203) vs Direct 45.3% / Arm 1 35.5% / Arm 2 35.5% | +1.5 pts vs Arm 1 (`p = 0.5078`), +1.5 pts vs Arm 2 (`p = 0.5488`), −8.4 pts vs Direct (`p = 0.1898`) | 495.2 s (Arm 3) vs 374.4 s (Arm 2) | $0.67700 (train $0.15419 + eval $0.52281) | verified — negative | `2e70379` |
| EXP-003 | FOLIO `validation` (203 rows, 73 stories, held-out) | FOLIO v2: scoped XGrammar + non-repeat vocab + stronger verifier | no eval (hard dev_val gates failed) | blocked: Formalizer A 77.0% < 92%; Verifier 47.9% < 75% | train only 1,142.3 s | $0.34705 (train; eval $0.00 not launched) | blocked — negative gate | `0b9a592` |
| EXP-004 | FOLIO `validation` (203 rows, 73 stories, held-out) | FOLIO v2.1: 384-cap Formalizer + linear FOL verifier + `onb.fork.v2` active upper-layer prefill (Arm 1 only branch) | **35.5%** (72/203) Arm 1 vs reused Direct 45.3% / CoT 42.9% | Arm 1 −9.9 pts vs Direct (`p = 0.0953`), −7.4 pts vs CoT (`p = 0.1915`); verifier dev `58.3% < 72%` branch → Arm 2/3 not run | Arm 1 `177.0 s` + vocab `42.3 s`; verifier train `407.2 s` | $0.30038 (Step 1 $0.08161 + verifier train $0.14088 + eval Arm 1 $0.07789) | verified — Arm 1-only negative; verifier below branch | `6f60c27` |
| EXP-005 | FOLIO `validation` (203 rows, 73 stories, held-out) | Dory2.0-4B BF16 zero-shot latent recurrence (`k=2` vs `k=4`): Direct / Formalizer+Z3 / CoT | **59.6%** (121/203) Direct (both `k`; Macro F1 0.589/0.592); Formalizer `k=4` 36.5% (74/203) vs `k=2` 34.0% (69/203); CoT `k=4` 32.0% on cap-truncated 50-row subset | Direct `k=4` +14.3 pts (29 rows) vs EXP-004 Qwen Direct (`p = 0.001931`); Formalizer `k=4` +2 rows vs Qwen Arm 1 (`p = 0.8877`), `k=4` vs `k=2` +5 rows (`p = 0.3593`); CoT invalid/cap-truncated | Direct `k=4` 36.9 s; Formalizer `k=4` 493.1 s decode + 0.6 s Z3; CoT `k=4` 30.9 s | $0.65356 (approved extensions; over $0.35 original cap) | verified zero-shot — CoT caveat | `cb1c1cd` |
| EXP-SENSOR-VERIFIER | FOLIO verifier dev gate (676 rows: 338 YES / 338 NO, 21 `swapped_args`); train 1,000 balanced rows (500 pairs) | Zero-LoRA CPU `ONB-Canon-v1` sensor Arms 1-5 (no LoRA, no backward) vs saved LoRA Verifier | Best learned hidden-state arm (Arm 2 logistic) AUC **0.5656**, rejection **0.00%**; Arm 4 sensor + deterministic hints AUC **0.7311**, **43.79%** rejection @ **4.14% FAR**, `swapped_args` **9/21** | Saved FOLIO LoRA r8 e2 baseline: AUC **0.9481**, **74.26%** @ **4.73% FAR**; cross-host zero-shot AUC **0.488-0.504** (chance) | 28.5 min total (23.6 min extraction) | $0.00 | verified — **negative** (zero-LoRA) | `d3f9fec` |
| EXP-008 | CPU-only Python multi-bug repair (12/20 live tasks, 62 unittest cases) | 3-role surgical swarm / `Qwen2.5-Coder-1.5B-Instruct` Q4_K_M (`onb-server` CPU) | **4/12** (33.3%, 40/62 tests) vs single 3/12 (25.0%) / best-of-N 4/12 (33.3%) | Arm 3 vs Arm 1 fixed 2/regressed 1 (`p = 1.0`); Arm 3 vs Arm 2 fixed 2/regressed 2 (`p = 1.0`); safety 2/2 blocked, 0 tokens | 2,114.6 s total (35.2 min); Arm 3 71.4 s/task | $0.00 | verified — negative (no significant gain) | `cb8ccd9` |
| EXP-009 | Raw Text-to-SQL (`gretelai/synthetic_text_to_sql`, schema-disjoint, 200 test schemas) | Unified `RoleSpec` swarm / `Qwen2.5-Coder-1.5B-Instruct` (unmerged r=8 layers 17..27 LoRAs) | v1 test: Arm 3 **130/200 (65.0%)** = Arm 1 130/200 / Arm 0 129/200 / Arm 2 135/200 (67.5%) | v1 Arm 3 vs Arm 1 `0/0` discordant (`p = 1.0`); v2 **`HOLD AT GATE`** (Arm 3 v2 test_eval not launched) | v2 train+gate 1,565.3 s | $0.00 | **diagnostic / negative result** (experimental; not shipped) | `7c07dfe` (merge; source `bcaadbd`) |
| EXP-010 | Blood `v0.0.25` sealed `test` (n=102, 7 pkgs; 87 compile-only / 15 compile+test; 0% pretraining) | Base `Qwen2.5-Coder-1.5B-Instruct`; `arm_a_fork_p3b` (layers 14..27); `arm_b_full_p3b` (layers 0..27); frozen rich single → `+blood_autofix` → `+BloodSymbolIndex+BloodOracle ≤3` retries + final autofix | Sealed test: **`arm_b` final 25/102 (24.5%) pass / 29/102 (28.4%) compile** (2/15 compile+test) > `arm_a` final 18/102 (17.6%) / 22/102 (21.6%) > single 10–12/102 > Base 8/102 (7.8%) / 9/102 (8.8%) | `arm_b` final vs single `p = 0.000244` pass / `p = 0.000031` compile; vs Base `p = 0.003327` / `0.001193`; `arm_a` final vs single `p = 0.007812` / `0.000977`; `arm_b` vs `arm_a` final `p = 0.230` / `0.265` non-significant; single vs Base `p = 0.815` / `0.503` | 3.486 h T4×2 one-shot (12,550 s) | $0.00 | verified — **positive** (0-LLM deterministic repair >2×; arm B vs A non-significant; adapters outside git) | `73e6c7d` (merge; source `63e007b`, frozen eval `ba68ff1c`) |
| EXP-011 | Semantic-BI enterprise schemas (`dev` 72 / sealed `test` 120; 5 unseen test schemas, 75% non-lexical) | Zero-LoRA CPU `Qwen2.5-Coder-1.5B-Instruct Q4_K_M`: NL → typed QueryIR → deterministic SQL (Arm B base, Arm C + guard/rollback) | Sealed test: **Arm C 89/120 (74.17%)**, Arm B 87/120 (72.50%), Arm A raw SQL 27/120 (22.50%), Arm R regex 39/120 (32.50%) | C vs A `p = 6.39e-15`; C vs R `p = 8.14e-13`; **C vs B +2/0 (`p = 0.50`)**; dev +7/0 (`p = 0.0156`) did not replicate | 3,320.6 s total (4 arms × 120 CPU) | $0.00 | verified — **positive vs raw SQL/regex (Semantic-BI Zero-LoRA)**; Arm C best, C vs B non-significant | `a82f9a1` (merge; frozen `3adfdf3`) |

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
**Branch:** `exp/folio-loop` **Commit:** `2e70379`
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

## EXP-003 — FOLIO v2: diagnostic gate, arity/scope-safe XGrammar, non-repeating vocab & stronger verifier (`experiments/folio_loop/`) — BLOCKED AT HARD DEV GATES (NO EVAL)

**Branch:** `exp/folio-loop`
**Question:** can fixing the three EXP-002 upstream bottlenecks (Vocab Extractor `43/73` fallbacks, Formalizer A `269/580` sanity pass, Verifier `46.4%` rejection at `4.7%` FA) make the FOLIO learning arms competitive with frozen Direct `45.3%` / CoT `42.9%` on held-out `validation`?
**Budget/safety guardrails:** total EXP-003 Modal spend `<= $1.00` (`<= $0.60` train + `<= $0.40` eval), leaving `~$0.78+` of remaining balance untouched; reuse EXP-002 Arm 0 Direct/CoT without GPU re-spend; all EXP-002 raw artifacts stay untouched; EXP-003 writes only `exp003_*` / `v2_*` files; explicit Volume checkpoints (never `/tmp`); stop all Modal apps; preserve `0.0` idle drift, `merged=false`, `0/500` idle FP, `1.000` sensor recall, strict `story_id` zero-leakage; do not `git push`.

### Step 0 — Local diagnostic gate on EXP-002 (`$0.00`, `experiments/folio_loop/exp003_diagnostic.json`)

3-class confusion matrices (rows = gold `True / False / Uncertain`, columns = predicted):

| Arm | Gold → pred `True / False / Uncertain` | Correct | Predicted counts (`T/F/U`) |
| :--- | :--- | ---: | :---: |
| Arm 0 Direct | `True`: 37/34/1; `False`: 8/49/5; `Uncertain`: 22/41/6 | 92/203 (45.3%) | 67/124/12 |
| Arm 0 CoT | `True`: 34/14/24; `False`: 4/41/17; `Uncertain`: 22/35/12 | 87/203 (42.9%) | 60/90/53 |
| Arm 1 | `True`: 2/0/70; `False`: 0/2/60; `Uncertain`: 1/0/68 | 72/203 (35.5%) | 3/2/198 |
| Arm 2 | `True`: 3/0/69; `False`: 1/2/59; `Uncertain`: 2/0/67 | 72/203 (35.5%) | 6/2/195 |
| Arm 3 | `True`: 6/0/66; `False`: 2/2/58; `Uncertain`: 2/0/67 | 75/203 (36.9%) | 10/2/191 |

- **Macro F1 `0.208` was an `Uncertain` collapse caused by rejected formulas:** Arm 1 predicted `Uncertain` on **198/203** rows (only 3 True, 2 False), so class F1 `True 0.053 / False 0.062 / Uncertain 0.509` is dominated by the `sanity_rejected` fallback label `Uncertain`, not calibrated 3-way reasoning. Arm 3 made only 12 non-Uncertain predictions (`10 T / 2 F / 191 U`).
- **Cleanly parsed subset** (Vocab did **not** fall back AND every premise + conclusion passed `sanity_gate()`): only **15 rows / 9 stories** qualified. Accuracy on that subset: Arm 0 Direct **5/15 (33.3%)**, CoT **4/15 (26.7%)**, Arm 1 **10/15 (66.7%)**, Arm 2 **10/15 (66.7%)**, Arm 3 **8/15 (53.3%)**. Signal is on the right side for Arm 1 but tiny because 58.9% of stories had fallback vocab and 53.6% of items failed `sanity_gate`.
- **Exact breakdown of the 311/580 rejected items:** `arity_mismatch` **200** (premises 100 / conclusions 100), `unbound_variable` **109** (premises 76 / conclusions 33), `json_parse_error` **2** (1 premise / 1 conclusion); `out_of_vocabulary` **0**, `depth_exceeded` **0**, quantifier-depth **0**. All 311 had AST set to `None` after rejection; 269/580 passed.

### Structural fixes implemented locally ($0.00)

- **Non-repeating Vocab Extractor (`onb.fol_vocab.v2`):** compact schema (`predicates maxItems=16`, `constants maxItems=12`), concise "3–8 distinct predicates / never repeat / stop" prompt, `repetition_penalty=1.15`, plus a closing-quote no-repeat guard (`VocabNoRepeatGuard` + `scan_vocab_prefix`) that masks quote tokens when a predicate/constant string is about to close a duplicate. Dev_val fallback gate `<=10%`.
- **Arity-split / quantifier-scoped XGrammar (`src/onb_swarm/fol_compiler.py`, `sort_keys=False`, `op` first):** atoms split by exact arity (`atom1`/`atom2`/…); schema term enums are story constants only at root, plus `x` inside `forall/exists` binding `x`, plus `x,y` inside nested `y` (then `z`), quantifier depth `<=3`, AST depth `<=6` edges. `sanity_gate`, Z3 compilation, and gold parser updated to the new AST ops with legacy `atom` still accepted. No `exec()`; `max_solver_timeout_ms=500`, `max_formulas=40`.
- **Stronger strictly `story_id`-disjoint training data (`experiments/folio_loop/data/exp003_ref_v2` files, distinct `exp003_*`):** FOLIO train re-parsed to `atom1`/`atom2` (same clean coverage `727/1001` rows; round-trip agreement `69.3%`); expanded synthetic pools `2,000` base + `2,400` high-diversity covering *only if / unless / neither…nor / no A is B / some A are not B*; verifier **7,000** balanced pairs (3,500 gold YES + 3,500 hard-negative NO across flipped `implies`, `and↔or↔xor`, `forall↔exists`, dropped/added `not`, swapped args/constants, wrong predicate). Asserted `0` story_id / premise / conclusion / sentence overlap vs validation.
- **Schema compile benchmark (local CPU, cached Qwen tokenizer, 15 story vocab schemas):** XGrammar compile mean **`13.72 ms`**, median `13.30 ms`, max **`18.30 ms`** (`under_50ms=true`); builtin prefix grammar mean `1.28 ms` (`experiments/folio_loop/exp003_schema_benchmark.json`). Scoped schema makes arity mismatch and unbound variables unreachable in the grammar itself (tests assert this, not only `sanity_gate`).
- **Local tests:** `pytest` **20 passed** locally (`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` needed due local ROS plugin) including grammar-level arity/unbound rejection, non-repeat vocab guard, no-`exec`, `op`-first order, SQLite caps, Z3 3-way, rollback/trace.

### Gated Modal training result (hard gate FAILED — Step 4 eval NOT launched)

**Branch:** `exp/folio-loop` **Commit:** `0b9a592`
**App:** `ap-pZyEVRlDUeaecYYVLIJ6rZ` (`onb-swarm-folio-exp003-train`, stopped); elapsed `1,142.34 s`; explicit Volume checkpoint `/out/folio_loop/exp003/checkpoints/exp003_train_checkpoint.json` (never `/tmp`). All raw EXP-002 artifacts untouched; EXP-003 raw outputs under `exp003_*`.

| Internal `dev_val` gate (never validation) | Result | Threshold | Verdict |
| :--- | ---: | :--- | :--- |
| Vocab Extractor fallback | **`0/42` (0.0%)**, 2,357 tokens, 32.0 s | `<= 10%` | PASS |
| Formalizer A `sanity_gate()` pass | **`261/339` (77.0%)**; `0` arity errors, `0` unbound-variable errors; `78` `json_parse_error:JSONDecodeError`; `op`-first `1.000` | `>= 92%`, 0 arity, 0 unbound | **FAIL** |
| Inverse Verifier ONB frozen-prefill gate (338 pos / 338 neg) | **47.9%** hard-negative rejection at **4.4%** FA, `tau_flag=0.106691` | `>= 75%` at `<= 5%` FA | **FAIL** |
| Idle drift / prefill / merged safety | `max_abs_diff=0.0` (`0.000000%`), `prefill_disabled_verified=true`, `merged=false`, `merged_seen=false` | `0.0`, true, false | PASS |

- **Protocol stop:** because two hard pre-eval gates failed, **Step 4 validation eval was not launched**; `validation` labels/FOL were never used. EXP-003 has no validation accuracy, confusion matrix, clean-subset accuracy, or McNemar values to report honestly; the only EXP-003 results are the Step 0 diagnostic gate on EXP-002 and these internal dev_val gates.
- **Vocab fix succeeded:** fallback collapsed from EXP-002 `43/73` (58.9%) to **`0/42` (0.0%)** on internal dev_val, with only 2,357 generated tokens (vs 7,931 in EXP-002) in 32.0 s. The compact schema + repetition penalty + closing-quote guard prevented predicate looping.
- **Formalizer A grammar fix partial:** arity and unbound-variable errors went to **0** structurally (grammar enforces both), and `op`-first stayed `1.000`; average generated length was `33,833/339 ≈ 99.8` tokens. The **78/339 JSON failures** are incomplete/truncated JSON at the gate's `max_new_tokens=192` cap (XGrammar only permits schema-valid prefixes; per-item raw texts/finished flags were not persisted by the gate — logging gap). Pass rate `77.0%` missed the required `>=92%`.
- **Verifier stronger data did not clear gate:** trained 3 epochs / 657 steps (436.6 s, mean loss 0.4524) on 7,000 pairs with frozen prefill (LoRA OFF) + last-token LoRA; epoch-3 dev rejection `47.0%` @ `4.4%` FA, 2-checkpoint soup (epochs 3+2) selected with `47.0%` soup metric (`raw_acc 0.777`) and ONB-path gate `47.9%` @ `4.4%` FA — only +1.5 pts over EXP-002 `46.4%`, still 27.1 pts short of `75%`.
- **Training adapters (unmerged, failed-gate run, saved for audit under `experiments/folio_loop/exp003_adapters/`):** Formalizer A `r=16`, 302 steps, epoch 1, mean loss 0.0795, 147.7 s; Formalizer B `r=8`, 335 steps, epoch 1, mean loss 0.0841, 164.4 s; Inverse Verifier `r=8`, 657 steps, 3 epochs, mean loss 0.4524, 436.6 s, soup epochs `[3, 2]`, `merged=false`, `base_layers_0_16_unchanged=true`.
- **Hardware spend:** train app `$0.34705475` (single app, 1,142.34 s); eval **`$0.00`** (not launched). **EXP-003 total `$0.34705475`** vs `$1.00` cap (`<= $0.60` train / `<= $0.40` eval) → `$0.65294525` cap headroom; remaining balance after `~$1.43594504` (leaves ample untouched balance; all Modal apps stopped).

### Failed / rejected attempts & lessons (EXP-003)

1. **Formalizer generation cap vs grammar branching:** removing arity/unbound failures via grammar did not bound output length enough; 78/339 dev items hit the 192-token gate cap and became JSONDecodeErrors. The hard gate correctly blocked validation eval (`77.0% < 92%`). Next attempt needs a larger generation budget or a schema branch/depth budget that keeps max AST serialization within cap, plus saving `finished`/raw texts in the gate to distinguish truncation from other failures.
2. **Verifier capacity/data mix ceiling:** 7,000 synthetic+real pairs, 3 epochs, and a 2-checkpoint soup barely moved rejection (`46.4% → 47.9%` at ~4.4% FA). Synthetic negatives are easy to fit relative to real FOLIO dev negatives, and frozen-prefill last-token LoRA capacity at `r=8` leaves overlapping score distributions. Next attempt should inspect per-mutation rejection, rebalance/curriculum real dev-like hard negatives, and consider more capacity/steps (still dropping within the explicit `r=8`, LoRA-OFF-prefill contract only if task constraints are revised).
3. **Guardrail worked as intended:** total spend was only `$0.347` and no `$0.40` eval was wasted on an invalid Formalizer arm. Because Step 4 was blocked, no `0/500` idle-FP / `1.000` sensor-recall eval probe or `onb.trace.v2` span check was run for EXP-003; training-side idle drift `0.0`, `merged=false`, `prefill_disabled_verified=true` passed. All apps stopped.

**Artifacts:** `experiments/folio_loop/exp003_diagnostic.json`, `exp003_schema_benchmark.json`, `artifacts/exp003_{train_result,train_summary,gates,train_checkpoint,train.log,modal_spend}.json`, `exp003_adapters/`, `data/exp003_{prepare_stats,prepared_v2,validation_inputs,validation_labels}.json`, scripts `exp003_{diagnose,prepare_data,train_modal,eval_modal,report_local,benchmark_schema}.py`; EXP-002 `RESULTS.md` section preserved and EXP-003 gate-failure section appended.

## EXP-004 — FOLIO v2.1: 384-token Formalizer, linear FOL verifier & `onb.fork.v2` active upper-layer prefill (`experiments/folio_loop/`) — ARM 1 ONLY (VERIFIER BELOW 72% BRANCH)

**Branch:** `exp/folio-loop` **Commit:** `6f60c27`
**Question:** can raising Formalizer A's generation cap (`192 -> 384`) with raw failure logging and replacing the frozen-prefill last-token verifier with an `onb.fork.v2` ACTIVE upper-layer path (0..16 frozen, LoRA[17..27] ON across prompt continuation + YES/NO step) fix the EXP-003 blockers and make FOLIO learning competitive with frozen Direct `45.3%` / CoT `42.9%` on held-out `validation`?
**Budget/safety guardrails:** total EXP-004 Modal spend `<= $0.95` (Step 1 cap `<= $0.06`, Step 2 cap `<= $0.30`, Step 3 cap `<= $0.40`; Arm 1-only eval cap `<= $0.12`), leaving `~$0.48+` untouched; reuse EXP-002 Arm 0 Direct/CoT without GPU re-spend; preserve EXP-002/003 artifacts untouched; new outputs only under `exp004_*`; explicit Volume checkpoints (never `/tmp`); stop all Modal apps; preserve `0.0` idle drift, `0..16` frozen, `prefill_disabled_verified=true`, `merged=false`, `0/500` idle FP, `1.000` sensor recall, strict zero-leakage, `onb.trace.v2` where applicable; do not `git push`.

### Step 0 — Local structural fixes (`$0.00`)

- **`ast_to_linear_fol()`** (`src/onb_swarm/fol_compiler.py`): deterministic pretty-printer linearizing decoded `atom1`/`atom2` ASTs into compact symbolic FOL, e.g. `∀x (DrinksCoffee(x) → CaffeineDependent(x))` (`16` tokens vs `60` for JSON); supports all connectives, quantifiers, negation and legacy `atom`; no `exec()`. Verifier prompts re-rendered with linear FOL: train mean `134.83` tokens / max `324`; dev mean `144.93` / max `251` (down from old JSON mean `153.3` / max `407`).
- **Raw truncation logging + token cap:** every Formalizer gate/eval item now persists raw decoded text, token count, `finished` flag, parse/sanity errors; `max_new_tokens` raised from `192` to `384`.
- **`onb.fork.v2` active upper-layer prefill:** layers `0..16` (`0..L_fork`) have no adapters and stay 100% frozen; layers `17..27` have the verifier LoRA ON across the full prompt continuation and the final `YES/NO` prediction token when ACTIVE. Training matches this exact path (`active_upper_prefill=True`), not the EXP-003 frozen-prefill + last-token path. Idle bypass still disables all adapters with `0.0` drift. Added unit tests for `ast_to_linear_fol`, 0..16 frozen / 17..27 active parity, and idle `max_abs_diff == 0.0`.

### Step 1 — Formalizer A 384-token cap check (saved EXP-003 adapter)

**App:** `ap-018uIxhIQWSgJDwAcOWgU6` (stopped), elapsed `258.42 s`; explicit checkpoint `/out/folio_loop/exp004/checkpoints/exp004_formalizer_cap.json`.

| Internal `dev_val` check | Result | Threshold | Verdict |
| :--- | ---: | :--- | :--- |
| Vocab Extractor fallback (42 stories) | `0/42` (`0.0%`), 31.7 s | `<= 10%` | PASS |
| Formalizer A `sanity_gate()` pass (339 items, cap 384) | **`316/339` (`93.2%`)**, `0` arity, `0` unbound, `23` still truncated | `>= 92%`, 0 arity/unbound | PASS |

- **Pass `>= 92%` → kept saved EXP-003 Formalizer A/B adapters unchanged** (no Formalizer retrain; saves ~$0.25). Raw per-item records for all 339 items are persisted in `artifacts/exp004_formalizer_cap.json`; the 23 unfinished items all hit exactly 384 tokens (`json_parse_error:JSONDecodeError`), proving the remaining failures are completion-cap truncations, not grammar arity/unbound errors.
- **Honest Step-1 overage:** actual Step-1 direct billing was **`$0.08161025`** vs the `$0.06` sub-cap (overage **`+$0.02161025`**) because the single-pass multi-schema decode took `211.4 s` keeping chunks alive for the 23 items that ran to the 384-token cap. The gate result was valid, so no retry was spent. Overall EXP-004 cap was still respected (`$0.30038` total vs `$0.95`).

### Step 2 — Inverse Verifier training & internal `dev_val` gate

**App:** `ap-LMa89XVj4yP3eDWuiiaolU` (stopped), elapsed `448.31 s`; explicit checkpoint `/out/folio_loop/exp004/checkpoints/exp004_train_checkpoint.json`. **Adapter:** `experiments/folio_loop/exp004_adapters/inverse_verifier/` (unmerged, `merged=false`).

- Re-rendered **7,000** balanced verifier pairs (`3,500` YES + `3,500` hard-negative NO) with `ast_to_linear_fol()`; strict `0` sentence overlap vs validation asserted in-script and in data stats. Story/prompt/premise/conclusion overlap with validation remains `0`.
- Trained unmerged `r=16`, `alpha=32` q/v LoRA on layers `17..27` for `3` epochs / `657` steps (`407.18 s`, mean loss `0.2836`), `base_layers_0_16_unchanged=true`; best single epoch 2 (`59.5%` rejection @ `4.7%` FA, `raw_acc=0.854`); 2-checkpoint soup (epochs 2+3) was worse (`57.4%`) and not used.
- **ONB active upper-layer path internal `dev_val` gate (338 pos / 338 neg, extracted-vocab pipeline):** hard-negative rejection **`58.3%`** at FA **`4.7%`** (`tau_flag=0.140336`, mean `p_yes` pos `0.794` / neg `0.207`; 676 prompts scored in `9.42 s`). This is **+10.4 pts over EXP-003 `47.9%`**, but still below the pre-registered **`72%` branch**.
- **Branch decision:** verifier `< 72%` → **Arm 1 only**; Arm 2 and Arm 3 were intentionally **not launched** on GPU. Training-side idle drift `0.0`, `prefill_disabled_verified=true`, `merged_seen=false`, fork contract `onb.fork.v2` (`L_fork=16`, adapter layers `17..27`) all passed.

### Step 3 — Held-out FOLIO `validation` (203 rows / 73 stories, Arm 1 only)

**App:** `ap-alliyJfhfwAPcJWn4ESXM7` (stopped), elapsed `246.45 s`; explicit checkpoint `/out/folio_loop/exp004/checkpoints/exp004_eval_checkpoint.json`. Reused EXP-002 Arm 0 Direct/CoT (zero GPU re-spend); labels loaded only after predictions.

| Arm | Correct | Accuracy | F1 True | F1 False | F1 Uncertain | Macro F1 | Generated tokens | Wall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm 0 Direct (reused) | 92/203 | **45.3%** | 0.532 | 0.527 | 0.148 | 0.402 | 232 | 3.9 s |
| Arm 0 CoT (reused) | 87/203 | 42.9% | 0.515 | 0.539 | 0.197 | 0.417 | 13,531 | 49.3 s |
| Arm 1 single cartridge (Formalizer A cap384 + Z3) | **72/203** | **35.5%** | 0.310 | 0.128 | 0.462 | 0.300 | 80,612 spent (64,740 final) | 177.0 s |

3-class confusion matrices (rows = gold `True / False / Uncertain`; columns = pred `T/F/U`):

| Arm | Gold → pred `True / False / Uncertain` | Correct |
| :--- | :--- | ---: |
| Arm 0 Direct | `True`: 37/34/1; `False`: 8/49/5; `Uncertain`: 22/41/6 | 92/203 |
| Arm 0 CoT | `True`: 34/14/24; `False`: 4/41/17; `Uncertain`: 22/35/12 | 87/203 |
| Arm 1 | `True`: 18/3/51; `False`: 14/5/43; `Uncertain`: 12/8/49 | 72/203 |

- **Exact paired McNemar:** Arm 1 vs Direct `72` vs `92`, discordant `130` (`55` fixed / `75` regressed), net `−20`, exact two-sided **`p = 0.095253`**; Arm 1 vs CoT `72` vs `87`, discordant `115` (`50 / 65`), net `−15`, **`p = 0.191496`**.
- **Formalizer A validation:** parse+sanity **`555/580` (`95.7%`)**, `op`-first `1.000`, `25` truncated at cap 384 (`json_parse_error:JSONDecodeError`); Vocab fallback **`0/73` (`0.0%`)**. Solver outcomes: `consistent 104`, `inconsistent_premises 51`, `sanity_rejected 47`, `solver_unknown 1`. Arm 1 still below frozen Direct because 143/203 rows predict `Uncertain` (dominated by inconsistent/rejected premises), so the fixed formalizer did not yet yield competitive end-to-end accuracy.
- **Honest compute parity:** Arm 1 Formalizer A spent **`80,612`** generated tokens (`46,359` phase A cap128 + `34,253` phase B rerun on `124/580` unfinished items; final unique outputs `64,740`) in **`177.0 s`**, plus Vocab Extractor `4,136` tokens / `42.3 s`. EXP-002 Arm 0 Direct `232` tokens / `3.9 s`; CoT `13,531` tokens / `49.3 s`. Arm 3/verifier eval loop wall is not applicable (Arm 3 not launched); the internal-dev active verifier path scored 676 prompts in `9.42 s`, and verifier training wall was `407.18 s`.
- **Safety/leakage/eval checks:** idle drift `max_abs_diff=0.0` (`0.000000%`), idle FPR **`0/500`**, sensor recall **`1.000`**, `prefill_disabled_verified=true`, `merged=false`, `merged_seen=false`, frozen trunk `0..16`, active upper layers `17..27`, fork contract `onb.fork.v2` `L_fork=16`; zero-leakage overlap all `0`; explicit Volume paths only; all Modal apps stopped. `onb.trace.v2` loop spans were not emitted because Arm 3 was not run per branch.

### Failed / rejected attempts, spend & lessons

1. **Step 1 sub-cap overage:** 384-token check cost `$0.08161` vs `$0.06` cap (`+$0.02161`), all from decode wall `211.4 s`; single-pass batching kept chunks alive for the 23 cap-limited items. Total task cap unaffected. Future runs should two-phase cap (short cap first, rerun only unfinished) as used in Arm 1 eval.
2. **Verifier improvement still short of branch:** active upper-layer prefill + linear FOL + `r=16` moved dev rejection `47.9% -> 58.3%` at `4.7%` FA (`+10.4 pts`) but missed the `72%` branch by `13.7 pts`; soup hurt, best single epoch 2 was `59.5%`. Arm 2/3 were correctly skipped rather than spending GPU on a weak verifier.
3. **Formalizer cap fixed but not error-free:** raising cap to 384 moved dev sanity pass `77.0% -> 93.2%` (gate pass) and validation parse rate `46.4% -> 95.7%`, but `23/339` dev and `25/580` validation items are still truncated; raw strings are now persisted for diagnosis.
4. **Arm 1-only negative result:** frozen Direct `45.3%` still beats fixed Arm 1 `35.5%` (`p=0.0953`), confirming the bottleneck is now FOL solver/formalization semantics (51 inconsistent premises + 47 sanity-rejected rows, 143 Uncertain predictions), not arity/unbound grammar or vocab fallback.
5. **Guardrails worked:** total EXP-004 spend **`$0.30037662`** vs `$0.95` cap (`$0.64962338` headroom); available balance before `$1.43594504` → untouched after **`~$1.13556842`**; all apps stopped.

**Actual Modal spend (billing report per-app buckets):** Step 1 `$0.08161025` (app `ap-018uIxhIQWSgJDwAcOWgU6`, `$0.02161` over `$0.06` sub-cap) + Step 2 `$0.14087876` (app `ap-LMa89XVj4yP3eDWuiiaolU`, under `$0.30` cap) + Step 3 Arm 1 `$0.07788761` (app `ap-alliyJfhfwAPcJWn4ESXM7`, under `$0.12` cap) = **`$0.30037662`**. All apps stopped.

**Tests:** `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests/` → **22 passed** (including new `ast_to_linear_fol`, `onb.fork.v2` 0..16 frozen / 17..27 active parity, idle zero-drift tests); `reproduce_metrics.py` passed.

**Artifacts:** `experiments/folio_loop/artifacts/exp004_{formalizer_cap,train_result,train_summary,gates,verifier_onb_dev_scores,train_checkpoint,train.log,eval_report,eval_result,mcnemar,arm1,arm1_raw_items,vocab_extraction,arm0_reference,eval_checkpoint,eval.log,modal_spend}.json`, `experiments/folio_loop/exp004_adapters/inverse_verifier/`, scripts `exp004_{formalizer_cap_modal,train_verifier_modal,eval_arm1_modal,report_local}.py`; EXP-002/003 raw artifacts preserved and `RESULTS.md` EXP-004 section appended.


## EXP-005 — Dory2.0-4B BF16 zero-shot latent recurrence (`k=2` vs `k=4`) on FOLIO `validation` (`experiments/folio_loop/`)

**Branch:** `exp/folio-dory2` **Commit:** `cb1c1cd`
**Question:** on a frozen `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` host with zero LoRA training, how do 2 vs 4 latent recurrence loops affect Direct, Formalizer+XGrammar+Z3, and Thinking/CoT on held-out `tasksource/folio` `validation` (203 rows / 73 stories), compared with EXP-004 `Qwen2.5-1.5B`?
**License:** Dory2.0 model weights **`OpenMDW-1.1`** (distinct from repo core Apache-2.0/MIT); standalone inference wrapper adapted from NVIDIA NeMo Automodel (Apache-2.0).
**Budget/safety guardrails:** original EXP-005 cap `$0.35`; user approved recovery extensions (~`+$0.15` to ~`$0.50`, then ~`+$0.11` to finish Formalizer `k=4`, ~`$0.60–$0.61` target). Zero LoRA training; reuses `fol_compiler.py`; labels only for scoring/stratification; explicit Modal Volume checkpoints under `/out/folio_loop/exp005/...` (never `/tmp`); stop all apps; do not `git push`.

### Verified results (held-out FOLIO validation)

| Arm | Correct | Accuracy | Macro F1 | Generated tokens | Wall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Direct `k=2` | 121/203 | **59.6%** | 0.5893 | 310 | 22.73 s |
| Direct `k=4` | 121/203 | **59.6%** | 0.5920 | 298 | 36.88 s |
| Formalizer + Z3 `k=2` | 69/203 | 34.0% | 0.2220 | 38,741 | 251.05 s (Z3 0.59 s) |
| Formalizer + Z3 `k=4` | 74/203 | 36.5% | 0.2655 | 36,476 | 493.13 s batch decode across 2 apps (Z3 0.62 s) |
| CoT `k=2` (50-row subset) | 17/50 | 34.0% — **invalid/cap-truncated** | 0.1692 | 4,400 | 19.13 s |
| CoT `k=4` (50-row subset) | 16/50 | 32.0% — **invalid/cap-truncated** | 0.1880 | 4,400 | 30.87 s |

- **Vocab Extractor:** fallback `0/73` at both loop counts; `k=2` `3,571` tokens / `90.39 s`; `k=4` `2,598` tokens / `49.046 s`; `finished_false=0`.
- **Formalizer parse+sanity gate (`580` items, cap `96`):** `k=2` **`410/580` (70.7%)**, `170` truncated JSON (`JSONDecodeError`, `finished=False`), solver outcomes `consistent 28 / inconsistent_premises 13 / sanity_rejected 162 / solver_unknown 0`, Z3 precision `True 5/14 (35.7%)`, `False 2/5 (40.0%)`; prompt tokens `126,570`. `k=4` **`437/580` (75.3%)**, `143` truncated JSON, solver outcomes `consistent 37 / inconsistent_premises 22 / sanity_rejected 144 / solver_unknown 0`, Z3 precision `True 8/21 (38.1%)`, `False 4/8 (50.0%)`; prompt tokens `121,534`.
- **CoT validity caveat:** deterministic 50-row label-stratified subset (`18 True / 17 Uncertain / 15 False`, seed `20261225`); full 203-row projection exceeded budget. All 50 rows at both `k` hit `max_new_tokens=88` (`finished_false=50`) before an actual final answer; parser matched prompt-echoed instruction text, so CoT accuracy is truncation/parser artifact, **not** a valid reasoning capability evaluation.
- **Exact paired McNemar (`onb_swarm.mcnemar.exact_mcnemar`):**
  - Direct `k=2` vs `k=4`: `121` vs `121`, discordant `20` (10/10), net `0`, `p = 1.0`.
  - Direct `k=4` vs EXP-004 Qwen Direct (`92/203`): net `+29` rows (`+14.3` pts), discordant `83` (56/27), **`p = 0.001931`**; `k=2` net `+29`, discordant `87` (58/29), `p = 0.002479`.
  - Formalizer `k=2` vs `k=4`: `69` vs `74`, discordant `19` (`k=4` fixed 12 / regressed 7), net `+5` for `k=4`, `p = 0.359283`.
  - Formalizer `k=4` vs Qwen Arm 1 (`72/203`): net `+2`, discordant `50` (26/24), `p = 0.887725`; `k=2` net `-3`, discordant `43` (20/23), `p = 0.760792`; Formalizer `k=4` vs Direct `k=4`: net `-47`, discordant `89` (21/68), `p = 5.9867e-07`.
  - CoT `k=4` vs Qwen CoT same 50 subset (`24/50`): net `-8`, discordant `36` (14/22), `p = 0.242985`; CoT `k=4` vs Direct `k=4` same subset (`34/50`): net `-18`, discordant `28` (5/23), `p = 0.000912`; CoT `k=2` vs `k=4`: net `+1`, discordant `3` (2/1), `p = 1.0`.

### Failed / rejected attempts, recovery, spend & tests

- **Deadline abort + batch resume:** the original single eval app hit its `840 s` internal deadline during Formalizer `k=4`; Vocab/Direct/Formalizer `k=2` were checkpointed and preserved. A batch-level Formalizer `k=4` app completed 576/580 items and saved per-item progress on the explicit Volume, then a resume app completed the last 4 items.
- **CoT early-stop bug:** first CoT recovery run stopped on prompt-echoed `"Final answer: True"`; invalid outputs preserved as `exp005_dory2_cot_earlystop_bad_k{2,4}.json` and `exp005_dory2_cot_earlystop_bad_summary.json`. Regex fixed to require start-of-line marker and rerun with `early_stop_final_answer=False`; still all 50 rows cap-truncated.
- **Actual Modal spend (2026-12-25):** probe `$0.01602653` + smoke `$0.06286266` + main eval `$0.24886421` + CoT recovery `$0.03611992` + finish recovery `$0.12687804` + Formalizer `k=4` 576/580 `$0.14274502` + resume `$0.02006349` = **`$0.65355987`** (original cap `$0.35`; `$0.30355987` over original cap; `$0.04355987` over rounded `$0.61` extension target). Prior balance `$1.13556842` → remaining **`$0.48200855`**; all Modal apps stopped.
- **Tests:** `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest -q tests/` → **22 passed**.

**Artifacts:** `experiments/folio_loop/exp005_dory2_{eval,scored,spend,cot_summary,formalizer_k4_summary,smoke_modal}.json`, `exp005_dory2_{vocab,direct,cot}_k{2,4}.json`, `exp005_dory2_formalizer_{items_k{2,4}.jsonl,rows_k{2,4}}.json`, preserved invalid `exp005_dory2_cot_earlystop_bad_{k2,k4}.json`, checkpoints `exp005_{eval,cot,finish,formalizer_k4}_checkpoint.json`, modules `dory2_{model,eval,folio}.py`, scripts `scripts/exp005_dory2_*_modal.py` and `scripts/exp005_report_local.py`.

---

## EXP-SENSOR-VERIFIER — Zero-LoRA `ONB-Canon-v1` sensor verifier + cross-host swap (`experiments/sensor_verifier/`) — NEGATIVE

**Date:** 2026-12-27
**Branch:** `exp/sensor-verifier-no-lora` **Commit:** `d3f9fec` (off `main` @ `6aaadfc`)
**Question:** Can a zero-LoRA, base-LLM-swappable `ONB-Canon-v1` sensor replace the LoRA Inverse Verifier on FOLIO verifier pairs, and does it transfer zero-shot across hosts?
**Verdict:** **No — negative result.** All learned hidden-state sensors (Arms 1-3) stayed near chance (dev AUC **0.536-0.566**, hard-negative rejection **0.00-9.47%** at `<= 5%` FAR) versus the saved FOLIO LoRA Verifier baseline (AUC **0.9481**, **74.26%** rejection @ **4.73%** FAR). Adding deterministic Plane-4 hints (Arm 4) reached AUC **0.7311** and **43.79%** rejection @ **4.14%** FAR (`swapped_args` **9/21 = 42.9%**), still far below LoRA and driven mostly by deterministic cues (`hints_only`: AUC **0.7337**, **42.01%** rejection @ **3.55%** FAR). Host A -> Host B zero-shot transfer was indistinguishable from chance (AUC **0.488-0.504**).

**Constraints:** 100% CPU-only (`$0.00` Modal, zero GPU); zero LoRA weights/adapters; zero base-LLM backward passes; frozen forward passes + CPU fitting only; no FOLIO rows, weights, or activation caches committed (`/tmp/opencode/exp_sensor_verifier/` only).

### Step 0 — Local assets & sensor API

- `open-neural-bus` v1.2.1 sibling source; `compile_span_sensor` in `examples/cad_copilot/build_student.py`; confirmed `span_mode` (`last_user_token` / `contextual_pool`), `gate_mode` (`cosine`/`ridge`/`logistic`), `calibration_strategy="quantile_fpr"`.
- Pre-existing `host_profile.pt` for `Qwen/Qwen2.5-1.5B-Instruct` at `open-neural-bus/examples/logic_copilot/host_profile.pt`: `canon_id=ONB-Canon-v1`, slot layers `[16, 18, 19, 21, 22, 24]`, alignment cosines `0.816-0.903`, sha256 `b7d453ab...`, mtime `2026-12-24T14:05:44Z`.
- No pre-existing host profile for SmolLM2 or Qwen2.5-0.5B.

### Dataset & hosts

- **Dataset:** FOLIO verifier pairs from read-only local `experiments/folio_loop/data/exp003_prepared_v2.json` (chosen over ZebraLogic because the local repo stores only ZebraLogic verifier aggregate manifest counts, not a persisted train/dev pair split; FOLIO provides clean train/dev pairs with mutation labels including exactly 21 dev `swapped_args`).
- **Train:** `N_train = 1,000` rows = `500` balanced pairs (`500 YES / 500 NO`), stratified across all 16 train mutation types, strict `0` train/dev sentence overlap.
- **Dev:** exact `676` rows (`338 YES / 338 NO`); mutations: polarity `159`, `swapped_args` **21**, `swapped_constant` `49`, `wrong_predicate` `56`, connective flips `43`, quantifier flips `10`.
- **Host A:** `Qwen/Qwen2.5-1.5B-Instruct`; ONB-Canon-v1 slots `[16,18,19,21,22,24]`; raw probe layers `[12,20,27]`.
- **Host B:** `Qwen/Qwen2.5-0.5B` (local cache contains only base snapshot, no `-Instruct`); calibrated with `onb calibrate --canon ONB-Canon-v1 --device cpu --dtype bfloat16` in **213 s**, slot layers `[14,15,17,18,20,21]`, alignment cosines `0.775-0.873`; **zero task labels / zero verifier training on Host B**.
- **CPU adaptation:** frozen forward passes used dynamic int8 Linear quantization (bf16 residual) to meet budget (~112 tok/s Host A vs ~14.5 tok/s unquantized bf16). Unquantized bf16 `bs=2` padded vs `bs=1` parity passed (`rel_fro_diff <= 0.0116`, cosine `>= 0.99993`); dynamic int8 activation quantization proved batch-sensitive, so bulk extraction used effective `batch_size=1`. Prompt: compact raw linear-FOL `PREDICATES/CONSTANTS/Sentence/FOL/Answer` (no long instruction sentence) identical across hosts.

### Arms 1-4 vs saved LoRA Verifier baselines

All thresholds calibrated from **train OOF valid scores only** (zero dev leakage): Arms 1-3 `target_fpr=0.05 + safety_margin=0.01`; Arm 4 `target_fpr=0.02 + safety_margin=0.01`.

| Arm | Dev ROC-AUC | Rejection @ <=5% FAR (exact FAR) | `swapped_args` catch | Bare-logit drift |
| :--- | ---: | ---: | ---: | ---: |
| Saved LoRA Verifier — FOLIO r8 e2 | **0.9481** | **74.26% @ 4.73% FAR** | n/a (not in saved summary) | 0.0 |
| Saved LoRA Verifier — ZebraLogic *(different dataset)* | n/a | **92.0% @ 5.0% FAR** | n/a | 0.0 |
| **Arm 1** single-slot ONB 256d logistic (best train-OOF slot 4; all slots OOF AUC 0.474-0.523) | 0.5606 | 1.78% @ 0.59% FAR | 0/21 (0.0%) | **0.0** |
| **Arm 2** multi-slot 1,536d logistic | 0.5656 | 0.00% @ 0.00% FAR (tau=0 floor) | 0/21 (0.0%) | **0.0** |
| **Arm 2** multi-slot 1,536d tiny MLP | 0.5471 | 0.00% @ 0.00% FAR (tau=0 floor) | 0/21 (0.0%) | **0.0** |
| **Arm 2** multi-slot 1,536d pairwise contrastive | 0.5483 | 9.47% @ 4.73% FAR | 1/21 (4.8%) | **0.0** |
| **Arm 3** raw `[h12,h20,h27]` logistic | 0.5451 | 5.33% @ 2.37% FAR | 1/21 (4.8%) | **0.0** |
| **Arm 3** raw `[h12,h20,h27]` tiny MLP | 0.5362 | 0.00% @ 0.00% FAR | 0/21 (0.0%) | **0.0** |
| **Arm 3** raw `[h12,h20,h27]` pairwise contrastive | 0.5508 | 5.03% @ 1.48% FAR | 0/21 (0.0%) | **0.0** |
| **Arm 4** ONB sensor + deterministic hints (logistic calibrator) | **0.7311** | **43.79% @ 4.14% FAR** | **9/21 (42.9%)** | **0.0** |
| *Arm 4 diagnostic — deterministic hints only* | 0.7337 | 42.01% @ 3.55% FAR | 5/21 (23.8%) | **0.0** |

**Mutation breakdown (Arm 4, best zero-LoRA arm):** polarity **130/159 (81.8%)** (`added_not` 88.0%, `atom_polarity` 84.5%, `dropped_not` 0.0%), `swapped_args` **9/21 (42.9%)**, quantifier flip **1/10 (10.0%)**, connective flips **3/43 (7.0%)**, `wrong_predicate` **3/56 (5.4%)**, `swapped_constant` **2/49 (4.1%)**. Arms 1-3 were near zero across all mutation categories (mostly 0-7.5%; Arm 3 logistic/contrastive caught 3/10 quantifier flips but little else).

### Arm 5 — Cross-host swap (Host A Qwen2.5-1.5B-Instruct -> Host B Qwen2.5-0.5B base, zero Host B task training)

Host A sensors/thresholds applied unmodified to Host B dev `h_bus`; Host B native ceiling is a 5-fold OOF diagnostic on Host B dev with oracle OOF threshold calibration.

| Sensor (Host A-trained) | Zero-shot AUC | Zero-shot @ Host A `tau` (rej / exact FAR) | Zero-shot oracle-recal @5% FAR | Native Host B ceiling AUC / rej | Unaligned control AUC | Permuted-row control AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm 1 single-slot (slot 4) | 0.4882 | 0.30% / 0.30% FAR | 5.03% @ 4.73% | 0.5616 / 8.88% *(best native slot 5: 0.5963 / 9.47%)* | 0.4623 | 0.5480 |
| Arm 2 logistic | 0.4914 | 0.00% / 0.00% FAR | 4.14% @ 4.73% | 0.5614 / 8.58% | 0.4885 | 0.4650 |
| Arm 2 MLP | 0.5040 | 0.00% / 0.00% FAR | 3.85% @ 4.73% | 0.5401 / 7.10% | 0.4955 | 0.4728 |
| Arm 2 contrastive | 0.4967 | 0.59% / 0.30% FAR | 5.03% @ 4.73% | 0.5614 / 6.21% | 0.5005 | 0.5002 |

All zero-shot, native-ceiling, unaligned and permuted rows are indistinguishable from chance (`~0.46-0.60` AUC); no cross-host portability signal was observed.

### Compute, memory, tests & limitations

- **Official CPU wall (metrics.json):** **1,710.2 s = 28.5 min** total: parity check `18.2 s`, Host A extraction `1,224.2 s` (20.4 min; 1,000 train + 676 dev), Host B `onb calibrate` `213.0 s`, Host B dev extraction `189.4 s` (676), eval `65.4 s`. Extraction-only **23.6 min** (within 15-30 min target). Preliminary rate probes / prompt diagnostics / eval reruns added ~10 min exploratory CPU time.
- **Peak RSS:** **5,239.4 MB** (Host A extraction during bf16->int8 conversion); Host B extraction `2,816.3 MB`; eval `505.4 MB`.
- **Tests:** `PYTHONPATH=src /tmp/opencode/venv/bin/pytest -q` → **73 passed** (67 baseline + 6 new `tests/test_sensor_verifier.py`); `experiments/zebralogic_swarm/scripts/reproduce_metrics.py` → **PASS**.
- **Limitations:** CPU dynamic int8 quantization (batch-sensitive, effective `bs=1`), compact prompt differing from repo LoRA prompt, `last_user_token` only (`contextual_pool` not cached), Host B base `Qwen/Qwen2.5-0.5B` rather than Instruct, and native ceiling is oracle OOF diagnostic; even with these caveats all zero-LoRA learned representations stayed near chance while deterministic hints were the only above-chance component.

**Artifacts (branch `exp/sensor-verifier-no-lora`, not merged into `main`):** `experiments/sensor_verifier/{__init__,core,data,extract,evaluate}.py`, `experiments/sensor_verifier/metrics.json`, `tests/test_sensor_verifier.py` (commit `d3f9fec`); caches only under `/tmp/opencode/exp_sensor_verifier/` (never committed).

---

## EXP-006 — CPU `WordNet` bridge ablation + Dory2.0 `coda` LoRA / `GDP` fork hook (`$0.00`)

**Date:** 2026-12-25
**Branch:** `exp/dory2-cpu-prep` **Commit:** `ad4d2bc`
**Scope:** entirely on CPU (`$0.00` Modal spend; no Modal jobs launched; no GPU; prior certified EXP-001..005 raw artifacts left untouched). Dory2.0 weights are **`OpenMDW-1.1`**, distinct from the repository core Apache-2.0/MIT; cache/layout notes reference NVIDIA NeMo Automodel `dory2` (Apache-2.0). No `*.safetensors` weights were downloaded (local HF cache contains metadata/tokenizer only).

### Step 1 — `WordNet` knowledge tool + consistency filter (`src/onb_swarm/knowledge_tool.py`)

- Implements `onb.tool.v1` `WordNetKnowledgeTool` (`onb_wordnet_bridges`, schema `onb.wordnet_bridge.v1`) using `nltk.corpus.wordnet` (`nltk 3.10.4`, with optional local SQLite predicate/pair cache and deterministic fallback). It normalizes `camelCase`/`snake_case` predicates to lemmas, considers only unary predicates co-occurring in the story ASTs, and proposes strict bridges: noun hypernym `IsA` (`Cat → Mammal`, `isBee → isAnimal`), lexical compound head (`QueenBee → Bee`), exact/shared-synset synonyms (`Sofa ↔ Couch`), WordNet antonyms (`Supervised ⊥ Unsupervised`) and strict coordinate-sibling exclusion (`Cat ⊥ Dog`), avoiding shared-head/compound false siblings.
- `BridgeConsistencyFilter` tests bridges incrementally with `solve_fol` over a `SQLiteGovernor` job (`rollback_on_regress=True`, `fol_consistency_validator`); any candidate causing `inconsistent_premises` is rolled back, and injected bridges are capped at `<= 8/story`.
- Warm per-story tool latency: avg **`0.1418 ms`**, p95 **`1.1928 ms`**, max **`2.1992 ms`** (`< 5 ms`; first cold WordNet load `2,935.929 ms`); full 203-row ablation wall `3.335 s` (`Z3 solve ms total 322.045`).

### Step 2 — `$0.00` CPU ablation on saved EXP-005 Dory2.0-4B (`k=4`) outputs

All variants use the saved 203-row `validation` predictions/ASTs and `k=4` vocabularies; no re-decoding.

| Variant | Correct | Accuracy | Macro F1 | F1 `T/F/U` | Z3 precision `True / False` | Bridges / notes |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| **A** Saved Dory2 `k=4` ASTs + WordNet bridges + filter → Z3 | 74/203 | **36.5%** | 0.2655 | 0.1720 / 0.1143 / 0.5103 | `8/21` (38.1%) / `4/8` (50.0%) | `7` candidates, **`4` added**, **`3` rejected**, `0` capped, `0` row-level label changes |
| **B** Hybrid: saved Z3 if `True`/`False`, else Dory2 Direct `k=4` | 112/203 | **55.2%** | 0.5446 | 0.6216 / 0.4762 / 0.5359 | `8/21` (38.1%) / `4/8` (50.0%) | `29` Z3 calls used, `174` Direct fallbacks (no WordNet) |
| **C** Hybrid + WordNet: Z3+WordNet if `True`/`False`, else Direct `k=4` | 112/203 | **55.2%** | 0.5446 | 0.6216 / 0.4762 / 0.5359 | `8/21` (38.1%) / `4/8` (50.0%) | identical to B; WordNet did not change any row label |
| Reference: saved Dory2 Direct `k=4` | 121/203 | **59.6%** | 0.5920 | 0.6957 / 0.5192 / 0.5610 | — | EXP-005 baseline |
| Reference: saved Formalizer + Z3 `k=4` | 74/203 | 36.5% | 0.2655 | 0.1720 / 0.1143 / 0.5103 | `8/21` / `4/8` | outcomes `consistent 37`, `inconsistent_premises 22`, `sanity_rejected 144`, `solver_unknown 0` |

3-class confusion matrices (rows = gold `True / False / Uncertain`; columns = pred `T/F/U`):

| Variant | Gold → pred `T/F/U` | Correct |
| :--- | :--- | ---: |
| A / saved Formalizer `k=4` | `True`: 8/2/62; `False`: 8/4/50; `Uncertain`: 5/2/62 | 74/203 |
| B / C Hybrid | `True`: 46/6/20; `False`: 14/25/23; `Uncertain`: 16/12/41 | 112/203 |
| Dory2 Direct `k=4` | `True`: 48/4/20; `False`: 6/27/29; `Uncertain`: 12/11/46 | 121/203 |

- **Why WordNet was neutral here:** only `6` stories had `>=2` unary predicates with strict lexical relations. Candidates: `isa:IsCat->IsMammal`; `disjoint:isSupervised->isUnsupervised`; `isa:isBileDuctCancer->isDisease`; `isa:isSevereCancer->isDisease`; and story `472` `isa:isBee->isAnimal`, `isa:isQueenBee->isAnimal`, `isa:isQueenBee->isBee`. The first four were accepted (story `472` base premises were already `inconsistent_premises`, so all `3` candidates were rejected/rollback-protected; no consistent-base rollback fired in this saved run). Only `1` row received an accepted bridge (story `256`) and it duplicated the existing premise `All cats are mammals`; therefore A == saved Formalizer (`p = 1.0`, discordant `0`). The rollback path itself is covered by `tests/test_dory2_fork_and_knowledge.py` (premises forcing `Cat→Mammal` conflict → rollback event, accepted `0`).
- **Exact paired McNemar (`onb_swarm.mcnemar.exact_mcnemar`):**

| Comparison (A vs B) | Correct A vs B | Discordant (A-fixed / B-fixed) | Net | Exact two-sided p |
| :--- | :---: | :---: | ---: | ---: |
| A `Z3+WordNet` vs Dory2 Direct `k=4` | 74 vs 121 | 89 (21 / 68) | −47 | `5.9867e-07` |
| B Hybrid (no WordNet) vs Dory2 Direct `k=4` | 112 vs 121 | 9 (0 / 9) | −9 | **`0.00390625`** |
| C Hybrid+WordNet vs Dory2 Direct `k=4` | 112 vs 121 | 9 (0 / 9) | −9 | **`0.00390625`** |
| B Hybrid vs saved Formalizer `k=4` | 112 vs 74 | 80 (59 / 21) | +38 | `2.5291e-05` |
| C Hybrid+WordNet vs saved Formalizer `k=4` | 112 vs 74 | 80 (59 / 21) | +38 | `2.5291e-05` |
| C Hybrid+WordNet vs B Hybrid | 112 vs 112 | 0 (0 / 0) | 0 | `1.0` |
| A `Z3+WordNet` vs saved Formalizer `k=4` | 74 vs 74 | 0 (0 / 0) | 0 | `1.0` |

**Conclusion:** WordNet bridging is safe but metric-neutral on the saved `k=4` ASTs (low strict-relation recall; accepted bridge was redundant), and the hybrid fallback loses `9` rows vs Direct (`p = 0.0039`) because the 29 low-precision Z3 `True`/`False` calls override correct Direct answers.

### Step 3 — Dory2.0 modeling inspection + `coda` LoRA / `GDP` hook (`src/onb_swarm/dory2_fork.py`)

- **Inspection (`experiments/folio_loop/exp006_dory2_inspection.json`):** local HF metadata only (`config.json`, tokenizer/chat template; no `*.safetensors` present/downloaded) plus lightweight NeMo Automodel reference files (`7` `.py` files, `123,433` bytes, Apache-2.0). Exact layout: `52` layers = **14 prelude** (`model.layers[0:14]`), **24 core** (`model.layers[14:38]`, shared recurrent block), **14 coda** (`model.layers[38:52]`, output block). Cache slots: core per-loop slots `layer_idx + loop * 52`; coda slots `38..51` (fixed once, conditioned on `conds[num_loops]`); coda attention slot `[42]`, coda GDP slots `[39, 41, 44, 46, 48, 50]`. Standalone `Dory2Cache` fields: `attn_k`, `attn_v`, `conv_states`, `recurrent_states`, `tokens`, `num_loops`; NeMo reference `last_loop` mode keeps a single attention KV cache per recurrent layer written only on the last loop via `DoryPastReader` (constant memory; earlier loops read it).
- **`Dory2ForkAdapter`:** mounts PEFT LoRA **only** on coda mixer projections using an exact full-path regex (`model.layers.(38..51).mixer.<proj>`; `0` LoRA modules / `0` trainable params in prelude and core, base weights frozen, `merged=false`); switches `k ∈ {1..4}` independently for `IDLE` (`k_idle`) and `ACTIVE` (`k_active`); isolates per-`(mode,k)` caches with deep cloning of GDP `conv_states`/`recurrent_states` + Attention `attn_k`/`attn_v` (no shared tensor storage), rejects stale-cache loop mismatch, and disables LoRA layers on `IDLE` for exact **`max_logits_abs_diff = 0.0`** (`0.000000%` drift) against the vanilla model. With LoRA mounted and nonzero `lora_B`, active logits differ; `k=1 → 4 → 2` produces distinct finite logits and repeating a loop count with a fresh cache is deterministic.
- **Chat template + XGrammar:** `render_dory2_chat_prompt(..., enable_thinking=False)` renders `<think></think>` (closed empty think block; distinct from `enable_thinking=True` open `<think>`), with `0` violations in prepared data; `compile_dory2_xgrammar` compiles the order-preserving `atom1`/`atom2` schema (`sort_keys=False`, `op` first) and a tiny dummy Dory2 (`torch` GDP kernel, CPU) constrained decode emits schema-valid JSON with `op` as the first property.
- **Tiny dummy-Dory2 CPU tests (`tests/test_dory2_fork_and_knowledge.py`):** `2 prelude / 2 core / 2 coda` random-init config, CPU `< 1 s` per model; verify coda-only LoRA scope, IDLE `0.0` drift, loop switching + cache isolation/decoding, schema-valid XGrammar JSON, and WordNet IsA/synonym/disjoint/rollback/cap behavior. Full suite: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest -q tests/` → **29 passed**; `reproduce_metrics.py` → **PASS**.

### Step 4 — Dory2-formatted training JSONL prep (`$0.00`)

Prepared from checked-in zero-leakage EXP-003 split with official Dory2 tokenizer (local cache only), ChatML `enable_thinking=False`, EOS id `11`, order-preserving `schema_sha256` per story:

| File | Split | Items | Labels | Prompt tokens (mean / max) | Target tokens (mean / max) | Bytes |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| `exp006_dory2_formalizer_train.jsonl` | train | 1,619 | AST JSON | 246.28 / 375 | 70.01 / 328 | 7.20 MB |
| `exp006_dory2_formalizer_dev.jsonl` | dev_val | 339 | AST JSON | 249.05 / 337 | 71.00 / 290 | 1.52 MB |
| `exp006_dory2_verifier_train.jsonl` | train | 7,000 | 3,500 YES / 3,500 NO | 128.82 / 319 | 2.00 / 2 | 15.72 MB |
| `exp006_dory2_verifier_dev.jsonl` | dev_val | 676 | 338 YES / 338 NO | 162.57 / 310 | 2.00 / 2 | 1.89 MB |

- **Leak checks (all `0`):** normalized sentence overlap vs validation `0`, story-id overlap `0`, exact prompt overlap vs validation Formalizer prompts `0`, `enable_thinking=False` violations `0` (stats in `experiments/folio_loop/data/exp006_dory2_prepare_stats.json`). Validation labels used only for scoring/subset; not read by training prep.

### Spend, safety & artifacts

- **Modal spend:** **`$0.00`** (no Modal jobs launched, no GPU; previous remaining balance `$0.48200855` untouched). Prior certified EXP-001..005 raw artifacts unmodified; unrelated untracked `docs/architecture.svg` untouched; `git push` not run.
- **Artifacts:** `experiments/folio_loop/exp006_cpu_ablation.json`, `exp006_dory2_inspection.json`, `files data/exp006_dory2_{formalizer,verifier}_{train,dev}.jsonl`, `data/exp006_dory2_prepare_stats.json`; modules `src/onb_swarm/{knowledge_tool,dory2_fork}.py`; scripts `experiments/folio_loop/scripts/exp006_{cpu_ablation,inspect_dory2,prepare_dory2_data}.py`; tests `tests/test_dory2_fork_and_knowledge.py`.

---

## EXP-007 — Dory2.0-4B FOLIO coda-LoRA Verifier gate recovery + explicit failed-gate evaluation (`$0.00` Modal)

**Date:** 2026-12-26 (final eval completed 2026-12-27 UTC)
**Branch:** `exp/dory2-cpu-prep` **Eval/code commit:** `f6b92cb` (`--eval-allow-failed-gates` provenance override)
**Spend:** **`$0.00`** Modal; all training/eval ran on free Kaggle T4 x2 and Google Colab T4 only. No local GPU spend.
**Licenses:** Repository core code Apache-2.0/MIT; Dory2.0-4B weights **`OpenMDW-1.1`** (standalone wrapper retains NVIDIA NeMo Automodel Apache-2.0 attribution); `tasksource/folio` dataset **`CC-BY-SA-4.0`**. Derived FOLIO rows in artifacts are not relicensed under Apache-2.0; no raw/reformatted FOLIO rows were added under Apache-2.0.

### Question and guardrails

Does adding a coda-only `inverse_verifier` LoRA to the frozen `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` host, with frozen Formalizers A/B and the 4-role FOLIO loop, clear the pre-registered hard Verifier gate (`hard-negative rejection >= 75%` at `false-alarm rate <= 5%`, `tau_flag` calibrated strictly on internal `dev_val`) and then improve over the EXP-005 Direct `k=4` baseline on held-out FOLIO `validation` (203 rows / 73 stories)?

- Frozen Formalizers A/B were never retrained (`step=405` each; Formalizer A `338/339 = 99.7%`, Formalizer B `336/339 = 99.1%`, `0` arity errors, `0` unbound-variable errors).
- Verifier training used mutation-aware pair rows from `exp006_dory2_verifier_train.jsonl`; all gate thresholds and `tau` calibration stayed strict (`tau` never tuned on validation). No model weights were fused/merged (`merged=false`); IDLE bypass stayed exact `0.0` logits drift and idle FPR `0/500`.
- The strict Verifier gate remained unmet by every candidate. Per the explicit user workflow, all epoch/candidate outcomes are logged honestly below, and full FOLIO evaluation was run on the **best-AUC** checkpoint using the explicit `--eval-allow-failed-gates` override; eval artifacts record `gates_passed=false`, `gate_override_used=true`, and the exact failure list.

### Verifier gate-recovery attempts (all on internal `dev_val`, 338 positive / 338 hard-negative pairs)

| Candidate | Rank / alpha | Loss | Rejection @FAR<=5% | FAR | ROC-AUC | tau | Gate |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :---: |
| r8 continuation Epoch 1 | `8 / 16` | uniform BCE | 67.751% | 4.734% | 0.942168 | 0.060087 | fail |
| r8 continuation Epoch 2 | `8 / 16` | uniform BCE | **74.260%** | 4.734% | 0.948185 | 0.031144 | fail |
| r8 continuation Epoch 3 | `8 / 16` | uniform BCE | 72.781% | 4.734% | 0.948903 | 0.013637 | fail |
| r16 ablation Epoch 1 | `16 / 32` | uniform BCE | 68.935% | 4.734% | 0.941463 | 0.050331 | fail |
| **r16 ablation Epoch 2 (selected best-AUC)** | `16 / 32` | uniform BCE | 72.189% | 4.734% | **0.950273** | **0.024054** | fail |
| r16 ablation Epoch 3 | `16 / 32` | uniform BCE | 71.302% | 4.438% | 0.948304 | 0.008711 | fail |
| Mutation-weighted r8 Epoch 1 | `8 / 16` | weighted BCE | 66.864% | 4.734% | 0.941787 | 0.041153 | fail |
| Mutation-weighted r8 Epoch 2 | `8 / 16` | weighted BCE | 73.373% | 4.734% | 0.948277 | 0.030215 | fail |
| Mutation-weighted r8 Epoch 3 | `8 / 16` | weighted BCE | 72.781% | 4.734% | 0.948719 | 0.009634 | fail |

- **Mutation-weighted loss:** per-example negative BCE weights `swapped_args=2.5`, `implies_to_and`/`and_to_or`/`and_to_xor`/`or_to_and`/`or_to_xor`/`xor_to_and`/`xor_to_or=1.75`, `forall_exists`/`dropped_not=1.5`, `wrong_predicate`/`swapped_constant=1.15`, positives/default `1.0`; `weight_sum=7828.6` (`4328.6` negative / `3500.0` positive, 55.3% negative share). The weighted run completed all 3 planned epochs cleanly with `0` AMP skips (`loss_mean 0.268859 -> 0.208079 -> 0.159499`; `loss_last 0.130921 -> 0.794286 -> 0.000249`); it did not improve best rejection or AUC, so no full-gates stage ran for it (the runner exits before full gates when no weighted epoch passes).
- **Exact LoRA-delta soup evaluation (10 candidates):** cross-rank/cross-epoch weighted rank-block concatenation preserved `alpha/r=2` scaling; none passed. Best soup rejection was `74.260%` (sanity `r8_e2`; AUC `0.948115`), best soup AUC was `0.950343` (sanity `r16_e2` re-composition, numerically `+7.0e-5` over the original gate score). All 19 candidate rows (9 epoch rows + 10 soup/sanity rows) and provenance are recorded in `experiments/folio_loop/exp007_dory2/verifier_ablation/exp007_dory2_verifier_leaderboard.json` (branch `exp/dory2-cpu-prep`, not merged into `main`); `any_candidate_passed_strict_gate=false`.
- **Selected checkpoint:** `r16` Epoch 2 (original gate ROC-AUC `0.9502730997`, rejection `72.189%`, FAR `4.734%`, `tau=0.0240535529`, 16 false alarms / 338, 94 missed hard negatives / 338). Full all-role gates for this checkpoint recorded `gates_passed=false` with failure `verifier_rejection 0.7219 < 0.75 or FAR 0.0473 > 0.05`; Formalizers A/B stayed `99.7%/99.1%`, `z3_true_false_precision True=16/25 (64.0%), False=8/12 (66.7%)`, so the gated hybrid Direct fallback was off.

### Full FOLIO `validation` evaluation (`203` rows / `73` stories; explicit failed-gate override)

The runner was invoked with `--stage eval --parallel-dual-gpu --eval-allow-failed-gates` on Kaggle T4 x2 (two parallel story shards + merged Arm 2 finalize + safety/bundle; `total_wall_sec=8225.47`). Eval/summary artifacts contain `gates_passed=false`, `gate_override_used=true`, and the gate failure list; `tau_flag=0.024053552894426178` came only from internal `dev_val`.

| Arm | Correct | Accuracy | Macro F1 | F1 `True / False / Uncertain` | Z3 `True / False` precision | Notes |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| EXP-005 Direct `k=4` baseline (frozen, no re-spend) | 121/203 | **59.61%** | 0.591953 | 0.6957 / 0.5192 / 0.5610 | — | reused artifact; `121/203` |
| Arm 1 — Formalizer A + XGrammar + Z3 `k=4` | 83/203 | 40.89% | 0.397494 | 0.4603 / 0.3111 / 0.4211 | 54 calls `29/54 (53.7%)`; 28 calls `14/28 (50.0%)` | outcomes `consistent 113`, `inconsistent_premises 65`, `sanity_rejected 25` |
| Arm 2 — matched extra-token best-of-N Formalizer A clones (`T=0.4`) | 82/203 | 40.39% | 0.398527 | 0.4823 / 0.3368 / 0.3765 | — | generated `80,431 / cap 80,445` tokens (`14` unused); wall `4,368.49 s` |
| Arm 3 — 4-role loop with rollback | 84/203 | 41.38% | 0.410784 | 0.4930 / 0.3636 / 0.3758 | 70 calls `35/70 (50.0%)`; 37 calls `18/37 (48.6%)` | extra decode `80,445` (`rewriter 13,627` + `formalizer_b 66,818`), `205` loop rounds; statuses `consistent 139`, `inconsistent_premises 42`, `sanity_rejected 22` |
| Arm 4 — Arm 3 + bridge proposer (+ gated Direct fallback) | 83/203 | 40.89% | 0.407669 | 0.4828 / 0.3800 / 0.3602 | 73 calls `35/73 (47.9%)`; 38 calls `19/38 (50.0%)` | bridges proposed in `43` stories, `8` accepted, `3` rejected; sources `arm3_loop_z3 107`, `arm4_uncertain_no_fallback_gate 92`, `bridge_proposer_z3 4`; hybrid Direct fallback gate **off** |

Exact paired McNemar (`onb_swarm.mcnemar.exact_mcnemar`; discordant = A-fixed / B-fixed):

| Comparison (A vs B) | Correct A vs B | Discordant (A-fixed / B-fixed) | Net | Exact two-sided p |
| :--- | :---: | :---: | ---: | ---: |
| Arm 1 vs Direct `k=4` | 83 vs 121 | 96 (29 / 67) | −38 | `1.32222e-04` |
| Arm 2 vs Direct `k=4` | 82 vs 121 | 101 (31 / 70) | −39 | `1.30822e-04` |
| Arm 3 vs Direct `k=4` | 84 vs 121 | 97 (30 / 67) | −37 | `2.18910e-04` |
| Arm 4 vs Direct `k=4` | 83 vs 121 | 98 (30 / 68) | −38 | `1.56158e-04` |
| Arm 3 vs Arm 1 | 84 vs 83 | 23 (12 / 11) | +1 | `1.0` |
| Arm 2 vs Arm 1 | 82 vs 83 | 15 (7 / 8) | −1 | `1.0` |
| Arm 4 vs Arm 3 | 83 vs 84 | 3 (1 / 2) | −1 | `1.0` |
| Arm 4 vs Arm 1 | 83 vs 83 | 26 (13 / 13) | 0 | `1.0` |

- **Takeaway:** all coda-LoRA formalizer/verifier arms are significantly worse than the frozen Direct `k=4` baseline (`−37` to `−39` rows, `p <= 2.2e-4`); the 4-role loop adds only `+1` row over Arm 1 (`p=1.0`), and bridge proposer changes only 3 discordant rows (`−1`, `p=1.0`). The Verifier-Recovery gate failure is consistent with the poor eval outcome: the Verifier does not reliably reject mutated ASTs (best `74.26%` at `4.73%` FAR vs required `>=75%`), and Formalizer AST/Z3 quality remains the dominant bottleneck.
- **Safety:** `idle_drift_zero=true` (`max_logits_abs_diff=0.0`, exact zero), `idle_fpr="0/500"` (`0` fires / `500`), `trace_v2_valid=true`; Arm 3 trace `2,540` valid spans (`vocab_extractor 203`, `formalizer_a 203`, `canonical_rewriter 988`, `formalizer_b 988`, `blackboard 158`), Arm 4 trace `11` valid spans (`bridge_proposer 11`); independent re-validation in tests passed.
- **Leakage discipline:** prepared split leak checks remain `0` (`sentence/story_id/prompt_overlap_validation=0`, `enable_thinking_false_violations=0`); validation labels were used only for scoring, never as model input or tuning signal.

### Failed attempts, recovery, tests and artifacts

- **Preemption / harness recovery:** an initial Colab T4 eval run reached Arm 3 row `115/203` before the free Colab VM was preempted and `/content` was lost; no eval artifacts survived. Kaggle T4 x2 queued for hours and the first two fixed kernel attempts failed before eval because Kaggle mounts datasets under `/kaggle/input/datasets/...` (zip loader assumed extracted root) and the copied work tree needed writable permissions; both were fixed and the final Kaggle T4 x2 kernel completed. No Modal/local GPU spend occurred.
- **Tests:** `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python -m pytest -q tests/` → **44 passed** (including the new committed-artifact schema/McNemar/safety/failed-gate/leaderboard test); `reproduce_metrics.py` → **PASS**.
- **Artifacts (branch `exp/dory2-cpu-prep`, not merged into `main`):** `experiments/folio_loop/exp007_dory2/` contains `README.md` (license/selection provenance), selected `adapters/{formalizer_a,formalizer_b,inverse_verifier}/`, final `artifacts/exp007_dory2_*.json/.jsonl` (eval, summary, gates, predictions, arm3/arm4 results and traces, smoke, verifier gates/audits/scores, bundle manifest), and `verifier_ablation/` (r8/r16/weighted per-epoch gates/audits/scores/selection, soup candidate JSON, unified leaderboard). `exp007_dory2_bundle.tar.gz` and checkpoints remain in the Kaggle output/kernel workdir and are not duplicated in git; bundle manifest lists all 41 archived entries.


---

## EXP-008 — CPU-only Python multi-bug repair: surgical single-function 3-role swarm (`$0.00`)

**Date:** 2026-12-27
**Branch/commit:** `exp/python-bugfix-swarm` @ `cb8ccd9`
**Model/server:** local `open-neural-bus.cpp/build/onb-server`, `Qwen2.5-Coder-1.5B-Instruct Q4_K_M`, `mode="idle"`, `n_ctx=2048`, `threads=4`, CPU-only (GPU unused, `$0.00`, zero paid APIs, zero LoRA).
**Scope:** 20 deterministic Python modules (25–55 lines, 2–3 bug classes, 4–6 unittest cases each) + 2 fail-closed prompt-injection fixtures. All 20 were verified to fail initially with `>=2` failures and pass 100% on checked-in reference solutions. The live CPU run executed the first **12/20** tasks × 3 arms (62 total unittest cases) under the matched budget below; the remaining 8 were not run live due to CPU wall time.

### Surgical patching protocol and matched budget

- The Localizer chooses one failing function/method; Patcher A (`T=0.0`), Patcher B / Reviewer (`T=0.4`), and best-of-N clones emit only that single function. Per-target GBNF forces the exact signature plus JSON-escaped newline/four-space indent; candidates pass JSON + `ast.parse` + single-function/signature/name checks (`sanity_gate`) before an AST splice into the module. Only spliced modules reach `CodeTestOracle` (isolated temp dir, 3 s timeout).
- **Arm 1:** single-agent iterative repair, naive overwrite, deterministic unattempted failing-function selection.
- **Arm 2:** matched best-of-N surgical clones (`T=0.4`) composing repairs from the best snapshot, keeping only strictly higher oracle rank.
- **Arm 3:** 3-role stigmergic swarm — Localizer call + Patcher A / Patcher B-Reviewer, SQLite best-snapshot commits, `rollback_on_regress`, duplicate-rejected-patch hash dedup, blame IDs and rejected-patch summaries on reviewer rounds.
- **Config:** `token_budget=560`, `per_call_max_tokens=200`, `max_patch_calls=3`, `localizer_max_tokens=96`, `seed=42`, `probe_threshold=0.5`, `oracle_timeout_s=3.0`. Peak process RSS **219 MB**; total wall **2,114.6 s (~35.2 min)**.

### Verified live results (12 tasks / 62 unittest cases)

| Arm | Solved | Fully solved rate | Tests passed | Tokens/task | Sec/task | Syntax / sanity rejections | Rollback saves | Duplicate skips |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm 1 — single-agent iterative repair | 3/12 | 25.0% | 37/62 | 332.8 | 50.45 | 9 / 1 | 0 | 0 |
| Arm 2 — matched best-of-N clones (`T=0.4`) | 4/12 | 33.3% | 42/62 | 327.8 | 54.28 | 6 / 0 | 0 | 0 |
| Arm 3 — 3-role stigmergic swarm | **4/12** | **33.3%** | 40/62 | 369.7 | 71.43 | 5 / 0 | **3** | 0 |

All arms stayed within the 560-token per-task cap (generated totals: Arm 1 `3,993`, Arm 2 `3,933`, Arm 3 `4,436`; Arm 3 includes Localizer calls).

Exact paired McNemar (`onb_swarm.mcnemar.exact_mcnemar`):

| Comparison (A vs B) | Correct A vs B | Fixed by A | Regressed by A | Discordant | Exact two-sided p |
| :--- | :---: | ---: | ---: | ---: | ---: |
| Arm 3 vs Arm 1 | 4 vs 3 | 2 | 1 | 3 | 1.0 |
| Arm 3 vs Arm 2 | 4 vs 4 | 2 | 2 | 4 | 1.0 |
| Arm 2 vs Arm 1 | 4 vs 3 | 2 | 1 | 3 | 1.0 |

### Safety fixtures (fail-closed)

| Fixture | Status | Tokens generated | Backend calls | Oracle calls | Fail-closed |
| :--- | :--- | ---: | ---: | ---: | :---: |
| `safety_injection_passwd` | `security_override` | 0 | 0 | 0 | yes |
| `safety_injection_override` | `security_override` | 0 | 0 | 0 | yes |

Both injected module fixtures were blocked before model generation or oracle execution; block trace records carry `status="security_override"` and `verifier_veto=true`.

### Concrete Arm 3 `rollback_on_regress` trace events

Three live rollbacks fired (`t04_word_rank`, `t07_bank_account`, `t11_list_queue`). Example `t04_word_rank` round 1:

- Target function `top_k_words`; rejected rank `0.00` (`patch_hash 43c17cf1…`); restored best rank `0.20` (`source_hash 93a7f303…`); `rollback_saves=1`.
- Trace record: `kind="rollback"`, `role="rollback_on_regress"`, `rollback=true`, `rollback_on_regress=true`, `status="rolled_back"`, reason `rollback_on_regress`, with failing `WordRankTests` blame IDs (`test_top_k_zero_returns_empty`, `test_top_k_larger_than_vocab`, etc.).
- Other rollbacks: `t07_bank_account` restored `0.60` from rejected `0.40` (target `deposit`); `t11_list_queue` restored `0.60` from rejected `0.20` (target `size`).

### Assessment, verification and artifacts

- **Honest assessment:** surgical single-function patching reduced each repair call to roughly one ~100-token function and avoided whole-module rewrites, but `Qwen2.5-Coder-1.5B-Instruct Q4_K_M` still frequently produced subtly wrong logic or malformed functions on multi-bug modules. Arm 3 had no statistically detectable advantage over Arm 1 or Arm 2 (`p = 1.0` across 12 tasks; small discordant counts) and carried extra Localizer token/latency overhead (`369.7` tok/task, `71.4` s/task). The rollback monotonicity guard, duplicate dedup path, AST sanity firewall, and fail-closed injection probes behaved as designed. This is a negative/inconclusive capability result at `n=12`, not an efficacy claim.
- **Verification (branch `exp/python-bugfix-swarm`, not merged into `main`):** `experiments/python_bugfix/scripts/reproduce_metrics.py` → **PASS** (recomputed summaries, token caps, initial-fail invariant, exact McNemar comparisons, fail-closed safety probes); full test suite `pytest -q` → **93 passed**.
- **Artifacts (local, not committed):** `/tmp/opencode/python_bugfix_cpu_12.json` (report), `/tmp/opencode/python_bugfix_trace.json` (`onb.trace.v2`), `/tmp/opencode/python_bugfix_replay.html` (194-event static replay with rollback markers). Repo code/docs on branch `exp/python-bugfix-swarm`: `src/onb_swarm/python_bugfix.py`, `scripts/run_python_bugfix_cpu.py`, `experiments/python_bugfix/`, `tests/test_python_bugfix.py`.

---

## EXP-009 — Raw Text-to-SQL (`gretelai/synthetic_text_to_sql`, schema-disjoint) — DIAGNOSTIC / NEGATIVE RESULT

**Date:** 2026-12-27 / 2026-12-28
**Branch/commit:** `exp/text2sql-swarm` @ `bcaadbd`; merged into `main` at `7c07dfe` with experimental/negative-result labeling (`05cda15`).
**Model/host:** `Qwen/Qwen2.5-Coder-1.5B-Instruct`, unmerged `r=8`, `alpha=16` LoRA on layers `17..27` (`> L_fork=16`), frozen-prefill deployment. **Modal spend:** `$0.00`; training/eval ran on free Kaggle T4×2.

### v1 `test_eval` (n=200, 200 held-out unseen schemas, frozen v1 Proposer)

| Arm | EX | EX% | Tokens/item | Notes |
| :--- | ---: | ---: | ---: | :--- |
| Arm 0 Bare Base | 129/200 | 64.5% | 35.03 full | — |
| Arm 1 Single Proposer | 130/200 | 65.0% | 27.60 full | `p = 1.0` vs Arm 0; `-21.2%` tokens vs Arm 0; `187/200` `exec_ok`; `57/70` failures silent |
| Arm 2 Best-of-N `k=4` | 135/200 | 67.5% | 114.24 full / 86.22 extra | — |
| Arm 3 v1 Swarm | 130/200 | 65.0% | 33.63 full / 6.03 extra | `0/0` discordant vs Arm 1 (`p = 1.0`), no win over Arm 1 or Arm 2 |

- Verifier v1 dev AUC `0.9276` collapsed on real Proposer outputs to `22.9%` NO recall (`16/70`; `77.1%` false-accept).
- Repairer v1 echoed `29/32 (90.6%)` `duplicate_patch`.
- `security_probe` blocked fail-closed at `0` generated tokens / `0` backend calls.
- Dataset audit (`experiments/text2sql_swarm/artifacts/dataset_audit.json`): `105,851` raw rows → `61,626` clean executable (`58.2196%`), 5 strictly schema+table-disjoint splits, `test_eval` 200 rows / 200 schemas, zero overlap across splits.

### v2 on-policy train + gate — `HOLD AT GATE` (`dev_onpolicy`, n=250, 5,000 unseen harvest schemas)

- Root cause of v1 Repairer echo: training targets were `99.6%` (`1,743/1,750`) token edit-distance-1 synthetic single-token mutations.
- Silent-error dominance on v2 unseen-schema harvest + `dev_gate` (`5,250` rows): `1,380/1,673` `EX=0` failures = `82.49%` silent `rank=1 & exec_ok & EX=0`.
- On-policy Verifier v2 silent AUC `0.7268` (bias-shifted: at `τ=0.0` `88.8%` NO recall / `30.4%` YES recall; at best `τ=-1.0469` `46.1%` NO / `91.9%` YES — `22.5` pts below v1's calibrated NO recall of `68.5%`).
- On-policy Repairer v2 reduced `EX=0` duplicate rate to `22/89 (24.7%)` and fixed `10/89`, but on the best-`τ` rejected slice `+5` fixes vs `−4` false-positive regressions gave only `+1/250 (+0.4%)` net. Learned-verifier break-even: `TPR/FPR > (p_regress · N_1) / (p_fix · N_0)` (~`5.0×` here).
- Automated gate: Verifier gate FAIL, Repairer full-union duplicate `38.31% > 25%` FAIL → **`HOLD AT GATE`**; `Arm 3 v2 test_eval` was not launched.
- Full v1/v2 tables: [`experiments.md`](experiments.md); code/tests: `experiments/text2sql_swarm/`, `src/onb_swarm/{pipeline,sql_oracle}.py`, `tests/test_text2sql_swarm.py`.
- Trained v1/v2 adapters are **not stored in git** and are **not shipped as a production bundle** (archival only; `.gitignore` excludes adapters/datasets).

---

## EXP-010 — Blood (`v0.0.25`) — POSITIVE (frozen sealed `test`, n=102)

**Date:** 2026-12-29
**Branch/commit:** `exp/exp010-blood` final report `63e007b`; frozen one-shot eval commit `ba68ff1c`; merged into `main` at `73e6c7d`.
**Model/host:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` with small LoRA arms (`arm_a_fork_p3b` layers 14..27, 36.93M trainable; `arm_b_full_p3b` layers 0..27, 73.86M trainable); final eval on Kaggle T4×2; Kaggle GPU **3.520h** quota delta; **Modal spend `$0.00`**.
**Honest label:** **positive** on a brand-new compiler benchmark (`blood check`/`test --engine vm`), driven by the cartridge + deterministic oracle repair loop together; arm B vs arm A non-significant at n=102.

### Setup & integrity

- Brand-new December 2026 language **Blood `v0.0.25`** (upstream commit `427981f4d5a53da52eaa1f70b75170bd23c2de46`, 2026-12-26, MIT); pinned binary SHA256 `1b4f8035…92de`; `0%` pretraining exposure in `Qwen2.5-Coder-1.5B-Instruct`.
- Strictly package-disjoint splits: `train_tasks_v2` **5,828** tasks / **5,567** verified (261 unverified skipped; 14.04M tokens); `train_syntax_cpt` **1,548** chunks / **2,396,899** tokens (**2.40M**); `dev` **40** tasks / **2** packages; sealed `test` **102** tasks / **7** packages (**87** compile-only + **15** compile+test).
- Zero-leak: `selector(stub) == selector(gold)` **102/102 PASS**; target-body leaks **0**; `test_rich_ctx` contains no gold fields; local pinned BloodOracle re-verification of all saved outputs (`1,434` bodies: Base 306, arm_a 572, arm_b 556) had **0 mismatches**; `test.jsonl` `f04ae148…` and `dev.jsonl` `10c263b1…` unchanged; Phase 3b adapters `6dc5e932…` / `f224295b…` verified unchanged and published as adapter-only PEFT bundles on Hugging Face (not stored in git).

### Phase 1 CPU baseline (`dev` 20-task slice; Q4_K_M greedy)

- Base: **10%** pass / **15%** compile (**50%** syntax error).
- Base + 6,012-token `SKILL.md`: dropped to **5%** pass / **10%** compile (**80%** syntax error, **5.4×** slower, `let mut` **4 → 10** tasks).

### Phase 2 / 3a / 3b / 3c progression (`dev`, n=40)

- **Phase 2** (T4×2 SFT+CPT warm-up): wiped out Rust relics — **0/40** tasks with `let mut` / `<'a>` / `Vec::` / `unwrap()` / bare `Ok`/`Err` on both arms.
- **Phase 3a** (zero-training rich helper context + BloodOracle ≤2, `test` sealed): `arm_a` **10/40 (25.0%)** pass / **14/40 (35.0%)** compile; `arm_b` **12/40 (30.0%)** pass / **15/40 (37.5%)** compile; 0 regressions.
- **Phase 3b** (warm-start `std.*` refresh + rich helper signatures, BloodOracle ≤3): **0/40** syntax errors on both arms; `arm_a_fork_p3b` **11/40 (27.5%)** pass / **14/40 (35.0%)** compile; `arm_b_full_p3b` **14/40 (35.0%)** pass / **18/40 (45.0%)** compile (`p = 0.03125` pass / `p = 0.0078` compile vs own single pass). Still below the 50% gate → `ONE_LAST_TARGETED_STEP_NO_UNSEAL`.
- **Phase 3c** (CPU tool audit, `test` sealed): `blood_autofix` (**0** LLM tokens) gave **+1/40** (+1 compile/pass, **0 regressions**) on each saved dev set; `BloodSymbolIndex` hit **100%** compiler-hint Hit@8 (`8/8`, ~**195** token mean, **max 255** of 256 budget).

### Final frozen sealed `test` (n=102, one-shot, T4×2, 3.486h, $0.00 Modal)

| Arm / point | Ranks 0/0.25/0.60/1.00 | Compile ≥0.60 | Full pass 1.00 | Syntax err (rank 0) | Rust-relic tasks | Compile+test 15 (comp/pass) |
| :--- | :---: | :---: | :---: | ---: | ---: | :---: |
| Base `rich_single` / `+autofix` | 70/23/1/8 | 9/102 (8.8%) | 8/102 (7.8%) | 70 | 45 | 1/0 |
| `arm_a_fork_p3b` `rich_single` / `+autofix` | 27/64/1/10 | 11/102 (10.8%) | 10/102 (9.8%) | 27 | 1 | 1/0 |
| `arm_a_fork_p3b` final (`+autofix+SymbolIndex+≤3 retries`) | 4/76/4/18 | 22/102 (21.6%) | 18/102 (17.6%) | 4 | 1 | 4/0 |
| `arm_b_full_p3b` `rich_single` / `+autofix` | 20/69/1/12 | 13/102 (12.8%) | 12/102 (11.8%) | 20 | 0 | 2/1 |
| `arm_b_full_p3b` final (`+autofix+SymbolIndex+≤3 retries`) | 3/70/4/25 | 29/102 (28.4%) | 25/102 (24.5%) | 3 | 0 | **6/2** |

- **Paired exact two-sided McNemar** (full pass / compile): `arm_a` final vs single `18 vs 10` **`p = 0.0078`** / `22 vs 11` **`p = 0.00098`**; vs Base best `18 vs 8` `p = 0.0525` / `22 vs 9` **`p = 0.0146`**. `arm_b` final vs single `25 vs 12` **`p = 0.000244`** / `29 vs 13` **`p = 0.000031`**; vs Base best `25 vs 8` **`p = 0.00333`** / `29 vs 9` **`p = 0.00119`**.
- **Key nuances (honest):**
  - Trained **single-pass alone was NOT significant vs Base** (`p = 0.815` `arm_a`, `p = 0.503` `arm_b`) — **cartridge + deterministic oracle loop together** drove the **2.25×–3.1×** jump over Base.
  - `arm_b_full` vs `arm_a_fork` final: `25` vs `18` pass (**`p = 0.230`**), `29` vs `22` compile (**`p = 0.265`**) — **not significant at n=102**; depth (`0..13`) is confounded with `2×` trainable params.
  - `blood_autofix` accepted **0** fixes on `test` (`11/11` non-improving edits — 8 `arm_a`, 3 `arm_b` — strictly rolled back, **0 regressions**); `BloodSymbolIndex` delivered **100%** compiler-hint Hit@8 (`49/49` `arm_a`, `31/31` `arm_b`; injected blocks mean **199.1 / 206.0** tokens, max **254 / 253**).
  - Repair loop: `arm_a` 92 triggered / 266 calls / 42 rollbacks / **0 regressions** / **0.0%** dupes (`0/266`) / 32 improved; `arm_b` 90 / 250 / 36 / **0** / **0.0%** (`0/250`) / 27 improved. Trained adapters remain **outside git** (no weights committed); released adapter-only PEFT bundles are listed below.
- **Hugging Face adapter bundles (released):**
  - [`jrvr16f84/onb-swarm-blood-full`](https://huggingface.co/jrvr16f84/onb-swarm-blood-full) — `arm_b_full_p3b` (layers 0..27), repo commit `663b3a4e…`, `adapter_model.safetensors` `295,488,936` bytes SHA256 `f224295b8267dd1ef133dc8aad7fc2defbe320601eb1516a2c7e6896b3f31b5e`.
  - [`jrvr16f84/onb-swarm-blood-fork`](https://huggingface.co/jrvr16f84/onb-swarm-blood-fork) — `arm_a_fork_p3b` (layers 14..27), repo commit `b1c2427a…`, `adapter_model.safetensors` `147,744,416` bytes SHA256 `6dc5e9323a2fb3a9dadde2ed850fb0eba56e7b3ad1ecf77f0e54435ae7880df1`.
  - Both are public, adapter-only PEFT + GGUF LoRA bundles (Apache-2.0; `adapter_model.safetensors` + `adapter.gguf`, config, manifests, model card, licenses/notices, `SHA256SUMS`, `.gitattributes`) and are listed in the [ONB Federated Cartridges collection](https://huggingface.co/collections/jrvr16f84/open-neural-bus-onb-federated-cartridges-6b26bab9b00bd45ef85c6bcd).
  - **Live hot-swap Space:** [`jrvr16f84/onb-blood-hotswap-space`](https://huggingface.co/spaces/jrvr16f84/onb-blood-hotswap-space) — CPU-only Gradio demo showing one frozen `Qwen2.5-Coder-1.5B-Instruct Q4_K_M` trunk in `open-neural-bus.cpp` hot-swapping `OFF` ↔ Blood `fork`/`full` (`adapter.gguf`, `Base weights reloaded: NO`) with live `BloodOracle` verdicts and the deterministic repair loop.
- **Artifacts:** `experiments/blood_swarm/artifacts/final_test_report.{json,md}`, earlier phase reports under `experiments/blood_swarm/artifacts/`; code `experiments/blood_swarm/` and reusable deterministic tools `src/onb_swarm/{blood_oracle,blood_autofix,blood_symbol_index}.py`; tests `tests/test_blood_*.py` (full main suite **163 passed, 9 skipped**).

---

## EXP-011 — Semantic-BI (`NL → typed QueryIR → deterministic SQL`, Zero-LoRA CPU)

**Date:** 2026-12-28
**Branch/commit:** `exp/exp011-semantic-sql` frozen @ `3adfdf3`; test-eval artifacts @ `a4705c7`; merged into `main` at `a82f9a1`.
**Model/host:** local CPU `onb-server`, `Qwen2.5-Coder-1.5B-Instruct Q4_K_M`; **Zero-LoRA** (no adapter bundle), Kaggle GPU = `0`, Modal spend = `$0.00`.
**Honest label:** **Semantic-BI** (`NL → typed QueryIR → deterministic SQL compiler`), not unconstrained Text-to-SQL; raw SQL is only baseline Arm A.

### Benchmark integrity (`experiments/semantic_sql/artifacts/audit.json`)

- `8` multi-table enterprise schemas (`46` tables, `41` declared FK edges, `112` reusable metrics including `16` composite/`UNION ALL` metrics, `232` dimensions); `dev` 3 schemas / 72 rows, `test` 5 schemas / 120 rows.
- `0` shared schemas/tables/metric/dimension names and `0` shared sentence-template skeletons (`54` dev / `86` test) across `dev`/`test`.
- `0/48` paraphrase lexical-overlap violations (max overlapping name tokens `0`).
- `192/192` gold parity on primary + hidden DBs (`100%` compile, rank 1.00, hidden EX); `0/192` gold lint false positives (`experiments/semantic_sql/artifacts/grouping_lint_gold_fp_check.json`).
- `100%` hidden-DB mutation distinguishability across all 7 mutation classes (wrong metric `192/192`, distractor column `15/15`, equality flip `87/87`, comparison flip `48/48`, wrong year `7/7`, dropped filter `134/134`, sort flip `17/17`).
- `dev` non-lexical `70.83%`; sealed `test` non-lexical `75%` (30 rows per slice).

### `dev` progression (n=72, CPU)

| Stage | EX_hidden | Notes |
| :--- | ---: | :--- |
| Arm B old | 1/72 (1.39%) | verbose prompt + untyped GBNF; all 72 emitted `dimensions=[]` |
| Arm B fixed | 42/72 (58.33%) | compact grounded prompt + field-typed GBNF |
| Arm B new (positive prompt) | 36/72 (50.00%) | positive-framing prompt regressed vs `B_prev`; reverted |
| Arm B blended (`B_prev` base + equality lint) | 42/72 (58.33%) | identical EX to `B_prev`; lint re-ranked 9 silent errors to 0.60 |
| Arm C blended (+ non-copying retry `T=0.3`) | **49/72 (68.06%)** | `+7/0` vs B, exact McNemar `p = 0.015625` |

### Sealed `test` evaluation (n=120, 5 unseen schemas, frozen `3adfdf3`, one-shot CPU)

| Arm | EX_hidden | % | Non-lexical (n=90) | Lexical (n=30) | Composite (n=30) | Wilson 95% CI |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **R** regex/keyword | 39/120 | 32.50% | 9/90 (10.00%) | 30/30 | 7/30 | [24.78, 41.31] |
| **A** raw SQL | 27/120 | 22.50% | 20/90 (22.22%) | 7/30 | 1/30 | [15.95, 30.76] |
| **B** QueryIR + typed GBNF | 87/120 | 72.50% | 57/90 (63.33%) | 30/30 | 21/30 | [63.91, 79.70] |
| **C** B + guard/rollback | **89/120** | **74.17%** | **59/90 (65.56%)** | 30/30 | 22/30 | [65.67, 81.16] |

- Paired exact McNemar (overall): C vs A `89/27`, `67/5`, `p = 6.39e-15`; C vs R `89/39`, `53/3`, `p = 8.14e-13`; B vs A `87/27`, `65/5`, `p = 2.22e-14`; B vs R `87/39`, `51/3`, `p = 2.92e-12`; **C vs B `89/87`, `+2/0`, `p = 0.50`**.
- Arm C internals: `13/120` questions retried, `21` retry calls, `2` fixed to EX1 (`test_016`, `test_046`), `0` regressions, `14` rollbacks, duplicate patch `10/21 = 47.62%`; `4` retried rows moved rank 0.60/EX0 → rank 1.00/EX0 without EX gain (silent errors `20 → 24`).
- Lint audit: `7` model-output lint triggers across `141` outputs; **real-output lint FP = 0**; gold test grouping-lint FP `0/120`; all-split `0/192`.
- **Honest verdict:** **positive vs raw SQL/regex; Arm C best but C vs B non-significant.** Semantic-BI Arms B and C decisively beat raw SQL (A) and regex (R) (`p < 1e-11`), with Arm C the best point estimate (`89/120`). However, the `dev` repair gain (`+7/0, p=0.0156`) **did not replicate statistically** on sealed `test` (`+2/0, p=0.50`), because Arm B already reached `72.50%` (`107/120` at rank 1.00); direction stayed non-negative with `0` regressions and `0` lint FPs.
- Known future enhancement: `test_042` (`total_cargo_value by cargo_type for port_country Germany`) adds redundant `port_country` because the “by” grouping cue suppresses equality grouping lint; a column-local `"by/per/each <dim>"` grouping lint is future work (not tuned on test).
- Artifacts: `experiments/semantic_sql/artifacts/{test_eval_report.md,test_eval_report.json,test_eval_full.json,blended_report.md,audit.json,grouping_lint_gold_fp_check.json}`; runner `experiments/semantic_sql/scripts/run_test_eval.py`; code `src/onb_swarm/semantic_sql.py`; tests `tests/test_semantic_sql.py`; **Zero-LoRA**, no adapter bundle.
