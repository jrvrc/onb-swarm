# Experiments — EXP-009 Detail

> Canonical cross-experiment summary table and EXP-011 Semantic-BI results live in [`EXPERIMENTS.md`](EXPERIMENTS.md); this file keeps the detailed EXP-009 v1/v2 record referenced by `experiments/text2sql_swarm/README.md`.

## General Rules / Laws Observed

### Capability Floor (≥ ~50%)
Below 50% single-pass, compound errors drown verifiers (Python bug-fix 1.5B).

### Error Observability (Non-Silent Oracle)
In Text-to-SQL, **82.5%** of all 5,250 unseen-schema failures are silent `exec_ok` wrong-result queries (just like FOLIO's silent `sat`/`Uncertain`).
- Observed: 1,380 / 1,673 EX=0 failures = **82.49%** silent `rank=1 & exec_ok & EX=0` on the v2 unseen-schema harvest + `dev_gate` pool.

### Break-Even Law for Learned Verifiers
When the oracle is silent and you rely on a learned Verifier, net Swarm gain requires:

**TPR / FPR > (p_regress · N_1) / (p_fix · N_0)**

- **5.0× here**, leaving only **~+0.4% headroom**.

---

## EXP-009 — Text-to-SQL Swarm (Qwen2.5-Coder-1.5B-Instruct)

### Status Summary
- **v1:** complete and preserved. `test_eval` PASS; verifier/repairer trained on synthetic mutations; Repairer collapsed to echo (`29/32 = 90.6%` `duplicate_patch`).
- **v2:** on-policy harvest + Verifier v2 + Repairer v2 trained and evaluated on `dev_onpolicy`; **`HOLD AT GATE`** — `Arm 3 v2 test_eval` was **not launched**.
- **Modal spend:** `$0.00`.
- **Frozen v1 Proposer kept unchanged:** SHA256 `1868a869b22e1da04e984fe13c238109b984a536347635e00ef0706f266279ca`.

---

## v1 Reference Baselines (`test_eval`, n=200, frozen v1 Proposer)

| Arm | EX | EX% | Tokens/item | Notes |
|---|---:|---:|---:|---|
| Arm 0 Bare Base | 129/200 | 64.5% | 35.03 full | — |
| Arm 1 Single Proposer | 130/200 | 65.0% | 27.60 full | 187/200 `exec_ok`; 57/70 failures silent |
| Arm 2 Best-of-N k=4 | 135/200 | 67.5% | 114.24 full / 86.22 extra | — |
| Arm 3 v1 Swarm | 130/200 | 65.0% | 33.63 full / 6.03 extra | 0/0 discordant vs Arm 1 |

- v1 Verifier on real `test_eval`: **22.9% NO recall (16/70)**, **77.1% false-accept**.
- v1 Repairer: **29/32 (90.6%) `duplicate_patch`**.
- v1 Repairer echo root cause: training JSONL had 1,750 examples, 0% normalized identity but **99.6% token edit distance = 1** and **100% ≤ 2**, all sharing the same first token; synthetic single-token mutations (`wrong_table 897`, `syntax_break 549`, `wrong_column 156`, `wrong_group_by 58`, `flipped_comparison 51`, `wrong_aggregate 39`) with no real on-policy failures. The model learned prompt-copying/tiny synthetic token mapping and echoed real Proposer failures.

---

## EXP-009 v2 Run — `onb-swarm-exp009-v2-train`

| Item | Value |
|---|---|
| Kernel | `jrvrc123/onb-swarm-exp009-v2-train` (private, T4×2) |
| Status | `COMPLETE` (`2026-12-27T22:51:47Z` → `2026-12-27T23:16:12Z`, 1565.3s / 26.1 min) |
| Stage times | harvest 620.0s, train 455.0s, gate 390.0s |
| Commit | `bcaadbd98af41f08b64fac0dc4b74f6187cafdbf` (`exp/text2sql-swarm`) |
| Outputs | `/home/vm/.cache/exp009_v2_kaggle_out/exp009_text2sql_v2/out_v2/` |
| Adapters v2 | `/home/vm/.cache/exp009_v2_kaggle_out/exp009_text2sql_v2/adapters_v2/{verifier,repairer}/` |
| Harvest dataset | `jrvrc123/onb-exp009-v2-harvest-pool` (private, 5,000 rows, 11 MB) |
| Full report | `/home/vm/.cache/exp009_v2_morning_report.md` |

### On-Policy Harvest Yield (unseen schemas, seed `20261227`)

| Split | n | EX=1 | EX=0 | silent `rank=1 & exec_ok & EX=0` | oracle/rank<1 EX=0 | tok/item |
|---|---:|---:|---:|---:|---:|---:|
| Harvest pool | 5,000 | 3,416 (68.32%) | 1,584 (31.68%) | 1,301 (82.13% of EX=0) | 283 (17.87%) | 29.43 |
| `dev_gate` on-policy | 250 | 161 (64.40%) | 89 (35.60%) | 79 (88.76% of EX=0) | 10 (11.24%) | 28.80 |
| **Combined** | **5,250** | **3,577 (68.13%)** | **1,673 (31.87%)** | **1,380 (82.49% of EX=0)** | **293 (17.51%)** | **29.40** |

Harvest-pool EX=0 composition: `exec_ok 1,301` (silent rank 1.0), `empty_result 91`, `runtime_error 180`, `syntax_error 10`, `unsafe_sql 2`.

**Zero-schema-leakage overlap audit:** 5,000 unique schema signatures / 5,000 unique table signatures; **0 shared schemas / 0 shared tables** against all six v1 splits (`train_proposer`, `train_verifier`, `train_repairer`, `dev_gate`, `dev_verifier`, `test_eval`) — confirmed at prepare and kernel startup. Candidate pool: 105,851 audited → 61,626 clean executable → 7,450 v1-excluded unique signatures → 38,425 unseen rows → selected 5,000 unique unseen schemas/tables.

### Training Health & Integrity (Proposer NOT retrained)

| Check | Verifier v2 | Repairer v2 |
|---|---:|---:|
| Rows | 3,500 (1,750 YES / 1,750 NO) | 1,584 (all real Proposer EX=0) |
| Recipe | 3,150 on-policy real + 350 synthetic hard NO; NO = 1,301 silent `exec_ok` + 99 oracle failure + 350 synthetic (74.34% of NO silent) | 1,301 silent `exec_ok` + 283 oracle error; 0 verbatim echo |
| Steps / optimizer steps | 1,750 / 438 | 792 / 198 |
| LoRA / dtype | r=8, α=16, layers 17–27, float16, prefill off | same |
| AMP | init 128 → final 128, floor 1.0, **0 skips** | same |
| Nonfinite events | 0 | 0 |
| Loss start / final / best / mean | 0.2581 / 0.3381 / 0.0149 / 0.2989 | 0.7451 / 0.3792 / 0.1028 / 0.3639 |
| Grad norm min–max–last | 0.0567–5.5229–0.8681 | 0.2309–1.1590–0.5234 |
| Peak VRAM alloc/res | 2,013.6 / 2,118 MB | 2,124.6 / 3,092 MB |
| Adapter integrity | 44 tensors (22 A + 22 B), 428,032 params, finite/nonzero, delta L2 3.1068 | 44 tensors, 428,032 params, finite/nonzero, delta L2 3.0843 |
| IDLE drift / prefill parity | 0.0% / 0.0 | 0.0% / 0.0 |
| SHA256 (`adapter_model.safetensors`) | `a32b24ec5f7aff02132b3dfdefbcbfa290917ae57ad1f4de6aaa07f65c928f88` | `6cbab592feb147e2a8a748759be8c0891b090b509f6f520b77629ccc0d2ca05b` |
| `train_v2_report.passed` | true (`gate_failures: []`) | — |

Harvest batch parity: both shards matched sequential greedy (batch size 16, used_batch=true). Repairer gate batch parity matched (v1/v2, batch 8, used_batch=true).

### `dev_onpolicy` Gate — Verifier v1 vs v2

`n=250`: 161 EX=1 YES / 89 EX=0 NO; silent subset `n=240`: 161 YES + 79 silent NO. Score = first-continuation-token `logit_gap = logit(YES) − logit(NO)`; accept if `gap ≥ τ` (τ=0 ⇔ `p_yes ≥ 0.5`).

| Metric | v1 τ=0.0 | v2 τ=0.0 | v1 best τ=2.5625 | v2 best τ=−1.046875 |
|---|---:|---:|---:|---:|
| Overall ROC AUC | 0.6967 | **0.7378** | — | — |
| Silent-error ROC AUC | 0.6866 | **0.7268** | — | — |
| NO recall | 0.2472 | 0.8876 | **0.6854** | **0.4607** |
| YES recall | 0.9503 | **0.3043** | 0.6335 | **0.9193** |
| False-accept rate | 0.7528 | 0.1124 | 0.3146 | 0.5393 |
| Rejection rate | 0.1200 | 0.7640 | 0.4800 | 0.2160 |
| Balanced accuracy | 0.5988 | 0.5960 | 0.6595 | 0.6900 |
| Youden J | 0.1975 | 0.1920 | 0.3189 | 0.3799 |
| p_yes threshold | 0.5000 | 0.5000 | 0.9284 | 0.2598 |
| Silent reject recall | 0.2405 | 0.8734 | 0.6709 | 0.4557 |
| Oracle-error reject recall | 0.3000 | 1.0000 | 0.8000 | 0.5000 |

Finding: v2 ranks better (AUC +4.1 pts; silent +4.0 pts) but has a large negative logit-gap bias (mean gap: YES −0.32 / NO −1.03). At τ=0 it rejects 76.4% of queries with only 30.4% YES recall; at calibrated best τ it gets 91.9% YES recall but only 46.1% NO recall, which is **22.5 pts below v1's calibrated 68.5%**.

### `dev_onpolicy` Gate — Repairer v1 vs v2

Feedback channels exactly matched: real Oracle error string for `rank<1`; exact constant `Verifier rejected this query...` for `rank==1 exec_ok`. Repairer gate union = 89 dev EX=0 failures + v2-rejected rows (201 unique).

| Subset | Version | n | `duplicate_patch` | Substantive edits | EX 0→1 fixes | Rank upgrades | EX 1→0 regressions |
|---|---|---:|---:|---:|---:|---:|---:|
| All EX=0 failures | v1 | 89 | 76 (85.39%) | 13 (14.61%) | 2 (2.25%) | 1 | 0 |
| | v2 | 89 | **22 (24.72%)** | 67 (75.28%) | **10 (11.24%)** | 3 | 0 |
| v2-rejected @ best τ | v1 | 54 | 42 (77.78%) | 12 (22.22%) | 2 (3.70%) | 0 | 0 |
| | v2 | 54 | **11 (20.37%)** | 43 (79.63%) | **5 (9.26%)** | 0 | 4 (FP 4/13 = 30.77%) |
| v2-rejected @ τ=0 | v1 | 191 | 175 (91.62%) | 16 (8.38%) | 2 (1.05%) | 1 | 1 (FP 1/112) |
| | v2 | 191 | **73 (38.22%)** | 118 (61.78%) | **9 (4.71%)** | 3 | **26 (FP 26/112 = 23.21%)** |
| Full repairer-gate union | v1 | 201 | 184 (91.54%) | 17 (8.46%) | 2 (1.00%) | 1 | 1 |
| | v2 | 201 | **77 (38.31%)** | 124 (61.69%) | **10 (4.98%)** | 3 | **26 (12.94%)** |
| Best-τ rejected EX=0 invalid only | v2 | 41 | 8 (19.51%) | 33 (80.49%) | 5 (12.20%) | 0 | 0 |
| Best-τ rejected EX=1 FP only | v2 | 13 | 3 (23.08%) | 10 (76.92%) | 0 | 0 | 4 (30.77%) |

Finding: v2 breaks verbatim echo collapse (substantive edits 8% → 62–80%; EX 0→1 fixes 2 → 10), but duplicate rate on the full union is still 38.31% (>25%) and it regresses 26/112 verifier false positives at τ=0.

### Automated Gate Decision — `HOLD AT GATE`

| # | Condition | Result |
|---|---|---|
| 1 | Training & integrity clean | **PASS** |
| 2 | Verifier v2: silent AUC ≥ 0.65; real NO recall ≥ +15 pts above v1 on `dev_onpolicy`; YES recall ≥ 0.60 | **FAIL** — τ=0: YES recall 30.43% fails; best τ: NO recall −22.47 pts vs v1 fails |
| 3 | Repairer v2: `duplicate_patch ≤ 25%` AND EX 0→1 fixes > 0 | **FAIL** — full union 38.31% > 25%; all-EX=0 subset 24.72% (borderline pass) with 10 fixes |
| 4 | Remaining GPU quota ≥ 10.0h | **PASS** (`22.47h`) |

**Decision:** `HOLD` — do **NOT** run `Arm 3 v2 test_eval`. No evaluator kernel submitted; no blind GPU retry.

### Representative Repairer Examples (`dev_onpolicy`)

1. **Silent EX 0→1 win — id `28591`**: Proposer `SELECT program_name, country FROM fw_programs WHERE country IN ('Germany','Japan');` (silent wrong result) → v1 echoed; v2 repaired to `SELECT program_name FROM fw_programs WHERE country IN ('Germany','Japan');` → **EX 1**. (v2 verifier gap for repaired SQL: −0.156, below τ=0.)
2. **FP regression — id `47327`**: correct Proposer `SELECT 'cargo' AS table_name, COUNT(*) AS vessel_count FROM cargo UNION ALL SELECT 'vessel_safety' AS table_name, COUNT(*) AS vessel_count FROM vessel_safety;` rejected by v2 verifier (`gap −1.703`) → v2 repairer rewrote to `SELECT COUNT(*) FROM cargo UNION ALL SELECT COUNT(*) FROM vessel_safety;` → **EX 0** (lost literal labels); v1 echo kept EX 1.
3. **Residual echo — id `1762`**: Proposer `SELECT MAX(revenue) FROM australian_agencies WHERE country = 'Australia' AND year = 2022;` vs gold `year = 2021`; v1 and v2 both echoed → EX 0.

### Quota, Spend & Isolation
- Kaggle GPU quota before v2 train: `22.92h` remaining; after: **`22.47h` remaining** (`+0.45h` used / 26.1-min kernel).
- Modal spend: **$0.00**.
- v1 outputs/adapters untouched; v1 Proposer SHA256 verified unchanged.
- EXP-010 Blood worktree/branch/kernels untouched.
