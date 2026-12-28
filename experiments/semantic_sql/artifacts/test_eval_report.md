# EXP-011 (Semantic-BI) — Frozen Sealed `test` Evaluation (n=120, CPU, One-Shot)

**Label:** Semantic-BI (`NL → typed QueryIR → deterministic SQL compiler`), not unconstrained Text-to-SQL.
**Frozen code/data:** `exp/exp011-semantic-sql` @ `3adfdf3` (zero test-split tuning).
**Scope:** CPU only (`onb-server`, Qwen2.5-Coder-1.5B-Instruct Q4_K_M, read-only GGUF). **Zero-LoRA** (no adapter bundle needed). Kaggle GPU = `0`; Modal spend = `$0.00`; no Phase-2/LoRA/cartridge training.
**Test split:** 120 rows across 5 unseen schemas (`projects_hr`, `logistics_cargo`, `healthcare_appointments`, `university_enrollments`, `support_tickets`); 30 rows per slice; **non-lexical combined n=90**.
**Provenance hashes (verified before run):**
- `src/onb_swarm/semantic_sql.py` = `cd3ae7be4491dcba86acdbe21dbffe2591a3e22213edda529b35064fc95044b6`
- `artifacts/test.jsonl` = `f88b3f1ce3db4740c6c0b1c7b01faec3d823c044c3f0696b1f8665fdd1d8cee7`
- `artifacts/schemas.json` = `669b22df51da3ea39645f79a5ba3c370dab533e8702509e268a7f1063c914181`
- All primary/hidden DB hashes are recorded in `test_eval_report.json`; `gold_ir`/`gold_sql`/schemas/DBs unchanged.
**Evaluation protocol:** `EX_hidden` scored on hidden fixture DBs; Arm C's oracle/rollback sees only the primary DB. Ordered rows if gold IR has `order_by`, else unordered multiset.

---

## 1. Main 4-Arm Results (all 120 test rows, single pass)

| Arm | EX_hidden | % | Wilson 95% CI | Ranks 0.00 / 0.25 / 0.60 / 1.00 | Silent errors | Tokens/task | Wall s/task |
|---|---:|---:|---:|---|---:|---:|---:|
| **R** regex/keyword baseline | 39/120 | 32.50% | [24.78, 41.31] | 0 / 28 / 22 / 70 | 34 | 0.00 | 0.003 |
| **A** raw Text-to-SQL | 27/120 | 22.50% | [15.95, 30.76] | 0 / 0 / 49 / 71 | 44 | 66.81 | 8.490 |
| **B** frozen B_prev QueryIR + typed GBNF | 87/120 | 72.50% | [63.91, 79.70] | 0 / 1 / 12 / 107 | 20 | 41.25 | 15.753 |
| **C** B + guard retries + `rollback_on_regress` | **89/120** | **74.17%** | [65.67, 81.16] | 0 / 0 / 7 / 113 | 24 | 53.36 | 19.151 |

- Total wall for all 4 arms on 120 rows: **3,320.582 s** (`2026-12-28T10:11:15Z` → `11:06:35Z`).
- Silent error = `rank >= 1.00` and `EX_hidden == 0`.
- C reduces catches at rank 0.60 (from 12 to 7) but increases silent failures 20 → 24: 4 retried rows moved from caught rank 0.60/EX0 to rank 1.00/EX0 without becoming correct (plus 2 rows repaired to EX1).

---

## 2. Per-Slice Breakdown (`EX_hidden`, k/n and %)

| Slice (n) | R regex | A raw SQL | B QueryIR | C guard |
|---|---:|---:|---:|---:|
| `lexical` (30) | 30/30 100.00% | 7/30 23.33% | 30/30 100.00% | 30/30 100.00% |
| `paraphrase_synonym` (30) | 0/30 0.00% | 14/30 46.67% | 15/30 50.00% | 15/30 50.00% |
| `negation_and_distractor` (30) | 2/30 6.67% | 5/30 16.67% | 21/30 70.00% | 22/30 73.33% |
| `composite_multihop` (30) | 7/30 23.33% | 1/30 3.33% | 21/30 70.00% | 22/30 73.33% |
| **Non-lexical combined (90)** | **9/90 10.00%** | **20/90 22.22%** | **57/90 63.33%** | **59/90 65.56%** |

---

## 3. Paired Exact Two-Sided McNemar

| Comparison (X vs Y) | Overall X/Y | X-only / Y-only | Exact p | Non-lexical X/Y | X-only / Y-only | Exact p |
|---|---:|---:|---:|---:|---:|---:|
| **C vs B** | 89 vs 87 | 2 / 0 | **0.5** | 59 vs 57 | 2 / 0 | **0.5** |
| **C vs A** | 89 vs 27 | 67 / 5 | **6.39e-15** | 59 vs 20 | 44 / 5 | **7.60e-09** |
| **C vs R** | 89 vs 39 | 53 / 3 | **8.14e-13** | 59 vs 9 | 53 / 3 | **8.14e-13** |
| **B vs A** | 87 vs 27 | 65 / 5 | **2.22e-14** | 57 vs 20 | 42 / 5 | **2.46e-08** |
| **B vs R** | 87 vs 39 | 51 / 3 | **2.92e-12** | 57 vs 9 | 51 / 3 | **2.92e-12** |

---

## 4. Arm C Internals

| Metric | Value |
|---|---:|
| Questions with retries (`retries_triggered`) | 13/120 |
| Total `retry_calls` | 21 |
| **`fixed_to_ex1`** | **2** (`test_016`, `test_046`) |
| **Regressions** (`EX 1 → 0`) | **0** |
| `rollbacks_fired` | 14 |
| Duplicate patch attempts | 10/21 = **47.62%** |
| Attempt-count distribution | `{1: 107, 2: 5, 3: 8}` |
| Selected-attempt distribution | `{0: 113, 1: 6, 2: 1}` |

Retry-attempt outcome detail: 7 selected retries → 2 fixed to `EX_hidden=1` (`test_016`, `test_046`); 5 selected retries remained `EX_hidden=0` (`test_010`, `test_032`, `test_082`, `test_088` reached rank 1.00 wrong; `test_116` improved rank 0.25 → 0.60 wrong). The other 14 retry calls were rolled back by `rollback_on_regress`.

### Lint triggers & real-output lint FP check

| Check | Value |
|---|---:|
| Arm B initial `lint_error` outputs | 5 (`redundant_dimension_with_equality_filter`: 2; `missing_numeric_value`: 3) |
| Arm B initial grouping-lint catches | 2/2 EX0, **0 FP** |
| Arm C retry `lint_error` outputs | 2 (both `test_007` grouping lint, EX0) |
| Total model-output lint triggers (141 model outputs checked: B initial + retries) | 7 |
| **Real-output lint FP** (`lint_error` output with `EX_hidden=1`) | **0** |
| Total grouping-lint triggers on model outputs | 4 (all EX0) |
| Grouping-lint real-output FP | **0** |
| C-selected `lint_error` outputs | 1 (`test_007`, EX0); 1/1 EX0 catch, **0 FP** |
| Gold-IR grouping-lint FP on test (n=120) | **0/120** |
| Gold-IR grouping-lint FP across all splits (n=192, saved check) | **0/192 (0.00%)** |

Note: Arm R (deterministic regex baseline, not a model output) had 3 `lint_error` rows with `EX_hidden=1` (`missing_numeric_value` from dropped `HAVING` clauses); its oracle flag was a true missing-threshold violation, and EX happened to match on the hidden DB. No LLM-generated output was ever flagged as a lint error while being `EX_hidden=1`.

---

## 5. Three Concise `test` Examples

### Example 1 — Arm C win over B (`test_016`, negation_and_distractor, projects_hr)
- **Q:** *What is total_employee_count for department_name not equal to 'Finance' and location_city Berlin?*
- **B:** emitted `dimensions: ["department_name", "location_city"]` with `filters: [department_name != 'Finance', location_city = 'Berlin']` → grouped by both filter fields; oracle **rank 0.60** with `redundant_dimension_with_equality_filter:location_city`, `EX_hidden=0`.
- **C:** retry attempt 1 removed dimensions → `dimensions: []`, same filters → **rank 1.00, `EX_hidden=1`** (repair, 1 retry, 0 rollbacks).

### Example 2 — Non-lexical win over R and A (`test_015`, negation_and_distractor, projects_hr)
- **Q:** *What is active_employee_count by role_level excluding department_name 'Finance'?*
- **R:** added `department_name` to dimensions/grouping (`GROUP BY department_name, role_level`) → `EX_hidden=0`.
- **A:** `SELECT role_level, COUNT(*) ... WHERE status='active' AND department_name != 'Finance'` — references `department_name` without the required join and counts rows instead of distinct active employees → `EX_hidden=0`.
- **C (same as B):** `dimensions: ["role_level"]`, filter `department_name != 'Finance'` → exact join + conditional distinct count → **rank 1.00, `EX_hidden=1`**.

### Example 3 — Remaining silent failure (`test_042`, composite_multihop, logistics_cargo)
- **Q:** *What is total_cargo_value by cargo_type for port_country Germany?*
- **Gold:** `total_cargo_value` grouped only by `cargo_type` with `ports.country = 'Germany'`.
- **B/C:** emitted `dimensions: ["cargo_type", "port_country"]` plus filter `port_country = 'Germany'`; SQL adds `GROUP BY port_country` → extra dimension splits rows. Because the question contains a grouping cue (`by cargo_type`), the equality-filter grouping lint did not fire; oracle **rank 1.00 (silent), `EX_hidden=0`**, no retries; R and A also `EX_hidden=0`.

---

## 6. Verdict vs `dev`

- **`dev` (n=72):** C `49/72 = 68.06%` vs B `42/72 = 58.33%`, +7 gains / 0 losses, exact McNemar **p = 0.015625**.
- **Unseen sealed `test` (n=120):** C `89/120 = 74.17%` vs B `87/120 = 72.50%`, **+2 gains / 0 losses, exact McNemar p = 0.5**.
- **Honest conclusion:** the large `dev` Arm C repair advantage (`+7/0, p=0.0156`) **did not replicate statistically** on the unseen `test` split. Direction stayed non-negative (2 repairs, 0 EX regressions), but the improvement was only **+2 rows (1.67 pts, p=0.5)**, while 4 retried rows were upgraded from caught rank 0.60 errors to silent rank 1.00 errors without EX gain. The frozen Semantic-BI QueryIR arms B and C still vastly outperform raw SQL (A) and regex (R) on overall and all non-lexical slices (`p < 1e-11`), and the grouping lint had **0 real-output false positives** on model outputs and **0/192 gold IR false positives**.
- **No test tuning or Phase-2 training was performed.**

## 7. Constraints / Isolation
- CPU only; **Kaggle GPU = 0**; **Modal spend = $0.00**.
- Frozen `semantic_sql.py`, prompt, typed GBNF, grouping lint, repair prompt, retry `T=0.3`, schemas, DBs, `gold_ir`/`gold_sql` unchanged (hashes above).
- `EXP-010` Blood worktree/branch untouched.
- No large binaries/DBs/caches added; checkpoint JSONL removed before commit.
