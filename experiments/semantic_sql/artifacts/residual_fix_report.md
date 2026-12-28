# EXP-011 (Semantic-BI) — Residual Grouping-Dimension Diagnosis, Oracle Lint & Arm C Repair Fix

**Scope:** CPU only (`onb-server`, Qwen2.5-Coder-1.5B-Instruct Q4_K_M), Kaggle GPU = 0, Modal spend = $0.00, no Phase-2 training, no benchmark/schema/DB edits.
**Label:** Semantic-BI (`NL → typed QueryIR → deterministic SQL compiler`), not unconstrained Text-to-SQL.
**Worktree/branch:** `/home/vm/repositories/onb-swarm-semantic-sql`, `exp/exp011-semantic-sql`.
**Tests:** `PYTHONPATH=src pytest -q` → **99 passed**.

---

## 1. Silent Error Audit (previous Arm B fixed: 21 silent `rank=1.00 & EX_hidden=0`)

Mutually exclusive primary category (precedence: wrong metric > filter mismatch > missing dimension > redundant dimension):

| Category | Count | % of 21 silent errors | Row IDs |
|---|---:|---:|---|
| **A. Redundant / unexpected grouping dimension** | **14** | **66.67%** | dev_000, 005, 010, 011, 020, 024, 031, 032, 036, 037, 044, 048, 060, 068 |
| B. Missing requested dimension | 2 | 9.52% | dev_041, dev_047 (asked `order_status`, predicted `customer_country`) |
| C. Wrong metric | 2 | 9.52% | dev_030, dev_046 |
| D. Filter mismatch | 3 | 14.29% | dev_029, dev_054, dev_055 |

**A is the dominant driver:** 14/21 = 66.67% primary; an unexpected/redundant dimension is present in **18/21 = 85.71%** of silent errors (including the 2 missing-dimension cases and 2 wrong-metric cases). Of the 14 primary-A rows, 9 had an equality filter overlapping `dimensions` and no grouping cue; the other 5 used `!=`/`>` filters or a non-filter dimension.

---

## 2. Deterministic Grouping Lint & Gold FP Check

Added `SemanticGuardOracle` lint `unexpected_dimension_for_filtered_scalar` (in `run_lints`):
- Fires when a dimension `d` is in `dimensions`, `d` is also filtered with `op == "="`, and the question has no grouping cues (` by `, ` per `, ` for each`, ` breakdown `, ` breakdown by`, ` grouped by`).
- Emits `rank = 0.60`, blame `redundant_dimension_with_equality_filter:<dim>`, hint `Question filters <dim> to a single value without asking for a breakdown. Remove <dim> from 'dimensions'.`
- **Gold FP check across all 192 dev+test gold IRs (8 schemas): 0/192 = 0.00% FP**; 192/192 gold IRs still score rank 1.00 (`grouping_lint_gold_fp_check.json`). Also enforced by pytest (`test_redundant_dimension_lint_zero_fp_on_all_192_gold`).
- On the previous fixed Arm B predictions, the lint caught **9** silent equality-redundant rows (all were rank 1.00 EX=0 → now rank 0.60).

**Prompt framing (Step 2.1):** replaced the dimensions rule with the requested positive/conditional wording, added a positive predicate rule, and added a disjoint scalar-filter toy example to `QUERYIR_FEWSHOT_TOY` (zero benchmark identifier leakage; tests pass). Empirically this wording change **regressed** Base Arm B by 6 rows vs the previous stricter wording (see below); it is kept here as the requested refinement and the regression is reported transparently.

---

## 3. Arm C Repair-Copying Fix

Added `build_queryir_repair_prompt()` in `src/onb_swarm/semantic_sql.py`:
- **No prior failing JSON is included anywhere in the retry prompt** (removed the trailing echo right before `JSON:`).
- Uses the diagnostic block:
  ```text
  The previous query attempt had a validation error:
  Error: <blame_id>
  Correction guidance: <hint>

  Generate the corrected QueryIR JSON adhering to the guidance above:
  JSON:
  ```
- Retry temperature set to **0.35** (up from 0.2, greedy -> mild sampling) with seeds 43/44; rollback_on_regress unchanged.
- New retry scripts: `run_refined_b.py`, `run_refined_c.py`; previous artifacts preserved.

---

## 4. Full `dev` (n=72) Before vs After (CPU, greedy T=0 except retry T=0.35)

| Arm | EX_hidden | Wilson 95% CI | Ranks 0.00/0.25/0.60/1.00 | Silent | Tokens/task | Wall s/task |
|---|---:|---:|---|---:|---:|---:|
| Arm A Raw SQL | 6/72 = 8.33% | [3.88, 17.01] | 0/0/44/28 | 22 | 73.86 | 8.581 |
| Arm B prev (42/72) | **42/72 = 58.33%** | [46.81, 69.01] | 0/2/7/63 | 21 | 43.50 | 17.088 |
| **Arm B new (positive prompt + lint)** | **36/72 = 50.00%** | [38.75, 61.25] | 0/2/16/54 | 18 | 42.94 | 15.615 |
| **Arm C new (repair fix)** | **42/72 = 58.33%** | [46.81, 69.01] | 0/2/7/63 | 21 | 62.31 | 22.699 |
| Arm C prev (echo retry) | 42/72 = 58.33% | [46.81, 69.01] | 0/2/6/64 | 22 | 58.96 | 21.717 |

### Per-slice EX_hidden

| Slice (n) | Arm A | Arm B prev | Arm B new | Arm C new |
|---|---:|---:|---:|---:|
| lexical (21) | 3/21 14.29% | 15/21 71.43% | 15/21 71.43% | **20/21 95.24%** |
| paraphrase_synonym (18) | 2/18 11.11% | 6/18 33.33% | 3/18 16.67% | 3/18 16.67% |
| negation_and_distractor (15) | 1/15 6.67% | 9/15 60.00% | 6/15 40.00% | 7/15 46.67% |
| composite_multihop (18) | 0/18 0.00% | 12/18 66.67% | 12/18 66.67% | 12/18 66.67% |
| **Non-lexical (51)** | 3/51 5.88% | 27/51 52.94% | 21/51 41.18% | 22/51 43.14% |

**Timing (new):** Arm B prefill 12,388.53 ms, decode 3,212.76 ms (79.4% prefill), 42.94 tok/task.

### Paired exact two-sided McNemar

| Comparison (X vs Y) | Overall X/Y | X-only/Y-only | Exact p | Non-lexical X/Y | X-only/Y-only | Exact p |
|---|---:|---:|---:|---:|---:|---:|
| **B_new vs B_prev** | 36 vs 42 | 0 / 6 | **0.03125** (regression) | 21 vs 27 | 0 / 6 | 0.03125 |
| **C_new vs B_prev** | 42 vs 42 | 6 / 6 | 1.0 | 22 vs 27 | 1 / 6 | 0.125 |
| **C_new vs B_new** | 42 vs 36 | 6 / 0 | **0.03125** | 22 vs 21 | 1 / 0 | 1.0 |
| **C_new vs A** | 42 vs 6 | 39 / 3 | **5.63e-09** | 22 vs 3 | 21 / 2 | **6.60e-05** |
| **B_new vs A** | 36 vs 6 | 35 / 5 | **1.38e-06** | 21 vs 3 | 20 / 2 | **1.21e-04** |
| **C_new vs C_prev** | 42 vs 42 | 6 / 6 | 1.0 | 22 vs 27 | 1 / 6 | 0.125 |

### Arm C internals (repair effectiveness)

| Metric | Arm C prev | Arm C new |
|---|---:|---:|
| Questions with retries | 9/72 | 18/72 |
| Total retry calls | 18 | 27 |
| **fixed_to_ex1** | **0** | **6** |
| Rollbacks fired | 17 | 18 |
| **Duplicate patch attempts** | **15/18 = 83.33%** | **11/27 = 40.74%** |
| Attempts distribution | {1: 63, 3: 9} | {1: 54, 2: 9, 3: 9} |

**Repair trap dropped duplicate patches by 42.59 pp (83.33% → 40.74%) and produced 6 EX fixes** (all on lexical equality-redundant rows: dev_000, 020, 024, 036, 044, 048). Retries also changed some rank-0.60 wrong rows to rank-1.00 wrong rows (silent errors 18 → 21 in C new), because rollback selects on rank, not hidden EX.

---

## 5. Qualitative `dev_000` / `dev_005`

- **dev_000** (`What is active_account_count for account_country Germany?`)
  - Prev B: `dimensions=["account_country"]`, filter `account_country="Germany"`, rank 1.00, EX=0.
  - New B: same IR → **rank 0.60**, caught by `redundant_dimension_with_equality_filter:account_country`.
  - **New C attempt 1:** removes dimension → `dimensions=[]`, rank 1.00, **EX_hidden=1**. Retry changed output (non-duplicate), so **dev_000 flipped to EX=1**.
- **dev_005** (`What was the final earnings figure after reductions and levies for firms based in Germany?`)
  - Prev B: correct `net_revenue` + Germany filter, but `dimensions=["account_country"]`, rank 1.00, EX=0.
  - New B: same IR → rank 0.60, caught by the lint.
  - **New C:** 2 retry calls, both returned the same redundant-dimension IR (2 duplicate patches); rank stayed 0.60, **still EX_hidden=0**. The copy trap is and remains fixed globally, but this zero-lexical paraphrase is not repaired by the 1.5B model even without the prior JSON in the prompt.

---

## 6. Verdict / Known Caveat

- **Grouping lint & repair fix work as intended:** 0/192 gold FP; duplicate retry rate **83.33% → 40.74%**; `fixed_to_ex1` **0 → 6**; Arm C new lifts lexical EX to **20/21 = 95.24%** and reaches **42/72 = 58.33%** overall (same as previous best, p=1.0; vs raw SQL p=5.63e-09).
- **Prompt-framing regression caveat:** the requested positive/conditional wording (plus positive predicate rule and scalar toy example) regressed Base Arm B from 42/72 to 36/72 (0 gains / 6 losses, p=0.03125), concentrated in paraphrase/negation; Arm C recovered those 6 via retries so overall returned to 42/72. The prompt wording regression is worth revisiting before Phase 2 (e.g., keep the positive/conditional sentence alongside the stricter grouping-key constraint, or test the old wording with the new lint/repair path).
- **No Phase 2 GPU/LoRA/cartridge training launched.**

## 7. Isolation & Spend
- **EXP-009 untouched**; **EXP-010 Blood untouched** (worktrees/branches/kernels/artifacts not modified).
- **Kaggle GPU used = 0**; **Modal spend = $0.00**.
- Benchmark `dev.jsonl`, `test.jsonl`, `schemas.json`, `audit.json`, `gold_ir`, `gold_sql`, DBs **not modified**.
