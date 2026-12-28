# EXP-011 (Semantic-BI) — Path A: Prompt-Blend Evaluation (CPU)

**Scope:** CPU only (`onb-server`, Qwen2.5-Coder-1.5B-Instruct Q4_K_M). Kaggle GPU = 0, Modal spend = $0.00, no Phase-2/LoRA/cartridge training, no benchmark/schema/DB/gold edits.
**Label:** Semantic-BI (`NL → typed QueryIR → deterministic SQL compiler`), not unconstrained Text-to-SQL.
**Worktree/branch:** `/home/vm/repositories/onb-swarm-semantic-sql`, `exp/exp011-semantic-sql`.
**Tests:** `PYTHONPATH=src pytest -q` → **99 passed**; gold lint FP **0/192** (all 192 gold IRs rank 1.00).

---

## 1. Path A Changes

1. **Base prompt restored to `B_prev` (`c6908f4`)**: compact grounded prompt with the strict grouping-key dimension rule (`ONLY grouping keys ('by X', 'per X', ...); never repeat a filter field in dimensions`). Removed the positive-framing rewrite and scalar-filter toy example that caused the 6-row regression in refined B.
2. **Typed GBNF retained** unchanged from `c6908f4`/`2dd84c8`.
3. **Zero-FP grouping lint retained**: `redundant_dimension_with_equality_filter:<dim>` (rank 0.60, actionable hint) in `SemanticGuardOracle`.
4. **Arm C repair retained**: `build_queryir_repair_prompt` diagnostic block (`Error:` / `Correction guidance:`), no prior failing JSON echo, retry temperature **0.3**, `max_retries=2`, `rollback_on_regress`.
5. New runners: `experiments/semantic_sql/scripts/run_blended_b.py`, `run_blended_c.py`.

---

## 2. Full `dev` (n=72) Results

| Arm | EX_hidden | Wilson 95% CI | Ranks 0.00/0.25/0.60/1.00 | Silent | Tokens/task | Wall s/task |
|---|---:|---:|---|---:|---:|---:|
| Arm A Raw SQL | 6/72 = 8.33% | [3.88, 17.01] | 0/0/44/28 | 22 | 73.86 | 8.581 |
| Arm B prev (c6908f4) | 42/72 = 58.33% | [46.81, 69.01] | 0/2/7/63 | 21 | 43.50 | 17.088 |
| **Arm B blended** | **42/72 = 58.33%** | [46.81, 69.01] | 0/2/16/54 | 12 | 43.50 | 14.267 |
| **Arm C blended** | **49/72 = 68.06%** | [56.61, 77.67] | 0/2/5/65 | 16 | 61.33 | 20.271 |
| Arm C new (c42dd43) | 42/72 = 58.33% | [46.81, 69.01] | 0/2/7/63 | 21 | 62.31 | 22.699 |

- **Arm B blended exactly reproduces `B_prev` semantics:** 42/72, 0 gains / 0 losses on `EX_hidden`; the new lint re-ranks 9 previously-silent equality-redundant errors from 1.00 to 0.60 (B blended silent errors 12 vs 21).
- **Arm C blended lifts EX by +7 rows with 0 losses:** **49/72 = 68.06%** (target band 46–48/72 exceeded by one row).
- B blended timing: prefill 11,082.20 ms, decode 3,170.80 ms (77.75% prefill).

### Per-slice EX_hidden

| Slice (n) | Arm A | B prev | B blended | C blended | C new (c42dd43) |
|---|---:|---:|---:|---:|---:|
| lexical (21) | 3/21 14.29% | 15/21 71.43% | 15/21 71.43% | **19/21 90.48%** | 20/21 95.24% |
| paraphrase_synonym (18) | 2/18 11.11% | 6/18 33.33% | 6/18 33.33% | **6/18 33.33%** | 3/18 16.67% |
| negation_and_distractor (15) | 1/15 6.67% | 9/15 60.00% | 9/15 60.00% | **10/15 66.67%** | 7/15 46.67% |
| composite_multihop (18) | 0/18 0.00% | 12/18 66.67% | 12/18 66.67% | **14/18 77.78%** | 12/18 66.67% |
| **Non-lexical (51)** | 3/51 5.88% | 27/51 52.94% | 27/51 52.94% | **30/51 58.82%** | 22/51 43.14% |

### Paired exact two-sided McNemar

| Comparison (X vs Y) | Overall X/Y | X-only / Y-only | Exact p | Non-lexical X/Y | X-only / Y-only | Exact p |
|---|---:|---:|---:|---:|---:|---:|
| **C_blended vs B_blended** | 49 vs 42 | 7 / 0 | **0.015625** | 30 vs 27 | 3 / 0 | 0.25 |
| **C_blended vs B_prev** | 49 vs 42 | 7 / 0 | **0.015625** | 30 vs 27 | 3 / 0 | 0.25 |
| **C_blended vs Arm A Raw SQL** | 49 vs 6 | 45 / 2 | **1.60e-11** | 30 vs 3 | 28 / 1 | **1.12e-07** |
| C_blended vs C_new (c42dd43) | 49 vs 42 | 8 / 1 | 0.0390625 | 30 vs 22 | 8 / 0 | 0.0078125 |
| C_blended vs B_new (c42dd43) | 49 vs 36 | 13 / 0 | 0.000244 | 30 vs 21 | 9 / 0 | 0.003906 |
| B_blended vs B_prev | 42 vs 42 | 0 / 0 | 1.0 | 27 vs 27 | 0 / 0 | 1.0 |
| B_blended vs Arm A Raw SQL | 42 vs 6 | 40 / 4 | 1.71e-08 | 27 vs 3 | 25 / 1 | 8.05e-07 |

### Arm C blended internals

| Metric | Value |
|---|---:|
| Questions with retries | 18/72 |
| Total retry calls | 28 |
| **`fixed_to_ex1`** | **7** |
| Rollbacks fired | 17 |
| Duplicate patch attempts | 13/28 = 46.43% |
| Attempts distribution | {1: 54, 2: 8, 3: 10} |

C blended fixed 7 previously-wrong rows: **dev_000, dev_015, dev_020, dev_023, dev_024, dev_036, dev_044** (0 regressions).

---

## 3. Qualitative Inspection

- **dev_000** (`What is active_account_count for account_country Germany?`):
  - B blended emits redundant `dimensions=["account_country"]` + `account_country="Germany"` filter → **rank 0.60**, caught by `redundant_dimension_with_equality_filter:account_country`.
  - C blended retry attempt 1 removes the dimension → rank 1.00, **`EX_hidden=1`**. Repaired.
- **dev_005** (`What was the final earnings figure after reductions and levies for firms based in Germany?`):
  - Base behavior matches `B_prev` exactly (`net_revenue` + Germany filter, redundant `dimensions=["account_country"]`, `EX_hidden=0`); blended B now catches it at rank 0.60.
  - C blended made 2 retries, both duplicates of the redundant-dimension IR (2 duplicate patches), selected attempt 0, rank 0.60, **`EX_hidden=0`**. Still unresolved by the 1.5B model.
- **Category A (redundant/unexpected dimension) new wins (5/14):** dev_000, dev_020, dev_024, dev_036, dev_044.
- **Additional non-Category-A wins (2):** dev_015, dev_023 (`missing_numeric_value:500000` repaired to `EX_hidden=1`).
- **Remaining Category A failures:** dev_005, dev_048, dev_068 remain rank 0.60 (repair repeated); dev_010, 011, 031, 032, 037 remain silent rank 1.00 (not caught by equality-only lint); dev_060 had the lint issue removed by retry but stayed silent rank 1.00 wrong.

---

## 4. Verdict

**Path A confirmed the swarm hypothesis.** Restoring the `B_prev` prompt recovered all 6 non-lexical rows lost to the positive-framing rewrite while the new zero-FP lint + non-copying `T=0.3` repair loop deterministically lifted Arm C from **42/72 to 49/72 (68.06%)** with **7 gains / 0 losses** (McNemar vs B_blended p=0.015625), retaining paraphrase (6/18) and improving negation (10/15) and composite (14/18). No Phase 2 training launched.

## 5. Isolation & Spend
- **EXP-009 untouched**; **EXP-010 Blood untouched**.
- **Kaggle GPU = 0**; **Modal spend = $0.00**.
- Benchmark `dev.jsonl`, `test.jsonl`, `schemas.json`, `audit.json`, `gold_ir`, `gold_sql`, DBs **not modified**.
