# EXP-011 (Semantic-BI) — Phase-1 CPU Root-Cause Fix & Re-Run

**Verdict: fixing prompt + typed GBNF produced a large, statistically significant
Zero-LoRA Semantic-BI jump over Raw SQL (Arm A) and regex (Arm R).**
- **Worktree:** `/home/vm/repositories/onb-swarm-semantic-sql`
- **Branch:** `exp/exp011-semantic-sql`
- **Code/tests fix commit:** `2dd84c83a93ddcc7af0b5ecfa3a69d6782653b85`
- **Pytest:** `PYTHONPATH=src pytest -q` → **96 passed**
- **Label:** Semantic-BI (`NL → typed QueryIR → deterministic SQL compiler`), not unconstrained Text-to-SQL.
- **Compute:** CPU only (`onb-server`, Qwen2.5-Coder-1.5B-Instruct Q4_K_M); Kaggle GPU = 0; Modal spend = $0.00; no Phase-2 training launched.
- **Benchmark data untouched:** `dev.jsonl`, `test.jsonl`, `schemas.json`, `audit.json`, all `dbs/*.sqlite`, questions/`gold_ir`/`gold_sql` unchanged.

---

## 1. Root-Cause Diagnosis (Step 1)

### 1.1 `dev_000` / `dev_005` prompt, grammar and failure
- Old rendered `Arm B` prompt: **4,781 chars** (`dev_000`) / **4,814 chars** (`dev_005`), old GBNF: **4,069 chars / 39 lines**.
- Both emitted `metrics=["gross_revenue","discount_total"]` despite `dev_000` literally naming `active_account_count`.
- The old prompt was verbose prose + DDL + long layer lists, with no structural format example or explicit grouping/filter separation; the model never populated `dimensions`:
  - **0/72** predictions had a non-empty `dimensions` list (`dimensions=[]` in all 72 rows).
  - **57/72** predictions emitted **2** metrics and **15/72** emitted 1 (gold is always exactly 1 metric).
- Metric predictions collapsed to early/generic schema metrics (old top per schema):
  - `saas_billing`: `gross_revenue` 16, `discount_total` 11, `net_revenue` 4, `gross_refund_amount` 4, `refund_amount` 3
  - `ecommerce_orders`: `gross_sales` 19, `item_discount_total` 15, `net_sales` 6, `order_count` 3
  - `sports_league`: `gross_ticket_revenue` 18, `net_ticket_revenue` 14, `total_games` 10, `total_points_scored` 3
- **Metric enum ordering was NOT the cause:** reversing and alphabetically sorting the GBNF `metric-name` enum for `dev_000` produced byte-identical `gross_revenue + discount_total` output (and identical for `dev_004`). The model was failing schema grounding / output-format control, not enum-head bias.
- Old `rank 0.25` errors were mostly untyped literal mismatches (14 `type_mismatch` rows: numbers/bools emitted as quoted strings, partial dates), plus 9 `union_mixed_metrics` and 4 `missing_order_by_for_top_k` / `wrong_sort_direction`.

### 1.2 Timing breakdown (old B was ~2× A for half the tokens)
| Metric (mean/task, n=72) | Arm A raw SQL | Arm B old | B/A |
|---|---:|---:|---:|
| Prefill ms | 4,348.59 | **12,051.94** | **2.77×** |
| Decode ms | 4,216.82 | 3,351.07 | 0.79× |
| Wall s | 8.581 | 15.421 | 1.80× |
| Tokens generated | 73.86 | 43.21 | 0.58× |
| Prefill share of prefill+decode | 50.8% | **78.2%** | — |

B's wall time was **78% prefill** (prompt ~4.8 KB vs A's much shorter DDL) and its decode was slower per token (~77.5 ms/tok vs ~57.1 ms/tok) due to GBNF sampling overhead, not extra output.

### 1.3 Arm C duplicate-retry echo
- Old C: 30/72 questions retried, **59 retry calls**, **52/59 = 88.14% byte-identical normalized outputs** to an earlier attempt; only 7 retries changed IR, only **1 rank-improving retry** (`dev_045`), **0 EX fixes**, 58 rollbacks.
- Cause: the old repair prompt appended the previous JSON immediately before the final `JSON:` marker and only said "Return a corrected compact QueryIR JSON object"; with greedy-ish `T=0.2` and the same long base prompt/GBNF, the 1.5B model anchors and copies the previous object. No separate retry-prompt code changes were made for the re-run; the fixed base prompt/GBNF is used automatically. After the fix C still echoed: 9 retried rows, 18 calls, **15/18 = 83.33% duplicates**, 0 EX fixes.

---

## 2. Exact Changes Made

1. **Compact grounded prompt (`build_queryir_prompt`, `format_semantic_layer_prompt`)**
   - Removed TABLES/FK DDL from the QueryIR prompt (the deterministic compiler resolves joins; the model only needs metric/dimension names).
   - Kept every declared metric/dimension name, type, neutral description and enum value **in full, untruncated**.
   - Added neutral structural rules: copy exact metric name (one metric); dimensions only for grouping phrases; filter fields never repeated in dimensions; typed literal rules; mandatory top/bottom `order_by`.
   - Added toy format examples on a completely unrelated toy schema (`loans_total`, `patron_count`, `shelf_code`, `active_patron_flag`, `loan_date`) — **zero identifier overlap** with all 8 benchmark schemas/tables/columns/metrics/dimensions, no paraphrase aliases or per-question hints.
   - New prompt: 4,720/4,753 chars; schema section shortened, total prompt similar order because structural rules + toy examples were added.
2. **Field-type-conditioned GBNF (`build_queryir_gbnf`)**
   - Filter entries branch by dimension type: `str` → quoted JSON string; `int` → JSON integer; `float` → JSON number; `date` → quoted ISO `YYYY-MM-DD`; `bool` → `true|false`.
   - Operator families match validation: `LIKE` only for `str`; comparisons/`BETWEEN` only for `int/float/date`; typed `IN` lists; `=`/`!=` for all.
   - Forbids `union_all` + non-union metric mixes: a sole union metric is allowed, multi-metric lists permit only non-union metrics.
   - **All 192/192 gold IRs match the new GBNF** (automated pytest).
3. **Tests added (4 targeted tests)**
   - typed GBNF accepts typed literals and rejects mistyped ones (e.g., `"2021"` for `int`, `"true"` for `bool`, partial date, `LIKE` on numeric);
   - union/non-union mix forbidden;
   - all 192 dev+test gold IRs match generated GBNF;
   - toy example has zero benchmark identifier leakage and prompt contains all names untruncated.
4. **New re-run scripts:** `experiments/semantic_sql/scripts/run_fixed_b.py`, `run_fixed_c.py` (separate artifacts; old Phase-1 files preserved).
5. **No changes** to benchmark questions, gold IR/SQL, schemas, DBs, or `run_cpu_baseline.py` scoring.

---

## 3. Before vs After — Full `dev` (n=72, CPU, greedy T=0, seed 42)

| Arm | EX_hidden | Wilson 95% CI | Ranks 0.00 / 0.25 / 0.60 / 1.00 | Silent errors | Tokens/task | Wall s/task |
|---|---:|---:|---|---:|---:|---:|
| **R** regex | 16/72 = 22.22% | [14.17, 33.09] | 0 / 17 / 13 / 42 | 27 | 0.00 | 0.003 |
| **A** raw SQL | 6/72 = 8.33% | [3.88, 17.01] | 0 / 0 / 44 / 28 | 22 | 73.86 | 8.581 |
| **B old** QueryIR | 1/72 = 1.39% | [0.25, 7.46] | 0 / 23 / 7 / 42 | 41 | 43.21 | 15.421 |
| **B fixed** QueryIR + typed GBNF + prompt | **42/72 = 58.33%** | **[46.81, 69.01]** | 0 / 2 / 7 / 63 | 21 | 43.50 | 17.088 |
| **C fixed** + guard retry/rollback | **42/72 = 58.33%** | **[46.81, 69.01]** | 0 / 2 / 6 / 64 | 22 | 58.96 | 21.717 |

Fixed B timing: prefill 12,985.23 ms, decode 4,085.66 ms (76.1% prefill); `B_fixed/A` prefill ratio 2.99×.

### Per-slice EX_hidden

| Slice (n) | Arm R | Arm A | Arm B old | **Arm B fixed** | Arm C fixed |
|---|---:|---:|---:|---:|---:|
| lexical (21) | **14/21 66.67%** | 3/21 14.29% | 0/21 0.00% | **15/21 71.43%** | 15/21 71.43% |
| paraphrase_synonym (18) | 0/18 0.00% | 2/18 11.11% | 0/18 0.00% | **6/18 33.33%** | 6/18 33.33% |
| negation_and_distractor (15) | 0/15 0.00% | 1/15 6.67% | 1/15 6.67% | **9/15 60.00%** | 9/15 60.00% |
| composite_multihop (18) | 2/18 11.11% | 0/18 0.00% | 0/18 0.00% | **12/18 66.67%** | 12/18 66.67% |
| **Non-lexical combined (51)** | 2/51 3.92% | 3/51 5.88% | 1/51 1.96% | **27/51 52.94%** | **27/51 52.94%** |

### Perturbation consistency (12 paired swaps; both variants EX=1)

| Pair kind | Pairs | R | A | B old | **B fixed** | C fixed |
|---|---:|---:|---:|---:|---:|---:|
| value/entity swap | 6 | 0/6 0.0% | 1/6 16.67% | 0/6 0.0% | **1/6 16.67%** | 1/6 16.67% |
| top↔bottom flip | 3 | 3/3 100.0% | 0/3 0.0% | 0/3 0.0% | **3/3 100.0%** | 3/3 100.0% |
| paraphrase invariance | 3 | 0/3 0.0% | 0/3 0.0% | 0/3 0.0% | 0/3 0.0% | 0/3 0.0% |
| **Overall** | **12** | 3/12 25.0% | 1/12 8.33% | 0/12 0.0% | **4/12 33.33%** | 4/12 33.33% |

### Paired exact two-sided McNemar

| Comparison (X vs Y) | Overall X/Y correct | X-only / Y-only | Exact p | Non-lexical X/Y | X-only / Y-only | Exact p |
|---|---:|---:|---:|---:|---:|---:|
| **B_fixed vs R** | 42 vs 16 | 27 / 1 | **2.16e-07** | 27 vs 2 | 26 / 1 | **4.17e-07** |
| **B_fixed vs A** | 42 vs 6 | 40 / 4 | **1.71e-08** | 27 vs 3 | 25 / 1 | **8.05e-07** |
| **B_fixed vs B_old** | 42 vs 1 | 42 / 1 | **1.00e-11** | 27 vs 1 | 27 / 1 | **2.16e-07** |
| **C_fixed vs B_fixed** | 42 vs 42 | 0 / 0 | 1.0 | 27 vs 27 | 0 / 0 | 1.0 |
| B_old vs R | 1 vs 16 | 1 / 16 | 0.000275 | 1 vs 2 | 1 / 2 | 1.0 |
| B_old vs A | 1 vs 6 | 1 / 6 | 0.125 | 1 vs 3 | 1 / 3 | 0.625 |
| A vs R | 6 vs 16 | 6 / 16 | 0.0525 | 3 vs 2 | 3 / 2 | 1.0 |

### Arm C internals (fixed B base)
- 9/72 questions retried; 18 retry calls; attempts distribution `{1: 63, 3: 9}`; **0 fixed_to_ex1**; 17 rollbacks; 15/18 = **83.33% duplicate patches**.
- C changed only ranks/status on some retries (rank 0.60: 7→6, rank 1.00: 63→64) with no EX gain and 1 more silent error (21→22).

---

## 4. Representative Fixed-Arm-B Examples

1. **`dev_000` / `saas_billing` (lexical) — metric fixed, extra-dimension residual bug.**
   - Question: *"What is active_account_count for account_country Germany?"*
   - Gold IR: `metrics=["active_account_count"]`, `dimensions=[]`, filter `account_country = "Germany"`.
   - B old: `metrics=["gross_revenue","discount_total"]` (literal smoking gun).
   - B fixed: `metrics=["active_account_count"]`, filter `account_country = "Germany"`, **but `dimensions=["account_country"]`** → rank 1.00, **EX=0** (extra GROUP BY column). The metric collapse is fixed; the remaining error is the model repeating a filter field as a grouping dimension in this sentence shape.
2. **`dev_005` / `saas_billing` (paraphrase_synonym) — paraphrase metric mapping fixed, same residual extra dimension.**
   - Question: *"What was the final earnings figure after reductions and levies for firms based in Germany?"*
   - Gold: `metrics=["net_revenue"]`, filter `account_country="Germany"`, `dimensions=[]`.
   - B old: `gross_revenue + discount_total` → silent EX=0.
   - B fixed: `metrics=["net_revenue"]` (correct composite net metric) + Germany filter, but `dimensions=["account_country"]` again → silent EX=0. No longer wrong metric; still one grouping-column mismatch.
3. **`dev_045` / `ecommerce_orders` (lexical) — full exact fix.**
   - Question: *"Return the bottom 3 product_category rows by gross_sales."*
   - B old: `dimensions=[]`, `order_by=[{gross_sales, DESC}]`, rank 0.60, EX=0.
   - B fixed: `metrics=["gross_sales"]`, `dimensions=["product_category"]`, `order_by=[{gross_sales, ASC}]`, `limit=3` → rank 1.00, **EX_hidden=1**, exact gold SQL/rows.

Remaining 30 failures are mostly: 21 silent rank-1.00 wrongs (extra filter-field dimension or wrong metric, 70% of all wrong), 2 semantic errors (`union_unmapped_dimension`), 4 missing numeric thresholds, 3 empty results.

---

## 5. Verdict & Recommendation

**Yes — fixing prompt/GBNF revealed a real Zero-LoRA Semantic-BI capability jump over Raw SQL on frozen 1.5B CPU:**
- Overall 58.33% vs 8.33% raw SQL (p=1.71e-08) and 22.22% regex (p=2.16e-07).
- Non-lexical 52.94% vs 5.88% raw SQL / 3.92% regex (p≤8.05e-07).
- Paraphrase 33.33% vs 11.11% raw SQL / 0% regex; composite 66.67% vs 0%; top/bottom perturbation consistency 100%.
- The old 1.39% result was **not** evidence that the 1.5B model cannot use an alien JSON DSL; it was dominated by prompt-grounding failure, all-empty dimensions, and permissive/untyped GBNF.

Frozen 1.5B still has real residual gaps (paraphrase 6/18, 21 silent rank-1.00 errors, repeated filter-field dimensions on `What is <metric> for <dim> <value>?`). **Stop here per instruction; do not launch Phase-2 GPU training yet.** Next diagnostic choices if continuing: (a) **7B host sanity check** with the same prompt/typed GBNF to separate scale from training need, or (b) a **`> L_fork` Semantic-BI cartridge** now that a 58.33% zero-LoRA baseline and non-lexical win exist; both remain unlaunched.

## 6. Isolation & Spend Confirmation
- EXP-009 (`exp/text2sql-swarm`, `/home/vm/.cache/exp009*`, v1/v2 artifacts/adapters) **untouched**.
- EXP-010 Blood (`/home/vm/repositories/onb-swarm-exp010`, `exp/exp010-blood`, `onb-swarm-exp010*` kernels) **untouched**.
- Kaggle GPU kernels launched: **0**; Modal spend **$0.00**; no LoRA/cartridge training.
