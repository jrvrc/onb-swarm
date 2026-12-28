# EXP-011 (Semantic-BI) — Phase 1 CPU Baseline Report

**Result: FAIL (negative Phase-1 hypothesis result; implementation + tests PASS).**
**Stop after Phase 1 — do NOT launch Phase-2 LoRA/cartridge training yet.**

- **Worktree:** `/home/vm/repositories/onb-swarm-semantic-sql`
- **Branch:** `exp/exp011-semantic-sql`
- **Pytest:** `PYTHONPATH=src pytest -q` → **92 passed**
- **Label:** Semantic-BI (`NL → typed QueryIR → deterministic SQL compiler`), **not** unconstrained Text-to-SQL.
- **Compute:** CPU only (local `onb-server`, Qwen2.5-Coder-1.5B-Instruct Q4_K_M); **Kaggle GPU = 0**, **Modal spend = $0.00**, zero LoRA/cartridge training.

---

## 1. Benchmark & Anti-Regex / Leakage Audit

| Item | Result |
|---|---|
| Schemas | **8** multi-table enterprise schemas: dev `saas_billing`, `ecommerce_orders`, `sports_league`; test `projects_hr`, `logistics_cargo`, `healthcare_appointments`, `university_enrollments`, `support_tickets` |
| Tables / declared FKs | **46 tables / 41 FK edges** (5–6 tables per schema) |
| Reusable metrics / dimensions | **112 metrics / 232 dimensions** (12–15 metrics and 27–30 dimensions per schema) |
| Composite metrics | **16** (2 per schema): ratios, net formulas, and 1 true `UNION ALL` metric (`total_games` across home/away teams) |
| Confusable distractor pairs | **54** explicit pairs (gross vs net vs refund, issue/due/paid dates, active vs registered counts, etc.) |
| Split sizes | dev **72** rows (60 base + 12 paired perturbation variants, 3 schemas); test **120** rows (5 schemas, 24 each) |
| Slice shares — dev | lexical 29.17% / paraphrase_synonym 25.00% / negation_and_distractor 20.83% / composite_multihop 25.00%; **non-lexical 70.83%** |
| Slice shares — test | lexical 25% / paraphrase_synonym 25% / negation_and_distractor 25% / composite_multihop 25%; **non-lexical 75%** |
| Schema/name disjointness | **0** shared schemas, tables, metric names or dimension names across dev/test |
| Template skeleton disjointness | **0** shared sentence-template skeletons across dev/test (54 dev / 86 test unique skeletons) |
| Paraphrase lexical-overlap audit | **0 violations / 48 paraphrase rows**, max overlapping metric/dimension name tokens = **0** |
| Gold invariant: compile | **100%** (192/192) compile via `compile_ir_to_sql` |
| Gold invariant: oracle | **100%** (192/192) rank **1.00**; lint false positives on gold = **0.00%** |
| Gold invariant: EX on primary + hidden | **100%** (192/192) on both DB fixtures |
| Hidden-DB mutation distinguishability | **100%** for all mutation classes: wrong_metric **192/192**, wrong distractor column **15/15**, flip equality `=↔!=` **87/87**, flip comparison `<↔>` **48/48**, wrong year **7/7**, dropped filter (every filter) **134/134**, flip ASC/DESC **17/17** |
| QueryIR expressivity limits | 8 documented limits: no window functions, correlated/scalar subqueries, ad-hoc/CASE/DISTINCT projection, model-authored set ops, HAVING on dimensions/nested aggregates, non-FK joins, free-form SQL/multi-statement, aliases/formatting |

Schema prompts contain **no** per-question answer metrics and **no** paraphrase-to-schema alias hints.

---

## 2. Main 4-Arm CPU Baseline (dev n=72)

Local CPU `onb-server`, Qwen2.5-Coder-1.5B-Instruct Q4_K_M, greedy `T=0.0` single pass (retries `T=0.2`, seed fixed).

| Arm | EX_hidden | Wilson 95% CI | Ranks 0.00 / 0.25 / 0.60 / 1.00 | Silent errors (rank=1.0 & EX=0) | Tokens/task | Wall s/task |
|---|---:|---:|---|---:|---:|---:|
| **Arm R** regex/keyword | **16/72 = 22.22%** | [14.17, 33.09] | 0 / 17 / 13 / 42 | 27 (48.21% of wrong) | 0.00 | 0.003 |
| **Arm A** raw Text-to-SQL | **6/72 = 8.33%** | [3.88, 17.01] | 0 / 0 / 44 / 28 | 22 (33.33% of wrong) | 73.86 | 8.581 |
| **Arm B** Semantic-BI QueryIR+GBNF | **1/72 = 1.39%** | [0.25, 7.46] | 0 / 23 / 7 / 42 | 41 (57.75% of wrong) | 43.21 | 15.421 |
| **Arm C** QueryIR + SemanticGuardOracle retry/rollback | **1/72 = 1.39%** | [0.25, 7.46] | 0 / 23 / 6 / 43 | 42 (59.15% of wrong) | 83.08 | 30.054 |

### Per-slice EX_hidden (k/N, %, rank breakdown silent count)

| Slice (n) | Arm R | Arm A | Arm B | Arm C |
|---|---:|---:|---:|---:|
| lexical (21) | **14/21 66.67%** [45.37, 82.81] silent 7 | 3/21 14.29% [4.98, 34.64] silent 5 | 0/21 0.00% silent 14 | 0/21 0.00% silent 15 |
| paraphrase_synonym (18) | 0/18 0.00% silent 0 | **2/18 11.11%** [3.10, 32.80] silent 10 | 0/18 0.00% silent 14 | 0/18 0.00% silent 14 |
| negation_and_distractor (15) | 0/15 0.00% silent 8 | 1/15 6.67% [1.19, 29.82] silent 6 | **1/15 6.67%** [1.19, 29.82] silent 6 | **1/15 6.67%** silent 6 |
| composite_multihop (18) | **2/18 11.11%** [3.10, 32.80] silent 12 | 0/18 0.00% silent 1 | 0/18 0.00% silent 7 | 0/18 0.00% silent 7 |
| **Non-lexical combined (51)** | **2/51 3.92%** [1.08, 13.22] silent 20 | **3/51 5.88%** [2.02, 15.92] silent 17 | **1/51 1.96%** [0.35, 10.30] silent 27 | **1/51 1.96%** [0.35, 10.30] silent 27 |

### Paired exact two-sided McNemar

| Comparison (X vs Y) | Overall X/Y correct | X-only / Y-only | Exact p | Non-lexical X/Y | X-only / Y-only | Exact p |
|---|---:|---:|---:|---:|---:|---:|
| B vs R | 1 vs 16 | 1 / 16 | **0.000275** | 1 vs 2 | 1 / 2 | 1.0 |
| B vs A | 1 vs 6 | 1 / 6 | 0.125 | 1 vs 3 | 1 / 3 | 0.625 |
| C vs B | 1 vs 1 | 0 / 0 | 1.0 | 1 vs 1 | 0 / 0 | 1.0 |
| C vs A | 1 vs 6 | 1 / 6 | 0.125 | 1 vs 3 | 1 / 3 | 0.625 |
| A vs R | 6 vs 16 | 6 / 16 | 0.0525 | 3 vs 2 | 3 / 2 | 1.0 |

### Arm C internals

- Questions with retries: **30/72**; total retry calls **59**; attempt distribution `{1: 42, 2: 1, 3: 29}`.
- `fixed_to_ex1`: **0**; `rollbacks_fired`: **58**.
- `duplicate_patch`: **52/59 retry calls = 88.14%** byte-identical normalized IR/SQL to a prior attempt.
- Guard lint catches (B): **6** lint errors, 6 EX=0 catches, **0** EX=1 false positives; C final: 5 lint errors, 5 catches, 0 FP.

---

## 3. Anti-Regex Verdict

- **Arm B/C did NOT beat Arm R on non-lexical slices** (`1.96%` vs `3.92%`, McNemar p=1.0), and Arm R significantly beat B overall (`22.22%` vs `1.39%`, p=0.000275).
- **Arm R is weak where it should be weak:** non-lexical EX is only **2/51 = 3.92%** (paraphrase 0%, composite 11.11%, negation 0%), so the benchmark is not surface-solvable. No "Arm R too high on non-lexical" flag.
- **But the semantic model did not show generalization either:** Arm B/C scored **0/18 paraphrase_synonym** and **1/51 non-lexical**; the only B/C win was one negation question (`dev_010`).
- Main failure modes: typed literal mismatches (numeric values emitted as strings), boolean/date type mismatches, selecting 2 metrics or union metrics illegally (`union_mixed_metrics`), and **41/72 silent wrong executions at rank 1.00** (valid IR, wrong business metric/filter).

---

## 4. Perturbation Consistency (12 paired swaps, both variants must be EX=1)

| Pair kind | Pairs | Arm R | Arm A | Arm B | Arm C |
|---|---:|---:|---:|---:|---:|
| value/entity swap | 6 | 0/6 (0.0%) | 1/6 (16.67%) | 0/6 (0.0%) | 0/6 (0.0%) |
| top↔bottom flip | 3 | **3/3 (100.0%)** | 0/3 (0.0%) | 0/3 (0.0%) | 0/3 (0.0%) |
| paraphrase invariance | 3 | 0/3 (0.0%) | 0/3 (0.0%) | 0/3 (0.0%) | 0/3 (0.0%) |
| **Overall** | **12** | **3/12 (25.0%)** | **1/12 (8.33%)** | **0/12 (0.0%)** | **0/12 (0.0%)** |

---

## 5. Silent Errors, Lint Catches & Representative Examples

### Silent-error comparison (rank=1.00 but EX_hidden=0)

| Arm | Silent errors / n | Share of all | Share of wrong |
|---|---:|---:|---:|
| Raw SQL (A) | 22/72 = 30.56% | 30.56% | 33.33% |
| Semantic-BI (B) | 41/72 = 56.94% | 56.94% | 57.75% |
| Semantic-BI + guard (C) | 42/72 = 58.33% | 58.33% | 59.15% |
| Regex (R) | 27/72 = 37.50% | 37.50% | 48.21% |

Deterministic lint catches: B caught 6/6 lint-triggered invalid outputs (all EX=0), 0 gold FP; C final 5/5 caught; one Arm R lint trigger (`dev_066`, missing numeric `10` although regex SQL coincidentally matched gold EX due redundant HAVING) was an EX-coincidence, not a gold lint FP.

### Representative examples (honest, including missing expected win)

1. **paraphrase_synonym — NO Arm B win over R & A exists (0/18).**
   Representative failure `dev_005` / `saas_billing`: *"What was the final earnings figure after reductions and levies for firms based in Germany?"*
   - Gold (`net_revenue`): `SUM(gross_amount) - SUM(discount_amount) + SUM(tax_amount)` for `account_country='Germany'`.
   - Arm R: failed (semantic/IR mapping); Arm A: emitted `gross_amount - discount_amount - tax_amount` (wrong tax sign) → silent EX=0; Arm B: emitted `gross_revenue` + `discount_total` (wrong metrics) → silent EX=0. This absence of a paraphrase win is itself the core Phase-1 negative finding.
2. **negation_and_distractor win — `dev_010` / `saas_billing`** *"What is net_revenue for invoices excluding account_country Germany?"*
   - **B and C EX=1** exactly matching gold `net_revenue` with `country != 'Germany'`, no extra grouping.
   - Arm R additionally grouped by `account_country` (extra dimension) → EX=0; Arm A computed `gross_amount - tax_amount` (missing discount, wrong sign) and grouped by `subscription_id` → EX=0.
3. **SemanticGuardOracle repair & rollback — `dev_045` / `ecommerce_orders`** *"Return the bottom 3 product_category rows by gross_sales."*
   - B initial: rank **0.60** `wrong_sort_direction_for_top_k:ASC` (ordered DESC, no dimension).
   - C retry fixed direction to ASC → rank **1.00** and accepted (`rollbacks_fired=0`), but EX still 0 because B omitted `product_category` grouping — guard fixed a deterministic lint, not the missing semantic projection.
   - Rollback case `dev_001` (*top 3 account_country by gross_revenue*): B rank 0.60 `missing_order_by_for_top_k:3`; two retries returned identical IR (duplicates) → 2 rollbacks, final rank stayed 0.60.
4. **Remaining silent failure — `dev_000` / `saas_billing`** *"What is active_account_count for account_country Germany?"*
   - B/C rank **1.00** (valid IR, executes non-empty) but selected `gross_revenue` + `discount_total` instead of `active_account_count` → **silent EX=0**; no lint fires because IR is type/schema/grounding-valid. Arm A similarly produced a silent wrong count (omitted active-status condition).

---

## 6. Phase 2 Recommendation

**Do NOT launch Phase-2 `> L_fork` QueryIR/Repairer cartridge training on this evidence.**
A synonym/distractor/negation training set over strictly unseen schemas/templates is only warranted **after** fixing the zero-shot blockers revealed here:

1. **Field-type-conditioned GBNF:** model emitted string values for numeric/date/bool filters (major source of 23/72 rank-0.25 semantic errors) and mixed metrics for union queries; GBNF should constrain value type per selected field and disallow union+non-union metric mixes.
2. **Repair loop is stuck, not repairing:** 52/59 (88.14%) retries were duplicate patches, 0 fixes to EX=1, with only 1 rank-improving retry; this echoes EXP-009's duplicate/echo risk. Deterministic repair candidates or a better-trained repairer is needed before trusting a cartridge.
3. **Non-lexical capability gap:** B/C non-lexical EX is 1.96% vs Arm R 3.92% and raw SQL 5.88%, with 0/18 paraphrase success. A Phase-2 cartridge must first show a credible mechanism for schema-instance grounding beyond surface retrieval.

---

## 7. Isolation & Spend Confirmation

- EXP-009 (`exp/text2sql-swarm`, `/home/vm/.cache/exp009*`, v1/v2 artifacts/adapters) **untouched**.
- EXP-010 Blood (`/home/vm/repositories/onb-swarm-exp010`, `exp/exp010-blood`, `onb-swarm-exp010*` kernels) **untouched**; model GGUF read-only from `/home/vm/.cache/exp010_blood/models/`.
- Kaggle GPU kernels launched: **0**. Modal spend: **$0.00**. No LoRA/cartridge training performed.
