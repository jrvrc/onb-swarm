# EXP-011 — Semantic-BI (NL → typed QueryIR → deterministic SQL compiler)

**Honest label: Semantic-BI (`NL → QueryIR → SQL`), NOT unconstrained Text-to-SQL.**
The model never authors arbitrary SQL in the Semantic-BI arms (B/C). It emits a
closed-world typed `QueryIR` JSON object constrained by a schema-derived GBNF
grammar; the deterministic compiler resolves FK joins, emits safe SQLite SQL,
and rejects unknown keys/metrics/dimensions, type/operator mismatches,
unreachable/ambiguous joins, and invalid HAVING/ORDER BY fields. Raw text-to-SQL
is a separate baseline arm (Arm A) for direct comparison on the same schemas
and questions.

## Deliverables

- Core implementation: `src/onb_swarm/semantic_sql.py`
  - `SemanticLayer` (typed tables/columns, PKs, declared FK edges, reusable
    dimensions and simple/composite/ratio/UNION ALL metrics)
  - dynamic per-schema GBNF (`build_queryir_gbnf`) enumerating legal metric,
    dimension, operator and sort-dir names
  - strict typed `QueryIR` validation and deterministic `compile_ir_to_sql`
  - `SemanticGuardOracle` (0.00 / 0.25 / 0.60 / 1.00 monotonic rank, grounding
    and intent lints, structured blame ids + repair hints)
  - `extract_ir_regex` fair non-LLM keyword/regex baseline (Arm R)
- Schemas + deterministic primary/hidden SQLite DB builders:
  `experiments/semantic_sql/schemas.py`
- Benchmark generation and audits: `experiments/semantic_sql/benchmark.py`
- Generated artifacts: `experiments/semantic_sql/artifacts/`
  - `schemas.json`, `dev.jsonl` (72 rows = 60 base + 12 perturbation variants),
    `test.jsonl` (120 rows), `audit.json`, `manifest.json`
  - primary/hidden DB fixtures under `artifacts/dbs/`
- Tests: `tests/test_semantic_sql.py`

## Benchmark design (anti-cheating)

- 8 realistic multi-table enterprise schemas: SaaS Billing, E-Commerce
  Orders/Returns, Sports League (dev: 3 schemas) and Projects/HR,
  Logistics/Cargo/Safety, Healthcare Appointments, University Enrollments,
  Support Tickets/SLAs (test: 5 schemas).
- Schema-disjoint and phrasing-template-disjoint splits: **0 shared**
  schemas/tables/metric/dimension names and **0 shared** sentence-template
  skeletons between dev and test.
- Four slices: `lexical` (25–29%), `paraphrase_synonym` (~25%),
  `negation_and_distractor` (~21–25%), `composite_multihop` (~25%).
- ≥70% of dev questions and 75% of test questions are non-lexical.
- Every schema defines reusable neutral metrics/dimensions with realistic
  confusable distractors and 1–2 composite/ratio/UNION ALL metrics. **No
  per-question answer metrics or paraphrase aliases are put in the schema
  prompt.** Paraphrase-slice questions have programmatically verified zero
  lexical-token overlap with all metric/dimension names in their schema.
- Hidden DB fixtures use a different seed and row counts; all gold queries
  match compiled gold SQL on both primary and hidden DBs, and wrong
  metric/distractor/equality/comparison/year/dropped-filter/sort mutations are
  distinguishable on the hidden DB (see `artifacts/audit.json`).

## QueryIR expressivity limits

The typed IR intentionally **cannot** express:

- window functions (running totals, rank/percentile, LAG/LEAD);
- correlated/scalar subqueries in filters or HAVING;
- arbitrary ad-hoc expressions, CASE expressions authored by the model, or
  DISTINCT projections;
- model-authored UNION/INTERSECT/EXCEPT (only pre-declared schema UNION ALL
  metrics are supported);
- HAVING on dimensions or nested aggregate expressions;
- joins outside the declared FK graph (disconnected/ambiguous joins fail
  closed; no Cartesian products are possible);
- free-form SQL, output formatting/aliases, or multi-statement queries.

## Artifact build

```bash
cd /home/vm/repositories/onb-swarm-semantic-sql
PYTHONPATH=src:. /home/vm/.venvs/onb-text2sql/bin/python \
  experiments/semantic_sql/benchmark.py
PYTHONPATH=src /home/vm/.venvs/onb-text2sql/bin/python -m pytest -q
```

## Phase-1 CPU baseline (zero LoRA, zero GPU, `$0.00` Modal)

Arms evaluated on the 72-row dev split (60 base + 12 paired perturbation rows)
using local CPU `open-neural-bus.cpp` `onb-server`, frozen
`Qwen2.5-Coder-1.5B-Instruct Q4_K_M` (read-only GGUF from
`/home/vm/.cache/exp010_blood/models/`):

- **Arm R** — non-LLM regex/keyword extractor → compiler → SQLite
- **Arm A** — raw Text-to-SQL → SqlOracle → SQLite
- **Arm B** — Semantic-BI query IR under schema-derived GBNF → compiler → SQLite
- **Arm C** — Arm B + up to 2 deterministic `SemanticGuardOracle`
  blame/hint repair retries with `rollback_on_regress` (no LLM Verifier; oracle
  sees only primary DB for repair, hidden DB used only for EX scoring)

Run:

```bash
PYTHONPATH=src:. /home/vm/.venvs/onb-text2sql/bin/python \
  experiments/semantic_sql/scripts/run_cpu_baseline.py
```

Outputs: `artifacts/cpu_baseline_report.json`, `artifacts/cpu_baseline_full.json`.

**Stop after Phase 1.** No LoRA/cartridge training or GPU/Modal job is launched
by this phase.
