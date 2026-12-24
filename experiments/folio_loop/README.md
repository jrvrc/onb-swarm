# FOLIO 4-Role Verification Loop (EXP-002)

Does the 4-role stigmergic loop architecture proven on templated ZebraLogic
(`91.7%`) generalize to human-written First-Order Logic (`tasksource/folio`,
held-out `validation`: 203 rows / 73 stories) on one frozen
`Qwen/Qwen2.5-1.5B-Instruct` host?

## Protocol (pre-registered)

- **Split hygiene:** `train` (1,001 rows / 340 stories) split by `story_id`
  into train / internal `dev_val` (~120 rows); assert `0` `story_id`,
  `0` premise, `0` conclusion / sentence-line overlap vs `validation`.
  `τ_flag` and templates tuned only on internal `dev_val`.
- **Safe FOL compiler** (`src/onb_swarm/fol_compiler.py`): deterministic JSON
  AST (`onb.schema.v2`, `sort_keys=False`, `op` first), depth cap `<= 6`,
  `sanity_gate` (variables, exact arity, vocabulary), Z3 3-way entailment over
  an uninterpreted sort with SQLite policy caps (`max_solver_timeout_ms=500`,
  `max_formulas=40`, `max_quantifier_depth=3`). No `exec()` on model output.
- **Arms:** Arm 0 frozen Direct/CoT · Arm 1 vocab+Formalizer A+Z3 (0 rounds) ·
  Arm 2 matched-decode-token best-of-N Formalizer A clones (`T=0.4`) ·
  Arm 3 4-role loop (`Vocab Extractor → Formalizer A → Inverse Verifier ONB
  path → Canonical Rewriter + Formalizer B → Z3 + non-destructive
  consistency-preserving rollback over `onb.blackboard.v1`).
- **Budget/safety:** total Modal spend `<= $1.45`; explicit Volume
  checkpoints (never `/tmp`); all Modal apps stopped; `0.000000%` idle drift,
  `merged=false`, `prefill_disabled_verified=true`, `0/500` idle FP, `1.000`
  sensor recall.

## Layout

```text
experiments/folio_loop/
  folio_data.py            prompts, synthetic FOL generator, verifier mutations
  folio_runtime.py         Modal/ONB runtime: training + constrained decode
  scripts/prepare_data.py  local CPU data prep + parser round-trip stats
  scripts/train_modal.py   Modal L4 training of 3 tiny LoRAs (ONB-path verifier)
  scripts/eval_modal.py    Modal L4 evaluation of all 4 arms (resumable)
  scripts/report_local.py  recompute McNemar / render RESULTS.md (CPU)
  data/                    prepared train/dev/synthetic + validation inputs/labels
  policy/folio_policy.db   SQLite solver policy caps
  adapters/                unmerged PEFT adapters (Formalizer A/B, Verifier)
  artifacts/               raw reports, cases, McNemar, spend ledger
  RESULTS.md               final report
```
