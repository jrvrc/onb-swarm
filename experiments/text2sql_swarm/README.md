# EXP-009 — Unified `RoleSpec` Auto-Train/Auto-Switch Swarm (Text-to-SQL)

Branch: `exp/text2sql-swarm` (merged into `main`). Zero Modal spend.
**Status: experimental / negative-result** — not a default or production
Text-to-SQL bundle. v1 `test_eval`: Arm 3 Swarm tied Arm 1 at `130/200`
(`0/0` discordant, not a win over Arm 1 or Arm 2); v1 Repairer collapsed to
echo. v2 Verifier/Repairer training completed on-policy, but the automated
gate decision is **`HOLD AT GATE`** and Arm 3 v2 `test_eval` was not launched.
Full v1/v2 results are recorded in `experiments.md`.

Base host: **`Qwen/Qwen2.5-Coder-1.5B-Instruct`** (Apache-2.0, 28 layers,
`d=1536`). Training scope: unmerged `r=8`, `alpha=16`, `q_proj`/`v_proj`
LoRA on layers **17..27** (`> L_fork=16`), `prefill_mode="off"` (frozen prompt
prefill, LoRA-active continuation).

## Added SDK surface

* `src/onb_swarm/pipeline.py`
  * `RoleSpec` + `SwarmPipeline.register()` / `prepare_cartridges()` / `run()`
  * cartridge verification (`bundle_check` finite tensors, `layers > l_fork`,
    `merged=false`) and training recipe with EXP-007 guards
    (`mix_within_lengths`, finite pre-backward checks, fail-fast
    `FailFastGradScaler` floor `min_scale=1.0`, GC/CUDA cleanup between roles)
  * optional `open-neural-bus.cpp/scripts/export_cartridge.py` GGUF hook
  * one frozen host preflight (`0.0%` idle drift, `SECURITY_OVERRIDE`
    `0`-token short-circuit), isolated per-role scratch KV ids, strict
    monotonic commit + verifier-confidence tie-break only on equal `exec_ok`
    rank, SQLite `rollback_on_regress`, duplicate-patch hash dedup, and
    `onb.trace.v2` spans compatible with `scripts/replay_trace.py`
* `src/onb_swarm/sql_oracle.py`
  * read-only `sanity_gate` (`SELECT`/`WITH` only, no multi-statements/DML/DDL/
    `PRAGMA`/`ATTACH`/`VACUUM`), isolated `:memory:` execution with read-only
    authorizer + `<= 500_000` VM-step progress timeout
  * deterministic ranks: `0.0` syntax/unsafe, `0.25` runtime/missing identifier/
    timeout, `0.60` empty_result, `1.00` exec_ok (never reads gold fields)
  * post-hoc EX evaluator with float tolerance and ordered vs unordered
    multiset handling; dynamic per-schema identifier grounding + ordered
    schema token guidance
* `experiments/text2sql_swarm/`
  * `dataset.py` — normalized schema/table fingerprints, strict schema-disjoint
    splitting, programmatic REPAIR/verifier SQL mutations, role prompts
  * `scripts/audit_dataset.py` — CPU dataset audit + local split builder
  * `scripts/exp009_text2sql_kaggle.py` — Kaggle T4×2 `--stage prepare|smoke|train|eval`
  * `artifacts/dataset_audit.json` — committed compact audit report (no rows)
* `tests/test_text2sql_swarm.py` — CPU contracts for oracle ranks/firewall/
  timeout/EX, pipeline registration/cartridge checks/auto-switch/rollback/
  refinement/dedup/security gate, and schema-disjoint partitioner

## Dataset audit result (`gretelai/synthetic_text_to_sql`, Apache-2.0)

* Audited raw rows: **105,851** (train `100,000` + test `5,851`)
* Clean single-query read-only `SELECT`/`WITH`, executes in `:memory:` and
  returns non-empty rows: **61,626** (**58.2196%** yield)
* Gate rejections: non-SELECT/WITH `10,604`; multiple statements `496`;
  forbidden keywords `369`; remaining rejected by execution/empty status
* Clean unique normalized schemas/table signatures: `48,042` full schema
  signatures / `19,081` table-name signatures
* Strictly disjoint splits (seed `20261227`, zero shared schema AND table
  signatures across all primary splits):
  * `train_proposer`: 3,500 rows / 3,500 schemas
  * `train_verifier`: 3,500 balanced pairs (1,750 YES / 1,750 NO) /
    1,750 schemas
  * `train_repairer`: 1,750 pairs / 1,750 schemas
  * `dev_gate`: 250 rows / 250 schemas (plus `dev_verifier` 476 derived pairs
    on 238 dev schemas for `<=5%` FAR calibration/proposer sanity)
  * `test_eval`: **200 rows / 200 held-out unseen schemas**

Generated JSONL splits are local-only (`experiments/text2sql_swarm/data/`
git-ignored); no dataset rows or model weights are committed.

## Estimated Kaggle T4×2 wall-clock (not yet launched)

Rough one-epoch estimates on free Kaggle T4×2 (1.5B, `bs=2`, `grad_accum=4`,
`max_length=1024`, frozen-prefill role training, fresh KV per call):

| Phase | Estimate |
| :--- | ---: |
| Proposer cartridge (3,500 rows, layers 17..27) | 8–12 min |
| Verifier cartridge (3,500 pairs, exact-length mixed) | 8–12 min |
| Repairer cartridge (1,750 pairs) | 4–7 min |
| **All 3 cartridges + verification/export overhead** | **~25–40 min** |
| Arm 0 Bare Base (200 items) | 4–8 min |
| Arm 1 Single Proposer A (200 items) | 4–8 min |
| Arm 2 Matched best-of-N (`k=4`, 200 items) | 15–25 min |
| Arm 3 RoleSpec Auto-Switch Swarm (200 items) | 15–30 min |
| **Total eval wall-clock** | **~40–70 min** |

Run `--stage smoke` on T4×2 first (1 step/role + 1 item) before full `train` /
`eval`. Estimated timings above are historical planning notes; actual v1/v2
results and the v2 `HOLD AT GATE` decision are in `experiments.md`.
