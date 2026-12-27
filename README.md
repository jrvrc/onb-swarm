# onb-swarm

![Open Neural Bus architecture diagram](docs/architecture.svg)

**Thesis:** one frozen base model per host can run specialized roles, N-tier escalation, and signed peer swarms when every handoff is guarded by deterministic tools, monotonic rollback, and matched-token controls.

Built on [`open-neural-bus>=1.1.0`](https://github.com/jrvrc/open-neural-bus). **Why it is cheap to try:** the swarm loads a single model and keeps role state in SQLite, so extra agents reuse the same weights instead of requiring their own machine. Tested on NVIDIA T4 and L4; a 16 GB GPU such as an RTX 3090 should reproduce the runs, and a 12 GB RTX 3060 should suffice for the headline 1.5B swarm. No paid APIs are required for the CPU tooling below.

## Three composable topologies

| Topology | Axis | Shape | VRAM contract |
| :--- | :--- | :--- | :--- |
| **Role Loop** | Depth | Specialized roles iterate over one shared SQLite blackboard (`onb.blackboard.v1`), e.g. Parser A → Inverse Verifier → Canonical Rewriter → Parser B. | One frozen host; roles reuse the same weights. |
| **Tiered Escalation** | Scale | `EscalationPolicy` batches unresolved items through `Tier 0..K` with the same monotonic-rank rollback gate and optional matched-rate random control. | Stage-batched: one tier backend resident at a time. |
| **Decentralized Swarm** | Distribution | Peers exchange signed/verified state over `onb.sync.v1`; deterministic sanity gates and rollback quarantine poisoned peers. | Virtual tiers / staged roles preserve low VRAM across the mesh. |

These topologies compose: the certified ZebraLogic run is a Role Loop, the CPU escalation layer adds Tiered Escalation, and the simulated Byzantine demo exercises signed Decentralized Swarm behavior.

📓 **Lab log:** [`EXPERIMENTS.md`](EXPERIMENTS.md) for pre-registered protocols, verified metrics, failed/rejected attempts, compute parity, safety invariants, and Modal spend. Engineering war stories are in [`docs/engineering_notes.md`](docs/engineering_notes.md).

## Certified ZebraLogic result (apples-to-apples, one frozen host)

**ZebraLogicBench `grid_mode`, all 1,000 puzzles, one frozen `Qwen/Qwen2.5-1.5B-Instruct` host.** Every number below is emitted by `python -m onb_swarm.bench_stats` from the saved artifacts.

| Scope | Arm | Correct | Acc | `full_run_tok/item` | `extra_tok/item` | `extra_tok/spend_item` | Rollback saves |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall `n=1000` | **Single** (`v7.1` saved) | 886/1000 | 88.6% | 221.408 | – | – | – |
| Overall `n=1000` | **Matched-Token best-of-N** | 898/1000 | 89.8% | 246.425 | +36.211 | 332.211 (n=109) | – |
| Overall `n=1000` | **Swarm** (4 roles) | **917/1000** | **91.7%** | 246.428 | +36.214 | 171.630 (n=211) | **67** |
| X-Large `n=200` | **Single** (`v7.1` saved) | 138/200 | 69.0% | 439.100 | – | – | – |
| X-Large `n=200` | **Matched-Token best-of-N** | 140/200 | 70.0% | n/a | 126.075 | 413.361 (n=61) | – |
| X-Large `n=200` | **Swarm** (4 roles) | **154/200** | **77.0%** | n/a | 112.345 | 252.461 (n=89) | – |

- **X-Large:** Swarm vs best-of-N is **`14 fixed / 0 regressed`**, exact McNemar **`p = 0.00012207`**, with **10.9% fewer extra tokens** than best-of-N (`112.345` vs `126.075` extra tokens/item; `22,469` vs `25,215` total extra decode tokens).
- **Token accounting:** Single `full_run_tok/item` is saved v7.1 `generated_tokens_total` (initial Parser-A + repair) per item. Arm 2/3 `extra_tok/item` is incremental decode tokens over the saved initial Parser-A base (`210,214` overall = `221,408 - 11,194`), divided by all items in scope; `extra_tok/spend_item` divides the same tokens only by items spending `>0`. Overall full-run Arm 2/3 totals are reconstructed as `210,214 + 36,211 = 246,425` and `210,214 + 36,214 = 246,428`; the per-bucket base split is absent from the artifact, so X-Large full-run totals stay `n/a` rather than fabricated. Metrics cover generated tokens only (prompt/verifier forward tokens excluded).
- **Exact McNemar (two-sided, fixed / regressed):**

| Comparison | A vs B | Fixed / regressed | Exact p |
| :--- | :---: | :---: | ---: |
| Arm 3 vs Arm 1 — overall | 917 vs 886 | 36 / 5 | 7.84157e-07 |
| Arm 3 vs Arm 2 — overall | 917 vs 898 | 27 / 8 | 0.00187823 |
| Arm 3 vs Arm 1 — X-Large | 154 vs 138 | 17 / 1 | 0.000144958 |
| **Arm 3 vs Arm 2 — X-Large** | **154 vs 140** | **14 / 0** | **0.00012207** |
| Arm 2 vs Arm 1 — overall | 898 vs 886 | 13 / 1 | 0.00183105 |

- **Saved artifact detail:** failure taxonomy `wrong_solution` `10 → 9 → 3`, `under_constrained` `54 → 44 → 34`, `unsat` `50 → 49 → 46`; unique-sat protection kept `789` untouched skips and `67` rollback-preserved states; `3,695` `onb.trace.v2` spans carry role/round/pheromone/rollback data.
- **Compute parity:** generated tokens were matched (`36,211` vs `36,214`; delta `-3`, `99.9917%` of cap), but total compute was not: Arm 3 ran the Inverse Verifier forward pass over all `10,388` clues (`11,338` forward calls) and took `525.1 s` vs Arm 2 `240.6 s` (`2.18×` wall). This is a *quality-per-generated-token* matched comparison, not equal-FLOP.

Reproducible artifacts live in `experiments/zebralogic_swarm/artifacts/` (saved report/cases/McNemar/adapters summary). LoRA adapters total **3.4 MB** and are not merged into the frozen host.

## Runnable CPU Demos & Quickstart

Install and verify locally (CPU only, zero GPU, zero paid API calls):

```bash
git clone https://github.com/jrvrc/onb-swarm.git
cd onb-swarm
pip install "open-neural-bus @ git+https://github.com/jrvrc/open-neural-bus.git@v1.1.0"
pip install -e ".[dev]"
pytest -q
python experiments/zebralogic_swarm/scripts/reproduce_metrics.py   # must PASS (886 / 898 / 917)
python -m onb_swarm.bench_stats                                     # correct scoped token table
```

CPU demos and tools:

```bash
python examples/schema_repair_demo.py          # 3-tier PolicyRepairOracle, locked clues preserved
python examples/code_repair_demo.py            # CPU mock-proposal CodeTestOracle + rollback loop
python scripts/demo_byzantine.py               # SIMULATED CPU fault-tolerance demo (not a benchmark)
python scripts/replay_trace.py \
  --input tests/fixtures/sample_trace.jsonl \
  --out /tmp/onb_replay_sample.html            # static XSS-safe HTML trace replay viewer
python scripts/check_bundle.py --bundle-dir <path> \
  --require-adapter-only --check-hashes        # pre-upload release/license/FOLIO/finite-values guard
python scripts/audit_arg_order.py --jsonl <local-dev-jsonl>  # synthetic-safe swapped_args prototype
```

- **`scripts/demo_byzantine.py`** is explicitly a **simulated CPU fault-tolerance demo** (poisoned peer, Ed25519 verification, `sanity_gate`, rollback); it uses no GPU model and claims no benchmark metric.
- **`examples/schema_repair_demo.py`** drives a 3-tier `PolicyRepairOracle` through the real `EscalationPolicy`, blackboard, and rollback gate while preserving locked clues.
- **`examples/code_repair_demo.py`** runs a buggy Python module through `CodeTestOracle` (`unittest` in an isolated temp dir with hard timeout and network disabled); tier 1 regresses passing tests and is rolled back, tier 2 verifies.
- **`scripts/replay_trace.py`** renders `onb.trace.v2` JSON/JSONL or SQLite blackboards to one self-contained static HTML file with escaped content.
- **`scripts/check_bundle.py`** checks license/notice provenance, Dory2/Nemotron `OpenMDW-1.1` attribution, adapter-only packaging, accidental FOLIO data markers, finite safetensors/JSON values, and SHA256 manifests.
- **`scripts/audit_arg_order.py`** evaluates the pure-Python lexical argument-order checker on a user-supplied local dev JSONL; repository tests are 100% synthetic and no FOLIO rows are redistributed.

Minimal package usage:

```python
from onb_swarm import CluePheromoneBoard, PuzzleSpec, run_swarm_puzzle
from onb.trace import TraceRecorder

board = CluePheromoneBoard(rho=0.2, tau_pheromone=0.5, max_hops=3)
trace = TraceRecorder(schema="onb.trace.v2")
result = run_swarm_puzzle(
    puzzle_id="p1",
    header=PuzzleSpec(clues=("A is in house 1.", "B is red.")),
    initial_by_cid={1: [{"op": "at_house_1_based", "a": "A", "k": 1}], 2: []},
    initial_verifier_scores={1: {"p_yes": 0.99, "entailment_log_odds": 3.1}, 2: {"p_yes": 0.1, "entailment_log_odds": 0.2}},
    solve_fn=your_solver, verifier_batch_fn=score_batch,
    rewriter_batch_fn=rewrite_batch, parser_b_batch_fn=parse_b_batch,
    board=board, tau_flag=0.679179, trace=trace,
)
```

## Key engineering notes

- **Frozen-prefill verifier mismatch:** the first full-sequence-trained Inverse Verifier scored `95.4%` hard-negative rejection (`4.8%` FA) with LoRA active throughout, but dropped to **`77.2%` rejection (`4.4%` FA)** on ONB's frozen-host prefill path (LoRA OFF on prefill, ON last-token/decode). Retraining on that exact path, fixing binary pair order `[NO, YES]`, and saving an unmerged `r=8` layers `17..27` soup (`0.625*B + 0.375*C`) recovered **`92.0%` rejection at `5.0%` FA** (`raw_acc=0.928`, `tau_flag=0.679179`, `merged=false`).
- **XGrammar property order, `GradScaler` fail-fast, and exact-length mixing** are documented with exact counts in [`docs/engineering_notes.md`](docs/engineering_notes.md) (lessons 3–4 originate in EXP-007; results are recorded in [`EXPERIMENTS.md`](EXPERIMENTS.md)).

## Package layout

```text
src/onb_swarm/
  pheromone.py      SQLite clue-pheromone board over onb.blackboard.v1
  orchestrator.py   4-role loop (Parser A, Verifier, Rewriter, Parser B) + trace spans
  escalation.py     N-tier stage-batched EscalationPolicy, TierBackend, rollback gate
  oracle.py         tiny Oracle protocol / Verdict / onb.tool.v1 adapter
  schema_repair.py  JSON policy-rule config repair oracle
  code_oracle.py    isolated unittest/doctest/pytest CodeTestOracle Oracle
  arg_order_check.py lexical binary-predicate argument-order checker prototype
  bundle_check.py   pre-upload release/license/FOLIO/finite-values guard
  bench_stats.py    CPU Single vs best-of-N vs Swarm scoped summary helper + CLI
  trace_replay.py   zero-dependency static HTML trace replay loader/renderer
  byzantine_demo.py simulated CPU poisoned-peer demo core
  dory2_fork.py     coda-only LoRA/GDP fork hook, cache isolation, exact IDLE 0.0 drift
  knowledge_tool.py WordNet onb.tool.v1 bridge proposer + rollback consistency filter
  mcnemar.py        exact discordant-pair McNemar statistics + CLI
  safety.py         0.0 idle-drift + onb.fork.v2 scope checks
  tool.py / grounding.py / sync.py / fol_compiler.py / fol_loop.py
scripts/
  analyze_mcnemar.py  demo_byzantine.py  replay_trace.py
  check_bundle.py     audit_arg_order.py
examples/
  schema_repair_demo.py  code_repair_demo.py
experiments/zebralogic_swarm/   certified 1,000-puzzle artifacts/adapters/scripts
experiments/folio_loop/         EXP-002 FOLIO loop (honest bounded/negative result)
tests/                          standalone synthetic CPU pytest suite
docs/                           architecture.svg + engineering_notes.md
```

## Safety, zero-leakage & spend

- **Safety invariants:** idle drift `max_loss_diff=0.0` (`0.000000%`), LoRA OFF on prefill/idle, `prefill_disabled_verified=true`, `merged=false`, idle FPR `0/500`, sensor held-out positive recall `1.000`, explicit Modal Volume checkpoints (never `/tmp`); all Modal apps stopped.
- **Zero-leakage:** training/calibration used disjoint synthetic pools; split clue/entity/prompt overlap vs the 1,000 test puzzles is `0/0/0` (verifier/Parser B synthetic pools also `0/0/0`; only 4 shared month tokens `feb, jan, mar, may` are honestly noted).
- **Exact Modal spend:** total task actual billing **`$1.45121`** vs `$1.65` cap (remaining `$0.19879`; available balance `~$2.46` untouched). Eval actual `$0.63992`; training/adapters actual `$0.74507` vs `$0.65` allocation (**+$0.09507 honest overage**); diagnostics/soup `$0.06622`. This repository launch and all CPU demos/tools above spent **`$0.00` GPU**.

## Honesty & Status Matrix

| Status | Scope | Evidence / claim boundary |
| :--- | :--- | :--- |
| **Certified on real benchmarks** | ZebraLogicBench `grid_mode` (1,000 puzzles, frozen `Qwen2.5-1.5B-Instruct`) | **ZebraLogic `91.7%`** (`886 → 898 → 917`); overall Arm 3 vs Arm 1 exact McNemar `p = 7.84157e-07`; X-Large Arm 3 vs Arm 2 `14 / 0`, **`p = 0.00012207`**, `rollback_saves=67`; recomputed by `reproduce_metrics.py` and `bench_stats`. |
| **Honest negative / bounded** | FOLIO held-out with the same 1.5B frozen-host stack; EXP-005–007 Dory2.0-4B | **FOLIO 1.5B wall:** EXP-002 `36.9%` vs frozen Direct `45.3%` (`p = 0.5078`); EXP-004 Arm 1-only `35.5%` (verifier below branch). **FOLIO Dory2.0-4B (EXP-005/007):** frozen Direct `k=4` `121/203 (59.6%)`; EXP-007 arms `82–84/203 (40.4–41.4%)`, all below Direct (`p <= 2.2e-4`); Verifier gate failed (best `74.26%` rejection @ `4.73%` FAR; selected best-AUC r16 Epoch 2 `0.950273`, `72.19%` rejection). Full failed-gate eval is recorded in `EXPERIMENTS.md` (raw artifacts on `exp/dory2-cpu-prep`). |
| **CPU-verified / simulated demos** | `EscalationPolicy`, `PolicyRepairOracle`, `CodeTestOracle`, `demo_byzantine`, `replay_trace`, `check_bundle`, `arg_order_check` prototype | Deterministic CPU unit tests and simulated demos only. `demo_byzantine.py` is explicitly a **simulated CPU fault-tolerance demo** (no GPU model, no benchmark metric). `audit_arg_order.py` runs only on a user-supplied local JSONL and ships synthetic tests only. Zero paid APIs or GPU spend. |

## Next experiments

1. **Dory2.0-4B FOLIO (EXP-007 complete, negative):** Verifier rejection stayed below the strict 75% gate (best `74.26%` @ `4.73%` FAR; selected best-AUC r16 Epoch 2 `0.950273`, `72.19%` rejection) and all four eval arms stayed below frozen Direct (`40.4–41.4%` vs `59.6%`, `p <= 2.2e-4`). Next lever is Formalizer AST/Z3 quality and Verifier mutation coverage; reusable coda-LoRA/GDP fork and WordNet bridge core is now on `main`.
2. **Byzantine contagion & immune swarm phase transitions** over signed `onb.sync.v1` replication packets, mapping consensus breakdown vs pheromone `rho` / quorum thresholds.
3. **`.nmod` social emergence** — exchange bounded cartridge-level deltas between frozen hosts via `onb.cartridge` / `onb.fork`.

## Licensing & Attribution

- **Repo code, synthetic data, and adapters:** `Apache-2.0` (see [`LICENSE`](LICENSE)).
- **Dory2.0 base model weights:** `OpenMDW-1.1`; not bundled with adapter-only releases (run `scripts/check_bundle.py` before upload).
- **Upstream `Yale-LILY/FOLIO`:** `CC-BY-SA-4.0`; not redistributed in this repository or its test suite.

Built on **[open-neural-bus](https://github.com/jrvrc/open-neural-bus)** — frozen hosts, unmerged zero-drift cartridges, `onb.blackboard.v1` rollback governance, and `onb.trace.v2` observability.
