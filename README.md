# onb-swarm

**Why it's cheap to try:** the swarm loads a single model and keeps each role's state in SQLite, so extra agents reuse the same weights rather than requiring their own machine. That makes multi-agent experiments affordable for small teams. Tested on NVIDIA T4 and L4; a 16 GB GPU such as an RTX 3090 should be enough to reproduce the runs. For the headline 1.5B swarm, a 12 GB RTX 3060 should be sufficient as well; 16 GB leaves headroom for the larger Dory2.0-4B experiments.

![Open Neural Bus architecture diagram](docs/architecture.svg)

**Emergent & stigmergic multi-role swarm lab built on [`open-neural-bus>=1.1.0`](https://github.com/jrvrc/open-neural-bus).**

Day-one verified benchmark: a **4-role heterogeneous stigmergic ZebraLogic swarm** over `onb.blackboard.v1` on **one frozen `Qwen/Qwen2.5-1.5B-Instruct` host** across all **1,000 `ZebraLogicBench grid_mode` puzzles** — jumping from a single-cartridge baseline **88.6% → 89.8% matched best-of-N → 91.7% four-role swarm** while keeping baseline conformance and safety invariants intact.

📓 **Lab log:** see [`EXPERIMENTS.md`](EXPERIMENTS.md) for the pre-registered protocol, verified metrics, failed/rejected attempts, honest compute parity, safety invariants, and exact Modal spend per experiment (EXP-001 ZebraLogic; EXP-002 FOLIO 4-role verification loop).

## Headline results (all 1,000 puzzles, one frozen host)

| Arm | Correct | Acc | Small | Medium | Large | X-Large | Pair | Value | Per-clue final | Extra decode tokens | GPU wall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 1** single cartridge `v7.1` (saved, zero GPU re-spend) | 886 | 88.6% | 311/320 | 265/280 | 172/200 | **138/200 (69.0%)** | 30/41 | 856/959 | 10,209/10,388 | 221,408 saved | 2006.4 s saved |
| **Arm 2** matched-compute best-of-N Parser A clones (`T=0.4`, Z3 `unique_sat`/majority) | 898 | 89.8% | 313/320 | 268/280 | 177/200 | **140/200 (70.0%)** | 30/41 | 868/959 | 10,222/10,388 | 36,211 / cap 36,214 | 240.6 s |
| **Arm 3** 4-role pheromone swarm (Parser A → Inverse Verifier → Canonical Rewriter → Parser B) | **917** | **91.7%** | 312/320 | 270/280 | 181/200 | **154/200 (77.0%)** | 31/41 | 886/959 | **10,230/10,388 (98.48%)** | **36,214** (rewriter 17,019 + Parser B 19,195) | **525.1 s** |

- **Failure taxonomy (`wrong_solution`):** `10 → 9 → 3`; **`under_constrained`:** `54 → 44 → 34`; `unsat`: `50 → 49 → 46`. Arm 3 solved **5/10** Arm-1 `wrong_solution` cases.
- **Non-unique rescues:** **28/31** newly solved non-unique puzzles came from `Canonical Rewriter + Parser B` (**3** from original-text Parser B; 78 non-unique puzzles remain unsolved).
- **Unique-sat protection:** 789 untouched skips (788 correct), 67 rollback-preserved, 33 accepted alternatives; **3,695 `onb.trace.v2` spans** all carrying `role`, `round`, `pheromone_delta`, `rollback`.
- **Reproducible artifacts:** `experiments/zebralogic_swarm/artifacts/swarm_zebralogic1000_modal.{json,cases.jsonl,md}`, `swarm_zebralogic1000_mcnemar.json`, `swarm_adapters_training_summary.json`.

### Exact McNemar significance (discordant pairs = A-only correct / B-only correct)

| Comparison (Arm A vs Arm B) | Correct A vs B | Discordant (fixed / regressed) | Net | Exact two-sided p | Continuity χ² (df=1) | p (χ²) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| Arm 3 vs Arm 1 — overall (1,000) | 917 vs 886 | 41 (36 / 5) | +31 | **7.84157e-07** | 21.951 | 2.79669e-06 |
| Arm 3 vs Arm 1 — X-Large (200) | 154 vs 138 | 18 (17 / 1) | +16 | **0.000144958** | 12.500 | 0.000406952 |
| Arm 3 vs Arm 2 — overall (1,000) | 917 vs 898 | 35 (27 / 8) | +19 | **0.00187823** | 9.257 | 0.00234579 |
| Arm 3 vs Arm 2 — X-Large (200) | 154 vs 140 | 14 (14 / 0) | +14 | **0.00012207** | 12.071 | 0.000512005 |
| Arm 2 vs Arm 1 — overall (1,000) | 898 vs 886 | 14 (13 / 1) | +12 | **0.00183105** | 8.643 | 0.00328346 |
| Arm 2 vs Arm 1 — X-Large (200) | 140 vs 138 | 4 (3 / 1) | +2 | 0.625 | 0.250 | 0.617075 |

Arm 3's gain is significant overall vs both the single cartridge and the matched-token best-of-N control, and on X-Large it improves 14/14 discordant pairs against Arm 2.

### Honest compute parity note

- **Generated tokens were matched:** Arm 2 used `36,211` vs Arm 3 `36,214` (delta `-3`, `99.9917%` of the cap).
- **Total compute was not matched:** Arm 3 additionally ran the `Inverse Verifier` forward scoring pass over all `10,388` clues (`11,338` total forward calls) and took **525.1 s** vs Arm 2's **240.6 s** (**2.18×** wall time). Arm 3 is therefore a *quality-per-generated-token* matched comparison, not an equal-FLOP comparison.

## Key engineering finding: frozen-prefill vs full-sequence verifier mismatch

The first full-sequence-trained Inverse Verifier looked excellent (`95.4%` hard-negative rejection at `4.8%` false alarm) — but that gate was measured with the LoRA active during the whole sequence. On the required ONB deployment path (frozen-host prefill with LoRA OFF, then last-token refresh/decode with LoRA ON), the same adapter dropped to **`77.2%` rejection at `4.4%` FA** and blew up to `24.4%` FA at its manifest threshold (4,687/10,388 test flags). The fix was to train on the exact ONB frozen-prefill + last-token path, correct the binary label pairing `[NO, YES]`, and save a single unmerged two-checkpoint model soup (`0.625*B + 0.375*C`) as one `r=8` layers `17..27` LoRA: **`92.0%` hard-negative rejection at `5.0%` FA** (`raw_acc=0.928`, `tau_flag=0.679179`), still `merged=false`.

Parser B: unmerged `r=8, alpha=16, layers 17..27` diverse LoRA; synthetic validation **`97.0%` teacher-forced exact (970/1000)** and **`100%` constrained sample (40/40)**, batched globally by grid width with strict per-puzzle enum post-validation.

## Package layout

```text
src/onb_swarm/
  pheromone.py      SQLite clue-pheromone board over onb.blackboard.v1
                    (decay rho, rollback_on_regress, unique_sat-only guard)
  orchestrator.py   4-role loop (Parser A, Verifier, Rewriter, Parser B)
                    with onb.trace.v2 spans; solver-agnostic hooks
  mcnemar.py        exact discordant-pair McNemar statistics + CLI
  safety.py         0.0 idle-drift + onb.fork.v2 scope checks (onb.backends)
  tool.py           solver adapter over onb.tool.v1
  grounding.py      clue grounding adapter over onb.grounding.v1
  sync.py           blackboard replication over onb.sync.v1
  fol_compiler.py   safe FOL JSON-AST compiler + Z3 3-way entailment + gold parser
  fol_loop.py       4-role FOLIO verification loop over onb.blackboard.v1
  escalation.py     N-tier stage-batched EscalationPolicy + pluggable TierBackend
                    (local / stage-batched / remote HTTP stub) + matched-rate
                    random_escalation control
  oracle.py         tiny Oracle protocol / Verdict / onb.tool.v1 adapter
  schema_repair.py  self-contained non-puzzle JSON policy-rule config repair oracle
  bench_stats.py    CPU Single vs best-of-N vs Swarm summary helper + CLI
  trace_replay.py   zero-dependency static HTML trace replay loader/renderer
  byzantine_demo.py simulated CPU poisoned-peer demo core
scripts/analyze_mcnemar.py
scripts/demo_byzantine.py
scripts/replay_trace.py
examples/schema_repair_demo.py
experiments/zebralogic_swarm/
  artifacts/        certified 1,000-puzzle report/cases/McNemar/adapters summary
  adapters/         swarm_verifier_lora/ (1.7 MB) + swarm_parser_b_lora/ (1.7 MB)
  scripts/          reproduce_metrics.py, eval_zebralogic1000_modal.py,
                    train_adapters_modal.py
experiments/folio_loop/  EXP-002 FOLIO 4-role verification loop (negative result;
                          see RESULTS.md + root EXPERIMENTS.md)
tests/              standalone CPU pytest suite
```

LoRA adapters total **3.4 MB** (well under the 25 MB threshold) and are checked in as standard `r=8` PEFT `adapter_model.safetensors` + configs/manifests. No monorepo imports are required: the package only imports public `onb` modules (`onb.blackboard`, `onb.trace`, `onb.backends`, `onb.tool`, `onb.grounding`, `onb.sync`, `onb.fork`).

## Install & quickstart

`open-neural-bus>=1.1.0` is published from Git tags; if not yet on your PyPI index, install the tag first:

```bash
git clone https://github.com/jrvrc/onb-swarm.git
cd onb-swarm
pip install "open-neural-bus @ git+https://github.com/jrvrc/open-neural-bus.git@v1.1.0"
pip install -e ".[dev]"          # or ".[eval]" / ".[train]" for GPU roles
pytest -q
python experiments/zebralogic_swarm/scripts/reproduce_metrics.py
```

CPU-only demos / helpers (zero GPU, zero paid API calls):

```bash
python examples/schema_repair_demo.py
python scripts/demo_byzantine.py                 # simulated 4-peer CPU demo
python scripts/replay_trace.py --sample --out /tmp/onb_replay_sample.html
python -m onb_swarm.bench_stats                  # ZebraLogic 886 / 898 / 917
```

Minimal usage of the public package:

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

## Safety, zero-leakage & spend

- **Safety invariants:** idle drift `max_loss_diff=0.0` (`0.000000%`), LoRA OFF on prefill/idle, `prefill_disabled_verified=true`, `merged=false`, idle FPR `0/500`, sensor held-out positive recall `1.000`, explicit Modal Volume checkpoint (never `/tmp`); all Modal apps stopped.
- **Zero-leakage:** training/calibration only on disjoint synthetic pools; split clue/entity/prompt overlap vs the 1,000 test puzzles is `0/0/0` (verifier and Parser B synthetic pools also `0/0/0`; only 4 shared month value tokens `feb, jan, mar, may` are honestly noted).
- **Exact Modal spend:** total task actual billing **`$1.45121`** vs `$1.65` cap (remaining `$0.19879`; available balance `~$2.46` untouched). Eval actual `$0.63992` (failed OOM attempt `$0.39999` + successful run `$0.23993`); training/adapters actual `$0.74507` vs `$0.65` allocation (**+$0.09507 honest overage** from deployment-path verifier re-training/soup); diagnostics/soup `$0.06622`. This repository launch itself spent **`$0.00` GPU**.

## Post-certification `unique_sat`-only replacement guard

The certified `917/1,000` run exposed one initially-solved regression (`lgp-test-2x5-9`: an accepted alternative changed `unique_sat → unsat` despite mean verifier log-odds rising `3.15 → 4.075`). `strict_entailment_validator` now requires `candidate.status == "unique_sat"` before replacing any committed `unique_sat` solution, in addition to strictly higher mean entailment log-odds. The guard was added **after** certification with **zero GPU re-spend**; the certified JSON/cases artifacts were not modified and still report `917/1,000`. Future runs will roll back that class of regression (covered by `tests/test_onb_swarm.py::test_unique_sat_replacement_guard_rejects_unsat_with_higher_logodds`).

## Status & honesty matrix

| Status | Scope | Evidence / claim boundary |
| :--- | :--- | :--- |
| **Certified on real benchmarks** | ZebraLogicBench `grid_mode` (1,000 puzzles, frozen `Qwen2.5-1.5B-Instruct`) | 886 → 898 → 917 correct (88.6% → 89.8% → 91.7%); overall Arm 3 vs Arm 1 exact McNemar `p = 7.84157e-07`; X-Large Arm 3 vs Arm 2 `14 / 0` fixed/regressed, `p = 0.00012207`; saved artifacts recomputed by `reproduce_metrics.py` and `bench_stats`. |
| **Bounded / honest negative** | FOLIO held-out validation with the same 1.5B frozen-host stack | EXP-002 36.9% vs frozen Direct 45.3% (no reliable gain over Arm 1, `p = 0.5078`); EXP-004 Arm 1-only negative (`35.5%`, verifier below branch); see `EXPERIMENTS.md`. The EXP-007 Dory2 continuation is in progress on a separate branch; no new EXP-007 result is claimed on this branch. |
| **CPU-verified / simulated demos** | New `EscalationPolicy`, JSON policy repair oracle (`schema_repair_demo.py`), CPU-only simulated `demo_byzantine.py`, static `replay_trace.py`, `bench_stats` helper | Deterministic CPU unit tests and simulated demos only; `demo_byzantine.py` is explicitly a **simulated CPU fault-tolerance demo** (no GPU model and no benchmark metric claimed). No paid APIs or GPU spend. |

## Next experiments

1. **FOLIO v2.1 (EXP-004, Arm 1 only):** raising Formalizer A to 384 tokens lifted internal dev sanity pass `77.0% -> 93.2%` (`23/339` still truncated; raw logs persisted), and `onb.fork.v2` active upper-layer prefill (`0..16` frozen, LoRA `17..27` ON) lifted dev verifier rejection `47.9% -> 58.3%` at `4.7%` FA — still below the `72%` branch, so Arm 2/3 were skipped; Arm 1 scored `35.5%` vs frozen Direct `45.3%` (`p=0.0953`); see `EXPERIMENTS.md` EXP-004. EXP-002/003 raw artifacts preserved.
2. **Byzantine contagion & immune swarm phase transitions** — inject adversarial/timeout/poisoned roles over signed replication packets (`onb.sync.v1`) and map consensus breakdown vs pheromone `rho` / quorum thresholds.
3. **`.nmod` social emergence** — exchange cartridge-level "memes" (bounded LoRA/task deltas) between frozen hosts through the ONB cartridge bus (`onb.cartridge`/`onb.fork`) and measure emergent task specialization.

Built on **[open-neural-bus](https://github.com/jrvrc/open-neural-bus)** — frozen hosts, unmerged zero-drift cartridges, `onb.blackboard.v1` rollback governance, and `onb.trace.v2` observability.
