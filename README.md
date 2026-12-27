# onb-swarm

**Why it's cheap to try:** the swarm loads a single frozen model (`~3 GB` VRAM on T4/L4/RTX 3060, or `~2.2 GB` RAM on CPU via [`open-neural-bus.cpp`](https://github.com/jrvrc/open-neural-bus.cpp)) and keeps each role's state in SQLite, so extra agents reuse the same base weights rather than needing their own GPU. (`16 GB` VRAM leaves headroom for the larger `Dory2.0-4B` experiments.)

![Open Neural Bus architecture diagram](docs/architecture.svg)

**Verified multi-role, tiered-escalation, and signed peer-swarm lab built on [`open-neural-bus>=1.2.1`](https://github.com/jrvrc/open-neural-bus).**

Day-one verified benchmark: a **4-role heterogeneous stigmergic ZebraLogic swarm** over `onb.blackboard.v1` on **one frozen `Qwen/Qwen2.5-1.5B-Instruct` host** across all **1,000 `ZebraLogicBench grid_mode` puzzles** — jumping from a single-cartridge baseline **88.6% → 89.8% matched best-of-N → 91.7% four-role swarm** while keeping `0.000000%` idle drift and safety invariants intact.

📓 **Lab log:** see [`EXPERIMENTS.md`](EXPERIMENTS.md) for the pre-registered protocol, verified metrics, failed/rejected attempts, honest compute parity, safety invariants, and exact spend per experiment (EXP-001 ZebraLogic; EXP-002–007 FOLIO and Dory2.0-4B coda-LoRA experiments).

---

## How `onb-swarm` differs (vs. CrewAI / LangGraph / Multi-LoRA)

Running multiple prompted agents on top of **one** frozen `vLLM` or `llama.cpp` server is commodity—LangGraph, CrewAI, AutoGen, and plain Python loops all do that. And `vLLM` / `S-LoRA` / `LoRAX` already serve multiple full-model LoRAs on one host.

`onb-swarm` does **not** try to reinvent general agent chat. It targets four specific gaps where those setups break:

* **Not free-form chat loops (Zero destructive drift):** Standard multi-agent frameworks append to a shared conversation buffer, so a noisy agent can talk the swarm out of a working answer. `onb-swarm` isolates each role's generation KV, constrains outputs via `XGrammar`/`GBNF`, and commits only through **deterministic Tool Oracles (`Z3`, `pytest`, schema rules) + SQLite `rollback_on_regress`** (`67` rollback saves and `14 fixed / 0 regressed` vs. best-of-N on ZebraLogic X-Large).
* **Not prompt-only switching on `1.5B` (The `L_fork` advantage):** When a small `1.5B` model faces an unfamiliar formal DSL, prompt-only swarming collapses. On our 10-puzzle hard ZebraLogic CPU ablation, identical `Scatter + GBNF + Z3 + rollback` with **zero LoRA** scored **`2/10 (20%)`** (`42/86` noisy verifier flags, `2,287` wasted tokens), whereas specialized **`> L_fork` forks (`1.7 MB` each)** hit **`9/10 (90%)`** (`150` extra tokens)—while keeping `0 → L_fork` shared and **`0.000000%` idle drift**.
* **Inline `0`-token quarantine & edge sync (`onb.sync.v1`):** `h[L_fork]` probes short-circuit poisoned prompts at **`0` generated tokens** before tools or broadcasts execute, while decentralized peers exchange tiny Ed25519-signed SQLite deltas over ROS 2 / Zenoh / HTTP.
* **Matched-token falsification built in:** Every headline gain is checked against **matched-token `best-of-N` clones** and exact **McNemar tests** (`p = 0.00012207`), and negative results are kept front-and-center.

### When to use (and when *not* to use) `onb-swarm`

- **Use `onb-swarm` when:** you have a **deterministic oracle** (`Z3`, unit tests, schema/policy checks, CAD/ROS validators), tight VRAM/RAM (`1.5B–4B`), strict `0%` idle-drift / `0`-token safety constraints, or untrusted multi-peer edge nodes.
- **Do *not* use `onb-swarm` when:** your task is **unconstrained open-ended English reasoning/debate with no deterministic checker** (see our honest `EXP-004`–`EXP-007` FOLIO negative results below: forcing Z3 formalization lost to frozen `Direct` **`41.4%` vs. `59.6%`**)—plain `vLLM` / `HF` prompting is simpler there.

---

## Headline results (all 1,000 puzzles, one frozen `1.5B` host)

| Arm | Correct | Acc | Small | Medium | Large | X-Large | Pair | Value | Per-clue final | Full-run tok/item | Extra decode tokens | GPU wall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 1** single cartridge `v7.1` (saved, zero GPU re-spend) | 886 | 88.6% | 311/320 | 265/280 | 172/200 | **138/200 (69.0%)** | 30/41 | 856/959 | 10,209/10,388 | `221.408` | 221,408 total (`210,214` base + `11,194` repair) | 2006.4 s saved |
| **Arm 2** matched-compute best-of-N Parser A clones (`T=0.4`, Z3 `unique_sat`/majority) | 898 | 89.8% | 313/320 | 268/280 | 177/200 | **140/200 (70.0%)** | 30/41 | 868/959 | 10,222/10,388 | `246.425` | 36,211 extra / cap 36,214 (`126.1`/XL item) | 240.6 s |
| **Arm 3** 4-role pheromone swarm (Parser A → Inverse Verifier → Canonical Rewriter → Parser B) | **917** | **91.7%** | 312/320 | 270/280 | 181/200 | **154/200 (77.0%)** | 31/41 | 886/959 | **10,230/10,388 (98.48%)** | `246.428` | **36,214 extra** (`112.3`/XL item; rewriter 17,019 + Parser B 19,195) | **525.1 s** |

- **Failure taxonomy (`wrong_solution`):** `10 → 9 → 3`; **`under_constrained`:** `54 → 44 → 34`; `unsat`: `50 → 49 → 46`. Arm 3 solved **5/10** Arm-1 `wrong_solution` cases.
- **X-Large (`n = 200`) efficiency:** Arm 3 spent **10.9% fewer extra tokens** than Arm 2 (`112.345` vs. `126.075` extra tok/item; `252.5` over `n=89` vs. `413.4` over `n=61` spending items) while winning **154 vs. 140**.
- **Non-unique rescues:** **28/31** newly solved non-unique puzzles came from `Canonical Rewriter + Parser B` (**3** from original-text Parser B; 78 non-unique puzzles remain unsolved).
- **Unique-sat protection:** 789 untouched skips (788 correct), **67 rollback-preserved**, 33 accepted alternatives; **3,695 `onb.trace.v2` spans** all carrying `role`, `round`, `pheromone_delta`, `rollback`.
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

### Honest compute parity note

- **Extra decode tokens were matched:** Arm 2 used `36,211` vs Arm 3 `36,214` (delta `-3`, `99.9917%` of the cap).
- **Total compute was not matched:** Arm 3 additionally ran the `Inverse Verifier` forward scoring pass over all `10,388` clues (`11,338` total forward calls) and took **525.1 s** vs Arm 2's **240.6 s** (**2.18×** wall time). Arm 3 is therefore a *quality-per-generated-token* matched comparison, not an equal-FLOP comparison.

---

## Key engineering finding: frozen-prefill vs full-sequence verifier mismatch

The first full-sequence-trained Inverse Verifier looked excellent (`95.4%` hard-negative rejection at `4.8%` false alarm) — but that gate was measured with the LoRA active during the whole sequence. On the required ONB deployment path (frozen-host prefill with LoRA OFF, then last-token refresh/decode with LoRA ON), the same adapter dropped to **`77.2%` rejection at `4.4%` FA** and blew up to `24.4%` FA at its manifest threshold (4,687/10,388 test flags). The fix was to train on the exact ONB frozen-prefill + last-token path, correct the binary label pairing `[NO, YES]`, and save a single unmerged two-checkpoint model soup (`0.625*B + 0.375*C`) as one `r=8` layers `17..27` LoRA: **`92.0%` hard-negative rejection at `5.0%` FA** (`raw_acc=0.928`, `tau_flag=0.679179`), still `merged=false`.

Parser B: unmerged `r=8, alpha=16, layers 17..27` diverse LoRA; synthetic validation **`97.0%` teacher-forced exact (970/1000)** and **`100%` constrained sample (40/40)**, batched globally by grid width with strict per-puzzle enum post-validation.

---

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
  dory2_fork.py     coda-only Dory2.0-4B adapter isolation
scripts/analyze_mcnemar.py
experiments/zebralogic_swarm/
  artifacts/        certified 1,000-puzzle report/cases/McNemar/adapters summary
  adapters/         swarm_verifier_lora/ (1.7 MB) + swarm_parser_b_lora/ (1.7 MB)
  scripts/          reproduce_metrics.py, eval_zebralogic1000_modal.py,
                    train_adapters_modal.py
experiments/folio_loop/  EXP-002..007 FOLIO verification loop & Dory2.0-4B
                          (negative/bounded results; see RESULTS.md + EXPERIMENTS.md)
tests/              standalone CPU pytest suite
```

*(Note: additional CPU tools/demos added on `main` — `escalation.py`, `oracle.py`, `schema_repair.py`, `code_oracle.py`, `cpp_backend.py`, `gbnf.py`, `bench_stats.py`, `trace_replay.py`, `byzantine_demo.py`, `bundle_check.py`, `arg_order_check.py` — can be listed here once merged with this branch.)*

LoRA adapters total **3.4 MB** (well under the 25 MB threshold) and are checked in as standard `r=8` PEFT `adapter_model.safetensors` + configs/manifests. No monorepo imports are required: the package only imports public `onb` modules (`onb.blackboard`, `onb.trace`, `onb.backends`, `onb.tool`, `onb.grounding`, `onb.sync`, `onb.fork`).

---

## Install & quickstart

```bash
git clone https://github.com/jrvrc/onb-swarm.git
cd onb-swarm
pip install "open-neural-bus[torch]>=1.2.1"   # or "[vllm]" for vLLM V1 serving
pip install -e ".[dev]"                       # or ".[eval]" / ".[train]" for GPU roles
pytest -q
python experiments/zebralogic_swarm/scripts/reproduce_metrics.py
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

---

## Safety, zero-leakage & spend

- **Safety invariants:** idle drift `max_loss_diff=0.0` (`0.000000%`), LoRA OFF on prefill/idle, `prefill_disabled_verified=true`, `merged=false`, idle FPR `0/500`, sensor held-out positive recall `1.000`, explicit Modal Volume checkpoint (never `/tmp`); all Modal apps stopped.
- **Zero-leakage:** training/calibration only on disjoint synthetic pools; split clue/entity/prompt overlap vs the 1,000 test puzzles is `0/0/0` (verifier and Parser B synthetic pools also `0/0/0`; only 4 shared month value tokens `feb, jan, mar, may` are honestly noted).
- **Exact Modal spend (ZebraLogic Swarm):** total task actual billing **`$1.45121`** vs `$1.65` cap (remaining `$0.19879`; available balance `~$2.46` untouched). Eval actual `$0.63992` (failed OOM attempt `$0.39999` + successful run `$0.23993`); training/adapters actual `$0.74507` vs `$0.65` allocation (**+$0.09507 honest overage** from deployment-path verifier re-training/soup); diagnostics/soup `$0.06622`. EXP-007 Dory2.0-4B ran on free Kaggle T4×2 (`$0.00` Modal).

---

## Post-certification `unique_sat`-only replacement guard

The certified `917/1,000` run exposed one initially-solved regression (`lgp-test-2x5-9`: an accepted alternative changed `unique_sat → unsat` despite mean verifier log-odds rising `3.15 → 4.075`). `strict_entailment_validator` now requires `candidate.status == "unique_sat"` before replacing any committed `unique_sat` solution, in addition to strictly higher mean entailment log-odds. The guard was added **after** certification with **zero GPU re-spend**; the certified JSON/cases artifacts were not modified and still report `917/1,000`. Future runs will roll back that class of regression (covered by `tests/test_onb_swarm.py::test_unique_sat_replacement_guard_rejects_unsat_with_higher_logodds`).

---

## Completed boundary studies & next directions

### Completed FOLIO studies (`EXP-002..007`)
1. **1.5B FOLIO (`EXP-002..004`):** raising Formalizer A to 384 tokens lifted dev parse pass `77.0% → 93.2%` (`95.7%` val) and active upper-layer prefill lifted dev verifier rejection `47.9% → 58.3%` at `4.7%` FA, yet Arm 1 scored **`35.5%`** vs. frozen Direct **`45.3%`** (`p = 0.0953`) due to unstated commonsense bridges and polarity inversions; see `EXPERIMENTS.md` EXP-004.
2. **Dory2.0-4B coda-LoRA FOLIO (`EXP-005–007`):** frozen Direct `k=4` remains **`121/203 (59.6%)`**; the EXP-007 Verifier gate peaked at `74.26%` rejection at `4.73%` FAR (selected best-AUC r16 Epoch 2 `0.950273`, `72.19%` rejection), and explicit failed-gate eval scored Arm 1 `83/203 (40.9%)`, Arm 2 `82/203 (40.4%)`, Arm 3 `84/203 (41.4%)`, Arm 4 `83/203 (40.9%)` — all below Direct (`p <= 2.2e-4`). Unlike closed-world ZebraLogic (`unsat` → `unsat_core`), missing open-domain axioms look `sat / Uncertain` to Z3, giving zero repair signal. Provenance and artifacts live in `experiments/folio_loop/exp007_dory2/`, `EXPERIMENTS.md`, and `experiments/folio_loop/RESULTS.md`.

### Next directions
1. **Full 1,000-puzzle ZebraLogic swarm on `open-neural-bus[vllm]` `v1.2.1` (`onb.vllm_loop`):** verify `~91.7%` parity in mixed `IDLE` / `ACTIVE` / `SECURITY_OVERRIDE` batches with CUDA graphs ON.
2. **Live-LLM Byzantine swarm on CPU (`open-neural-bus.cpp`):** run 4 isolated peer processes sharing one `onb-server` (`~2.2 GB` RAM) with an active poisoned peer over `onb.sync.v1`.
3. **Non-puzzle GPU benchmark (`pytest` code repair / `AR-LSAT`) + `EscalationPolicy`:** evaluate Single vs. Matched-Token best-of-N vs. Swarm vs. Tiered Escalation (+ random-escalation control).

---

## Licensing & attribution

- **`onb-swarm` code, synthetic data, and ZebraLogic adapters:** **Apache-2.0** (`LICENSE`).
- **Base models:** `Qwen/Qwen2.5-1.5B-Instruct` (**Apache-2.0**); `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (**OpenMDW-1.1**, NVIDIA Corporation — base weights not redistributed here).
- **External benchmarks:** `allenai/ZebraLogicBench` (**Apache-2.0**); `Yale-LILY/FOLIO` / `tasksource/folio` (**CC-BY-SA-4.0**, Han et al., 2022 — fetched at runtime and never bundled under Apache-2.0).

Built on **[open-neural-bus](https://github.com/jrvrc/open-neural-bus)** and **[open-neural-bus.cpp](https://github.com/jrvrc/open-neural-bus.cpp)** — frozen hosts, unmerged zero-drift cartridges, `onb.blackboard.v1` rollback governance, and `onb.trace.v2` observability.
