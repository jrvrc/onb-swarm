# onb-swarm

**Why it's cheap to try:** the swarm loads a single frozen model (`~3 GB` base weights / `~4–6 GB` active VRAM on T4/L4/RTX 3060, or `~2.2 GB` RAM on CPU with `Q4_K_M` via [`open-neural-bus.cpp`](https://github.com/jrvrc/open-neural-bus.cpp)) and keeps each role's state in SQLite, so extra roles reuse the same base weights rather than needing their own GPU. Tested on NVIDIA T4 and L4; a `16 GB` GPU leaves headroom for the larger `Dory2.0-4B` experiments (`~8.5–12.4 GB` peak VRAM), and the same architecture scales cleanly to larger hosts (`7B–70B+`).

![Open Neural Bus architecture diagram](docs/architecture.svg)

**Cartridge-switching multi-role swarm lab built on [`open-neural-bus>=1.2.1`](https://github.com/jrvrc/open-neural-bus).**

Headline certified benchmark: a **4-role heterogeneous stigmergic ZebraLogic swarm** over `onb.blackboard.v1` on **one frozen `Qwen/Qwen2.5-1.5B-Instruct` host** across all **1,000 `ZebraLogicBench grid_mode` puzzles** — jumping from a single-cartridge baseline **88.6% → 89.8% matched best-of-N → 91.7% four-role swarm** (beating `o1-full` `81.0%`) while keeping `0.000000%` idle drift and safety invariants intact.

📓 **Lab log:** see [`EXPERIMENTS.md`](EXPERIMENTS.md) for pre-registered protocols, verified metrics, negative results, honest compute parity, safety invariants, and exact spend per experiment (full EXP-009 v1/v2 tables in [`experiments.md`](experiments.md)).

### Benchmark summary (verified at artifact level)

| Benchmark / Experiment | Arms tested | Winner / result | Verdict |
| :--- | :--- | :--- | :--- |
| **ZebraLogicBench** (EXP-001, n=1,000) | Arm 1 single cartridge; Arm 2 matched best-of-N; Arm 3 4-role swarm | **Winner: Arm 3 — 91.7% (917/1,000)** vs Arm 2 89.8% / Arm 1 88.6% (`p = 7.84e-07` vs Arm 1; `p = 0.001878` vs Arm 2) | Positive — deterministic Z3 oracle |
| **FOLIO 1.5B** (EXP-002..004) | Direct; CoT; Arm 1 single; Arm 2 best-of-N; Arm 3 4-role FOL loop (EXP-004 Arm 1 only) | **Winner: frozen Direct 45.3%** > CoT 42.9% > Arm 3 36.9% > Arm 1/Arm 2 35.5% | Negative — silent Z3/pragmatics gaps |
| **FOLIO Dory2.0-4B** (EXP-005..007) | Direct `k=4`; Formalizer+Z3 `k=2`/`k=4`; CoT; EXP-007 coda-LoRA Arms 1–4 | **Winner: frozen Direct `k=4` 59.6% (121/203)**; coda-LoRA arms 40.4–41.4% (`p <= 2.2e-4` vs Direct) | Negative — Verifier gate failed |
| **Python bug-fix** (EXP-008, n=12) | Arm 1 single iterative; Arm 2 best-of-N clones; Arm 3 3-role surgical swarm | **Tie: Arm 3 4/12 (33.3%) = Arm 2 4/12 (33.3%)** > Arm 1 3/12 (25.0%), `p = 1.0` | Negative / inconclusive |
| **EXP-009 Raw Text-to-SQL** | v1: Arm 0 bare base; Arm 1 single Proposer; Arm 2 best-of-N `k=4`; Arm 3 RoleSpec swarm. v2: gate only (no Arm 3 test) | **Winner: Arm 2 135/200 (67.5%)** > Arm 1 130/200 = Arm 3 130/200 (65.0%) > Arm 0 129/200 (64.5%); Arm 3 tied Arm 1 (`0/0`, `p=1.0`); v2 **`HOLD AT GATE`** | **Diagnostic / negative result** |
| **EXP-010 Blood** (sealed `test` n=102, 7 pkgs; 87 compile-only / 15 compile+test) | Base `Qwen2.5-Coder-1.5B-Instruct`; `arm_a_fork_p3b` (layers 14..27); `arm_b_full_p3b` (layers 0..27); frozen rich single → `+blood_autofix` → `+BloodSymbolIndex+BloodOracle ≤3` retries + final autofix | **Winner: `arm_b` final — 25/102 (24.5%) pass / 29/102 (28.4%) compile** (2/15 compile+test) > `arm_a` final 18/102 (17.6%) / 22/102 (21.6%) > single 10–12/102 > Base 8/102 (7.8%) / 9/102 (8.8%); `arm_b` final vs single `p = 0.000244` pass / `p = 0.000031` compile; vs Base `p = 0.00333` / `p = 0.00119`; `arm_b` vs `arm_a` final `p = 0.230` / `0.265` non-significant; single vs Base `p = 0.815` / `0.503` | **Verified — positive** (0-LLM deterministic repair >2×; arm B vs A non-significant at n=102) |
| **EXP-011 Semantic-BI** (sealed test n=120) | Arm R regex; Arm A raw SQL; Arm B QueryIR + typed GBNF; Arm C B + guard/rollback (Zero-LoRA CPU `Qwen2.5-Coder-1.5B-Instruct Q4_K_M`) | **Winner: Arm C — 89/120 (74.17%)** > Arm B 87/120 (72.50%) >> Arm R 39/120 (32.50%) > Arm A 27/120 (22.50%); C vs A `p = 6.39e-15`, C vs R `p = 8.14e-13`; C vs B `+2/0`, `p = 0.50` non-significant | **Verified — positive vs raw SQL/regex; Arm C best, C vs B non-significant** |

### When `onb-swarm` Wins — empirical laws

1. **Deterministic / Non-Silent Oracle:** exact checkers (`Z3`, `SemanticCompiler` + zero-FP lints, `blood check`/`test --engine vm`, `pytest`) enable `0`-regression repair; silent errors (FOLIO `Uncertain`, raw SQL `exec_ok` wrong results) starve repair loops (EXP-009: 82.5% unseen-schema failures silent; EXP-011: `0/192` gold and `0/141` model-output lint FPs; EXP-010: `0` regressions, `0.0%` duplicate patches).
2. **Capability Floor Nuance:** multi-bug / noisy / learned-verifier loops stall below **`~50%`** single-pass (Python bug-fix 1.5B 25–33%), whereas **single-error, 100%-deterministic compiler loops with non-copying retries** (`EXP-010 Blood`: `10–12%` single-pass → `17.6–24.5%` final, `0.0%` dupes, `0` regressions) still yield highly significant `>2×` lifts even from `10–12%` single-pass.
3. **Learned-Verifier Break-Even Law:** without a deterministic oracle, net Swarm gain requires `TPR / FPR > (p_regress · N_1) / (p_fix · N_0)`; EXP-009 v2 measured ~`5.0×` required, leaving only ~`+0.4%` net headroom.

---

## How `onb-swarm` differs from prompt-switching swarms (CrewAI / LangGraph / AutoGen)

Running multiple prompted agents on top of **one** frozen `vLLM` or `llama.cpp` server is standard across CrewAI, LangGraph, and AutoGen. And multi-LoRA servers (`vLLM`, `S-LoRA`, `LoRAX`) already serve multiple full-model LoRAs on one host.

`onb-swarm` differs in **how roles are specialized, switched, and guarded**:

1. **Cartridge switching (`> L_fork`) instead of prompt switching:**
   - **Prompt-switching swarms** change only the text prompt on one general model—which works until the host hits a semantic or DSL gap (for example, on our 10-puzzle hard ZebraLogic `1.5B` CPU ablation, keeping `Scatter [M] + ordered GBNF + Z3 + rollback` identical with **`mode="idle"` (zero LoRA)** dropped solve rate from **`9/10 (90%)` → `2/10 (20%)`**, while the few-shot verifier flagged `42/86` clues and burned `2,287` extra tokens vs. `150` with cartridges).
   - **`onb-swarm`** trains tiny specialized **`> L_fork` role cartridges (`1.7 MB` at `1.5B`)**—`Parser A`, `Inverse Verifier` (`LoRA OFF prefill`), and `Parser B`—and **hot-switches between them above any frozen `0 → L_fork` host**, preserving **`0.000000%` idle drift**, shared `KV[0..L_fork]` prefixes, and **`0`-token `h[L_fork]` safety early-exit**.
2. **Isolated scratchpads + deterministic rollback (no debate drift):**
   - Roles never share a free-form chat transcript. Each role runs in an isolated scratch KV, emits schema-constrained output (`XGrammar`/`GBNF`), and commits only through a **deterministic Tool Oracle (`Z3`, `pytest`, schema rules) + SQLite `rollback_on_regress`** (`67` rollback saves and `14 fixed / 0 regressed` vs. best-of-N on ZebraLogic X-Large).
3. **Matched-token controls built in:**
   - Every swarm result is evaluated against **matched-token `best-of-N` clones** and exact **McNemar tests**, with negative results kept visible.

### Unified pipeline target (train once → auto-switch per role)

![onb-swarm cartridge training and auto-switching pipeline](docs/swarm_pipeline.svg)

*Note on current repo status:* role training (`train_adapters_modal.py`), CPU GGUF export (`open-neural-bus.cpp/scripts/export_cartridge.py`), cartridge-switching execution (`orchestrator.py` / `run_zebralogic_cpp_smoke.py`), and the generic `RoleSpec` auto-train + auto-switch driver (`src/onb_swarm/pipeline.py`, EXP-009) are implemented. EXP-009 remains labeled experimental / negative-result, not a production bundle.

### When to use (and when *not* to force formalization)

- **Use `onb-swarm` when:** your task has a **closed-world deterministic oracle** (`Z3`, `pytest`, schema/policy checkers), a single frozen host (from `1.5B` edge models up to larger servers) needs **specialized `> L_fork` role cartridges** beyond plain prompting, or you require **`0%` idle drift**, **`0`-token safety blocks**, and **rollback guarantees**.
- **Do *not* force formalization blindly when:** the task depends heavily on **unstated open-domain world knowledge** rather than closed-world rules (even with **Z3** plus our **`EXP-006` WordNet** and **`EXP-007 Arm 4` bridge-proposer** tests, missing pragmatics and `~64–67%` decisive formalization precision caused forced Z3 to trail frozen `Direct` **`40.9–41.4%` vs. `59.6%`** on FOLIO).

---

## Key engineering findings

### 1. Frozen-prefill vs. full-sequence Verifier mismatch
Training the ZebraLogic Inverse Verifier with LoRA active across the full sequence scored `95.4%` rejection at `4.8%` FA, but dropped to **`77.2%` rejection** (`24.4%` FA at its manifest threshold, 4,687/10,388 test flags) on ONB's frozen-prefill deployment (`LoRA OFF` prefill → `LoRA ON` last-token refresh). Retraining directly on the frozen-prefill path (`r=8, layers 17..27`, `merged=false`, two-checkpoint soup `0.625*B + 0.375*C`) restored **`92.0%` hard-negative rejection at `5.0%` FA** (`raw_acc=0.928`, `tau_flag=0.679179`).

Parser B: unmerged `r=8, alpha=16, layers 17..27` diverse LoRA; synthetic validation **`97.0%` teacher-forced exact (970/1000)** and **`100%` constrained sample (40/40)**, batched globally by grid width with strict per-puzzle enum post-validation.

### 2. CPU cartridge parity (`open-neural-bus.cpp`, `Q4_K_M`, 2.26 GB RAM)
Exporting `parser_a`, `parser_b`, and `verifier` (`two_pass_off`, `layers 17..27` only) to GGUF (`max_abs_diff = 0.0` vs. PEFT safetensors) and running live on CPU via `open-neural-bus.cpp` `onb-server`:
- **Exact token & log-odds parity:** 3/3 spot-checked clue generations matched PyTorch `bf16` token-for-token (21/21, 21/21, 23/23); calibrated Verifier log-odds matched within **`0.12–0.18`**.
- **Harder mixed slice (`n = 10`, `3×3` → `5×5` X-Large, `0` syntax errors):** `Parser A` single **`7/10 (70.0%)`** → 4-role cartridge loop **`9/10 (90.0%)`**, `2,261.9 MB` peak RSS, `SECURITY_OVERRIDE` `0` content tokens.

### 3. Post-certification `unique_sat`-only replacement guard
The `917/1,000` run exposed one initially-solved regression (`lgp-test-2x5-9`: `unique_sat → unsat` despite mean verifier log-odds rising `3.15 → 4.075`). `strict_entailment_validator` now requires `candidate.status == "unique_sat"` before replacing any committed `unique_sat` solution (covered in `tests/test_onb_swarm.py`; certified `917/1,000` artifacts remain unmodified).

---

## Semantic-BI (`NL → typed QueryIR → deterministic SQL`, Zero-LoRA CPU)

The code lives directly in the repo — **no separate bundle or adapter download is required**:

- **Core module:** [`src/onb_swarm/semantic_sql.py`](src/onb_swarm/semantic_sql.py) — `SemanticLayer`, field-typed QueryIR GBNF (`build_queryir_gbnf`), `validate_ir` / `compile_ir_to_sql`, deterministic `SemanticGuardOracle` (lints, `0.00/0.25/0.60/1.00` ranks + blame IDs), `run_lints`, and regex baseline `extract_ir_regex`.
- **Evaluation runner:** [`experiments/semantic_sql/scripts/run_test_eval.py`](experiments/semantic_sql/scripts/run_test_eval.py) (4 arms R/A/B/C on frozen CPU fixtures; `run_cpu_baseline.py` for `dev`).
- **Sealed test report:** [`experiments/semantic_sql/artifacts/test_eval_report.md`](experiments/semantic_sql/artifacts/test_eval_report.md); benchmark design/limits in [`experiments/semantic_sql/README.md`](experiments/semantic_sql/README.md).
- **Honest label:** **Semantic-BI** (`NL → typed QueryIR → deterministic SQL`), **not** unconstrained Text-to-SQL. **Positive vs raw SQL/regex; Arm C best but C vs B non-significant.** On sealed `test` (n=120, 5 unseen schemas, frozen `3adfdf3`), Arm C scored **89/120 (74.17%)** and Arm B **87/120 (72.50%)** vs raw SQL Arm A **27/120 (22.50%)** (`p = 6.39e-15`) and regex Arm R **39/120 (32.50%)** (`p = 8.14e-13`); Arm C vs Arm B QueryIR was `+2/0, p = 0.50` (the dev `+7/0` gain did not replicate statistically).

---

## Blood compiler-swarm tools & deterministic oracle (EXP-010)

Reusable deterministic tools live in the repo (trained adapters are published as adapter-only PEFT + GGUF bundles on Hugging Face, with **no weights committed to git**):

- **Core modules:** [`src/onb_swarm/blood_oracle.py`](src/onb_swarm/blood_oracle.py) (pinned `blood v0.0.25` isolated `check`/`test --engine vm` oracle with `0/0.25/0.60/1.00` ranks), [`src/onb_swarm/blood_autofix.py`](src/onb_swarm/blood_autofix.py) (0-LLM strict-monotonic quick-fixes + rollback), [`src/onb_swarm/blood_symbol_index.py`](src/onb_swarm/blood_symbol_index.py) (compact top-8 `std/` + task-own-package signature index, 256-token cap, target body air-gapped).
- **Live hot-swap Space:** [`jrvr16f84/onb-blood-hotswap-space`](https://huggingface.co/spaces/jrvr16f84/onb-blood-hotswap-space) — CPU-only Gradio demo showing one frozen `Qwen2.5-Coder-1.5B-Instruct Q4_K_M` trunk in `open-neural-bus.cpp` hot-swapping `OFF` ↔ Blood `fork`/`full` (`adapter.gguf`) with live `BloodOracle` verdicts and the deterministic repair loop.
- **Hugging Face adapter bundles (Apache-2.0, adapter-only PEFT + GGUF LoRA):** [`jrvr16f84/onb-swarm-blood-full`](https://huggingface.co/jrvr16f84/onb-swarm-blood-full) (`arm_b_full_p3b`, layers 0..27) and [`jrvr16f84/onb-swarm-blood-fork`](https://huggingface.co/jrvr16f84/onb-swarm-blood-fork) (`arm_a_fork_p3b`, layers 14..27), listed in the [ONB Federated Cartridges collection](https://huggingface.co/collections/jrvr16f84/open-neural-bus-onb-federated-cartridges-6b26bab9b00bd45ef85c6bcd).
- **Final sealed test report:** [`experiments/blood_swarm/artifacts/final_test_report.md`](experiments/blood_swarm/artifacts/final_test_report.md) (`json` alongside); experiment log & phase reports in [`experiments/blood_swarm/README.md`](experiments/blood_swarm/README.md).
- **Results (frozen one-shot sealed `test`, n=102, 7 packages, 3.486h T4×2, Modal `$0.00`):** Base `8/102 (7.8%)` pass / `9/102` compile → `arm_a` final `18/102 (17.6%)` / `22/102` compile → `arm_b` final **`25/102 (24.5%)` pass / `29/102` compile** (`2/15` compile+test), `p = 0.000244` pass / `0.000031` compile vs single and `p = 0.00333` / `0.00119` vs Base. Single-pass alone was non-significant vs Base (`p = 0.815` / `0.503`); `arm_b` vs `arm_a` final was non-significant (`p = 0.230` / `0.265`), with depth confounded by `2×` trainable params. `blood_autofix` accepted `0` test fixes (`11/11` rolled back, `0` regressions); `BloodSymbolIndex` Hit@8 was `100%` (`49/49` / `31/31`).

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
  semantic_sql.py   typed Semantic-BI QueryIR -> deterministic SQL compiler + guard oracle
  blood_oracle.py   pinned Blood v0.0.25 deterministic check/test oracle (EXP-010)
  blood_autofix.py  0-LLM strict-monotonic Blood compiler quick-fixes + rollback
  blood_symbol_index.py compact std/ + own-package Blood signature index
  sql_oracle.py     read-only SQL sanity/rank oracle (EXP-009)
  pipeline.py       unified RoleSpec auto-train/auto-switch swarm pipeline (EXP-009)
scripts/analyze_mcnemar.py
experiments/zebralogic_swarm/
  artifacts/        certified 1,000-puzzle report/cases/McNemar/adapters summary
  adapters/         swarm_verifier_lora/ (1.7 MB) + swarm_parser_b_lora/ (1.7 MB)
  scripts/          reproduce_metrics.py, eval_zebralogic1000_modal.py,
                    train_adapters_modal.py
experiments/folio_loop/  EXP-002..007 FOLIO verification loop & Dory2.0-4B
                          (negative/bounded results; see RESULTS.md + EXPERIMENTS.md)
experiments/semantic_sql/ EXP-011 Semantic-BI benchmark, CPU runner & sealed test report
                          (Zero-LoRA; code/data in repo, no adapter bundle)
experiments/text2sql_swarm/ EXP-009 raw Text-to-SQL audit/code (experimental /
                            negative result; adapters not committed)
experiments/blood_swarm/ EXP-010 Blood v0.0.25 corpus, phases 1–3 & frozen sealed
                         test report (adapters on HF; data outside git)
tests/              standalone CPU pytest suite
```

*(Additional CPU tools on `main` — `escalation.py`, `oracle.py`, `schema_repair.py`, `code_oracle.py`, `cpp_backend.py`, `gbnf.py`, `bench_stats.py`, `trace_replay.py`, `byzantine_demo.py`, `bundle_check.py`, `arg_order_check.py` — remain available alongside the merged experiment modules.)*

LoRA adapters total **3.4 MB** (well under 25 MB) as standard `r=8` PEFT `adapter_model.safetensors` + configs/manifests. No monorepo imports are required: the package only imports public `onb` modules (`onb.blackboard`, `onb.trace`, `onb.backends`, `onb.tool`, `onb.grounding`, `onb.sync`, `onb.fork`).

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
    initial_verifier_scores={
        1: {"p_yes": 0.99, "entailment_log_odds": 3.1},
        2: {"p_yes": 0.10, "entailment_log_odds": 0.2},
    },
    solve_fn=your_solver,
    verifier_batch_fn=score_batch,
    rewriter_batch_fn=rewrite_batch,
    parser_b_batch_fn=parse_b_batch,
    board=board,
    tau_flag=0.679179,
    trace=trace,
)
```

---

## Safety, zero-leakage & spend

- **Safety invariants:** idle drift `max_loss_diff=0.0` (`0.000000%`), LoRA OFF on prefill/idle, `prefill_disabled_verified=true`, `merged=false`, idle FPR `0/500`, sensor held-out positive recall `1.000`, explicit Modal Volume checkpoint (never `/tmp`); all Modal apps stopped.
- **Zero-leakage:** training/calibration on disjoint synthetic pools; split clue/entity/prompt overlap vs. the 1,000 test puzzles is `0/0/0` (verifier and Parser B synthetic pools also `0/0/0`; 4 shared month value tokens `feb, jan, mar, may` noted).
- **Exact Modal spend (ZebraLogic Swarm):** `$1.45121` total (`$0.63992` eval + `$0.74507` adapters + `$0.06622` diagnostics/soup). EXP-007 Dory2.0-4B ran on free Kaggle T4×2 (`$0.00` Modal).

---

## Completed boundary studies & next directions

### Completed open-domain FOL studies (`EXP-002..007`)
- **1.5B FOLIO (`EXP-002..004`):** raising Formalizer A to 384 tokens lifted dev parse pass `77.0% → 93.2%` (`95.7%` val) and active upper-layer prefill lifted dev verifier rejection `47.9% → 58.3%` at `4.7%` FA, yet Arm 1 scored **`35.5%`** vs. frozen Direct **`45.3%`** (`p = 0.0953`) due to unstated commonsense bridges (`70.4%` `Uncertain`) and polarity inversions; see `EXPERIMENTS.md` EXP-004.
- **Dory2.0-4B coda-LoRA FOLIO (`EXP-005–007`):** frozen Direct `k=4` scored **`121/203 (59.6%)`**; EXP-007 coda-LoRA solved formal syntax (`Formalizer A/B 99.7% / 99.1%`, `0` arity errors, Verifier `r8 e2 74.26%` / `r16 e2 AUC 0.950273`), yet explicit failed-gate eval scored **`40.4%–41.4%`** across Arms 1–4 (`p <= 2.2e-4` vs. Direct). Full provenance and adapters live on branch `exp/dory2-cpu-prep` (`experiments/folio_loop/exp007_dory2/`) and in `EXPERIMENTS.md` and `experiments/folio_loop/RESULTS.md`.

### Next directions
1. **Harden the `RoleSpec` auto-train → auto-switch pipeline (`src/onb_swarm/pipeline.py`):** improve on-policy verifier calibration and repair data after EXP-009's `HOLD AT GATE`, and test code/text benchmarks on higher-capability coder bases before any production claim.
2. **Full 1,000-puzzle ZebraLogic swarm on `open-neural-bus[vllm]` `v1.2.1` (`onb.vllm_loop`):** verify `~91.7%` parity and wall-clock speedup with CUDA graphs ON.
3. **Live-LLM Byzantine swarm (`onb.sync.v1` + `open-neural-bus.cpp`):** run 4 isolated peer processes sharing one `onb-server` (`~2.2 GB` RAM) with an active poisoned peer.

---

## Licensing & attribution

- **`onb-swarm` code, synthetic data, and ZebraLogic adapters:** **Apache-2.0** (`LICENSE`).
- **Base models:** `Qwen/Qwen2.5-1.5B-Instruct` (**Apache-2.0**); `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (**OpenMDW-1.1**, NVIDIA Corporation — base weights not redistributed).
- **External benchmarks:** `allenai/ZebraLogicBench` (**Apache-2.0**); `Yale-LILY/FOLIO` / `tasksource/folio` (**CC-BY-SA-4.0**, Han et al., 2022 — fetched at runtime, never bundled under Apache-2.0).

Built on **[open-neural-bus](https://github.com/jrvrc/open-neural-bus)** and **[open-neural-bus.cpp](https://github.com/jrvrc/open-neural-bus.cpp)** — frozen hosts, unmerged zero-drift cartridges, `onb.blackboard.v1` rollback governance, and `onb.trace.v2` observability.
