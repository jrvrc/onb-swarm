# EXP-010 — Blood (Phase 1 Setup, Oracle, Dataset & CPU Zero-Shot Baseline)

Branch: `exp/exp010-blood` (worktree `/home/vm/repositories/onb-swarm-exp010`,
based on `exp/text2sql-swarm` @ `f7cc60d` so the existing oracle interface is
reused; no EXP-009 files are modified).

## Pinned toolchain

- Upstream: `https://github.com/anomalyco/blood`
- Release tag: **`v0.0.25`**
- Commit SHA: **`427981f4d5a53da52eaa1f70b75170bd23c2de46`** (2026-12-26)
- License: **MIT**
- Local source clone: `/home/vm/.cache/exp010_blood/blood`
- Prebuilt binary: `/home/vm/.cache/exp010_blood/bin/blood`
  (`blood-0.0.25-linux-x86_64.tar.gz`, SHA256 checked against release
  `SHA256SUMS.txt`; binary SHA256 `1b4f8035…92de`)
- Tests use **`blood test --engine vm`** on CPU because no Clang is installed
  in this environment (`blood test` native refuses with "could not start
  clang"; the VM lane is deterministic and requires no compiler).
- Assets at pinned commit:
  - `skills/blood/SKILL.md` — 17,921 bytes, 220 lines, **6,012** Qwen tokens
  - `site/llms.txt` — 1,869 bytes, 469 Qwen tokens
  - `editors/tree-sitter/grammar.js` — 34,940 bytes, 1,260 lines
    (tree-sitter asset kept for potential Phase 2 GBNF work; no GBNF written)

## Oracle

`src/onb_swarm/blood_oracle.py` implements `BloodOracle` with the same
`Verdict(status, rank, blame_ids, feedback)` protocol as `SqlOracle` /
`CodeTestOracle`. Every check runs the pinned binary in an isolated temp
sandbox (`work/`, `home/`, `tmp/`, `db/` outside the checkout), with a hard
timeout, process-group kill, minimal environment, network proxy guards and
safe relative `.blood` path validation.

Deterministic monotonic ranks:

| Rank | Condition |
| :---: | :--- |
| `0.00` | syntax/parse error, missing binary, empty/invalid JSON output or timeout |
| `0.25` | parses, fails type/ownership/mode/effect/name check |
| `0.60` | compiles cleanly, fails unit test(s) or lint errors (compile-only) |
| `1.00` | compiles cleanly + passes all selected unit tests (or clean check + 0 lint errors) |

`blame_ids` carry concise `code:file:line:col` or `test:<name>:<code>` tokens;
`feedback["diagnostics"]` stores structured rule code, file/line/col, message,
hint, and raw diagnostic text for Repairer prompts.

## Dataset (`experiments/blood_swarm/`)

- `dataset.py` — corpus inventory, top-level Blood item parser, prompt builder
  (target body completely stripped), hash dedupe, package-disjoint splitter,
  overlap/token summaries.
- `scripts/build_dataset.py` — audits eligible packages, extracts tasks,
  verifies every gold target with `BloodOracle` in an isolated sandbox, writes
  `data/{train,dev,test}.jsonl` (local, git-ignored) and
  `artifacts/{dataset_audit,split_manifest}.json`.
- `scripts/run_cpu_baseline.py` — Arm 0 / Arm 1 zero-shot CPU baseline on a
  20-task `dev` slice using `Qwen2.5-Coder-1.5B-Instruct` Q4_K_M +
  `open-neural-bus.cpp/build/onb-cli`.
- Artifacts: `artifacts/compiler_probe.json`,
  `artifacts/dataset_audit.json`, `artifacts/split_manifest.json`,
  `artifacts/cpu_baseline_report.json`.

Generated JSONL splits are local-only under `experiments/blood_swarm/data/`.

## CPU zero-shot baseline (20-task `dev` slice, Q4_K_M, greedy, `n_ctx=16384`)

Model: `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf`
(SHA256 `cc324af0…b046`), runtime `open-neural-bus.cpp/build/onb-cli`,
execution engine `blood test --engine vm`, CPU 8 threads, `max_tokens=640`.
Slice: 20 tasks (`11` compile+test, `9` compile-only; packages `tools/binsec` and
`tools/blood-suggest`). Arm 1 prepends the pinned `SKILL.md` (6,012 Qwen
tokens); max prompt tokens Arm 0 = 1,663, Arm 1 = 7,690 (both fit `n_ctx` with
`max_tokens`).

| Metric | Arm 0 Base | Arm 1 Base + SKILL.md |
| :--- | ---: | ---: |
| Rank `0.00` | 10 | 16 |
| Rank `0.25` | 7 | 2 |
| Rank `0.60` | 1 | 1 |
| Rank `1.00` | 2 | 1 |
| Compile rate (`>=0.60`) | 15% | 10% |
| Full pass rate (`==1.00`) | 10% | 5% |
| Mean generated tokens/task | 143.35 | 230.80 |
| Mean wall-clock s/task | 26.33 | 142.73 |

Exact per-task raw generations, diagnostics, error root-cause categories and
representative examples are in `artifacts/cpu_baseline_report.json` and local
`out/baseline_full_results.json`. Phase 2 GPU training was not launched.

## Phase 1.5 — CPU corpus expansion (train only, zero leakage)

Completed on CPU only (`Modal spend = $0.00`; no Kaggle GPU/Modal job launched).
Manifest: `artifacts/split_manifest_v2.json` (local data under `data/`, git-ignored).

- Workspace-aware audit of isolated package sandboxes (minimal dependency
  closure, preserved repo-relative layout) unblocked **161/173** candidate
  packages (including newly unblocked Phase 1 packages; 6 heavy packages hit
  the 60 s timeout, 3 real check failures, 1 missing path dep, 1 closure too
  large, 1 workspace refusal).
- `data/train_tasks_v2.jsonl`: **5,828** tasks / **14.04M** total tokens
  (5,744 compile-only, 84 compile+test), **5,567 verified** (95.5%), 261
  parse-only; prompt p50/p90/p99 2236.5 / 2392 / 2399 tokens; target body
  p50/p90/p99 310 / 780 / 1289.7 tokens. All 61 large non-dev/test packages
  considered (with `pkg/ui` excluded as an ancestor of sealed dev/test
  `pkg/ui/handoff`) are covered.
- `data/train_syntax_cpt.jsonl`: **1,548** chunks / **2,396,899** tokens
  (512–2,048 token chunks, deduped exact/near-exact), from 134 check-passing
  packages, 100% workspace-check-passing source packages.
- Zero-leakage audit: all checks **0**, `dev.jsonl` / `test.jsonl` SHA256
  unchanged from Phase 1 (`10c263b1…` / `f04ae148…`), prompt-body leaks **0**,
  stale Rust patterns (`<'a>`, `-> impl Trait`) **0**.
- Phase 2 GPU training was **not** launched.

## Phase 2 — unattended Kaggle T4×2 training (completed, private)

- `phase2_train.py` — self-contained trainer: Stage A CPT (all-token causal loss
  on `train_syntax_cpt.jsonl`, 2,398,444 tokens/epoch, 3 chunks truncated by
  1 token at `max_seq_len=2048`), Stage B SFT on `train_tasks_v2.jsonl`
  filtered to `verified is True` (5,567 tasks, 13,641,301 tokens including
  chat template + EOS, `max_seq_len=3328`, zero oversize skips), strict
  target-only loss masking (`labels=-100` on prompt tokens, target body + EOS
  only). LoRA `r=64`, `alpha=128`, dropout `0.05`, q/k/v/o/gate/up/down;
  fp16 base/autocast with `GradScaler(init_scale=128.0)` and 1.0 floor;
  gradient checkpointing; frozen-prefix `no_grad`; exact layer-scope check;
  pre-injection raw-base logits IDLE drift check (`0.0`); graceful 9.5h
  per-arm deadline; Stage A/B adapters, config, manifest, loss JSONL and raw
  greedy `dev.jsonl` (`n=40`) predictions.
- `kaggle_phase2_runner.py` + `scripts/prepare_phase2_kaggle.py` — private
  `jrvrc123/onb-swarm-exp010-blood-train` T4×2 kernel (`NvidiaTeslaT4`) with
  Gate 0 (50-step `arm_a_fork` smoke on GPU 0, auto-abort on OOM/NaN/scope/
  drift/loss failure), arm_b_full 10-step throughput calibration on GPU 1,
  `>9.0h` projected-runtime CPT 2→1 epoch trim rule, parallel isolated
  subprocesses (`arm_a_fork` GPU 0 layers 14..27, `arm_b_full` GPU 1 layers
  0..27), and consolidated `out/phase2_summary.json`. The runner removes the
  optional Kaggle `torchao 0.10.0` (incompatible with PEFT's LoRA dispatch,
  not used by unquantized LoRA); `phase2_train.py` also has a defensive PEFT
  dispatch override for the same environment issue. Gate 0 checks true base
  weights are `float16` separately from PEFT's standard `float32` LoRA adapter
  weights; CUDA uses `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to keep
  T4 reserved-memory headroom.
- Uploaded dataset files: `train_syntax_cpt.jsonl`, `train_tasks_v2.jsonl`,
  `dev.jsonl`, `split_manifest_v2.json`, `token_counts.json`,
  `phase2_train.py` + `phase2_source_manifest.json`; **`test.jsonl` is not
  uploaded** and was not loaded/trained/evaluated. `dev.jsonl` / `test.jsonl`
  SHA256 unchanged (`10c263b1…` / `f04ae148…`). Modal spend `$0.00`.
- Preflight artifact: `artifacts/phase2_preflight.json` — bare `Ok(`/`Err(`
  spot-check: 85 occurrences, all enum variant declarations (80) or doc
  comments (5) in prompt context, 0 bare calls in gold bodies, harmless.
- CPU tiny-model tests: `tests/test_blood_phase2.py` covers layer scope,
  frozen-prefix no-grad, IDLE drift 0.0, target-only masks, verified filter,
  AMP guard fail-fast, graceful deadline, adapter save/reload, greedy dev
  generation.

### Phase 2 run results (Kaggle T4×2, kernel v3, source commit `d62f642`)

- Kernel `jrvrc123/onb-swarm-exp010-blood-train` finished **`COMPLETE`** in
  **9.09h** (`32,722s`, including Gate 0 + arm B calibration). Gate 0
  (`arm_a_fork`) and calibration (`arm_b_full`) passed all checks; projected
  max arm runtime was **8.02h < 9.0h**, so CPT stayed at **2 epochs** (no trim).
  Neither arm reached the 9.5h deadline (`wall_clock_stopped=false`).
- Both arms completed `rc=0` with Stage A CPT 2 epochs / Stage B SFT 1 epoch on
  the 5,567 verified tasks (261 unverified skipped, 0 overlong):
  - `arm_a_fork` (layers 14..27, 36.93M trainable): wall **6.09h**
    (`21,931s`), peak VRAM **9.73 GB**, CPT optimizer-step mean loss
    `1.323 → 0.880`, SFT mean loss `0.851 → 0.772`.
  - `arm_b_full` (layers 0..27, 73.86M trainable): wall **8.82h**
    (`31,762s`), peak VRAM **10.40 GB**, CPT optimizer-step mean loss
    `1.323 → 0.786`, SFT mean loss `0.804 → 0.712`.
  - Both: base weights `float16`, LoRA adapters standard PEFT `float32`;
    `GradScaler` stayed at `128.0` with **0** NaN/Inf/floor hits or skipped
    steps; IDLE drift **0.0**; exact LoRA layer scope (`0` out-of-scope params);
    saved adapter SHA256 verified against stage manifests.
- Local `BloodOracle` dev scoring (all 40 dev tasks; gold sanity 40/40 rank
  1.00; `artifacts/phase2_dev_scoring.json`):

| Metric | `arm_a_fork` | `arm_b_full` |
| :--- | ---: | ---: |
| Rank `0.00` | 3 | 4 |
| Rank `0.25` | 31 | 24 |
| Rank `0.60` | 1 | 2 |
| Rank `1.00` | 5 | 10 |
| Compile rate (`>=0.60`) | 15.0% | 30.0% |
| Full pass rate (`==1.00`) | 12.5% | 25.0% |

- Paired per-task: `arm_b_full` wins **8**, `arm_a_fork` wins **4**, ties
  **28**. On the 20-task subset scored by the CPU zero-shot baseline, full pass
  rates are: base Q4 **10%**, base+SKILL.md **5%**, `arm_a_fork` **15%**,
  `arm_b_full` **20%** (compile rates 15% / 10% / 20% / 30%).
- Caveat: the SFT epoch ends with a 7-microbatch partial accumulation window
  that is not flushed (695 optimizer steps vs 696 projected; 0.13% of SFT
  tasks forwarded/backwarded without an applied update). CPT has no remainder
  (3,096 microbatches / 8 = 387 exact steps).
- `test.jsonl` was never uploaded/trained/evaluated; sealed split hashes
  remain `10c263b1…` (`dev`) / `f04ae148…` (`test`). Full Kaggle output copy:
  `/home/vm/.cache/exp010_phase2_final/`; trimmed summary:
  `artifacts/phase2_run_summary.json`. Modal spend `$0.00`.
