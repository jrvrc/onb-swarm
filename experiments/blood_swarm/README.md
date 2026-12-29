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

## Phase 2.5 — CPU diagnostic audit (`dev`, n=40; `test.jsonl` sealed)

Read-only CPU audit committed at `34cd38d9`: `artifacts/phase2_error_audit.json`
/ `.md` and `scripts/audit_phase2_errors.py`. Key findings: 23/30 (76.7%)
failing `arm_b_full` dev tasks had gold-referenced package helper declarations
missing from the prompt (28/40 across all dev; not token-cap truncation; max
prompt 1,634 < 1,800); all 24/24 `arm_b` and 31/31 `arm_a` rank-0.25 failures
had exactly one blocking diagnostic; 5/30 failures hit `max_tokens=640`.
Recommended richer non-cheating helper-signature context first, then
zero-training BloodOracle repair loop.

## Phase 3a — non-cheating helper context + zero-training BloodOracle repair (completed)

- `phase3a.py` — non-cheating selector: reads only whitelisted task metadata
  and pinned package sources; air-gaps the target function body region in the
  target source file before parsing and excludes the target item; emits
  signature/type-only declarations prioritizing same-file declarations then
  sibling package modules ranked by non-cheating cross-file reference
  centrality. Never reads `gold_body`; unit test proves
  `selector(stub_body) == selector(gold_body)` and a source-body sentinel
  mutation changes nothing.
- `scripts/build_phase3a_context.py` — writes local `dev_rich_ctx.jsonl` (no
  gold fields) and `artifacts/phase3a_context_audit.{json,md}`. Extra helper
  section cap 1,500 tokens; rich prompt p50/p90/max **2358 / 2993 / 3071**
  tokens (base 988.5 / 1560.1 / 1634). Post-hoc coverage: **28/40 -> 28/28**
  tasks with any previously missing helper now visible (27/28 all, 59/60
  symbols = 98.3%); **0** target-body leaks.
- `phase3a_eval.py` + `kaggle_phase3a_runner.py` + `scripts/prepare_phase3a_kaggle.py`
  — private DEV-only dataset `jrvrc123/onb-exp010-blood-phase3a-ctx` (flat
  staged files; verified hashes; no test file) and kernel
  `jrvrc123/onb-swarm-exp010-phase3a-dev` (T4×2, 2.0h wall cap). Reuses exact
  saved Phase 2 Stage-B adapters (SHA256 verified); downloads + verifies pinned
  Blood v0.0.25 inside kernel; `BloodOracle --engine vm` preflight passes.
  Greedy pass-1 at `max_new_tokens=1024`; up to 2 repair retries at `T=0.3`,
  non-copying diagnostic prompt (blame_id/file:line:col/message/hint only, no
  previous code), `rollback_on_regress`; optional `arm_b_full` old-prompt 1024
  control.
- Kernel run **`COMPLETE`** in **0.997h** (`3,588.2s`); local pinned
  BloodOracle re-scoring had **0** in-kernel vs local mismatches (gold sanity
  40/40 rank 1.00). Report: `artifacts/phase3a_dev_report.{json,md}`
  (script `scripts/score_phase3a_dev.py`).

| Setting (`dev`, n=40) | 0.00 | 0.25 | 0.60 | 1.00 | Compile >=0.60 | Full pass |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm_a_fork` Phase 2 old prompt (640) | 3 | 31 | 1 | 5 | 15.0% | 12.5% |
| `arm_b_full` Phase 2 old prompt (640) | 4 | 24 | 2 | 10 | 30.0% | 25.0% |
| `arm_a_fork` rich single pass (1024, greedy) | 10 | 19 | 3 | 8 | 27.5% | 20.0% |
| `arm_b_full` rich single pass (1024, greedy) | 6 | 25 | 2 | 7 | 22.5% | 17.5% |
| `arm_a_fork` rich + BloodOracle loop (<=2 retries) | 1 | 25 | 4 | 10 | 35.0% | 25.0% |
| `arm_b_full` rich + BloodOracle loop (<=2 retries) | 1 | 24 | 3 | 12 | 37.5% | 30.0% |
| `arm_b_full` CONTROL old prompt (1024, no repair) | 5 | 23 | 2 | 10 | 30.0% | 25.0% |

- Paired exact two-sided McNemar: rich single vs Phase 2 old full pass
  `arm_a` 8 vs 5 (p=0.508), `arm_b` 7 vs 10 (p=0.453); repair loop vs rich
  single full pass `arm_a` 10 vs 8 (p=0.500), `arm_b` 12 vs 7 (p=0.0625;
  compile 15 vs 9 p=0.03125); `arm_b` vs `arm_a` rich single full pass p=1.0,
  rich repair p=0.727. Control 1024 vs old 640: identical 10/40 (p=1.0) — the
  decode-budget raise alone did not help; rich context reduced truncations but
  hurt `arm_b` pass1 (needs prompt-format training/inference alignment).
- Repair loop: `arm_a`/`arm_b` triggered 32/33 tasks, 63/65 retry calls,
  0.0% duplicate patches, fixed-to-compile (0.25 -> >=0.60) 2/6, fixed-to-pass
  2/5, rollbacks fired 7/4, **0 regressions** (final never below pass1).
- Remaining buckets after repair (`arm_a` / `arm_b`): A 3/3, B 17/17, C 4/4,
  D 2/1, E 4/3. Best arm still **12/40 = 30.0%** full pass (below 50%
  threshold). Recommendation: **do not unlock sealed `test.jsonl` yet**; do a
  short SFT refresh on the richer helper-signature prompt format and/or an
  on-policy `Repairer` cartridge for residual failures (B dominant, 17/28 on
  `arm_b`).
- Kaggle GPU quota: **16.82h used / 13.18h remaining -> 17.82h used / 12.18h
  remaining** (delta **1.00h**, kernel wall 0.997h). Zero training; adapters
  untouched; Modal spend **$0.00**; `test.jsonl` never uploaded/loaded/parsed/
  trained/evaluated (SHA256 `f04ae148…` unchanged); `dev.jsonl` unchanged
  `10c263b1…`; EXP-009 and `main` untouched.

## Phase 3b — warm-start rich-context + `std.*` refresh (`dev`, n=40; `test.jsonl` sealed)

- `phase3b.py`, `phase3b_train.py`, `kaggle_phase3b_runner.py`, CPU builder
  `scripts/build_phase3b_data.py`, staging `scripts/prepare_phase3b_kaggle.py`,
  local scorer `scripts/score_phase3b_dev.py`, tests `tests/test_blood_phase3b.py`
  (123 total tests passing). Data audit: `artifacts/phase3b_data_audit.{json,md}`.
- Warm-start from verified copies of saved Phase 2 Stage-B adapters (originals
  untouched; source SHA256 `3f0fdb48…` / `99e84ac4…`, loaded-weight max abs
  diff 0.0), saving to new dirs `arm_a_fork_p3b/` and `arm_b_full_p3b/`:
  1 epoch `std.*` refresh (824 deduped usage/API chunks, 1,120,795 tok/epoch,
  lr `2e-5`, causal LM all tokens) then 1 epoch rich-context SFT (1,500 rows,
  5,105,404 tok, lr `3e-5`, target-only masking, max seq 4,096). Selector is
  invariant to gold body (`selector(stub) == selector(gold)`); zero-leak gate
  PASS; `test.jsonl` absent from dataset/outputs and never parsed/loaded.
- Private dataset `jrvrc123/onb-exp010-blood-phase3b-ctx` (37 flat files) and
  private kernel `jrvrc123/onb-swarm-exp010-phase3b` (commit `f15f38a`,
  timeout 25,200s). Gate 0 PASS (`arm_a_fork_p3b` 959.7 tok/s, 11.32 GB peak),
  calibration B PASS (`arm_b_full_p3b` 674.5 tok/s, 7.91 GB peak), projection
  4.78h <= 5.0h (all 1,500 rich rows kept). Kernel **`COMPLETE`** in
  **4.933h** (`17,758.3s`), both training arms `rc=0`, zero AMP NaN/Inf/floor
  hits, IDLE drift 0.0, exact layer scope. Local pinned BloodOracle re-scoring:
  gold sanity 40/40 rank 1.00, in-kernel vs local mismatches **0**.
- Training: `arm_a_fork_p3b` wall 2.54h (std refresh 944.6 tok/s loss
  1.0505→0.8847, rich SFT 644.0 tok/s loss 0.6421→0.6093, peak 11.73 GB);
  `arm_b_full_p3b` wall 3.76h (std refresh 651.1 tok/s loss 0.9902→0.8258,
  rich SFT 434.0 tok/s loss 0.5543→0.5200, peak 12.45 GB). Report:
  `artifacts/phase3b_dev_report.{json,md}`.

| Setting (`dev`, n=40) | 0.00 | 0.25 | 0.60 | 1.00 | Compile >=0.60 | Full pass |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm_a_fork` Phase 2 old 640 | 3 | 31 | 1 | 5 | 15.0% | 12.5% |
| `arm_a_fork` Phase 3a rich + repair <=2 | 1 | 25 | 4 | 10 | 35.0% | 25.0% |
| `arm_a_fork_p3b` rich single 1024 | 6 | 24 | 3 | 7 | 25.0% | 17.5% |
| `arm_a_fork_p3b` rich + repair <=3 | 0 | 26 | 3 | 11 | 35.0% | 27.5% |
| `arm_b_full` Phase 2 old 640 | 4 | 24 | 2 | 10 | 30.0% | 25.0% |
| `arm_b_full` Phase 3a rich + repair <=2 | 1 | 24 | 3 | 12 | 37.5% | 30.0% |
| `arm_b_full_p3b` rich single 1024 | 6 | 24 | 2 | 8 | 25.0% | 20.0% |
| `arm_b_full_p3b` rich + repair <=3 | 0 | 22 | 4 | 14 | 45.0% | 35.0% |

- Paired exact two-sided McNemar (full pass): `arm_b_full_p3b` repair 14 vs
  Phase 2 old 10 (p=0.289; compile 18 vs 12 p=0.109), vs Phase 3a repair 12
  (p=0.688; compile 18 vs 15 p=0.453), vs own rich single 8 (p=0.03125;
  compile 18 vs 10 p=0.0078). `arm_a_fork_p3b` repair 11 vs Phase 2 old 5
  (p=0.03125; compile 14 vs 6 p=0.0078), vs Phase 3a repair 10 (p=1.0).
  `arm_b_full_p3b` vs `arm_a_fork_p3b` repair 14 vs 11 (p=0.453).
- Repair internals: `arm_a`/`arm_b` triggered 33/32 tasks, 94/88 retry calls,
  0.0%/2.27% duplicate patches, fixed-to-compile 2/7, fixed-to-full-pass 4/6,
  15/12 rollbacks, **0 final regressions**. Remaining buckets after repair
  (`arm_a` / `arm_b`): A 4/3, B 14/15, C 5/4, D 3/0, E 3/4. Bucket B
  (std.*/API-symbol) dropped **17 → 14** (`arm_a`) and **17 → 15** (`arm_b`)
  vs Phase 3a; remaining std-related failing diagnostics 11 / 7.
- Three examples: `parse_mem_range` Phase 3a 0.25 → Phase 3b 1.00 (prompt-shift
  win); `format_table_line` pass1 0.00 → final 1.00 on retry #2; stubborn
  `copy_tree_clean` remains 0.25 (`std.path.is_absolute` unbound).
- Best arm **14/40 = 35.0%** full pass (threshold 20/40 = 50%), compile
  18/40 = 45.0%; compile+test 0/11. Decision: **`ONE_LAST_TARGETED_STEP_NO_UNSEAL`**
  — do not unlock sealed `test.jsonl`; recommend one last targeted step
  (on-policy Repairer / compiler-hint focused repair) before sealed test.
- Kaggle GPU quota: **17.82h used / 12.18h remaining -> 22.76h used / 7.24h
  remaining** (delta **4.94h**, kernel wall 4.933h). Modal spend **$0.00**;
  sealed hashes unchanged (`dev` `10c263b1…`, `test` `f04ae148…`); Phase 2
  adapters, EXP-009 and `main` untouched.

## Phase 3c — deterministic `blood_autofix` + `BloodSymbolIndex` CPU audit (`dev`, n=40; `test.jsonl` sealed)

- Added reusable `src/onb_swarm/blood_autofix.py` (0-LLM single-span compiler
  quick-fixes: `did you mean` unbound/method/field replacements, bare `Ok(x)`/
  `Err(x)` -> `.Ok`/`.Err` when hinted, `moved_read_param` explicit
  `<param>.clone()` including struct-field shorthand `note: note.clone()`,
  fixable lint `redundant_self_copy`/`needless_clone` copy removal and
  `needless_get_cloned` -> `get_view`) and `src/onb_swarm/blood_symbol_index.py`
  (deterministic std/ + task-own-package signature index, top-8 query lookup,
  compact `Relevant Blood API signatures:` block with exact token budget and
  token counting; local cache only under `~/.cache/exp010_blood/`). Integration
  helpers in `experiments/blood_swarm/phase3c_tools.py` expose
  `run_prediction_autofix` / `build_symbol_retry_context` /
  `append_symbol_retry_block` for a final `--autofix --symbol-index` runner.
- Tests: `tests/test_blood_phase3c_tools.py`; full suite **`141 passed`**.
  Zero-leak `stub_body == gold_body` invariance PASS; tools receive sanitized
  non-gold metadata only; target function body air-gapped before package
  indexing; only `std/` + task package indexed.
- Step 1 diagnostic inventory across saved Phase 3b dev outputs: 16 codes
  observed (dominant `unbound_name` 113, `type_mismatch` 12, `dot_call` 10,
  `syntax_error` 9, `unhandled_failure` 7, `view_escapes` 6, `unknown_field` 5,
  `invalid_operator` 5, `moved_read_param` 4, `argument_arity_mismatch` 2,
  `trait_impl` 2, `non_exhaustive_match` 2, `convention_mismatch` 2,
  `unsupported_pattern` 2, `unclosed_delimiter` 2, `unterminated_string` 1);
  lint findings were non-error advice/warnings only (`fixable: true` absent in
  dev output, supported in tool/tests). Spans confirmed 1-based line/col in
  Unicode scalar characters; lint spans are UTF-8 byte offsets.
- CPU benchmark `scripts/bench_phase3c_tools.py` on all 4 saved dev sets
  (pinned BloodOracle sandbox, 0 LLM tokens, strict monotonic accept/revert,
  **0 regressions**): `arm_a_fork_p3b` rich single 10→11/40 compile, 7→8/40
  pass; `arm_a_fork_p3b` rich+repair 14→15/40 compile, 11→12/40 pass;
  `arm_b_full_p3b` rich single 10→11/40 compile, 8→9/40 pass;
  `arm_b_full_p3b` rich+repair 18→19/40 compile, 14→15/40 pass. Fired rule:
  `moved_read_param_field_clone` on `verdict.blood::empty_verdict::604`
  (`note,` -> `note: note.clone(),`, 0.25 → 1.00). Attempted `did_you_mean`
  edits on `copy_tree_clean` (same rank/error count) and
  `extract_yaml_block_kv` (errors 1→6) were strictly rolled back. Paired exact
  McNemar vs before p=1.0 for both compile and pass (one discordant task).
- `BloodSymbolIndex` recall audit (32 diagnostics: Bucket B 29 tasks +
  unbound/unknown/arity extras): returned ≥1 real signature 30/32 = 93.8%;
  API-lookup codes 30/30 = 100%; compiler-hint/exact target Hit@8 **8/8 =
  100%**; post-hoc dev gold-referenced any-API Hit@8 4/29 = 13.8% (gold
  missing-from-prompt 3/29 = 10.3%; combined hint-or-gold 10/31 = 32.3%).
  Exact Qwen retry-block tokens: mean **194.56**, median 210, p90 **241**, max
  **255** (budget 256; ~3.2% of 6k-token `SKILL.md`). Examples include
  `copy_tree_clean` `std.path.is_absolute` -> `std.path.OsPath.is_absolute`
  and `std.sys.Fs.list_entries` -> available `std.sys.Fs.list` top-8.
- Report: `artifacts/phase3c_tools_audit.{json,md}`; local detailed traces
  under `/home/vm/.cache/exp010_phase3c_tools/`.
- Recommendation for final sealed `test.jsonl` (n=102, ~2.5–3.5h T4×2 out of
  7.24h left): primary `arm_b_full_p3b` with `rich single → +blood_autofix →
  BloodSymbolIndex-augmented BloodOracle ≤3 retries → final +blood_autofix`,
  concurrent second trained arm `arm_a_fork_p3b` on GPU1, and Base single-pass
  only if runner projection stays ≤3.5h. CPU only (Kaggle GPU used **0**),
  Modal **$0.00**; `test.jsonl` untouched/sealed `f04ae148…`; `dev.jsonl`
  unchanged `10c263b1…`; Phase 2/3b adapters, EXP-009 and `main` untouched.

## Phase 4 — FINAL frozen one-shot sealed `test.jsonl` evaluation (`n=102`, T4×2)

- Frozen pipeline commit `ba68ff1c…`; kernel `jrvrc123/onb-swarm-exp010-final-test`
  completed **`COMPLETE`** in **3.486h** (`12,550s`): both trained arms ran
  concurrently (GPU0 `arm_a_fork_p3b`, GPU1 `arm_b_full_p3b`) over all 102
  sealed test tasks, then conditional Base `rich_single + blood_autofix`
  (no LLM retries) completed all 102 on GPU0. Graceful 4.5h deadline not hit.
- **Exact frozen decomposition** per arm: `rich_single` (greedy T=0, 1024
  tokens) → `+blood_autofix` (0 LLM tokens, strict monotonic rollback) → if
  rank < 1.00: non-copying repair prompt + `BloodSymbolIndex` top-8 block
  (256-token cap) + `BloodOracle ≤3` retries (T=0.3, rollback_on_regress) →
  final `+blood_autofix`. No tuning/retraining after unsealing.
- **Zero-leak pre-flight:** `selector(stub) == selector(gold)` **102/102 PASS**
  using frozen Phase 3a selector (unchanged caps 1500/3200); target-body leaks
  **0**; `test_rich_ctx.jsonl` has no gold fields; prompt tokens (Qwen):
  base p50/p90/max 1682.0/1741.9/1790, rich 3117.0/3153.9/3169, helper max
  1464. Std-only SymbolIndex **7,674** entries; task-local package siblings
  indexed per lookup with target body air-gapped (std + own package only).
- **Main results (`n=102`; 87 compile-only / 15 compile+test):**

| Arm / point | Ranks 0/0.25/0.60/1.00 | Compile ≥0.60 (Wilson 95% CI) | Full pass 1.00 (Wilson 95% CI) | Compile-only 87 (comp/pass) | Compile+test 15 (comp/pass) | Trunc 1024 | Rust-relic tasks |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| Base `rich_single` / `+autofix` | 70/23/1/8 | 9/102 (8.8%, 4.7–15.9) | 8/102 (7.8%, 4.0–14.7) | 8/8 | 1/0 | 4 | 45 |
| `arm_a_fork_p3b` `rich_single` / `+autofix` | 27/64/1/10 | 11/102 (10.8%, 6.1–18.3) | 10/102 (9.8%, 5.4–17.1) | 10/10 | 1/0 | 22 | 1 |
| `arm_a_fork_p3b` final | 4/76/4/18 | 22/102 (21.6%, 14.7–30.5) | 18/102 (17.6%, 11.5–26.2) | 18/18 | 4/0 | 5 | 1 |
| `arm_b_full_p3b` `rich_single` / `+autofix` | 20/69/1/12 | 13/102 (12.8%, 7.6–20.6) | 12/102 (11.8%, 6.9–19.4) | 11/11 | 2/1 | 18 | 0 |
| `arm_b_full_p3b` final | 3/70/4/25 | 29/102 (28.4%, 20.6–37.8) | 25/102 (24.5%, 17.2–33.7) | 23/23 | 6/2 | 5 | 0 |

- **Paired exact two-sided McNemar** (full pass / compile): `arm_a` final vs
  single 18 vs 10 **p=0.007812** / 22 vs 11 **p=0.000977**; `arm_a`
  +autofix vs single p=1.0 / p=1.0; `arm_a` final vs +autofix same as final vs
  single. `arm_b` final vs single 25 vs 12 **p=0.000244** / 29 vs 13
  **p=0.000031**; `arm_b` +autofix vs single p=1.0 / p=1.0; `arm_b` final vs
  +autofix same. `arm_b` vs `arm_a`: single 12 vs 10 p=0.8145 / 13 vs 11
  p=0.8238; +autofix same; final 25 vs 18 **p=0.2295** / 29 vs 22
  **p=0.2649**. vs Base: `arm_b` single 12 vs 8 p=0.5034 / 13 vs 9 p=0.5235;
  `arm_b` final vs Base best (+autofix, no retries) 25 vs 8 **p=0.003327** /
  29 vs 9 **p=0.001193**; `arm_a` single p=0.8145; `arm_a` final 18 vs 8
  p=0.0525 pass / 22 vs 9 **p=0.014633** compile.
- **Tool & loop internals:** `blood_autofix` 0 LLM tokens, **0 regressions**;
  test had **0 accepted fixes** (11 attempted `did_you_mean` edits all strictly
  rolled back; dev Phase 3c had 1 win). `BloodSymbolIndex`: arm_a 261/266
  retries looked up (98.1%), 182 injected (68.4%), injected tokens mean
  199.1 / p90 242 / max 254, hint-target Hit@8 **49/49 (100%)**; arm_b 244/250
  (97.6%), 190 injected (76.0%), mean 206.0 / p90 242 / max 253, hint-target
  Hit@8 **31/31 (100%)**. Repair loop: arm_a 92 triggered / 266 calls /
  42 rollbacks / **0** regressions (final<pass1 or final<autofix) / 32
  improved; arm_b 90 triggered / 250 calls / 36 rollbacks / **0** regressions
  / 27 improved; duplicate patches **0.0%** both; final failures 84 / 77.
- **Remaining buckets (A/B/C/D/E):** Base 3/72/14/4/1 (94 failing); arm_a
  6/53/16/5/4 (84 failing); arm_b 9/45/14/5/4 (77 failing). Concrete examples:
  `arm_a` `pkg/color::cube.blood::cube_line` 0.25 → 1.00 on retry #1 with
  SymbolIndex block injected; compile+test pass
  `arm_b` `pkg/noise::fractal.blood::Noise.warp4` 0.00 → 1.00 retry #3;
  stubborn `arm_b` `bench/zoekt/blood::fixtures.blood::queries` 0.25 → 0.60
  test_failed after 3 retries; strict rollback `arm_a`
  `pkg/color::cube.blood::parse_f32_tok` `std.text.trim_ascii` →
  `std.bytes.trim_ascii` rank 0.25/errors 1→1 rolled back.
- **Local pinned re-verification:** all saved outputs (`1434` bodies: Base
  306, arm_a 572, arm_b 556) re-scored locally with BloodOracle v0.0.25
  (`--engine vm`): **0 mismatches** (rank/status/blame/compact diagnostics).
  `test.jsonl` `f04ae148…` and `dev.jsonl` `10c263b1…` unchanged; Phase 3b
  adapters unchanged (`6dc5e932…`, `f224295b…`); EXP-009/main untouched;
  Modal spend **$0.00**.
- **Quota:** before `22.76h` used / `7.24h` remaining → after `26.28h` used /
  `3.72h` remaining (delta **3.520h**; kernel wall **3.486h**; ~0.034h from
  preflight error attempts before successful run). Report:
  `artifacts/final_test_report.{json,md}`; local scored outputs
  `/home/vm/.cache/exp010_final_test/local_scored/`.
- **3-line takeaway:** Base 1.5B 8/102 pass (9/102 compile) → `> L_fork`
  `arm_a` final 18/102 pass (22/102 compile) → all-28 `arm_b` final 25/102
  pass (29/102 compile), powered by a 0-LLM deterministic autofix +
  `SymbolIndex`/BloodOracle repair loop. All-layer `arm_b` beats `arm_a`
  pointwise (25 vs 18 pass; 29 vs 22 compile) but paired n=102 p=0.230/0.265;
  retry+SymbolIndex lifts both arms significantly vs single/autofix (p≤0.0078
  arm_a, p≤0.00024 arm_b). Frozen one-shot sealed-test eval complete with 0
  local mismatches, 0 final/autofix regressions, zero target-body leaks, Modal
  `$0.00`; READY to merge `exp/exp010-blood`.

## Released adapter bundles (Hugging Face)

The frozen Phase 3b final adapters are published as public adapter-only PEFT
LoRA bundles (Apache-2.0; no base weights, Blood toolchain, datasets or test
split included; adapter weights remain outside git):

| Bundle | Arm / layers | Adapter bytes / SHA256 | HF repo commit |
| :--- | :--- | :--- | :--- |
| [onb-swarm-blood-full](https://huggingface.co/jrvr16f84/onb-swarm-blood-full) | `arm_b_full_p3b` / 0..27 | `295,488,936` / `f224295b8267dd1ef133dc8aad7fc2defbe320601eb1516a2c7e6896b3f31b5e` | `663b3a4e90d19d56749ff6f7e3ad6831247ec2ee` |
| [onb-swarm-blood-fork](https://huggingface.co/jrvr16f84/onb-swarm-blood-fork) | `arm_a_fork_p3b` / 14..27 | `147,744,416` / `6dc5e9323a2fb3a9dadde2ed850fb0eba56e7b3ad1ecf77f0e54435ae7880df1` | `b1c2427a21141a882d23bd5c1cd3c0ed72b1c3a9` |

Both are listed in the [ONB Federated Cartridges collection](https://huggingface.co/collections/jrvr16f84/open-neural-bus-onb-federated-cartridges-6b26bab9b00bd45ef85c6bcd)
and contain `adapter_model.safetensors`, `adapter.gguf`, `adapter_config.json`,
`manifest.json`, `bundle_manifest.json`, a model card (`README.md`), `LICENSE`,
`THIRD_PARTY_NOTICES.md`, `SHA256SUMS`, and `.gitattributes`. Both passed local
`check_bundle --require-adapter-only --check-hashes --max-weight-mb 350`
validation with 0 errors/0 warnings; local upload staging copies were removed
after upload verification.

**Live hot-swap Space:** [onb-blood-hotswap-space](https://huggingface.co/spaces/jrvr16f84/onb-blood-hotswap-space)
is a CPU-only Gradio demo showing one frozen `Qwen2.5-Coder-1.5B-Instruct
Q4_K_M` trunk in `open-neural-bus.cpp` hot-swapping `OFF` ↔ Blood `fork`/`full`
via `adapter.gguf` (`Base weights reloaded: NO`) with live `BloodOracle`
verdicts and the deterministic repair loop.
