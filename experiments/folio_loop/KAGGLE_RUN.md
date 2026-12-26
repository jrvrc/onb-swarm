# EXP-007 — Kaggle `T4 x2` runner for Dory2.0-4B FOLIO (`$0.00` Modal)

Self-contained runner: [`scripts/kaggle_dory2_folio.py`](../../scripts/kaggle_dory2_folio.py).
All checkpoints/artifacts go under `/kaggle/working/exp007_dory2/`; no Modal jobs
or paid GPUs are used. Dory2.0 weights are **OpenMDW-1.1** (distinct from this
repo's Apache-2.0/MIT core); the standalone Dory2 wrapper retains NVIDIA NeMo
Automodel **Apache-2.0** attribution.

## Kaggle notebook settings (before running any cell)

1. Create a new Kaggle Notebook and attach the `tasksource/folio` dataset if you
   want a fresh copy; the repo already contains the checked-in zero-leakage
   `exp003_validation_*` split and `exp005_dory2_*` artifacts used by the runner.
2. Right sidebar → **Session options**:
   - **Accelerator:** `GPU T4 x2` (32 GB total; the runner trains/evaluates on
     `cuda:0` inside 16 GB using coda-only LoRA + gradient checkpointing).
   - **Internet:** `ON` (needed for `pip install` and the Dory2 checkpoint).
   - **Persistence:** optional; `/kaggle/working/exp007_dory2/` is resumable
     within the session and can be downloaded as a bundle.
3. Run the setup cell once. It installs the pinned runtime pieces and the
   `open-neural-bus@v1.1.0` core. `torch` is kept as Kaggle's preinstalled
   2.x CUDA build unless it is missing.

### Copy-paste Cell 1 — setup

```python
%cd /kaggle/working
import os, pathlib, subprocess, sys

# Persistent HF cache on /kaggle/working (do not use /tmp for outputs).
os.environ.setdefault("HF_HOME", "/kaggle/working/hf_cache")
pathlib.Path(os.environ["HF_HOME"]).mkdir(parents=True, exist_ok=True)

REPO = pathlib.Path("/kaggle/working/onb-swarm")
if not REPO.exists():
    !git clone -b exp/dory2-cpu-prep https://github.com/jrvrc/onb-swarm.git /kaggle/working/onb-swarm

%cd /kaggle/working/onb-swarm

# Core dependencies (Kaggle T4 image already ships a CUDA torch 2.x).
!python -m pip install -q "transformers>=4.57.0,<5" "safetensors>=0.4.5" \
    "huggingface_hub>=0.34.0,<1" "peft>=0.13" "accelerate>=1.1.1" \
    "xgrammar>=0.1.10" "z3-solver>=4.12" "nltk>=3.8" "einops" "pyyaml>=6.0"
# GDP kernels for Dory2 (T4 sm_75 may fall back to the pure-torch GDP path;
# the runner probes bf16/fp16 and reports kernel_selected in the smoke JSON).
!python -m pip install -q "flash-linear-attention>=0.3" || true
!python -m pip install -q "open-neural-bus @ git+https://github.com/jrvrc/open-neural-bus.git@v1.1.0"
!python -m pip install -q --no-deps -e .
# Kaggle ships an old torchao (0.10) that makes PEFT 0.21/0.22 LoRA injection
# raise `Found an incompatible version of torchao`; this runs standard LoRA
# without torchao quantization, so remove the unused old wheel.
!python -m pip uninstall -y torchao || true

# Optional CPU-only sanity check of the full orchestration (no model download).
!python scripts/kaggle_dory2_folio.py --dry-run --stage all \
    --work-dir /kaggle/working/exp007_dory2_dryrun --checkpoint-every 1 \
    --eval-checkpoint-every 1
```

> If `flash-linear-attention` fails to install or its Triton kernels reject
> `sm_75`, leave it uninstalled or ignore the warning: `--stage smoke` probes
> both `bfloat16` and `float16` and automatically uses the pure-PyTorch GDP
> kernel (`kernel_selected: "torch"`), reporting the exact diagnostic.

### Copy-paste Cell 2 — Stage 0: 60-second T4 compatibility smoke gate

```python
%cd /kaggle/working/onb-swarm
!python scripts/kaggle_dory2_folio.py --stage smoke \
    --work-dir /kaggle/working/exp007_dory2 2>&1 | tee /kaggle/working/exp007_dory2_smoke.log
```

Checks and records in `/kaggle/working/exp007_dory2/artifacts/exp007_dory2_smoke.json`:

- GPU name/capability (`T4` = `sm_75`) and `bf16`/`fp16` FLA GDP probe + fallback;
- Dory2 checkpoint load (`trust_remote_code=True` config probe + audited standalone
  weight loader; no remote code is shipped by the checkpoint);
- coda-only LoRA scope (`0` trainable params in prelude `0..13` and core `14..37`);
- one `gradient_checkpointing=True` coda-LoRA backward step and peak VRAM
  `<= 16384 MB` on `cuda:0`;
- one ordered `atom1`/`atom2` XGrammar decode (`sort_keys=False`, `op` first);
- one exact `0.0` IDLE bypass logits-diff check.

If the smoke gate fails, the script exits with code `2` and prints failures;
do not run `--stage train` until it passes.

The expanded smoke gate also logs/records: right/left padding parity (`bs=2`
padded vs `bs=1`), warmed throughput and peak VRAM for `microbatch_size` in
`{1, 2, 4}` at `L=256` and `L=512` (OOMs at higher batch sizes are marked and
skipped safely), `float16` GradScaler skip counts, an optional cached-`h_core`
coda-only matrix, the exact float16 `h_core` disk budget, and revised
single-GPU / dual-T4 training ETA projections.

### Optional speedups (all `$0.00` Modal; still Kaggle T4 only)

```python
# Dual-T4 train: cuda:0 = Formalizer A+B, cuda:1 = Verifier (no DDP);
# parent runs the dev gates on cuda:0 after both workers exit. Per-role logs
# and checkpoints are kept under artifacts/ and checkpoints/.
!python scripts/kaggle_dory2_folio.py --stage train --parallel-dual-gpu \
    --microbatch-size 4 --work-dir /kaggle/working/exp007_dory2

# Optional frozen prelude+core h_core cache (float16); runner checks free disk
# and falls back to live no_grad forward with a clear log if space is short.
!python scripts/kaggle_dory2_folio.py --stage train --parallel-dual-gpu \
    --microbatch-size 4 --cache-h-core --work-dir /kaggle/working/exp007_dory2

# Sharded dual-T4 eval: shards 0/2 and 1/2 run in parallel, then merge and
# finalize (Arm 2 + safety + McNemar + bundle) on cuda:0.
!python scripts/kaggle_dory2_folio.py --stage eval --parallel-dual-gpu \
    --work-dir /kaggle/working/exp007_dory2
# Standalone shard / merge steps:
!python scripts/kaggle_dory2_folio.py --stage eval --eval-shard 0/2 \
    --gpu-index 0 --work-dir /kaggle/working/exp007_dory2
!python scripts/kaggle_dory2_folio.py --stage eval-merge \
    --work-dir /kaggle/working/exp007_dory2
```

### Verifier stabilization + fail-fast + Formalizer A reuse (EXP-007 retry)

- Verifier defaults are now `--verifier-lr 1e-4` (`--lr-verifier` remains an
  alias) with 5% linear warmup + cosine decay, `--verifier-grad-accum 4`
  (micro-batches; `8` rows/step at `--microbatch-size 2`), and exact-length
  random mixing so label-blocked JSONL no longer creates pure-label buckets.
  Formalizer training remains constant-LR and keeps its original bucketing.
- AMP guards reject non-finite forward/backward losses before backward, never
  call `scaler.step()` when scale `< --grad-scaler-min-scale` (default `1.0`)
  or grads are non-finite, persist `pre_clip_grad_norm`, write
  `artifacts/failure_diagnostics.json` and abort after
  `--max-consecutive-amp-skips 15` consecutive skips. Checkpoints are only
  overwritten after trainable params/optimizer state are verified finite
  (`checkpoints/<role>_last_good.json` tracks the rolling last-good step).
- Formalizer roles run in fresh subprocesses on `cuda:0`; the gradient-checkpoint
  bound-method cycle is broken (`gc.collect()` + `empty_cache()`), preventing
  the Formalizer A -> B OOM on 16 GB T4.
- Reuse a completed downloaded Formalizer A without retraining:
  `--reuse-formalizer-a-dir <path>` (path to the downloaded output tree or the
  `formalizer_a` adapter dir). With `--parallel-dual-gpu` only Formalizer B
  runs on `cuda:0` and Verifier on `cuda:1`; the parent then runs dev gates on
  all three adapters.

```python
# Reuse downloaded Formalizer A + retrain only Formalizer B (cuda:0) and Verifier (cuda:1).
!python scripts/kaggle_dory2_folio.py --stage train --parallel-dual-gpu \
    --reuse-formalizer-a-dir /kaggle/input/exp007-formalizer-a \
    --microbatch-size 2 --verifier-grad-accum 4 \
    --work-dir /kaggle/working/exp007_dory2
```

### Verifier continuation + per-epoch audit (EXP-007 gate recovery)

- `--stage verifier-gate --verifier-gate-tag <tag>` scores the current Verifier
  adapter on the 676 `dev_val` pairs and persists full per-pair scores plus an
  audit (`artifacts/exp007_dory2_verifier_dev_scores[_<tag>].json`,
  `artifacts/exp007_dory2_verifier_audit[_<tag>].json`) with ROC-AUC,
  rejection at FAR `{3%, 5%, 7%, 10%}`, all false alarms, and top-15 missed hard
  negatives. Main `--stage train` gates write the untagged audit as well.
- `--continue-verifier --epochs-verifier <total> --verifier-continue-lr 5e-5
  --verifier-continue-total-epochs 3` continues a completed Verifier from its
  saved adapter/optimizer/state using cosine decay without warmup over the
  planned continuation epochs. Formalizer A/B states remain `completed=true`
  and are never retrained.
- `--verifier-rank` / `--verifier-alpha` set the Verifier LoRA geometry
  (defaults `8` / `16.0`; e.g. `--verifier-rank 16 --verifier-alpha 32`
  keeps the same alpha/r=2 scaling for an r=16 gate-recovery ablation).
- `--verifier-mutation-weights-json '{"swapped_args":2.5,...}'` (plus
  `--verifier-mutation-default-weight`, `--verifier-positive-weight`) applies
  mutation-aware per-example BCE weights to Verifier negatives; rows align with
  `exp003_prepared_v2.json` `verifier_train_pairs`. Empty map + unit defaults
  keeps the legacy uniform example-mean BCE path exactly.
- `--eval-allow-failed-gates` is an explicit, honest provenance override for
  running eval on a best-AUC checkpoint when the hard dev gate remains below
  threshold; eval artifacts record `gates_passed=false`,
  `gate_override_used=true`, and the exact failure list. It is off by default.
- `--cache-h-core --h-core-cache-dir /tmp/exp007_h_core_cache` builds/reuses the
  float16 frozen-prelude+core cache for Verifier training; keep the cache
  outside `work_dir` so it is not downloaded as a kernel output.

```python
# Continue Verifier from Epoch 1 -> Epoch 2 (planned schedule through Epoch 3)
!python scripts/kaggle_dory2_folio.py --stage train --train-roles inverse_verifier \
    --continue-verifier --epochs-verifier 2 \
    --verifier-continue-lr 5e-5 --verifier-continue-total-epochs 3 \
    --microbatch-size 2 --verifier-grad-accum 4 --verifier-lr 1e-4 \
    --checkpoint-every 25 --cache-h-core --h-core-cache-dir /tmp/exp007_h_core_cache \
    --work-dir /kaggle/working/exp007_dory2 && \
python scripts/kaggle_dory2_folio.py --stage verifier-gate --verifier-gate-tag epoch_2 \
    --work-dir /kaggle/working/exp007_dory2
```

### Copy-paste Cell 3 — Stage 1: train coda LoRAs + hard `dev_val` gates

```python
%cd /kaggle/working/onb-swarm
!python scripts/kaggle_dory2_folio.py --stage train \
    --work-dir /kaggle/working/exp007_dory2 2>&1 | tee /kaggle/working/exp007_dory2_train.log
```

Trains three unmerged coda-only adapters (checkpoint every `50` steps to
`/kaggle/working/exp007_dory2/`; re-running the command resumes):

- `formalizer_a` — `r=16, alpha=32`, seed `20261225`, `enable_thinking=False`;
- `formalizer_b` — `r=8, alpha=16`, diverse seed/order (`seed+17`, dropout `0.05`);
- `inverse_verifier` — `r=8, alpha=16`, exact ACTIVE coda prefill scope
  (prelude/core frozen), calibrated only on internal `dev_val` (`tau_flag`).

Hard gates (written to `artifacts/exp007_dory2_gates.json`; eval refuses to run
unless they pass):

- Formalizer A/B `sanity_gate >= 92%`, `0` arity errors, `0` unbound-variable errors;
- Verifier hard-negative rejection `>= 75%` at false-alarm rate `<= 5%`,
  `tau_flag` calibrated strictly on `dev_val` (never validation);
- dev-val Z3 True/False precision records the gated Hybrid fallback decision.

Useful optional knobs if a Kaggle session is short:
`--max-steps-per-role 200` (pauses cleanly; re-run to resume),
`--epochs-formalizer-a 1 --epochs-formalizer-b 1 --epochs-verifier 1`.

### Copy-paste Cell 4 — Stage 2: full 203-row FOLIO evaluation + bundle

```python
%cd /kaggle/working/onb-swarm
!python scripts/kaggle_dory2_folio.py --stage eval \
    --work-dir /kaggle/working/exp007_dory2 2>&1 | tee /kaggle/working/exp007_dory2_eval.log
```

The runner checkpoints every `10` rows (`checkpoints/eval_checkpoint.json`) and
resumes on re-run. It evaluates the full `tasksource/folio` `validation` split
(203 rows / 73 stories), reusing the saved EXP-005 `Dory2 Direct k=4`
(`121/203 = 59.6%`) predictions as the baseline:

- **Arm 1:** Dory2 coda `Formalizer A` + ordered XGrammar + Z3 (`k=4`);
- **Arm 2:** matched extra-generated-token `best-of-N` clones (`Formalizer A`, `T=0.4`);
- **Arm 3:** 4-role loop (`Formalizer A` + `Inverse Verifier` + frozen `Rewriter`
  + `Formalizer B` + `Z3` + consistency-preserving rollback over
  `onb.blackboard.v1`, `onb.trace.v2` spans);
- **Arm 4 (Hybrid + Bridge):** same Arm 3 loop, adding up to `<= 3`
  consistency-checked `Dory2 Bridge Proposer` axioms only when Z3 returns
  `Uncertain`, then falling back to `Dory2 Direct k=4` if still `Uncertain`
  (gated on dev-val Z3 True/False precision). Disable with
  `--disable-bridge-proposer` if desired.

It verifies exact `0.0` IDLE drift, `0/500` idle arbitration false positives,
and `onb.trace.v2` span validity, computes exact paired McNemar p-values vs the
`59.6%` baseline, and writes a ready-to-download bundle:

```python
# Final artifacts under /kaggle/working/exp007_dory2/:
#   artifacts/exp007_dory2_{smoke,gates,train_summary,eval,summary,predictions,...}
#   artifacts/exp007_dory2_arm3_trace.jsonl, exp007_dory2_arm4_trace.jsonl
#   adapters/{formalizer_a,formalizer_b,inverse_verifier}/...
#   exp007_dory2_bundle.tar.gz
import json, pathlib
work = pathlib.Path("/kaggle/working/exp007_dory2")
print(json.dumps(json.loads((work / "exp007_dory2_summary.json").read_text()), indent=2))
print("bundle:", work / "exp007_dory2_bundle.tar.gz")
```

Download `exp007_dory2_bundle.tar.gz` (or the `artifacts/` + `adapters/`
directories) from the Kaggle output pane and unpack into the repo for EXP-007
reporting. A partial eval can be stopped/resumed at any row with
`--eval-row-limit 10` (then re-run without it); `--force` restarts a stage.

## Quick CPU dry-run locally

```bash
PYTHONPATH=src python scripts/kaggle_dory2_folio.py \
  --dry-run --stage all --work-dir /tmp/exp007_dryrun \
  --checkpoint-every 1 --eval-checkpoint-every 1
```

`--dry-run` uses the tiny 2/2/2 dummy Dory2 config and a 3-row mock slice on CPU
(`$0.00`, no GPU, no weight download); it exercises smoke, gradient-checkpointed
backward, checkpoint/resume, hard gates, all 4 arms, Bridge Proposer,
SQLiteGovernor rollback, trace validation, McNemar and bundling.

## Expected artifacts to bring back into the repo

- `exp007_dory2_{smoke,gates,train_summary,eval,summary,predictions,arm3_results,arm4_results}.json/jsonl`
- `exp007_dory2_arm{3,4}_trace.jsonl`
- `adapters/{formalizer_a,formalizer_b,inverse_verifier}/{adapter_config.json,adapter_model.safetensors,training_manifest.json}`
- `exp007_dory2_bundle.tar.gz`

No certified `EXP-001..006` raw artifacts are modified by this runner.
