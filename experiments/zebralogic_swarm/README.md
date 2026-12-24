# ZebraLogic 1,000-puzzle stigmergic swarm benchmark

This directory complements the root README with the self-contained artifacts
and local scripts for the day-one benchmark.

## Contents

- `artifacts/swarm_zebralogic1000_modal.{json,cases.jsonl,md}` — certified
  full 1,000-puzzle report, per-puzzle cases, and human-readable table
  (`Arm 1 886 → Arm 2 898 → Arm 3 917`, unchanged from certification).
- `artifacts/swarm_zebralogic1000_mcnemar.json` — exact paired McNemar tests.
- `artifacts/swarm_adapters_training_summary.json` — adapter gates/recipes.
- `adapters/swarm_verifier_lora/` — unmerged `r=8` `alpha=16` layers 17..27
  Inverse Verifier model soup (`merged=false`, ONB-path gate `92.0%` rejection
  @ `5.0%` FA, `tau_flag=0.679179`).
- `adapters/swarm_parser_b_lora/` — unmerged `r=8` `alpha=16` layers 17..27
  diverse Parser B (`97.0%` teacher-forced / `100%` constrained synthetic val).
- `scripts/reproduce_metrics.py` — CPU-only exact verification of every
  headline count, safety invariant, and recomputed McNemar value.
- `scripts/eval_zebralogic1000_modal.py` — Modal wrapper for artifact
  verification plus an optional L4 adapter-mount/idle-drift probe.
- `scripts/train_adapters_modal.py` — Modal wrapper validating adapter
  manifests and demonstrating the ONB frozen-prefill + last-token LoRA path.

## Reproduce locally (zero GPU)

```bash
python scripts/analyze_mcnemar.py \
  --cases experiments/zebralogic_swarm/artifacts/swarm_zebralogic1000_modal.cases.jsonl \
  --out /tmp/mcnemar_check.json
python experiments/zebralogic_swarm/scripts/reproduce_metrics.py
```

## Provenance

The certified 1,000-puzzle evaluation ran once on Modal L4 on 2026-12-24
(`open-neural-bus` branch `exp/logic-swarm`, final local commit `2ff04d0`,
base `main` `e8d73e55` / tag `v1.1.0`). Successful eval actual billing was
`$0.23993`; total task actual billing `$1.45121` (available Modal balance
`~$2.46` untouched afterwards). The post-certification `unique_sat`-only
replacement guard in `onb_swarm` was added after that run with `$0.00` GPU
spend and did not modify the certified JSON/cases.
