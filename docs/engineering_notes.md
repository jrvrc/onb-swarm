# Engineering notes

Short war-stories log of verified CPU/GPU-debugging lessons from `onb-swarm` and the EXP-007 work log. Numbers are copied from the repository artifacts and lab notes; no extrapolated claims.

## 1. XGrammar property ordering (`sort_keys=False`)

- **Symptom:** schema-constrained JSON targets were alphabetically reordered (`a,b,k,op`) instead of `op`-first (`op,a,b,k`), so valid constraints missed or failed parsing.
- **Fix:** preserve schema property order with `sort_keys=False` (and keep `op` first in `onb.schema.v2` / compact serialization).
- **Verified effect:** ZebraLogic 5-puzzle matrix went from **`1/5` to `5/5`**, with **`73/73` clues** parsed.

## 2. Frozen-prefill verifier mismatch (`95.4% -> 77.2% -> 92.0%`)

- **Symptom:** the first full-sequence-trained Inverse Verifier scored **`95.4%`** hard-negative rejection at **`4.8%`** false alarm when LoRA was active over the whole sequence. On the ONB deployment path (frozen-host prefill with LoRA OFF, last-token/decode refresh with LoRA ON) the same adapter dropped to **`77.2%`** rejection at **`4.4%`** FA (and `24.4%` FA at its manifest threshold, `4,687/10,388` flags).
- **Fix:** retrain on the exact frozen-prefill + last-token path, correct the binary label pairing `[NO, YES]`, and save one unmerged `r=8` layers `17..27` model soup (`0.625*B + 0.375*C`), `merged=false`.
- **Verified effect:** **`92.0%`** hard-negative rejection at **`5.0%`** FA (`raw_acc=0.928`, `tau_flag=0.679179`).

## 3. PyTorch `GradScaler` check-before-unscale `inv_scale=inf` implosion

_(Originates from the ongoing **EXP-007 Dory2.0-4B** branch `exp/dory2-cpu-prep`.)_

- **Symptom:** with a stale/desynced scaler state, checking `found_inf` before unscaling could observe `found_inf=0` while `inv_scale` had become `inf`; unscaling produced NaN/Inf grads and `scaler.step()` still reached `AdamW.step()` on those NaN grads.
- **Fix:** fail fast on non-finite `inv_scale`/grads before any optimizer step, never call `scaler.step()` when scale is below the floor or grads are non-finite, persist diagnostics (`pre_clip_grad_norm`, `failure_diagnostics.json`), keep a rolling `last_good` checkpoint, and abort after consecutive AMP skips (`--max-consecutive-amp-skips 15`).

## 4. Stable `(length, row_index)` sorting on label-block JSONL

_(Originates from the ongoing **EXP-007 Dory2.0-4B** branch `exp/dory2-cpu-prep`.)_

- **Symptom:** stably sorting a label-blocked JSONL by `(length, row_index)` kept same-label rows adjacent inside equal-length buckets, so **`95.6%`** of microbatches were pure-label — **`3,346/3,500` at `bs=2`**.
- **Fix:** exact-length random mixing across labels before forming microbatches.
- **Verified effect:** pure-label microbatch rate dropped to **`51.4%`**.
