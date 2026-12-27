# EXP-007 — Dory2.0-4B FOLIO coda-LoRA Verifier gate recovery + full validation eval

**Spend:** `$0.00` Modal; training/eval ran on free Kaggle T4 x2 / Colab T4 only.
**Code commit used for the final eval:** `f6b92cb` (`--eval-allow-failed-gates` provenance override).

## License attribution

- Repository core code remains Apache-2.0 / MIT.
- Dory2.0 model weights (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`) are **`OpenMDW-1.1`**; the standalone inference wrapper follows NVIDIA NeMo Automodel Apache-2.0 attribution. The coda-only LoRA adapters in `adapters/` are derivatives for this experiment under the same weight terms.
- `tasksource/folio` is **`CC-BY-SA-4.0`**. Artifacts here containing FOLIO validation conclusions/gold labels/predictions (for example `artifacts/exp007_dory2_predictions.jsonl`, `artifacts/exp007_dory2_arm{3,4}_results.jsonl`, and verifier dev scores/audits derived from FOLIO) must not be relicensed as Apache-2.0; keep CC-BY-SA-4.0 attribution when redistributing those rows. No raw or reformatted FOLIO rows were added under Apache-2.0 by this experiment.

## Selected checkpoint and failed-gate provenance

- Best-AUC Verifier across all evaluated candidates: **r16 Epoch 2** (`r=16, alpha=32`), original `dev_val` gate ROC-AUC **`0.9502730997`** (soup sanity re-score `0.9503431252`), hard-negative rejection **`72.1893%`** at FAR **`4.7337%`** (16 false alarms / 338, 94 missed hard negatives / 338), calibrated `tau_flag = 0.024053552894426178` on internal `dev_val` only.
- Best rejection candidate remained **r8 Epoch 2**: `74.2604%` at FAR `4.7337%`, ROC-AUC `0.948185`.
- Strict Verifier gate requires rejection `>= 75%` at FAR `<= 5%`; **no candidate passed**. Full all-role gates record `gates_passed=false` and failure `verifier_rejection 0.7219 < 0.75 or FAR 0.0473 > 0.05`; Formalizer A/B remained `338/339 = 99.7%` and `336/339 = 99.1%` with `0` arity/unbound errors.
- Full 203-row FOLIO eval was run explicitly on the best-AUC checkpoint with `--eval-allow-failed-gates`; eval and summary artifacts record `gates_passed=false`, `gate_override_used=true`, and the exact gate failure list. No tau/threshold was tuned on validation.

## Layout

- `adapters/{formalizer_a,formalizer_b,inverse_verifier}/` — selected coda-only unmerged LoRA adapters + manifests/configs used for eval.
  - Formalizer A/B are frozen (`step=405`); selected Verifier adapter is r16 Epoch 2 (`step=1778`, adapter sha256 `1163ea5ad601a715279ef78a3ea3d8cf3d9301010b58124442f569a845cf619e`).
- `artifacts/` — final eval/gates/audits/predictions/results/traces/summary and bundle manifest from the completed Kaggle T4 x2 run (`total_wall_sec=8225.47`).
- `verifier_ablation/` — honest per-epoch gate/audit/score artifacts for r8 continuation, r16 ablation, and mutation-weighted r8, exact LoRA-delta soup candidate summary, and unified `exp007_dory2_verifier_leaderboard.json`. All 19 candidate rows failed the strict gate; `any_candidate_passed_strict_gate=false`.

## Final validation results (203 rows / 73 stories)

| Arm | Correct | Accuracy | Macro F1 |
| :--- | ---: | ---: | ---: |
| EXP-005 Direct k=4 baseline | 121/203 | 59.61% | 0.591953 |
| Arm 1 — Formalizer A + XGrammar + Z3 | 83/203 | 40.89% | 0.397494 |
| Arm 2 — matched extra-token best-of-N | 82/203 | 40.39% | 0.398527 |
| Arm 3 — 4-role swarms with rollback | 84/203 | 41.38% | 0.410784 |
| Arm 4 — Arm 3 + bridge proposer | 83/203 | 40.89% | 0.407669 |

All arms scored below the frozen Direct baseline (exact paired McNemar p `<= 0.00022`); Arm 3 vs Arm 1 was `+1` row (`p = 1.0`). Full details and caveats are in `EXPERIMENTS.md` and `experiments/folio_loop/RESULTS.md`.
