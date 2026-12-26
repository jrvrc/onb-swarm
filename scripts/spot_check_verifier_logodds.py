#!/usr/bin/env python3
"""Spot-check C++ verifier YES/NO log-odds vs PyTorch bf16 PEFT LoRA[17..27].

C++ path: onb-server ``verifier`` cartridge with ``two_pass_off`` (LoRA-OFF
prefix prefill + LoRA-ON final token re-eval), target-token logprobs for
YES/NO.  PyTorch path: Qwen2.5-1.5B-Instruct bf16 + swarm_verifier_lora with
the same frozen-host prefill + last-token LoRA-ON refresh.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_zebralogic_cpp_smoke as smoke  # noqa: E402
from onb_swarm.cpp_backend import CppServerBackend  # noqa: E402

HF_SNAPSHOT = Path(
    "/home/vm/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/"
    "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
)
PEFT_DIR = REPO_ROOT / "experiments/zebralogic_swarm/adapters/swarm_verifier_lora"
SERVER_BIN = REPO_ROOT.parent / "open-neural-bus.cpp/build/onb-server"
MODEL_PATH = Path("/tmp/opencode/qwen2.5-1.5b-instruct-q4_k_m.gguf")
CARTRIDGE_DIR = Path("/tmp/opencode/onb_carts")


def build_prompts() -> List[Dict[str, Any]]:
    records, _ = smoke.load_records(None)
    by_id = {str(r.get("puzzle_id") or r.get("id")): r for r in records}
    specs = [
        ("lgp-test-3x3-38", 1, False),
        ("lgp-test-4x4-21", 1, False),
        ("lgp-test-4x5-12", 1, True),
    ]
    prompts: List[Dict[str, Any]] = []
    for pid, cid, mutate in specs:
        rec = by_id[pid]
        header = smoke._record_to_zebra(rec)
        constraints = [dict(n) for n in smoke.gold_nodes_by_cid(header, rec)[cid]]
        variant = "gold"
        if mutate and constraints:
            node = copy.deepcopy(constraints[0])
            if node.get("op") == "same_entity":
                node["op"] = "not_same_entity"
            elif node.get("op") == "not_same_entity":
                node["op"] = "same_entity"
            elif node.get("op") == "at_house_1_based":
                node["op"] = "not_at_house_1_based"
            elif node.get("op") == "not_at_house_1_based":
                node["op"] = "at_house_1_based"
            else:
                node["op"] = "not_same_entity"
            constraints = [node]
            variant = "mutated_hard_negative"
        raw_prompt = smoke.build_verifier_prompt(header, header.clues[cid - 1], constraints)
        prompts.append({
            "puzzle_id": pid,
            "cid": cid,
            "size": header.size_label(),
            "variant": variant,
            "constraints": constraints,
            "raw_prompt": raw_prompt,
            "rendered_prompt": smoke.render_chat_prompt(raw_prompt),
        })
    return prompts


def cpp_outputs(prompts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    with CppServerBackend(
        server_bin=SERVER_BIN,
        model_path=MODEL_PATH,
        cartridges=[CARTRIDGE_DIR / "verifier"],
        port=0,
        n_ctx=2048,
        startup_timeout=180.0,
        timeout=300.0,
    ) as backend:
        for p in prompts:
            t0 = time.perf_counter()
            res = backend.active(
                p["rendered_prompt"],
                cartridge="verifier",
                gbnf=smoke.VERIFIER_GBNF,
                max_tokens=1,
                temperature=0.0,
                seed=42,
                top_logprobs=5,
                target_token_ids=[
                    smoke.VERIFIER_YES_TOKEN_ID,
                    smoke.VERIFIER_NO_TOKEN_ID,
                ],
            )
            wall = time.perf_counter() - t0
            score = smoke.verifier_scores_from_logprobs(res, str(res.get("text", "")))
            results.append({
                "status": res.get("status"),
                "text": res.get("text"),
                "tokens_generated": res.get("tokens_generated"),
                "prefill_mode": res.get("prefill_mode"),
                "final_token_reevaluated": res.get("final_token_reevaluated"),
                "callback_detached_for_decode": res.get("callback_detached_for_decode"),
                "score": score,
                "log_odds": None if score is None else score["entailment_log_odds"],
                "logprob_yes": None if score is None else score["logprob_yes"],
                "logprob_no": None if score is None else score["logprob_no"],
                "logit_yes": None if score is None else score["logit_yes"],
                "logit_no": None if score is None else score["logit_no"],
                "wall_sec": wall,
                "raw": res,
            })
    return results


def torch_outputs(prompts: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from onb.backends.lora import LoRABackend
    from onb.prefill_kv import crop_past_key_values

    tokenizer = AutoTokenizer.from_pretrained(str(HF_SNAPSHOT))
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(HF_SNAPSHOT), dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            str(HF_SNAPSHOT), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
    model.eval()
    lora = LoRABackend(
        model,
        suffixes=("q_proj", "v_proj"),
        layer_indices=list(range(17, 28)),
        upper_layer_start=17,
        kv_cache_policy="upper_layers_only",
    )
    lora.load_peft_adapter("verifier", PEFT_DIR)
    yes_id = int(tokenizer.encode("YES", add_special_tokens=False)[0])
    no_id = int(tokenizer.encode("NO", add_special_tokens=False)[0])
    assert yes_id == smoke.VERIFIER_YES_TOKEN_ID and no_id == smoke.VERIFIER_NO_TOKEN_ID
    results: List[Dict[str, Any]] = []
    for p in prompts:
        t0 = time.perf_counter()
        enc = tokenizer(
            p["rendered_prompt"], return_tensors="pt", add_special_tokens=False
        )
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        with torch.inference_mode():
            try:
                out = lora.prefill(
                    model,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=True,
                    logits_to_keep=1,
                )
            except TypeError:
                out = lora.prefill(
                    model,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=True,
                )
            lora.activate("verifier", has_prefill_cache=True)
            past = out.past_key_values
            L = int(input_ids.shape[1])
            if L > 1:
                cropped = crop_past_key_values(past, L - 1)
                try:
                    out = model(
                        input_ids=input_ids[:, -1:],
                        attention_mask=attention_mask,
                        past_key_values=cropped,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                except TypeError:
                    out = model(
                        input_ids=input_ids[:, -1:],
                        attention_mask=attention_mask,
                        past_key_values=cropped,
                        use_cache=True,
                    )
            logits = out.logits[:, -1, :].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            logit_yes = float(logits[0, yes_id].item())
            logit_no = float(logits[0, no_id].item())
            logp_yes = float(log_probs[0, yes_id].item())
            logp_no = float(log_probs[0, no_id].item())
            lora.deactivate()
        log_odds = logp_yes - logp_no
        results.append({
            "tokens_in_prompt": int(input_ids.shape[1]),
            "logit_yes": logit_yes,
            "logit_no": logit_no,
            "logprob_yes": logp_yes,
            "logprob_no": logp_no,
            "log_odds": log_odds,
            "label": "YES" if log_odds >= 0.0 else "NO",
            "wall_sec": time.perf_counter() - t0,
        })
    meta = {
        "model": "Qwen/Qwen2.5-1.5B-Instruct bf16 CPU",
        "adapter": str(PEFT_DIR),
        "layer_indices": lora.layer_indices(),
        "prefill_disabled_verified": bool(lora.prefill_disabled_verified),
        "merged": any(bool(w.merged) for w in lora.wrappers),
    }
    return results, meta


def main() -> int:
    out_path = Path(
        sys.argv[1] if len(sys.argv) > 1 else "/tmp/opencode/spot_check_verifier_logodds.json"
    )
    prompts = build_prompts()
    print("[verifier-spot] running C++ onb-server outputs...", flush=True)
    cpp = cpp_outputs(prompts)
    print("[verifier-spot] running PyTorch bf16 PEFT outputs...", flush=True)
    torch_res, torch_meta = torch_outputs(prompts)
    rows = []
    for p, c, t in zip(prompts, cpp, torch_res):
        if c["log_odds"] is None or t["log_odds"] is None:
            abs_diff = None
        else:
            abs_diff = abs(float(c["log_odds"]) - float(t["log_odds"]))
            assert math.isfinite(abs_diff)
        rows.append({
            "puzzle_id": p["puzzle_id"],
            "cid": p["cid"],
            "size": p["size"],
            "variant": p["variant"],
            "constraints": p["constraints"],
            "cpp": c,
            "torch": t,
            "abs_diff_log_odds": abs_diff,
        })
    out = {
        "note": (
            "C++ Qwen2.5-1.5B-Instruct Q4_K_M GGUF + verifier adapter.gguf "
            "(two_pass_off, LoRA-OFF prefill + LoRA-ON final token) vs PyTorch "
            "bf16 Qwen2.5-1.5B-Instruct + swarm_verifier_lora LoRA[17..27] on "
            "the same frozen-host path; log_odds = logp_yes - logp_no."
        ),
        "torch_meta": torch_meta,
        "rows": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"torch_meta": torch_meta, "rows": [
        {
            "puzzle_id": r["puzzle_id"],
            "cid": r["cid"],
            "size": r["size"],
            "variant": r["variant"],
            "cpp_log_odds": r["cpp"]["log_odds"],
            "torch_log_odds": r["torch"]["log_odds"],
            "abs_diff_log_odds": r["abs_diff_log_odds"],
            "cpp_label": None if r["cpp"]["score"] is None else r["cpp"]["score"]["label"],
            "torch_label": r["torch"]["label"],
            "cpp_logprob_yes": r["cpp"]["logprob_yes"],
            "torch_logprob_yes": r["torch"]["logprob_yes"],
            "cpp_logprob_no": r["cpp"]["logprob_no"],
            "torch_logprob_no": r["torch"]["logprob_no"],
        }
        for r in rows
    ]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
