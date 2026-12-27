#!/usr/bin/env python
"""EXP-009 Text-to-SQL RoleSpec benchmark recipe for free Kaggle T4×2.

Stages:
  prepare  Build the schema-disjoint dataset splits (downloads HF dataset).
  smoke    Minimal 1-step-per-role GPU smoke + 1-item inference check.
  train    Train/verify all three unmerged LoRA[>16] cartridges.
  eval     Evaluate Arm 0 Bare Base, Arm 1 Single Proposer, Arm 2 Matched
           best-of-N, and Arm 3 RoleSpec Auto-Switch Swarm on test_eval.
  all      prepare + train + eval (use --stage smoke first on a fresh GPU box).

No Modal spend.  No weights/datasets are committed; all outputs go under
``--data-dir`` / ``--adapters-dir`` / ``--out-dir`` (defaults git-ignored).
The script is intentionally lazy-importing GPU libraries so it can be
syntax-checked and its data stage can run on CPU.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb_swarm.pipeline import (  # noqa: E402
    RoleSpec,
    SwarmPipeline,
    train_lora_cartridge,
)
from onb_swarm.sql_oracle import SqlOracle, STATUS_EXEC_OK  # noqa: E402
from experiments.text2sql_swarm.dataset import (  # noqa: E402
    DEFAULT_SEED,
    DEFAULT_TARGETS,
    audit_and_filter_rows,
    build_proposer_prompt,
    build_role_splits,
    load_raw_rows,
    split_overlap_report,
    summarize_splits,
    write_splits,
)

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ROLE_NAMES = ("proposer", "verifier", "repairer")
SQL_BLOCK_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def ensure_data(data_dir: Path, *, seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    needed = [
        "train_proposer.jsonl",
        "train_verifier.jsonl",
        "train_repairer.jsonl",
        "dev_gate.jsonl",
        "dev_verifier.jsonl",
        "test_eval.jsonl",
        "split_manifest.json",
    ]
    if all((data_dir / name).is_file() for name in needed):
        return json.loads((data_dir / "split_manifest.json").read_text(encoding="utf-8"))
    raw = load_raw_rows(source="both")
    clean, stats = audit_and_filter_rows(raw, progress_every=25_000, progress_prefix="[prepare] ")
    splits = build_role_splits(clean, seed=seed, targets=DEFAULT_TARGETS)
    overlap = split_overlap_report(splits)
    if not overlap["zero_overlap"]:
        raise RuntimeError(f"leakage detected in splits: {overlap}")
    write_splits(splits, data_dir)
    summary = summarize_splits(splits)
    manifest = {
        "dataset": "gretelai/synthetic_text_to_sql",
        "audit": stats,
        "summary": summary,
        "metadata": splits.get("metadata") or {},
        "disjointness": overlap,
    }
    _write_json(data_dir / "split_manifest.json", manifest)
    return manifest


def _role_specs(adapters_dir: Path, data_dir: Path, *, train_cfg: Mapping[str, Any]) -> List[RoleSpec]:
    def make_builder(role_name: str):
        dataset_path = data_dir / f"train_{role_name}.jsonl"

        def builder(role, *, output_dir, mix_labels=None, **kwargs):
            examples = _read_jsonl(dataset_path)
            if kwargs.get("smoke"):
                examples = examples[:8]
            return train_lora_cartridge(
                role,
                examples,
                output_dir=output_dir,
                seed=int(train_cfg.get("seed", 42)),
                epochs=int(train_cfg.get("epochs", 1)),
                batch_size=int(train_cfg.get("batch_size", 2)),
                grad_accum=int(train_cfg.get("grad_accum", 4)),
                lr=float(train_cfg.get("lr", 2e-4)),
                max_length=int(train_cfg.get("max_length", 1024)),
                mix_labels=mix_labels,
                max_steps=kwargs.get("max_steps"),
            )

        return builder

    return [
        RoleSpec(
            name="proposer",
            role_kind="proposer",
            base_model=MODEL,
            l_fork=16,
            lora_r=8,
            lora_alpha=16,
            prefill_mode="off",
            temperature=0.0,
            max_tokens=192,
            adapter_dir=str(adapters_dir / "proposer"),
            train_builder=make_builder("proposer"),
        ),
        RoleSpec(
            name="verifier",
            role_kind="verifier",
            base_model=MODEL,
            l_fork=16,
            lora_r=8,
            lora_alpha=16,
            prefill_mode="off",
            temperature=0.0,
            max_tokens=4,
            adapter_dir=str(adapters_dir / "verifier"),
            train_builder=make_builder("verifier"),
        ),
        RoleSpec(
            name="repairer",
            role_kind="repairer",
            base_model=MODEL,
            l_fork=16,
            lora_r=8,
            lora_alpha=16,
            prefill_mode="off",
            temperature=0.0,
            max_tokens=192,
            adapter_dir=str(adapters_dir / "repairer"),
            train_builder=make_builder("repairer"),
        ),
    ]


# ---------------------------------------------------------------------------
# GPU inference backend (lazy torch/transformers/peft imports)
# ---------------------------------------------------------------------------


class HostRoleBackend:
    """One frozen base model + hot-switched PEFT role adapters (fresh KV per call)."""

    def __init__(self, roles: Sequence[RoleSpec], adapters_dir: Optional[Path] = None) -> None:
        import torch  # type: ignore
        from peft import PeftModel  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self.torch = torch
        self.model_name = roles[0].base_model if roles else MODEL
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else (torch.float16 if torch.cuda.is_available() else torch.float32)
        )
        base = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        base.eval()
        self.roles = {r.name: r for r in roles if r.adapter_dir and Path(r.adapter_dir).is_dir()}
        if self.roles:
            first = next(iter(self.roles.values()))
            model = PeftModel.from_pretrained(
                base, first.adapter_dir, adapter_name=first.name
            )
            for name, role in self.roles.items():
                if name == first.name:
                    continue
                model.load_adapter(role.adapter_dir, adapter_name=name)
            self.model = model
        else:
            self.model = base
        self.device = next(self.model.parameters()).device

    def _render(self, prompt: str) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def generate_text(
        self,
        prompt: str,
        *,
        adapter: Optional[str],
        max_new_tokens: int,
        temperature: float = 0.0,
        seed: int = 0,
    ) -> Dict[str, Any]:
        torch = self.torch
        rendered = self._render(prompt)
        enc = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        prompt_tokens = int(input_ids.shape[1])
        eos_ids = set()
        for tok in (
            getattr(self.tokenizer, "eos_token_id", None),
            self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            if getattr(self.tokenizer, "chat_template", None)
            else None,
        ):
            if isinstance(tok, int) and tok >= 0:
                eos_ids.add(int(tok))
        if adapter is not None and adapter in self.roles:
            role = self.roles[adapter]
            set_adapter = getattr(self.model, "set_adapter", None)
            if callable(set_adapter):
                self.model.set_adapter(adapter)
            disable = getattr(self.model, "disable_adapter", None)
            if role.prefill_mode == "off" and callable(disable):
                with torch.inference_mode():
                    with disable():
                        out = self.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                    past = out.past_key_values
                    logits = out.logits[:, -1, :]
                    current_ids = input_ids[:, -1:]
                    cur_mask = attention_mask
                    generated: List[int] = []
                    for _ in range(int(max_new_tokens)):
                        if temperature > 0.0:
                            probs = torch.softmax(
                                logits.float() / float(temperature), dim=-1
                            )
                            nxt = int(torch.multinomial(probs, 1).item())
                        else:
                            nxt = int(logits.argmax(dim=-1).item())
                        if nxt in eos_ids:
                            break
                        generated.append(nxt)
                        current_ids = torch.tensor(
                            [[nxt]], dtype=torch.long, device=self.device
                        )
                        cur_mask = torch.cat(
                            [
                                cur_mask,
                                torch.ones(
                                    (1, 1), dtype=cur_mask.dtype, device=self.device
                                ),
                            ],
                            dim=1,
                        )
                        out = self.model(
                            input_ids=current_ids,
                            attention_mask=cur_mask,
                            past_key_values=past,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                        past = out.past_key_values
                        logits = out.logits[:, -1, :]
            else:
                generated = self._decode_loop(
                    input_ids,
                    attention_mask,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
        else:
            generated = self._decode_loop(
                input_ids,
                attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return {
            "text": text,
            "generated_tokens": len(generated),
            "prompt_tokens": prompt_tokens,
        }

    def _decode_loop(
        self,
        input_ids: Any,
        attention_mask: Any,
        *,
        max_new_tokens: int,
        temperature: float,
    ) -> List[int]:
        torch = self.torch
        eos_ids = set()
        tok = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(tok, int):
            eos_ids.add(int(tok))
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(int(im_end))
        generated: List[int] = []
        with torch.inference_mode():
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
                logits_to_keep=1,
            )
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            cur_mask = attention_mask
            for _ in range(int(max_new_tokens)):
                if temperature > 0.0:
                    probs = torch.softmax(logits.float() / float(temperature), dim=-1)
                    nxt = int(torch.multinomial(probs, 1).item())
                else:
                    nxt = int(logits.argmax(dim=-1).item())
                if nxt in eos_ids:
                    break
                generated.append(nxt)
                next_ids = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
                cur_mask = torch.cat(
                    [
                        cur_mask,
                        torch.ones((1, 1), dtype=cur_mask.dtype, device=self.device),
                    ],
                    dim=1,
                )
                out = self.model(
                    input_ids=next_ids,
                    attention_mask=cur_mask,
                    past_key_values=past,
                    use_cache=True,
                    logits_to_keep=1,
                )
                past = out.past_key_values
                logits = out.logits[:, -1, :]
        return generated


def _extract_sql(text: str) -> str:
    raw = str(text or "").strip()
    match = SQL_BLOCK_RE.search(raw)
    if match:
        raw = match.group(1).strip()
    # Take the first statement only; leave oracle firewall to validate it.
    lines = [line for line in raw.splitlines() if not line.strip().startswith("--")]
    return " ".join(" ".join(lines).split()).strip()


def _backend_callable(host: HostRoleBackend, role_name: str, role_kind: str):
    def call(request: Mapping[str, Any]) -> Dict[str, Any]:
        if role_kind == "verifier":
            from experiments.text2sql_swarm.dataset import build_verifier_prompt

            prompt = build_verifier_prompt(
                {
                    "sql_context": request.get("sql_context", ""),
                    "sql_prompt": request.get("question", ""),
                },
                str(request.get("candidate_sql", "")),
            )
            out = host.generate_text(
                prompt,
                adapter=role_name,
                max_new_tokens=3,
                temperature=0.0,
            )
            return {
                "text": out["text"],
                "tokens": out["generated_tokens"],
            }
        if role_kind == "repairer":
            from experiments.text2sql_swarm.dataset import build_repairer_prompt

            prompt = build_repairer_prompt(
                {
                    "sql_context": request.get("sql_context", ""),
                    "sql_prompt": request.get("question", ""),
                },
                str(request.get("broken_sql", request.get("candidate_sql", ""))),
                str(request.get("feedback") or request.get("blame_ids") or ""),
            )
            out = host.generate_text(
                prompt,
                adapter=role_name,
                max_new_tokens=192,
                temperature=0.0,
            )
        else:
            from experiments.text2sql_swarm.dataset import build_proposer_prompt

            prompt = build_proposer_prompt(
                {
                    "sql_context": request.get("sql_context", ""),
                    "sql_prompt": request.get("question", ""),
                }
            )
            out = host.generate_text(
                prompt,
                adapter=role_name,
                max_new_tokens=192,
                temperature=0.0,
            )
        return {"sql": _extract_sql(out["text"]), "tokens": out["generated_tokens"]}

    return call


def stage_eval(args: argparse.Namespace) -> Dict[str, Any]:
    data_dir = Path(args.data_dir)
    adapters_dir = Path(args.adapters_dir)
    test_rows = _read_jsonl(data_dir / "test_eval.jsonl")
    if args.limit:
        test_rows = test_rows[: int(args.limit)]
    oracle = SqlOracle()
    roles = _role_specs(adapters_dir, data_dir, train_cfg={"seed": args.seed})
    host = HostRoleBackend(roles)
    backs = {r.name: _backend_callable(host, r.name, r.role_kind) for r in roles}
    pipeline = SwarmPipeline(roles, oracle=oracle, max_rounds=2, verifier_tau=0.5)

    def evaluate_arm(arm_name: str, predict_fn):
        results = []
        for idx, row in enumerate(test_rows):
            item = {
                "task_id": f"test-{idx}",
                "question": row["question"],
                "sql_context": row["sql_context"],
            }
            started = time.monotonic()
            pred_sql, tokens = predict_fn(item, row, idx)
            ex = oracle.offline_evaluate(
                pred_sql, row["gold_sql"], row["sql_context"]
            )
            results.append(
                {
                    "id": row.get("id"),
                    "pred_sql": pred_sql,
                    "gold_sql": row["gold_sql"],
                    "ex": bool(ex["ex"]),
                    "tokens": int(tokens),
                    "wall_s": round(time.monotonic() - started, 4),
                }
            )
        n = len(results)
        correct = sum(1 for r in results if r["ex"])
        return {
            "arm": arm_name,
            "n": n,
            "correct": correct,
            "ex_percent": round(100.0 * correct / n, 3) if n else 0.0,
            "tokens_total": sum(r["tokens"] for r in results),
            "wall_s": round(sum(r["wall_s"] for r in results), 3),
            "rows": results,
        }

    def arm0(item, row, idx):
        out = host.generate_text(
            build_proposer_prompt(row),
            adapter=None,
            max_new_tokens=192,
            temperature=0.0,
        )
        return _extract_sql(out["text"]), out["generated_tokens"]

    def arm1(item, row, idx):
        out = backs["proposer"](
            {
                "role": "proposer",
                "role_kind": "proposer",
                "sql_context": item["sql_context"],
                "question": item["question"],
            }
        )
        return out["sql"], out["tokens"]

    def arm2(item, row, idx):
        prompt = build_proposer_prompt(row)
        best_sql = ""
        best_rank = -1.0
        total_tokens = 0
        for sample in range(int(args.best_n)):
            out = host.generate_text(
                prompt,
                adapter="proposer",
                max_new_tokens=192,
                temperature=0.4,
            )
            total_tokens += int(out["generated_tokens"])
            cand = _extract_sql(out["text"])
            verdict = oracle.check({"sql": cand, "sql_context": item["sql_context"]})
            if verdict.rank > best_rank:
                best_rank = verdict.rank
                best_sql = cand
        return best_sql, total_tokens

    def arm3(item, row, idx):
        result = pipeline.run(item, backends=backs)
        return result["sql"], int(result["tokens"]["total"])

    arms = {
        "arm0_bare_base": evaluate_arm("arm0_bare_base", arm0),
        "arm1_single_proposer": evaluate_arm("arm1_single_proposer", arm1),
        "arm2_matched_best_of_n": evaluate_arm("arm2_matched_best_of_n", arm2),
        "arm3_rolespec_autoswitch": evaluate_arm("arm3_rolespec_autoswitch", arm3),
    }
    report = {
        "schema": "onb.exp009_eval.v1",
        "model": MODEL,
        "n_test": len(test_rows),
        "arms": arms,
    }
    out_path = Path(args.out_dir) / "exp009_eval.json"
    _write_json(out_path, report)
    for name, arm in arms.items():
        print(f"{name}: EX={arm['ex_percent']}% ({arm['correct']}/{arm['n']}) tokens={arm['tokens_total']}")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["prepare", "smoke", "train", "eval", "all"],
        default="prepare",
    )
    parser.add_argument(
        "--data-dir",
        default=str(REPO_ROOT / "experiments/text2sql_swarm/data"),
    )
    parser.add_argument(
        "--adapters-dir",
        default=str(REPO_ROOT / "experiments/text2sql_swarm/adapters"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "experiments/text2sql_swarm/out"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--best-n", type=int, default=4)
    parser.add_argument(
        "--train-config",
        default="{}",
        help="JSON dict overrides (epochs, batch_size, grad_accum, lr, max_length).",
    )
    args = parser.parse_args(argv)
    train_cfg = json.loads(args.train_config)
    data_dir = Path(args.data_dir)
    adapters_dir = Path(args.adapters_dir)
    out_dir = Path(args.out_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in ("prepare", "all"):
        manifest = ensure_data(data_dir, seed=args.seed)
        _write_json(out_dir / "prepare_manifest.json", manifest)
        print(json.dumps(manifest.get("summary", {}), indent=2, sort_keys=True))
    if args.stage in ("smoke", "train", "all"):
        ensure_data(data_dir, seed=args.seed)
        roles = _role_specs(adapters_dir, data_dir, train_cfg=train_cfg)
        pipeline = SwarmPipeline(roles, oracle=SqlOracle(), max_rounds=2)
        kwargs = {"smoke": True, "max_steps": 1} if args.stage == "smoke" else {}
        statuses = pipeline.prepare_cartridges(train_kwargs=kwargs)
        summary = [s.to_dict() for s in statuses]
        _write_json(out_dir / f"{args.stage}_cartridges.json", summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        if args.stage == "smoke":
            # One smoke eval item if the adapter dirs are present.
            test_row = _read_jsonl(data_dir / "test_eval.jsonl")[0]
            roles2 = _role_specs(adapters_dir, data_dir, train_cfg=train_cfg)
            host = HostRoleBackend(roles2)
            backs = {r.name: _backend_callable(host, r.name, r.role_kind) for r in roles2}
            smoke_pipeline = SwarmPipeline(roles2, oracle=SqlOracle(), max_rounds=1)
            result = smoke_pipeline.run(
                {
                    "task_id": "smoke-1",
                    "question": test_row["question"],
                    "sql_context": test_row["sql_context"],
                },
                backends=backs,
            )
            _write_json(out_dir / "smoke_result.json", result)
            print("smoke pred sql:", result.get("sql"))
            return 0
    if args.stage in ("eval", "all"):
        stage_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
