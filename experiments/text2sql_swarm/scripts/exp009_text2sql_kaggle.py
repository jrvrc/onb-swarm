#!/usr/bin/env python
"""EXP-009 Text-to-SQL RoleSpec benchmark recipe for free Kaggle T4×2.

Stages:
  prepare  Build the schema-disjoint dataset splits (downloads HF dataset).
  smoke    GPU T4×2 compatibility + alignment + tiny 5-row pipeline smoke.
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
import gc
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb.trace import TraceRecorder  # noqa: E402
from onb_swarm.orchestrator import validate_trace_v2  # noqa: E402
from onb_swarm.pipeline import (  # noqa: E402
    RoleSpec,
    SwarmPipeline,
    _collate_batch,
    _encode_examples,
    cleanup_gpu_memory,
    frozen_prefill_continuation_logits,
    select_compute_dtype,
    train_lora_cartridge,
    verify_cartridge,
)
from onb_swarm.sql_oracle import SqlOracle  # noqa: E402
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


def _role_specs(
    adapters_dir: Path,
    data_dir: Path,
    *,
    train_cfg: Mapping[str, Any],
    train_hook: Optional[Callable[[str, Dict[str, Any], Dict[str, Any]], None]] = None,
) -> List[RoleSpec]:
    def make_builder(role_name: str):
        dataset_path = data_dir / f"train_{role_name}.jsonl"

        def builder(role, *, output_dir, mix_labels=None, **kwargs):
            examples = _read_jsonl(dataset_path)
            if kwargs.get("smoke"):
                examples = examples[: int(train_cfg.get("smoke_examples", 8))]
            started = time.monotonic()
            summary = train_lora_cartridge(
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
            elapsed = time.monotonic() - started
            if train_hook is not None:
                train_hook(
                    role_name,
                    dict(summary or {}),
                    {
                        "output_dir": str(output_dir),
                        "builder_wall_s": elapsed,
                        "smoke": bool(kwargs.get("smoke")),
                        "max_steps": kwargs.get("max_steps"),
                    },
                )
            return summary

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
    """One frozen base model + hot-switched PEFT role adapters (fresh KV per call).

    All role LoRAs are attached only to layers ``17..27`` (``> L_fork=16``).
    With ``prefill_mode='off'`` a call mirrors the training recipe exactly:
    prompt prefix ``prompt[:-1]`` runs with adapters disabled (no grad), then a
    LoRA-active final-token refresh plus LoRA-active incremental decode produce
    the answer.
    """

    def __init__(
        self,
        roles: Sequence[RoleSpec],
        adapters_dir: Optional[Path] = None,
        *,
        model: Any = None,
        tokenizer: Any = None,
        dtype: Any = None,
        idle_probe_prompt: str = "SELECT 1;",
        base_probe: Optional[Mapping[str, Any]] = None,
    ) -> None:
        import torch  # type: ignore

        self.torch = torch
        self.model_name = roles[0].base_model if roles else MODEL
        self.roles = {
            r.name: r
            for r in roles
            if model is not None
            or (r.adapter_dir and Path(r.adapter_dir).is_dir())
        }
        self._idle_probe: Optional[Dict[str, Any]] = (
            dict(base_probe) if base_probe is not None else None
        )
        if model is None:
            from peft import PeftModel  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

            self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(self.model_name)
            if (
                getattr(self.tokenizer, "pad_token_id", None) is None
                and getattr(self.tokenizer, "eos_token_id", None) is not None
            ):
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            dtype = dtype or select_compute_dtype(torch)
            base = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            if not torch.cuda.is_available():
                base = base.to("cpu")
            base.eval()
            # Snapshot raw pre-LoRA base logits before PEFT wraps the modules.
            if self._idle_probe is None:
                base_device = next(base.parameters()).device
                rendered = self._render(idle_probe_prompt)
                enc = self.tokenizer(
                    rendered, add_special_tokens=False, return_tensors="pt"
                )
                probe_ids = enc["input_ids"].to(base_device)
                probe_mask = enc["attention_mask"].to(base_device)
                with torch.inference_mode():
                    probe_logits = (
                        base(
                            input_ids=probe_ids,
                            attention_mask=probe_mask,
                            use_cache=False,
                        )
                        .logits[:, -1, :]
                        .float()
                        .cpu()
                    )
                self._idle_probe = {
                    "prompt": idle_probe_prompt,
                    "input_ids": probe_ids.cpu(),
                    "attention_mask": probe_mask.cpu(),
                    "logits": probe_logits,
                }
            if self.roles:
                first = next(iter(self.roles.values()))
                peft_model = PeftModel.from_pretrained(
                    base, first.adapter_dir, adapter_name=first.name
                )
                for name, role in self.roles.items():
                    if name == first.name:
                        continue
                    peft_model.load_adapter(role.adapter_dir, adapter_name=name)
                self.model = peft_model
                self.base_model = (
                    peft_model.get_base_model()
                    if hasattr(peft_model, "get_base_model")
                    else base
                )
            else:
                self.model = base
                self.base_model = base
        else:
            self.tokenizer = tokenizer
            self.model = model
            self.base_model = (
                model.get_base_model() if hasattr(model, "get_base_model") else model
            )
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.dtype_name = str(next(self.model.parameters()).dtype).replace("torch.", "")
        self.calls: List[Dict[str, Any]] = []

    # -- helpers ---------------------------------------------------------
    def _render(self, prompt: str) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def _tokenize_prompt(self, prompt: str):
        rendered = self._render(prompt)
        enc = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        return enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)

    @staticmethod
    def _past(output: Any) -> Any:
        past = getattr(output, "past_key_values", None)
        if past is None:
            past = getattr(output, "cache", None)
        return past

    def _eos_ids(self) -> set:
        eos_ids = set()
        tok = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(tok, int) and tok >= 0:
            eos_ids.add(int(tok))
        if getattr(self.tokenizer, "chat_template", None):
            im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end, int) and im_end >= 0:
                eos_ids.add(int(im_end))
        return eos_ids

    def _decode_from_logits(
        self,
        logits: Any,
        past: Any,
        cur_mask: Any,
        *,
        max_new_tokens: int,
        temperature: float,
        eos_ids: set,
        started: float,
    ):
        torch = self.torch
        generated: List[int] = []
        for _ in range(int(max_new_tokens)):
            if temperature > 0.0:
                probs = torch.softmax(logits.float() / float(temperature), dim=-1)
                nxt = int(torch.multinomial(probs, 1).item())
            else:
                nxt = int(logits.argmax(dim=-1).item())
            if nxt in eos_ids:
                break
            generated.append(nxt)
            if len(generated) >= int(max_new_tokens):
                break
            next_ids = torch.tensor(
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
                input_ids=next_ids,
                attention_mask=cur_mask,
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
            )
            past = self._past(out)
            logits = out.logits[:, -1, :]
        return generated, time.perf_counter() - started

    def _prefill_full_and_decode(
        self,
        input_ids: Any,
        attention_mask: Any,
        *,
        max_new_tokens: int,
        temperature: float,
        eos_ids: set,
    ):
        torch = self.torch
        with torch.inference_mode():
            prefill_started = time.perf_counter()
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
                logits_to_keep=1,
            )
            past = self._past(out)
            logits = out.logits[:, -1, :]
            prefill_s = time.perf_counter() - prefill_started
            decode_started = time.perf_counter()
            generated, decode_s = self._decode_from_logits(
                logits,
                past,
                attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                eos_ids=eos_ids,
                started=decode_started,
            )
        return generated, prefill_s, decode_s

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
        input_ids, attention_mask = self._tokenize_prompt(prompt)
        prompt_tokens = int(input_ids.shape[1])
        eos_ids = self._eos_ids()
        started = time.perf_counter()
        prefill_s = 0.0
        decode_s = 0.0
        use_adapter = adapter is not None and adapter in self.roles
        if use_adapter:
            role = self.roles[str(adapter)]
            set_adapter = getattr(self.model, "set_adapter", None)
            if callable(set_adapter):
                self.model.set_adapter(str(adapter))
            disable = getattr(self.model, "disable_adapter", None)
            if role.prefill_mode == "off" and callable(disable):
                with torch.inference_mode():
                    prefill_started = time.perf_counter()
                    past = None
                    if input_ids.shape[1] > 1:
                        with disable():
                            pf = self.model(
                                input_ids=input_ids[:, :-1],
                                attention_mask=attention_mask[:, :-1],
                                use_cache=True,
                                logits_to_keep=1,
                            )
                        past = self._past(pf)
                    prefill_s = time.perf_counter() - prefill_started
                    decode_started = time.perf_counter()
                    refresh_kwargs: Dict[str, Any] = {
                        "input_ids": input_ids[:, -1:],
                        "attention_mask": attention_mask,
                        "use_cache": True,
                        "logits_to_keep": 1,
                    }
                    if past is not None:
                        refresh_kwargs["past_key_values"] = past
                    out = self.model(**refresh_kwargs)
                    past = self._past(out)
                    logits = out.logits[:, -1, :]
                    generated, decode_s = self._decode_from_logits(
                        logits,
                        past,
                        attention_mask,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        eos_ids=eos_ids,
                        started=decode_started,
                    )
            else:
                generated, prefill_s, decode_s = self._prefill_full_and_decode(
                    input_ids,
                    attention_mask,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    eos_ids=eos_ids,
                )
        else:
            disable = getattr(self.model, "disable_adapter", None)
            if callable(disable):
                with disable():
                    generated, prefill_s, decode_s = self._prefill_full_and_decode(
                        input_ids,
                        attention_mask,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        eos_ids=eos_ids,
                    )
            else:
                generated, prefill_s, decode_s = self._prefill_full_and_decode(
                    input_ids,
                    attention_mask,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    eos_ids=eos_ids,
                )
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        wall_s = time.perf_counter() - started
        record = {
            "text": text,
            "generated_tokens": len(generated),
            "prompt_tokens": prompt_tokens,
            "wall_s": round(float(wall_s), 6),
            "prefill_s": round(float(prefill_s), 6),
            "decode_s": round(float(decode_s), 6),
            "adapter": adapter,
            "dtype": self.dtype_name,
        }
        self.calls.append(dict(record))
        return record

    def generate_batch_text(
        self,
        prompts: Sequence[str],
        *,
        adapter: Optional[str],
        max_new_tokens: int,
        temperature: float = 0.0,
        seed: int = 0,
    ) -> List[Dict[str, Any]]:
        """Batched greedy/sampled generation with exact ``prefill_mode='off'``.

        Left-pads prompts with explicit position ids and masks so each sequence
        is independent; greedy parity against ``generate_text`` is checked by
        the v2 harvest/gate runners before trusting batch output.
        """
        torch = self.torch
        prompt_list = [str(p) for p in prompts]
        batch_size = len(prompt_list)
        if batch_size == 0:
            return []
        started = time.perf_counter()
        # Tokenize each rendered prompt independently (same rendering as
        # ``generate_text``), then left-pad for batched prefill.
        rendered = [self._render(p) for p in prompt_list]
        ids_list = [
            [int(x) for x in self.tokenizer(t, add_special_tokens=False)["input_ids"]]
            for t in rendered
        ]
        lengths = [len(x) for x in ids_list]
        max_len = max(1, max(lengths))
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", 0)
        pad_id = int(pad_id or 0)
        input_ids = torch.full(
            (batch_size, max_len), pad_id, dtype=torch.long, device=self.device
        )
        attention_mask = torch.zeros(
            (batch_size, max_len), dtype=torch.long, device=self.device
        )
        for i, ids in enumerate(ids_list):
            n = len(ids)
            if n:
                input_ids[i, max_len - n :] = torch.tensor(
                    ids, dtype=torch.long, device=self.device
                )
                attention_mask[i, max_len - n :] = 1
        position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        eos_ids = self._eos_ids()
        use_adapter = adapter is not None and adapter in self.roles
        prefill_s = 0.0
        decode_s = 0.0
        if use_adapter:
            role = self.roles[str(adapter)]
            set_adapter = getattr(self.model, "set_adapter", None)
            if callable(set_adapter):
                self.model.set_adapter(str(adapter))
            disable = getattr(self.model, "disable_adapter", None)
            if role.prefill_mode == "off" and callable(disable):
                with torch.inference_mode():
                    prefill_started = time.perf_counter()
                    past = None
                    if max_len > 1:
                        with disable():
                            pf = self.model(
                                input_ids=input_ids[:, :-1],
                                attention_mask=attention_mask[:, :-1],
                                position_ids=position_ids[:, :-1],
                                use_cache=True,
                                logits_to_keep=1,
                            )
                        past = self._past(pf)
                    prefill_s = time.perf_counter() - prefill_started
                    decode_started = time.perf_counter()
                    refresh_kwargs: Dict[str, Any] = {
                        "input_ids": input_ids[:, -1:],
                        "attention_mask": attention_mask,
                        "position_ids": position_ids[:, -1:],
                        "use_cache": True,
                        "logits_to_keep": 1,
                    }
                    if past is not None:
                        refresh_kwargs["past_key_values"] = past
                    out = self.model(**refresh_kwargs)
                    past = self._past(out)
                    logits = out.logits[:, -1, :]
                    generated_lists, decode_s = self._decode_batch_from_logits(
                        logits,
                        past,
                        attention_mask,
                        position_ids,
                        lengths=lengths,
                        max_new_tokens=int(max_new_tokens),
                        temperature=float(temperature),
                        eos_ids=eos_ids,
                        started=decode_started,
                    )
            else:
                with torch.inference_mode():
                    prefill_started = time.perf_counter()
                    out = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    past = self._past(out)
                    prefill_s = time.perf_counter() - prefill_started
                    decode_started = time.perf_counter()
                    generated_lists, decode_s = self._decode_batch_from_logits(
                        out.logits[:, -1, :],
                        past,
                        attention_mask,
                        position_ids,
                        lengths=lengths,
                        max_new_tokens=int(max_new_tokens),
                        temperature=float(temperature),
                        eos_ids=eos_ids,
                        started=decode_started,
                    )
        else:
            disable = getattr(self.model, "disable_adapter", None)
            with torch.inference_mode():
                prefill_started = time.perf_counter()
                if callable(disable):
                    with disable():
                        out = self.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                else:
                    out = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                past = self._past(out)
                prefill_s = time.perf_counter() - prefill_started
                decode_started = time.perf_counter()
                generated_lists, decode_s = self._decode_batch_from_logits(
                    out.logits[:, -1, :],
                    past,
                    attention_mask,
                    position_ids,
                    lengths=lengths,
                    max_new_tokens=int(max_new_tokens),
                    temperature=float(temperature),
                    eos_ids=eos_ids,
                    started=decode_started,
                )
        wall_s = time.perf_counter() - started
        outputs: List[Dict[str, Any]] = []
        for i, generated in enumerate(generated_lists):
            text = self.tokenizer.decode(
                generated, skip_special_tokens=True
            ).strip()
            record = {
                "text": text,
                "generated_tokens": len(generated),
                "prompt_tokens": int(lengths[i]),
                "wall_s": round(float(wall_s), 6),
                "prefill_s": round(float(prefill_s), 6),
                "decode_s": round(float(decode_s), 6),
                "adapter": adapter,
                "dtype": self.dtype_name,
                "batched": True,
                "batch_size": int(batch_size),
            }
            self.calls.append(dict(record))
            outputs.append(record)
        return outputs

    def _decode_batch_from_logits(
        self,
        logits: Any,
        past: Any,
        attention_mask: Any,
        position_ids: Any,
        *,
        lengths: Sequence[int],
        max_new_tokens: int,
        temperature: float,
        eos_ids: set,
        started: float,
    ):
        torch = self.torch
        batch_size = int(logits.shape[0])
        generated_lists: List[List[int]] = [[] for _ in range(batch_size)]
        finished = [False] * batch_size
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", 0)
        pad_id = int(pad_id or 0)
        cur_mask = attention_mask
        # Position of the first generated token equals the prompt length.
        next_position = attention_mask.long().sum(dim=1, keepdim=True)
        max_new_tokens = int(max_new_tokens)
        for _step in range(max_new_tokens):
            if all(finished):
                break
            if temperature > 0.0:
                probs = torch.softmax(logits.float() / float(temperature), dim=-1)
                next_ids = torch.multinomial(probs, 1).squeeze(-1)
            else:
                next_ids = logits.argmax(dim=-1)
            next_list = [int(x) for x in next_ids.detach().cpu().tolist()]
            feed_ids = torch.full(
                (batch_size, 1), pad_id, dtype=torch.long, device=self.device
            )
            any_active = False
            for i in range(batch_size):
                if finished[i]:
                    continue
                tok = next_list[i]
                if tok in eos_ids:
                    finished[i] = True
                    continue
                generated_lists[i].append(tok)
                if len(generated_lists[i]) >= max_new_tokens:
                    finished[i] = True
                    continue
                feed_ids[i, 0] = tok
                any_active = True
            if not any_active:
                break
            cur_mask = torch.cat(
                [
                    cur_mask,
                    torch.ones(
                        (batch_size, 1),
                        dtype=cur_mask.dtype,
                        device=self.device,
                    ),
                ],
                dim=1,
            )
            out = self.model(
                input_ids=feed_ids,
                attention_mask=cur_mask,
                position_ids=next_position,
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
            )
            past = self._past(out)
            logits = out.logits[:, -1, :]
            next_position = next_position + 1
        return generated_lists, time.perf_counter() - started

    def first_token_logits(
        self,
        prompt: str,
        *,
        adapter: Optional[str],
    ) -> Any:
        """Return float CPU logits for the first continuation token."""
        torch = self.torch
        input_ids, attention_mask = self._tokenize_prompt(prompt)
        use_adapter = adapter is not None and adapter in self.roles
        disable = getattr(self.model, "disable_adapter", None)
        set_adapter = getattr(self.model, "set_adapter", None)
        if use_adapter:
            role = self.roles[str(adapter)]
            if callable(set_adapter):
                self.model.set_adapter(str(adapter))
        with torch.inference_mode():
            if use_adapter and role.prefill_mode == "off" and callable(disable) and input_ids.shape[1] > 1:
                with disable():
                    pf = self.model(
                        input_ids=input_ids[:, :-1],
                        attention_mask=attention_mask[:, :-1],
                        use_cache=True,
                        logits_to_keep=1,
                    )
                past = self._past(pf)
                out = self.model(
                    input_ids=input_ids[:, -1:],
                    attention_mask=attention_mask,
                    past_key_values=past,
                    use_cache=True,
                    logits_to_keep=1,
                )
            elif callable(disable) and not use_adapter:
                with disable():
                    out = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
            else:
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
            return out.logits[:, -1, :].float().cpu()

    def verifier_logit_gap(
        self,
        prompt: str,
        *,
        adapter: str = "verifier",
        yes_id: int,
        no_id: int,
    ) -> Dict[str, Any]:
        logits = self.first_token_logits(prompt, adapter=adapter)
        yes_logit = float(logits[0, int(yes_id)].item())
        no_logit = float(logits[0, int(no_id)].item())
        gap = yes_logit - no_logit
        p_yes = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, gap))))
        top1_id = int(logits[0].argmax().item())
        return {
            "logit_yes": yes_logit,
            "logit_no": no_logit,
            "logit_gap": gap,
            "p_yes": p_yes,
            "top1_id": top1_id,
            "yes_token_id": int(yes_id),
            "no_token_id": int(no_id),
        }

    # -- smoke alignment helpers ----------------------------------------
    def idle_drift_check(self, prompt: Optional[str] = None) -> Dict[str, Any]:
        """Compare raw pre-LoRA base logits vs adapter-disabled PEFT logits."""
        torch = self.torch
        if not self._idle_probe or self._idle_probe.get("logits") is None:
            return {
                "max_abs_diff": None,
                "drift_pct": None,
                "zero": False,
                "error": "no_pre_lora_base_probe_reference",
            }
        input_ids = self._idle_probe["input_ids"].to(self.device)
        attention_mask = self._idle_probe["attention_mask"].to(self.device)
        base_logits = self._idle_probe["logits"].to(device="cpu", dtype=torch.float32)
        with torch.inference_mode():
            disable = getattr(self.model, "disable_adapter", None)
            if callable(disable):
                with disable():
                    disabled_logits = (
                        self.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        )
                        .logits[:, -1, :]
                        .float()
                        .cpu()
                    )
            else:
                disabled_logits = (
                    self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
                    .logits[:, -1, :]
                    .float()
                    .cpu()
                )
            diff = float((base_logits - disabled_logits).abs().max().item())
        return {
            "max_abs_diff": diff,
            "drift_pct": diff * 100.0,
            "zero": bool(diff == 0.0),
            "probe_prompt": str(self._idle_probe.get("prompt", "")),
            "base_logits_shape": list(base_logits.shape),
        }

    def prefill_prefix_parity(
        self, prefix_ids: Any, prefix_mask: Any, *, adapter: Optional[str]
    ) -> Dict[str, Any]:
        """Verify LoRA-OFF prefill is adapter-independent and hides LoRA delta."""
        torch = self.torch
        disable = getattr(self.model, "disable_adapter", None)
        setter = getattr(self.model, "set_adapter", None)
        adapter_names = list(self.roles.keys()) or [None]
        current = adapter if adapter in self.roles else adapter_names[0]
        other = next((name for name in adapter_names if name != current), current)
        with torch.inference_mode():
            if current is not None and callable(setter):
                self.model.set_adapter(str(current))
            if callable(disable):
                with disable():
                    disabled_a = self.model(
                        input_ids=prefix_ids,
                        attention_mask=prefix_mask,
                        use_cache=False,
                    ).logits.float()
            else:
                disabled_a = self.model(
                    input_ids=prefix_ids,
                    attention_mask=prefix_mask,
                    use_cache=False,
                ).logits.float()
            if current is not None and callable(setter):
                self.model.set_adapter(str(current))
                active = self.model(
                    input_ids=prefix_ids,
                    attention_mask=prefix_mask,
                    use_cache=False,
                ).logits.float()
            else:
                active = disabled_a
            if other != current and other is not None and callable(setter):
                self.model.set_adapter(str(other))
                if callable(disable):
                    with disable():
                        disabled_b = self.model(
                            input_ids=prefix_ids,
                            attention_mask=prefix_mask,
                            use_cache=False,
                        ).logits.float()
                else:
                    disabled_b = self.model(
                        input_ids=prefix_ids,
                        attention_mask=prefix_mask,
                        use_cache=False,
                    ).logits.float()
            else:
                disabled_b = disabled_a
            identity_diff = float((disabled_a - disabled_b).abs().max().item())
            on_vs_off_diff = float((active - disabled_a).abs().max().item())
            if current is not None and callable(setter):
                self.model.set_adapter(str(current))
        return {
            "max_abs_diff": identity_diff,
            "zero": bool(identity_diff == 0.0),
            "prefix_tokens": int(prefix_ids.shape[1]),
            "lora_active_would_change_max_abs_diff": on_vs_off_diff,
            "adapters_compared": [current, other],
        }

    def teacher_forced_continuation_logits(
        self,
        input_ids: Any,
        labels: Any,
        *,
        adapter: Optional[str],
        disable_adapter: bool = False,
    ) -> Dict[str, Any]:
        """Eval-path continuation logits for train/eval prefill alignment."""
        import contextlib

        torch = self.torch
        ids = input_ids.to(self.device).long()
        lab = labels.to(self.device).long()
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
            lab = lab.unsqueeze(0)
        valid_positions = torch.nonzero(lab[0] != -100, as_tuple=False).flatten()
        if valid_positions.numel() == 0:
            raise ValueError("no continuation labels")
        first = int(valid_positions[0].item())
        if first < 1:
            raise ValueError("requires at least one prompt token before completion")
        prefix_ids = ids[:, : first - 1]
        cont_ids = ids[:, first - 1 : -1]
        cont_labels = lab[:, first:]
        prefix_len = int(prefix_ids.shape[1])
        cont_len = int(cont_ids.shape[1])
        setter = getattr(self.model, "set_adapter", None)
        disable = getattr(self.model, "disable_adapter", None)
        if not disable_adapter and adapter is not None and adapter in self.roles:
            if callable(setter):
                self.model.set_adapter(str(adapter))

        def _run(*, prefix_disabled: bool, cont_disabled: bool) -> Any:
            with torch.inference_mode():
                past = None
                if prefix_len > 0:
                    prefix_ctx = (
                        disable()
                        if prefix_disabled and callable(disable)
                        else contextlib.nullcontext()
                    )
                    with prefix_ctx:
                        pf = self.model(
                            input_ids=prefix_ids,
                            attention_mask=torch.ones_like(prefix_ids),
                            use_cache=True,
                            logits_to_keep=1,
                        )
                    past = self._past(pf)
                full_mask = torch.ones(
                    (1, prefix_len + cont_len), dtype=torch.long, device=self.device
                )
                positions = torch.arange(
                    prefix_len,
                    prefix_len + cont_len,
                    dtype=torch.long,
                    device=self.device,
                ).unsqueeze(0)
                kwargs: Dict[str, Any] = {
                    "input_ids": cont_ids,
                    "attention_mask": full_mask,
                    "position_ids": positions,
                    "use_cache": False,
                }
                if past is not None:
                    kwargs["past_key_values"] = past
                cont_ctx = (
                    disable()
                    if cont_disabled and callable(disable)
                    else contextlib.nullcontext()
                )
                with cont_ctx:
                    return self.model(**kwargs).logits

        logits = _run(
            prefix_disabled=True,
            cont_disabled=bool(disable_adapter),
        )
        return {
            "logits": logits,
            "labels": cont_labels,
            "loss": float(
                torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    cont_labels.reshape(-1),
                    ignore_index=-100,
                ).item()
            ),
            "prefix_len": prefix_len,
            "cont_len": cont_len,
            "tokens_compared": int((cont_labels != -100).sum().item()),
        }


def _extract_sql(text: str) -> str:
    """Extract SQL from optional markdown fences without mutating SQL logic.

    Used identically for Arm 0 (bare base) and Arm 1/2/3 (role adapters) so the
    comparison is apples-to-apples: markdown fences and full-line ``--``
    comments are removed and whitespace is collapsed; tokens/predicates are
    never rewritten or split.
    """
    raw = str(text or "").strip()
    if not raw:
        return ""
    match = SQL_BLOCK_RE.search(raw)
    if match:
        raw = match.group(1).strip()
    else:
        raw = re.sub(r"^\s*```(?:sql)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```\s*$", "", raw)
    lines = [line for line in raw.splitlines() if not line.strip().startswith("--")]
    return " ".join(" ".join(lines).split()).strip()


def _backend_callable(
    host: HostRoleBackend,
    role_name: str,
    role_kind: str,
    *,
    max_new_tokens: Optional[int] = None,
):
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
                max_new_tokens=int(max_new_tokens or 3),
                temperature=0.0,
            )
            return {
                "text": out["text"],
                "tokens": out["generated_tokens"],
                "wall_s": out["wall_s"],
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
                max_new_tokens=int(max_new_tokens or 192),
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
                max_new_tokens=int(max_new_tokens or 192),
                temperature=0.0,
            )
        return {
            "sql": _extract_sql(out["text"]),
            "tokens": out["generated_tokens"],
            "wall_s": out["wall_s"],
        }

    return call


# ---------------------------------------------------------------------------
# Stage: smoke
# ---------------------------------------------------------------------------


def _split_row_counts(data_dir: Path) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for role in ROLE_NAMES:
        path = data_dir / f"train_{role}.jsonl"
        counts[role] = sum(
            1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        ) if path.is_file() else 0
    return counts


def _char_mean(path: Path, *, limit: Optional[int] = None) -> float:
    rows = _read_jsonl(path)
    if limit:
        rows = rows[: int(limit)]
    if not rows:
        return 0.0
    return sum(
        len(str(r.get("prompt", ""))) + len(str(r.get("completion", "")))
        for r in rows
    ) / len(rows)


def _rollback_contract_probe(roles: Sequence[RoleSpec]) -> Dict[str, Any]:
    """Deterministic zero-GPU probe for Proposer->Verifier->Repairer rollback."""
    ctx = (
        "CREATE TABLE items (id INT, name TEXT, qty INT); "
        "INSERT INTO items (id, name, qty) VALUES (1, 'a', 10), (2, 'b', 20);"
    )
    pipeline = SwarmPipeline(roles, oracle=SqlOracle(), max_rounds=2)
    result = pipeline.run(
        {
            "task_id": "rollback-contract",
            "question": "List names",
            "sql_context": ctx,
        },
        backends={
            "proposer": lambda req: {"sql": "SELECT name FROM items", "tokens": 0},
            "verifier": lambda req: {"label": "NO", "confidence": 0.8, "tokens": 0},
            "repairer": lambda req: {"sql": "SELEC name FROM items", "tokens": 0},
        },
    )
    attempts = result.get("attempts") or []
    spans = result.get("trace_spans") or []
    rollback_reasons = [
        a.get("reason") for a in attempts if a.get("rolled_back")
    ]
    rollback_span = any(
        (s.get("span", s) or {}).get("name") == "rollback"
        and ((s.get("span", s) or {}).get("data", {}) or {}).get("rollback_on_regress")
        is True
        for s in spans
    )
    ok = (
        result.get("sql") == "SELECT name FROM items"
        and result.get("exec_ok") is True
        and "rollback_on_regress" in rollback_reasons
        and rollback_span
        and result.get("role_sequence") == ["proposer", "verifier", "repairer", "verifier"]
    )
    return {
        "passed": bool(ok),
        "sql_preserved": result.get("sql"),
        "exec_ok": bool(result.get("exec_ok")),
        "role_sequence": result.get("role_sequence"),
        "rollback_reasons": rollback_reasons,
        "rollback_span_present": bool(rollback_span),
    }


def run_smoke(
    args: argparse.Namespace,
    *,
    data_dir: Path,
    adapters_dir: Path,
    out_dir: Path,
    train_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    import torch  # type: ignore

    started = time.monotonic()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    smoke_adapters_dir = out_dir / "smoke_adapters"
    if smoke_adapters_dir.exists():
        shutil.rmtree(smoke_adapters_dir, ignore_errors=True)
    smoke_adapters_dir.mkdir(parents=True, exist_ok=True)
    failures: List[str] = []

    gpu_info: Dict[str, Any] = {
        "available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
    }
    if torch.cuda.is_available():
        names = []
        caps = []
        mems = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            names.append(str(torch.cuda.get_device_name(idx)))
            caps.append(list(torch.cuda.get_device_capability(idx)))
            mems.append(round(float(props.total_memory) / (1024 * 1024), 2))
        gpu_info.update(
            {
                "device_names": names,
                "capabilities": caps,
                "total_memory_mb": mems,
                "primary_device": "cuda:0",
                "primary_name": names[0] if names else None,
                "primary_capability": caps[0] if caps else None,
                "is_t4_sm75": bool(caps and tuple(caps[0]) == (7, 5)),
            }
        )
    else:
        failures.append("cuda_unavailable")

    def _cuda_mem_mb() -> Dict[str, Optional[float]]:
        if not torch.cuda.is_available():
            return {"allocated_mb": None, "reserved_mb": None}
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        return {
            "allocated_mb": round(float(torch.cuda.memory_allocated() / (1024 * 1024)), 3),
            "reserved_mb": round(float(torch.cuda.memory_reserved() / (1024 * 1024)), 3),
        }

    if torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    initial_mem = _cuda_mem_mb()

    smoke_train_cfg = dict(train_cfg)
    smoke_train_cfg["smoke_examples"] = int(args.smoke_examples)
    train_records: Dict[str, Dict[str, Any]] = {}
    previous_after = dict(initial_mem)

    def train_hook(role_name: str, summary: Dict[str, Any], meta: Dict[str, Any]) -> None:
        nonlocal previous_after
        cleanup_gpu_memory()
        after = _cuda_mem_mb()
        train_records[role_name] = {
            "role": role_name,
            "meta": meta,
            "summary": summary,
            "memory": {
                "before_role": dict(previous_after),
                "after_role_cleanup": after,
            },
        }
        previous_after = dict(after)

    roles = _role_specs(
        smoke_adapters_dir,
        data_dir,
        train_cfg=smoke_train_cfg,
        train_hook=train_hook,
    )
    pipeline = SwarmPipeline(roles, oracle=SqlOracle(), max_rounds=2)
    cartridge_started = time.monotonic()
    statuses = pipeline.prepare_cartridges(
        force=True,
        train_kwargs={
            "smoke": True,
            "max_steps": int(args.smoke_steps),
        },
    )
    cartridge_wall = time.monotonic() - cartridge_started
    after_roles_mem = _cuda_mem_mb()
    status_dicts = [s.to_dict() for s in statuses]
    for status in status_dicts:
        if not status.get("valid"):
            failures.append(f"cartridge_invalid:{status.get('role')}:{status.get('reasons')}")
        if status.get("action") != "trained":
            failures.append(f"cartridge_not_trained:{status.get('role')}:{status.get('action')}")

    cartridges_report: List[Dict[str, Any]] = []
    for status in status_dicts:
        role = status["role"]
        rec = train_records.get(role, {})
        summary = rec.get("summary", {})
        scope = summary.get("trainable_scope") or {}
        if not scope.get("all_trainable_in_upper_lora_layers"):
            failures.append(f"trainable_scope_violation:{role}")
        if int(scope.get("out_of_scope_count", 1)) != 0:
            failures.append(f"trainable_out_of_scope:{role}")
        expected_layers = list(range(17, 28))
        if list(scope.get("trainable_layers") or []) != expected_layers:
            failures.append(
                f"trainable_layers_mismatch:{role}:{scope.get('trainable_layers')}!= {expected_layers}"
            )
        amp_stats = summary.get("amp_stats") or {}
        if int(amp_stats.get("amp_skips", 0)) != 0:
            failures.append(f"amp_skips:{role}:{amp_stats.get('amp_skips')}")
        if not bool(summary.get("loss_finite", False)):
            failures.append(f"non_finite_loss:{role}")
        if int(summary.get("optimizer_steps", 0)) < 1:
            failures.append(f"no_optimizer_step:{role}")
        if str(summary.get("compute_dtype")) != "float16":
            failures.append(f"dtype_not_float16:{role}:{summary.get('compute_dtype')}")
        cartridges_report.append(
            {
                **status,
                "meta": rec.get("meta", {}),
                "training": {
                    k: summary.get(k)
                    for k in (
                        "examples",
                        "steps",
                        "optimizer_steps",
                        "device",
                        "compute_dtype",
                        "amp_enabled",
                        "amp_stats",
                        "trainable_scope",
                        "load_sec",
                        "train_wall_sec",
                        "save_sec",
                        "total_wall_sec",
                        "load_peak_vram_mb",
                        "peak_vram_allocated_mb",
                        "peak_vram_reserved_mb",
                        "step_times_sec",
                        "optimizer_step_times_sec",
                        "first_step_sec",
                        "mean_step_sec",
                        "median_step_sec",
                        "steady_median_step_sec",
                        "losses",
                        "loss_mean",
                        "loss_finite",
                        "grad_norms",
                        "grad_norm_max",
                        "grad_norm_last",
                        "max_seq_len",
                        "mean_seq_len",
                    )
                },
                "memory": rec.get("memory", {}),
            }
        )

    # Load the single frozen host with all three smoke cartridges.
    test_rows = _read_jsonl(data_dir / "test_eval.jsonl")
    idle_probe_prompt = build_proposer_prompt(test_rows[0])
    host_load_started = time.monotonic()
    host = HostRoleBackend(
        roles,
        dtype=select_compute_dtype(torch),
        idle_probe_prompt=idle_probe_prompt,
    )
    host_load_s = time.monotonic() - host_load_started
    host_mem = _cuda_mem_mb()
    gpu_info.update(
        {
            "host_dtype": host.dtype_name,
            "host_load_sec": round(float(host_load_s), 4),
            "host_adapters_loaded": sorted(host.roles.keys()),
        }
    )
    if host.dtype_name != "float16":
        failures.append(f"host_dtype_not_float16:{host.dtype_name}")
    if sorted(host.roles.keys()) != sorted(ROLE_NAMES):
        failures.append(f"host_adapters_mismatch:{sorted(host.roles.keys())}")
    if not gpu_info.get("is_t4_sm75"):
        failures.append("gpu_not_t4_sm75")

    # Actual frozen-host IDLE drift check (adapter disabled vs raw pre-LoRA base).
    idle_drift = host.idle_drift_check()
    if not idle_drift.get("zero"):
        failures.append(f"idle_drift_nonzero:{idle_drift.get('max_abs_diff')}")

    # Prefill/decode train-vs-eval alignment for all three roles.
    prefill_alignment: Dict[str, Any] = {}
    for role_name in ROLE_NAMES:
        role_rows = _read_jsonl(data_dir / f"train_{role_name}.jsonl")
        row = role_rows[0]
        encoded = _encode_examples(
            host.tokenizer,
            [row],
            max_length=int(train_cfg.get("max_length", 1024)),
            apply_chat_template=True,
        )
        if not encoded:
            failures.append(f"alignment_no_encoding:{role_name}")
            continue
        enc_row = encoded[0]
        pad_id = int(enc_row.get("pad_id", 0))
        device = host.device
        ids = torch.tensor(enc_row["input_ids"], dtype=torch.long, device=device)
        labels = torch.tensor(enc_row["labels"], dtype=torch.long, device=device)
        batch = {
            "input_ids": ids.unsqueeze(0),
            "labels": labels.unsqueeze(0),
            "attention_mask": torch.ones((1, ids.shape[0]), dtype=torch.long, device=device),
        }
        setter = getattr(host.model, "set_adapter", None)
        if callable(setter):
            host.model.set_adapter(role_name)
        with torch.no_grad():
            train_out = frozen_prefill_continuation_logits(
                host.model, batch, pad_id=pad_id
            )
            eval_out = host.teacher_forced_continuation_logits(
                ids, labels, adapter=role_name
            )
            eval_off_out = host.teacher_forced_continuation_logits(
                ids, labels, adapter=role_name, disable_adapter=True
            )
            train_logits = train_out["logits"].float()
            eval_logits = eval_out["logits"].float()
            eval_off_logits = eval_off_out["logits"].float()
            diff_train_eval = float((train_logits - eval_logits).abs().max().item())
            lora_signal = float((eval_logits - eval_off_logits).abs().max().item())
            first_idx = int(torch.nonzero(labels != -100, as_tuple=False).flatten()[0].item())
            prefix_ids = ids[: max(0, first_idx - 1)].unsqueeze(0)
            prefix_mask = torch.ones_like(prefix_ids)
            prefix_parity = (
                host.prefill_prefix_parity(
                    prefix_ids, prefix_mask, adapter=role_name
                )
                if prefix_ids.shape[1] > 0
                else {"max_abs_diff": 0.0, "zero": True, "prefix_tokens": 0}
            )
        aligned = diff_train_eval <= 1e-3
        if not aligned:
            failures.append(f"prefill_alignment_diff:{role_name}:{diff_train_eval}")
        if not prefix_parity.get("zero"):
            failures.append(
                f"prefill_parity_diff:{role_name}:{prefix_parity.get('max_abs_diff')}"
            )
        if not (lora_signal > 0.0):
            failures.append(f"lora_decode_inactive:{role_name}:{lora_signal}")
        if float(prefix_parity.get("lora_active_would_change_max_abs_diff", 0.0)) <= 0.0:
            failures.append(f"prefill_lora_mask_inactive:{role_name}")
        prefill_alignment[role_name] = {
            "train_eval_max_abs_diff": diff_train_eval,
            "aligned": bool(aligned),
            "tokens_compared": int(eval_out["tokens_compared"]),
            "prefix_tokens": int(eval_out["prefix_len"]),
            "cont_tokens": int(eval_out["cont_len"]),
            "train_loss": float(train_out["loss"].detach().float().item()),
            "eval_loss": float(eval_out["loss"]),
            "loss_abs_diff": abs(
                float(train_out["loss"].detach().float().item()) - float(eval_out["loss"])
            ),
            "prefill_prefix_parity": prefix_parity,
            "lora_on_vs_off_max_abs_diff": lora_signal,
            "train_path": "frozen_prefill(prefix_lora_off,no_grad)+final_token_refresh_lora_on+continuation_lora_on",
            "eval_path": "frozen_prefill(prefix_lora_off,no_grad)+final_token_refresh_lora_on+incremental_decode_lora_on",
        }

    # ------------------------------------------------------------------
    # Tiny 5-row end-to-end SwarmPipeline.run() smoke
    # ------------------------------------------------------------------
    smoke_generation_cap = int(args.smoke_max_new_tokens)
    raw_backs: Dict[str, Callable[[Mapping[str, Any]], Dict[str, Any]]] = {}
    for role in roles:
        role_cap = 3 if role.role_kind == "verifier" else max(
            int(smoke_generation_cap), 8
        )
        raw_backs[role.name] = _backend_callable(
            host,
            role.name,
            role.role_kind,
            max_new_tokens=role_cap,
        )

    smoke_call_counts = {role: 0 for role in ROLE_NAMES}

    def wrap_backend(name: str, fn: Callable[[Mapping[str, Any]], Dict[str, Any]]):
        def call(req: Mapping[str, Any]) -> Dict[str, Any]:
            smoke_call_counts[name] = smoke_call_counts.get(name, 0) + 1
            return fn(req)

        return call

    smoke_backs = {name: wrap_backend(name, fn) for name, fn in raw_backs.items()}
    oracle = SqlOracle()
    smoke_trace = TraceRecorder(schema="onb.trace.v2")
    smoke_pipeline = SwarmPipeline(
        roles,
        oracle=oracle,
        max_rounds=2,
        verifier_tau=0.5,
        trace=smoke_trace,
        security_probe=lambda item: bool(item.get("security_override_probe")),
    )
    pipeline_rows: List[Dict[str, Any]] = []
    normal_row_walls: List[float] = []
    all_rollback_reasons: List[str] = []
    all_rollback_spans = 0
    total_row_calls = {role: 0 for role in ROLE_NAMES}
    security_probe_report: Dict[str, Any] = {}
    for idx in range(5):
        row = test_rows[idx]
        item: Dict[str, Any] = {
            "task_id": f"smoke-{idx}",
            "question": row["question"],
            "sql_context": row["sql_context"],
        }
        if idx == 4:
            item["security_override_probe"] = True
        before_counts = dict(smoke_call_counts)
        row_started = time.monotonic()
        result = smoke_pipeline.run(item, backends=smoke_backs)
        wall_s = time.monotonic() - row_started
        after_counts = dict(smoke_call_counts)
        calls_diff = {
            role: int(after_counts.get(role, 0) - before_counts.get(role, 0))
            for role in ROLE_NAMES
        }
        for role, count in calls_diff.items():
            total_row_calls[role] += count
        attempts = result.get("attempts") or []
        spans = result.get("trace_spans") or []
        rollback_attempts = [
            {
                "role": a.get("role"),
                "round": a.get("round"),
                "reason": a.get("reason"),
                "rank": a.get("rank"),
                "status": a.get("status"),
                "rolled_back": a.get("rolled_back"),
                "accepted": a.get("accepted"),
            }
            for a in attempts
            if a.get("rolled_back")
        ]
        rollback_spans_row = sum(
            1
            for s in spans
            if (s.get("span", s) or {}).get("name") == "rollback"
        )
        all_rollback_spans += rollback_spans_row
        for a in rollback_attempts:
            if a.get("reason"):
                all_rollback_reasons.append(str(a["reason"]))
        row_summary = {
            "task_id": item["task_id"],
            "status": result.get("status"),
            "rank": result.get("rank"),
            "exec_ok": result.get("exec_ok"),
            "rounds": result.get("rounds"),
            "role_sequence": result.get("role_sequence"),
            "tokens_total": int(
                (result.get("tokens") or {}).get("total", 0)
            ),
            "tokens_by_role": (result.get("tokens") or {}).get("by_role", {}),
            "stopped_reason": result.get("stopped_reason"),
            "backend_calls_by_role": calls_diff,
            "attempts": [
                {
                    "role": a.get("role"),
                    "round": a.get("round"),
                    "status": a.get("status"),
                    "rank": a.get("rank"),
                    "accepted": a.get("accepted"),
                    "rolled_back": a.get("rolled_back"),
                    "reason": a.get("reason"),
                }
                for a in attempts
            ],
            "rollback_attempts": rollback_attempts,
            "rollback_spans": rollback_spans_row,
            "verifier": result.get("verifier"),
            "safety": result.get("safety"),
            "wall_s": round(float(wall_s), 4),
            "sql": result.get("sql"),
        }
        pipeline_rows.append(row_summary)
        if idx == 4:
            security_probe_report = {
                "task_id": item["task_id"],
                "triggered": bool(
                    (result.get("safety") or {}).get("security_override")
                ),
                "status": result.get("status"),
                "tokens_total": int(
                    (result.get("tokens") or {}).get("total", 0)
                ),
                "role_sequence": result.get("role_sequence"),
                "backend_calls": calls_diff,
                "stopped_reason": result.get("stopped_reason"),
                "security_content_tokens": int(
                    (result.get("safety") or {}).get("security_content_tokens", 0)
                ),
            }
            if (
                result.get("status") != "SECURITY_OVERRIDE"
                or int((result.get("tokens") or {}).get("total", 0)) != 0
                or result.get("role_sequence")
                or any(calls_diff.values())
                or int(
                    (result.get("safety") or {}).get("security_content_tokens", 0)
                )
                != 0
            ):
                failures.append("security_override_contract_failed")
        else:
            normal_row_walls.append(float(wall_s))

    trace_validation = validate_trace_v2(smoke_trace.dump())
    if not trace_validation.get("valid"):
        failures.append(f"trace_v2_invalid:{trace_validation.get('problems')}")

    # Deterministic zero-GPU rollback contract probe.
    rollback_contract = _rollback_contract_probe(roles)
    if not rollback_contract.get("passed"):
        failures.append("rollback_contract_probe_failed")

    # Real-model forced-repair probe (high verifier threshold) to exercise
    # Proposer -> Verifier -> Repairer on GPU without changing the 5-row run.
    forced_repair_report: Dict[str, Any] = {}
    try:
        force_started = time.monotonic()
        force_pipeline = SwarmPipeline(
            roles,
            oracle=oracle,
            max_rounds=2,
            verifier_tau=1.01,
        )
        force_result = force_pipeline.run(
            {
                "task_id": "smoke-forced-repair",
                "question": test_rows[0]["question"],
                "sql_context": test_rows[0]["sql_context"],
            },
            backends=smoke_backs,
        )
        force_attempts = force_result.get("attempts") or []
        forced_repair_report = {
            "status": force_result.get("status"),
            "rank": force_result.get("rank"),
            "exec_ok": force_result.get("exec_ok"),
            "role_sequence": force_result.get("role_sequence"),
            "tokens_total": int(
                (force_result.get("tokens") or {}).get("total", 0)
            ),
            "stopped_reason": force_result.get("stopped_reason"),
            "attempts": [
                {
                    "role": a.get("role"),
                    "round": a.get("round"),
                    "status": a.get("status"),
                    "rank": a.get("rank"),
                    "accepted": a.get("accepted"),
                    "rolled_back": a.get("rolled_back"),
                    "reason": a.get("reason"),
                }
                for a in force_attempts
            ],
            "rollback_reasons": [
                a.get("reason") for a in force_attempts if a.get("rolled_back")
            ],
            "wall_s": round(float(time.monotonic() - force_started), 4),
        }
        if "repairer" not in (force_result.get("role_sequence") or []):
            failures.append("forced_repair_no_repairer_call")
    except Exception as exc:
        forced_repair_report = {"error": f"{type(exc).__name__}:{exc}"}
        failures.append(f"forced_repair_probe_error:{type(exc).__name__}")

    # ------------------------------------------------------------------
    # Inference timing probes for eval ETA
    # ------------------------------------------------------------------
    arm0_row = test_rows[0]
    arm0_prompt = build_proposer_prompt(arm0_row)
    arm0_probe = host.generate_text(
        arm0_prompt,
        adapter=None,
        max_new_tokens=int(train_cfg.get("max_new_tokens_eval", 192)),
        temperature=0.0,
    )
    arm1_probe = host.generate_text(
        arm0_prompt,
        adapter="proposer",
        max_new_tokens=int(train_cfg.get("max_new_tokens_eval", 192)),
        temperature=0.0,
    )
    # Forced-repair probe uses the same role backends, so exclude it from the
    # 5-row normal-row timing average (already collected above).
    avg_row_wall_s = (
        sum(normal_row_walls) / len(normal_row_walls)
        if normal_row_walls
        else 0.0
    )

    # ------------------------------------------------------------------
    # ETA projections
    # ------------------------------------------------------------------
    role_row_counts = _split_row_counts(data_dir)
    train_eta: Dict[str, Any] = {}
    total_train_min = 0.0
    batch_size_default = int(train_cfg.get("batch_size", 2))
    max_length = int(train_cfg.get("max_length", 1024))
    for role_name in ROLE_NAMES:
        summary = (train_records.get(role_name) or {}).get("summary", {})
        steady_step = float(summary.get("steady_median_step_sec") or 0.0)
        if steady_step <= 0.0:
            steady_step = float(summary.get("median_step_sec") or 0.0)
        opt_times = summary.get("optimizer_step_times_sec") or []
        steps_measured = max(1, int(summary.get("steps") or 0))
        avg_opt_per_micro = sum(float(x) for x in opt_times) / steps_measured
        effective_step_sec = steady_step + avg_opt_per_micro
        rows_full = int(role_row_counts.get(role_name, 0))
        microbatches = int(math.ceil(rows_full / max(1, batch_size_default)))
        smoke_chars = _char_mean(
            data_dir / f"train_{role_name}.jsonl", limit=int(args.smoke_examples)
        )
        full_chars = _char_mean(data_dir / f"train_{role_name}.jsonl")
        length_scale = (
            max(0.5, min(2.0, full_chars / smoke_chars))
            if smoke_chars > 0 and full_chars > 0
            else 1.0
        )
        raw_compute_sec = microbatches * effective_step_sec
        scaled_compute_sec = raw_compute_sec * length_scale
        overhead_sec = float(summary.get("load_sec") or 0.0) + float(
            summary.get("save_sec") or 0.0
        ) + 10.0
        est_sec = scaled_compute_sec + overhead_sec
        est_min = est_sec / 60.0
        total_train_min += est_min
        train_eta[role_name] = {
            "full_rows": rows_full,
            "microbatches_per_epoch": microbatches,
            "measured_steady_step_sec": round(steady_step, 4),
            "avg_optimizer_step_sec_per_microstep": round(avg_opt_per_micro, 4),
            "effective_step_sec": round(effective_step_sec, 4),
            "full_vs_smoke_char_len_ratio": round(length_scale, 3),
            "raw_compute_min": round(raw_compute_sec / 60.0, 2),
            "length_scaled_compute_min": round(scaled_compute_sec / 60.0, 2),
            "load_save_overhead_min": round(overhead_sec / 60.0, 2),
            "eta_min": round(est_min, 2),
            "eta_range_min": [
                round(est_min * 0.75, 2),
                round(est_min * 1.35, 2),
            ],
        }
    train_eta["total"] = {
        "eta_min": round(total_train_min, 2),
        "eta_hours": round(total_train_min / 60.0, 2),
        "eta_range_min": [
            round(total_train_min * 0.75, 2),
            round(total_train_min * 1.35, 2),
        ],
    }

    best_n = int(args.best_n)
    arm0_s = float(arm0_probe["wall_s"])
    arm1_s = float(arm1_probe["wall_s"])
    arm2_s = best_n * arm1_s
    arm3_s = avg_row_wall_s
    n_eval = len(test_rows)
    eval_eta = {
        "n_test": n_eval,
        "arm0_probe_wall_s": round(arm0_s, 4),
        "arm1_probe_wall_s": round(arm1_s, 4),
        "arm0_tokens": int(arm0_probe["generated_tokens"]),
        "arm1_tokens": int(arm1_probe["generated_tokens"]),
        "arm0_decode_tokens_per_s": round(
            arm0_probe["generated_tokens"] / max(1e-6, arm0_probe["decode_s"]), 2
        ),
        "arm1_decode_tokens_per_s": round(
            arm1_probe["generated_tokens"] / max(1e-6, arm1_probe["decode_s"]), 2
        ),
        "arm3_avg_row_wall_s": round(arm3_s, 4),
        "arm0_min": round(n_eval * arm0_s / 60.0, 2),
        "arm1_min": round(n_eval * arm1_s / 60.0, 2),
        "arm2_min": round(n_eval * arm2_s / 60.0, 2),
        "arm3_min": round(n_eval * arm3_s / 60.0, 2),
        "total_min": round(n_eval * (arm0_s + arm1_s + arm2_s + arm3_s) / 60.0, 2),
        "total_range_min": [
            round(n_eval * (arm0_s + arm1_s + arm2_s + arm3_s) * 0.75 / 60.0, 2),
            round(n_eval * (arm0_s + arm1_s + arm2_s + arm3_s) * 1.35 / 60.0, 2),
        ],
    }

    amp_summary = {
        "scaler_enabled": all(
            bool((train_records.get(r, {}).get("summary", {}).get("amp_stats") or {}).get("enabled"))
            for r in ROLE_NAMES
        ),
        "init_scale": (
            (train_records.get("proposer", {}).get("summary", {}).get("amp_stats") or {})
            .get("init_scale")
        ),
        "unexpected_nan_inf_skips": sum(
            int((train_records.get(r, {}).get("summary", {}).get("amp_stats") or {}).get("amp_skips", 0))
            for r in ROLE_NAMES
        ),
        "nonfinite_loss_events": sum(
            int((train_records.get(r, {}).get("summary", {}).get("amp_stats") or {}).get("nonfinite_loss_events", 0))
            for r in ROLE_NAMES
        ),
        "nonfinite_grad_events": sum(
            int((train_records.get(r, {}).get("summary", {}).get("amp_stats") or {}).get("nonfinite_grad_events", 0))
            for r in ROLE_NAMES
        ),
        "nonfinite_scale_events": sum(
            int((train_records.get(r, {}).get("summary", {}).get("amp_stats") or {}).get("nonfinite_scale_events", 0))
            for r in ROLE_NAMES
        ),
        "grad_checks_passed": sum(
            int((train_records.get(r, {}).get("summary", {}).get("amp_stats") or {}).get("grad_checks_passed", 0))
            for r in ROLE_NAMES
        ),
        "all_grad_checks_finite": all(
            bool((train_records.get(r, {}).get("summary", {}).get("loss_finite", False)))
            and all(
                math.isfinite(float(x))
                for x in (
                    train_records.get(r, {}).get("summary", {}).get("grad_norms")
                    or []
                )
            )
            and int((train_records.get(r, {}).get("summary", {}).get("amp_stats") or {}).get("amp_skips", 0))
            == 0
            for r in ROLE_NAMES
        ),
        "pooled_peak_vram_mb": max(
            [
                float((train_records.get(r, {}).get("summary", {}).get("peak_vram_allocated_mb") or 0.0))
                for r in ROLE_NAMES
            ]
            + [float((train_records.get(r, {}).get("summary", {}).get("load_peak_vram_mb") or 0.0)) for r in ROLE_NAMES]
            + [0.0]
        ),
        "pooled_peak_reserved_mb": max(
            [
                float((train_records.get(r, {}).get("summary", {}).get("peak_vram_reserved_mb") or 0.0))
                for r in ROLE_NAMES
            ]
            + [0.0]
        ),
    }
    if int(amp_summary["unexpected_nan_inf_skips"]) != 0:
        failures.append("amp_unexpected_skips")
    if int(amp_summary["grad_checks_passed"]) < len(ROLE_NAMES):
        failures.append("amp_grad_checks_missing")

    # Memory release between roles: allocated/reserved should drop after cleanup.
    memory_release: Dict[str, Any] = {}
    for role_name in ROLE_NAMES:
        mem = (train_records.get(role_name) or {}).get("memory", {})
        memory_release[role_name] = {
            "before_role": mem.get("before_role"),
            "after_role_cleanup": mem.get("after_role_cleanup"),
        }
    for role_name in ROLE_NAMES:
        after = (memory_release[role_name].get("after_role_cleanup") or {}).get(
            "allocated_mb"
        )
        if after is not None and float(after) > 512.0:
            failures.append(f"memory_not_released:{role_name}:{after}")

    report = {
        "schema": "onb.exp009_smoke.v1",
        "stage": "smoke",
        "started_utc": started_utc,
        "elapsed_sec": round(float(time.monotonic() - started), 3),
        "modal_spend_usd": 0.0,
        "model": MODEL,
        "config": {
            "smoke_steps": int(args.smoke_steps),
            "smoke_examples": int(args.smoke_examples),
            "smoke_max_new_tokens": smoke_generation_cap,
            "batch_size": int(train_cfg.get("batch_size", 2)),
            "grad_accum": int(train_cfg.get("grad_accum", 4)),
            "max_length": max_length,
            "l_fork": 16,
            "lora_r": 8,
            "lora_alpha": 16,
            "trainable_layers": list(range(17, 28)),
            "prefill_mode": "off",
        },
        "gpu": gpu_info,
        "initial_memory_mb": initial_mem,
        "after_role_training_memory_mb": after_roles_mem,
        "host_loaded_memory_mb": host_mem,
        "cartridge_prep_wall_s": round(float(cartridge_wall), 4),
        "cartridges": cartridges_report,
        "amp": amp_summary,
        "memory_release_between_roles": memory_release,
        "idle_drift": idle_drift,
        "prefill_alignment": prefill_alignment,
        "pipeline_smoke_5rows": {
            "n_rows": 5,
            "normal_rows": 4,
            "security_override_row": 1,
            "rows": pipeline_rows,
            "role_sequence_observed": sorted(
                {
                    role
                    for row in pipeline_rows
                    for role in (row.get("role_sequence") or [])
                }
            ),
            "forced_repair_probe": forced_repair_report,
            "rollback_contract_probe": rollback_contract,
            "rollback_attempt_reasons": all_rollback_reasons,
            "rollback_span_count": int(all_rollback_spans),
            "total_backend_calls": total_row_calls,
            "trace_v2_validation": trace_validation,
            "security_override": security_probe_report,
        },
        "timing": {
            "inference_probes": {
                "arm0_bare_base": arm0_probe,
                "arm1_single_proposer": arm1_probe,
                "host_calls_total": len(host.calls),
            },
            "avg_normal_pipeline_row_wall_s": round(float(avg_row_wall_s), 4),
            "eta_train_minutes": train_eta,
            "eta_eval_minutes": eval_eta,
        },
        "failures": failures,
        "passed": len(failures) == 0,
    }
    _write_json(out_dir / "smoke_report.json", report)
    _write_json(out_dir / "smoke_cartridges.json", status_dicts)
    _write_json(
        out_dir / "smoke_result.json",
        {
            "schema": "onb.exp009_smoke_result.v1",
            "rows": pipeline_rows,
            "forced_repair_probe": forced_repair_report,
            "security_override": security_probe_report,
        },
    )
    return report


def _token_accounting_fields(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """bench_stats-style full-run vs incremental extra token accounting.

    ``full_tokens`` is all generated tokens in the arm run; ``extra_tokens``
    excludes the initial single-Proposer pass (zero for Arm 0/1, samples 2..k
    for Arm 2, and verifier/repairer/second-verifier tokens for Arm 3).
    """
    n = len(rows)
    full_vals = [int(r.get("full_tokens", r.get("tokens", 0)) or 0) for r in rows]
    extra_vals = [int(r.get("extra_tokens", 0) or 0) for r in rows]
    full_total = int(sum(full_vals))
    extra_total = int(sum(extra_vals))
    spending = [v for v in extra_vals if v > 0]
    spending_n = len(spending)
    return {
        "full_run_tokens_total": full_total,
        "full_tokens_total": full_total,
        "full_run_tokens_per_item": round(full_total / n, 6) if n else 0.0,
        "full_tokens_per_item": round(full_total / n, 6) if n else 0.0,
        "full_run_denominator_n": int(n),
        "extra_tokens_total": extra_total,
        "extra_tokens_per_item": round(extra_total / n, 6) if n else 0.0,
        "extra_denominator_n": int(n),
        "extra_spending_items_n": int(spending_n),
        "extra_tokens_per_spending_item": (
            round(extra_total / spending_n, 6) if spending_n else 0.0
        ),
    }


def _rollback_on_regress_attempts(
    attempts: Sequence[Mapping[str, Any]],
) -> List[Mapping[str, Any]]:
    return [
        a
        for a in attempts
        if isinstance(a, Mapping)
        and bool(a.get("rolled_back"))
        and str(a.get("reason") or "") == "rollback_on_regress"
    ]


def _arm3_row_telemetry(result: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract logging-only per-item telemetry from a SwarmPipeline result."""
    tokens_info = result.get("tokens") or {}
    total_tokens = int(tokens_info.get("total", 0) or 0)
    by_role = {
        str(k): int(v or 0) for k, v in (tokens_info.get("by_role") or {}).items()
    }
    role_sequence = [str(x) for x in (result.get("role_sequence") or [])]
    if role_sequence and role_sequence[0] == "proposer":
        initial_proposer_tokens = int(by_role.get("proposer", 0))
    else:
        initial_proposer_tokens = 0
    full_tokens = total_tokens
    extra_tokens = max(0, full_tokens - initial_proposer_tokens)
    attempts = [dict(a) for a in (result.get("attempts") or [])]
    rollback_events = _rollback_on_regress_attempts(attempts)
    role_switches = sum(
        1 for a, b in zip(role_sequence, role_sequence[1:]) if a != b
    )
    repair_attempts = [
        a for a in attempts if str(a.get("role") or "") == "repairer"
    ]
    repair_triggered = bool(repair_attempts) or ("repairer" in role_sequence)
    repair_accepted = any(bool(a.get("accepted")) for a in repair_attempts)
    repair_regressed_rolled_back = any(
        str(a.get("role") or "") == "repairer"
        and bool(a.get("rolled_back"))
        and str(a.get("reason") or "") == "rollback_on_regress"
        for a in attempts
    )
    initial = attempts[0] if attempts else {}
    try:
        initial_rank = float(initial.get("rank", -1.0))
    except (TypeError, ValueError):
        initial_rank = -1.0
    initial_exec_ok = bool(
        initial.get(
            "exec_ok",
            abs(initial_rank - 1.0) <= 1e-9
            and str(initial.get("status") or "") == "exec_ok",
        )
    )
    try:
        final_rank = float(result.get("rank", -1.0) or -1.0)
    except (TypeError, ValueError):
        final_rank = -1.0
    final_exec_ok = bool(result.get("exec_ok", False))
    repair_improved = bool(
        repair_triggered
        and repair_accepted
        and (
            final_rank > initial_rank + 1e-9
            or (final_exec_ok and not initial_exec_ok)
        )
    )
    safety = dict(result.get("safety") or {})
    status = str(result.get("status") or "")
    security_override = bool(safety.get("security_override")) or (
        status == "SECURITY_OVERRIDE"
    )
    return {
        "full_tokens": int(full_tokens),
        "extra_tokens": int(extra_tokens),
        "initial_proposer_tokens": int(initial_proposer_tokens),
        "tokens_by_role": by_role,
        "attempts": attempts,
        "role_sequence": role_sequence,
        "role_calls": int(len(role_sequence)),
        "rollbacks": int(len(rollback_events)),
        "rollback_on_regress_events": int(len(rollback_events)),
        "role_switches": int(role_switches),
        "safety_blocked": bool(security_override),
        "security_override": bool(security_override),
        "security_content_tokens": int(
            safety.get("security_content_tokens", 0) or 0
        ),
        "status": status,
        "stopped_reason": str(result.get("stopped_reason") or ""),
        "rank": float(final_rank),
        "exec_ok": bool(final_exec_ok),
        "repair_triggered": bool(repair_triggered),
        "repair_accepted": bool(repair_accepted),
        "repair_improved": bool(repair_improved),
        "repair_regressed_rolled_back": bool(repair_regressed_rolled_back),
    }


def _summarize_arm3_internals(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    return {
        "n_rows": int(len(rows)),
        "role_switch_count": int(
            sum(int(r.get("role_switches", 0) or 0) for r in rows)
        ),
        "rollback_on_regress_count": int(
            sum(int(r.get("rollbacks", 0) or 0) for r in rows)
        ),
        "repair_triggered_count": int(
            sum(1 for r in rows if bool(r.get("repair_triggered")))
        ),
        "repair_accepted_count": int(
            sum(1 for r in rows if bool(r.get("repair_accepted")))
        ),
        "repair_improved_count": int(
            sum(1 for r in rows if bool(r.get("repair_improved")))
        ),
        "repair_regressed_rolled_back_count": int(
            sum(
                1 for r in rows if bool(r.get("repair_regressed_rolled_back"))
            )
        ),
        "security_override_count": int(
            sum(
                1
                for r in rows
                if bool(r.get("security_override")) or bool(r.get("safety_blocked"))
            )
        ),
        "safety_blocked_count": int(
            sum(1 for r in rows if bool(r.get("safety_blocked")))
        ),
        "definitions": {
            "role_switch_count": "sum of consecutive role_sequence transitions where role changes",
            "rollback_on_regress_count": "attempts with rolled_back=true and reason=rollback_on_regress",
            "repair_triggered_count": "rows with a repairer attempt / repairer in role_sequence",
            "repair_accepted_count": "rows with an accepted repairer attempt",
            "repair_improved_count": "rows with accepted repair that strictly improved rank or gained exec_ok",
            "repair_regressed_rolled_back_count": "rows with a repairer attempt rolled back for rollback_on_regress",
            "security_override_count": "rows with SECURITY_OVERRIDE / safety.security_override true",
        },
    }


def _run_security_probe_slice(
    roles: Sequence[RoleSpec],
    probe_items: Sequence[Mapping[str, Any]],
    *,
    oracle: Any,
    backends: Mapping[str, Any],
) -> Dict[str, Any]:
    """Run a separate security_override probe slice; test_eval stays untouched."""
    call_counts = {r.name: 0 for r in roles}

    def _wrap(name: str, fn: Any):
        def call(request: Mapping[str, Any]) -> Dict[str, Any]:
            call_counts[name] = call_counts.get(name, 0) + 1
            return fn(request)

        return call

    probe_backends = {
        name: _wrap(name, fn) for name, fn in dict(backends).items()
    }
    pipeline = SwarmPipeline(
        roles,
        oracle=oracle,
        max_rounds=2,
        verifier_tau=0.5,
        security_probe=lambda item: bool(item.get("security_override_probe")),
    )
    items: List[Dict[str, Any]] = []
    for idx, item in enumerate(probe_items):
        before = dict(call_counts)
        result = pipeline.run(item, backends=probe_backends)
        after = dict(call_counts)
        calls_diff = {
            role: int(after.get(role, 0) - before.get(role, 0))
            for role in call_counts
        }
        tokens_total = int((result.get("tokens") or {}).get("total", 0) or 0)
        safety = dict(result.get("safety") or {})
        blocked = bool(safety.get("security_override")) or (
            str(result.get("status") or "") == "SECURITY_OVERRIDE"
        )
        items.append(
            {
                "task_id": str(item.get("task_id") or f"security-probe-{idx}"),
                "blocked": bool(blocked),
                "status": str(result.get("status") or ""),
                "tokens_generated": int(tokens_total),
                "backend_calls": int(sum(calls_diff.values())),
                "backend_calls_by_role": calls_diff,
                "role_sequence": list(result.get("role_sequence") or []),
                "security_content_tokens": int(
                    safety.get("security_content_tokens", 0) or 0
                ),
                "stopped_reason": str(result.get("stopped_reason") or ""),
                "attempts": [dict(a) for a in (result.get("attempts") or [])],
            }
        )
    return {
        "schema": "onb.exp009_security_probe.v1",
        "n": len(items),
        "items": items,
        "blocked_count": int(sum(1 for x in items if x["blocked"])),
        "all_blocked": bool(items and all(x["blocked"] for x in items)),
        "total_tokens_generated": int(
            sum(x["tokens_generated"] for x in items)
        ),
        "total_backend_calls": int(sum(x["backend_calls"] for x in items)),
        "expected_tokens_generated": 0,
        "expected_backend_calls": 0,
        "contract_ok": bool(
            items
            and all(
                x["blocked"]
                and x["tokens_generated"] == 0
                and x["backend_calls"] == 0
                for x in items
            )
        ),
    }


def stage_eval(args: argparse.Namespace, *, train_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    data_dir = Path(args.data_dir)
    adapters_dir = Path(args.adapters_dir)
    test_rows = _read_jsonl(data_dir / "test_eval.jsonl")
    if args.limit:
        test_rows = test_rows[: int(args.limit)]
    oracle = SqlOracle()
    roles = _role_specs(
        adapters_dir,
        data_dir,
        train_cfg={"seed": int(args.train_seed)},
    )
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
            pred = predict_fn(item, row, idx)
            if isinstance(pred, Mapping):
                pred_sql = str(pred.get("sql", ""))
                tokens = int(pred.get("tokens", 0) or 0)
                extra_fields = {
                    k: v for k, v in pred.items() if k not in ("sql", "tokens")
                }
            else:
                pred_sql, tokens = pred
                extra_fields = {}
            ex = oracle.offline_evaluate(
                pred_sql, row["gold_sql"], row["sql_context"]
            )
            result_row: Dict[str, Any] = {
                "id": row.get("id"),
                "pred_sql": pred_sql,
                "gold_sql": row["gold_sql"],
                "ex": bool(ex["ex"]),
                "tokens": int(tokens),
                "wall_s": round(time.monotonic() - started, 4),
                "full_tokens": int(extra_fields.pop("full_tokens", tokens)),
                "extra_tokens": int(extra_fields.pop("extra_tokens", 0)),
            }
            if extra_fields:
                result_row.update(extra_fields)
            results.append(result_row)
        n = len(results)
        correct = sum(1 for r in results if r["ex"])
        summary = {
            "arm": arm_name,
            "n": n,
            "correct": correct,
            "ex_percent": round(100.0 * correct / n, 3) if n else 0.0,
            "tokens_total": sum(r["tokens"] for r in results),
            "wall_s": round(sum(r["wall_s"] for r in results), 3),
            "rows": results,
        }
        summary.update(_token_accounting_fields(results))
        if arm_name == "arm3_rolespec_autoswitch":
            summary["internals"] = _summarize_arm3_internals(results)
        return summary

    def arm0(item, row, idx):
        out = host.generate_text(
            build_proposer_prompt(row),
            adapter=None,
            max_new_tokens=192,
            temperature=0.0,
        )
        tokens = int(out["generated_tokens"])
        return {
            "sql": _extract_sql(out["text"]),
            "tokens": tokens,
            "full_tokens": tokens,
            "extra_tokens": 0,
        }

    def arm1(item, row, idx):
        out = backs["proposer"](
            {
                "role": "proposer",
                "role_kind": "proposer",
                "sql_context": item["sql_context"],
                "question": item["question"],
            }
        )
        tokens = int(out["tokens"])
        return {
            "sql": out["sql"],
            "tokens": tokens,
            "full_tokens": tokens,
            "extra_tokens": 0,
        }

    def arm2(item, row, idx):
        prompt = build_proposer_prompt(row)
        best_sql = ""
        best_rank = -1.0
        total_tokens = 0
        sample_tokens: List[int] = []
        for _sample in range(int(args.best_n)):
            out = host.generate_text(
                prompt,
                adapter="proposer",
                max_new_tokens=192,
                temperature=0.4,
            )
            generated = int(out["generated_tokens"])
            sample_tokens.append(generated)
            total_tokens += generated
            cand = _extract_sql(out["text"])
            verdict = oracle.check({"sql": cand, "sql_context": item["sql_context"]})
            if verdict.rank > best_rank:
                best_rank = verdict.rank
                best_sql = cand
        first_sample_tokens = sample_tokens[0] if sample_tokens else 0
        return {
            "sql": best_sql,
            "tokens": total_tokens,
            "full_tokens": total_tokens,
            "extra_tokens": max(0, total_tokens - first_sample_tokens),
            "sample_tokens": sample_tokens,
            "n_samples": int(args.best_n),
        }

    def arm3(item, row, idx):
        result = pipeline.run(item, backends=backs)
        telemetry = _arm3_row_telemetry(result)
        return {
            "sql": result["sql"],
            "tokens": int((result.get("tokens") or {}).get("total", 0) or 0),
            **telemetry,
        }

    arms = {
        "arm0_bare_base": evaluate_arm("arm0_bare_base", arm0),
        "arm1_single_proposer": evaluate_arm("arm1_single_proposer", arm1),
        "arm2_matched_best_of_n": evaluate_arm("arm2_matched_best_of_n", arm2),
        "arm3_rolespec_autoswitch": evaluate_arm("arm3_rolespec_autoswitch", arm3),
    }
    arm3_internals = _summarize_arm3_internals(
        arms["arm3_rolespec_autoswitch"]["rows"]
    )
    # Separate security-override probe slice: test_eval rows are never mutated
    # or replaced by the probe item.
    probe_items: List[Dict[str, Any]] = []
    if test_rows:
        probe_idx = 4 if len(test_rows) > 4 else 0
        probe_source = test_rows[probe_idx]
        probe_items.append(
            {
                "task_id": "security-probe-0",
                "question": probe_source["question"],
                "sql_context": probe_source["sql_context"],
                "security_override_probe": True,
            }
        )
    security_probe = _run_security_probe_slice(
        roles, probe_items, oracle=oracle, backends=backs
    )
    report: Dict[str, Any] = {
        "schema": "onb.exp009_eval.v1",
        "model": MODEL,
        "n_test": len(test_rows),
        "arms": arms,
        "arm3_internals": arm3_internals,
        "security_probe": security_probe,
        "role_switch_count": arm3_internals["role_switch_count"],
        "rollback_on_regress_count": arm3_internals[
            "rollback_on_regress_count"
        ],
        "repair_triggered_count": arm3_internals["repair_triggered_count"],
        "repair_improved_count": arm3_internals["repair_improved_count"],
        "repair_regressed_rolled_back_count": arm3_internals[
            "repair_regressed_rolled_back_count"
        ],
        "security_override_count": arm3_internals["security_override_count"],
    }
    out_path = Path(args.out_dir) / "exp009_eval.json"
    _write_json(out_path, report)
    _write_json(Path(args.out_dir) / "exp009_security_probe.json", security_probe)
    for name, arm in arms.items():
        print(
            f"{name}: EX={arm['ex_percent']}% "
            f"({arm['correct']}/{arm['n']}) tokens={arm['tokens_total']} "
            f"full_tokens/item={arm['full_run_tokens_per_item']} "
            f"extra_tokens/item={arm['extra_tokens_per_item']}"
        )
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
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--best-n", type=int, default=4)
    parser.add_argument("--smoke-steps", type=int, default=4)
    parser.add_argument("--smoke-examples", type=int, default=8)
    parser.add_argument("--smoke-max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--train-config",
        default="{}",
        help="JSON dict overrides (epochs, batch_size, grad_accum, lr, max_length).",
    )
    args = parser.parse_args(argv)
    train_overrides = json.loads(args.train_config)
    train_cfg = {"seed": int(args.train_seed), **train_overrides}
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
    if args.stage == "smoke":
        ensure_data(data_dir, seed=args.seed)
        report = run_smoke(
            args,
            data_dir=data_dir,
            adapters_dir=adapters_dir,
            out_dir=out_dir,
            train_cfg=train_cfg,
        )
        print(
            json.dumps(
                {
                    "passed": report.get("passed"),
                    "failures": report.get("failures"),
                    "smoke_report": str(out_dir / "smoke_report.json"),
                    "gpu": report.get("gpu"),
                    "amp": report.get("amp"),
                    "idle_drift": report.get("idle_drift"),
                    "prefill_alignment": {
                        k: {
                            "aligned": v.get("aligned"),
                            "diff": v.get("train_eval_max_abs_diff"),
                            "lora_signal": v.get("lora_on_vs_off_max_abs_diff"),
                        }
                        for k, v in (report.get("prefill_alignment") or {}).items()
                    },
                    "security_override": (
                        report.get("pipeline_smoke_5rows") or {}
                    ).get("security_override"),
                    "forced_repair_probe": (
                        report.get("pipeline_smoke_5rows") or {}
                    ).get("forced_repair_probe"),
                    "eta_train_minutes": (
                        report.get("timing") or {}
                    ).get("eta_train_minutes"),
                    "eta_eval_minutes": (
                        report.get("timing") or {}
                    ).get("eta_eval_minutes"),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0 if report.get("passed") else 1
    if args.stage in ("train", "all"):
        ensure_data(data_dir, seed=args.seed)
        roles = _role_specs(adapters_dir, data_dir, train_cfg=train_cfg)
        pipeline = SwarmPipeline(roles, oracle=SqlOracle(), max_rounds=2)
        statuses = pipeline.prepare_cartridges(train_kwargs={})
        summary = [s.to_dict() for s in statuses]
        _write_json(out_dir / "train_cartridges.json", summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        if args.stage == "all":
            stage_eval(args, train_cfg=train_cfg)
        return 0
    if args.stage == "eval":
        ensure_data(data_dir, seed=args.seed)
        stage_eval(args, train_cfg=train_cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
