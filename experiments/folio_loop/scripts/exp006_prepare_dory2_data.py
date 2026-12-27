#!/usr/bin/env python
"""EXP-006 Step 4.2: prepare Dory2-formatted FOLIO training JSONLs (CPU, $0).

Renders the existing zero-leakage EXP-003 train/dev Formalizer items and
Inverse Verifier pairs through the official Dory2 ChatML template with
``enable_thinking=False`` (``<think></think>``), serializes compact JSONL files
with tokenized prompt/target ids, and independently asserts zero validation
overlap (normalized sentences, story ids, prompt text).

No Modal jobs, no GPU, no weight download; reads only cached tokenizer/config
metadata and checked-in EXP-003 data.
"""

from __future__ import annotations

import collections
import glob
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

try:
    REPO_ROOT = Path(__file__).resolve().parents[3]
    if not (REPO_ROOT / "experiments").is_dir():
        raise IndexError
except (IndexError, OSError):
    REPO_ROOT = Path.cwd()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from experiments.folio_loop.folio_data import (  # noqa: E402
    formalizer_prompt,
    norm_text,
    verifier_prompt_linear,
)
from onb_swarm.dory2_fork import (  # noqa: E402
    DORY2_MODEL_ID,
    DORY2_WEIGHT_LICENSE,
    dory2_chat_template_contract,
    render_dory2_chat_prompt,
)
from onb_swarm.fol_compiler import ast_to_json, build_fol_ast_schema  # noqa: E402

EXP = REPO_ROOT / "experiments" / "folio_loop"
DATA = EXP / "data"
MODEL_CACHE_GLOB = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
    / "snapshots"
    / "*"
)
POLICY_PATH = EXP / "policy" / "folio_policy.db"
MAX_DEPTH = 6
MAX_QUANTIFIER_DEPTH = 3


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_info(path: Path) -> Dict[str, Any]:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return {
        "path": str(path.relative_to(REPO_ROOT)),
        "bytes": int(path.stat().st_size),
        "lines": sum(1 for _ in path.open("rb")),
        "sha256": h.hexdigest(),
    }


def _encode(tokenizer: Any, text: str, cache: Dict[str, Tuple[int, ...]]) -> List[int]:
    if text not in cache:
        enc = tokenizer(text, add_special_tokens=False)
        ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        cache[text] = tuple(int(x) for x in ids)
    return list(cache[text])


def _load_tokenizer() -> Tuple[Any, str]:
    from transformers import PreTrainedTokenizerFast

    snapshots = sorted(glob.glob(str(MODEL_CACHE_GLOB)))
    if not snapshots:
        raise FileNotFoundError(
            f"Dory2 tokenizer cache not found at {MODEL_CACHE_GLOB}; "
            "EXP-006 must remain CPU-only / no weight download"
        )
    model_dir = snapshots[0]
    tok = PreTrainedTokenizerFast.from_pretrained(model_dir, local_files_only=True)
    return tok, model_dir


def main() -> int:
    t0 = time.time()
    prepared = json.loads(
        (DATA / "exp003_prepared_v2.json").read_text(encoding="utf-8")
    )
    val_inputs = json.loads(
        (DATA / "exp003_validation_inputs.json").read_text(encoding="utf-8")
    )
    val_labels = json.loads(
        (DATA / "exp003_validation_labels.json").read_text(encoding="utf-8")
    )
    tokenizer, model_dir = _load_tokenizer()
    contract = dory2_chat_template_contract(tokenizer)
    assert contract["template_honors_enable_thinking"], "Dory2 template must honor enable_thinking"
    assert contract["false_has_empty_closed_think_block"], contract
    assert not contract["false_ends_with_open_think"], contract

    eos_id = int(
        tokenizer.eos_token_id
        if tokenizer.eos_token_id is not None
        else tokenizer.convert_tokens_to_ids("<|im_end|>")
    )
    encode_cache: Dict[str, Tuple[int, ...]] = {}

    val_story_ids = {int(r["story_id"]) for r in val_inputs}
    val_sentences: set = set()
    for r in val_inputs:
        val_sentences.add(norm_text(r["conclusion"]))
        for line in r["premises_lines"]:
            val_sentences.add(norm_text(line))
        val_sentences.add(norm_text(" ".join(r["premises_lines"])))
        val_sentences.add(norm_text(" ".join(r["premises_lines"]) + " " + r["conclusion"]))
    val_labels_norm = {norm_text(str(k)) for k in val_labels}
    val_prompt_norms: set = set()
    val_vocab_path = DATA / "exp005_dory2_vocab_k4.json"
    if val_vocab_path.is_file():
        val_per_story = json.loads(
            val_vocab_path.read_text(encoding="utf-8")
        ).get("per_story") or {}
        for r in val_inputs:
            sid = str(r["story_id"])
            vocab = (val_per_story.get(sid) or {}).get("vocab")
            if not vocab:
                continue
            for line in r["premises_lines"]:
                val_prompt_norms.add(norm_text(formalizer_prompt(line, vocab)))
            val_prompt_norms.add(
                norm_text(formalizer_prompt(r["conclusion"], vocab))
            )

    story_vocabs = prepared["story_vocabs"]
    schema_options = {
        "max_depth": MAX_DEPTH,
        "max_quantifier_depth": MAX_QUANTIFIER_DEPTH,
        "sort_keys": False,
        "property_order": "op_first",
    }
    schema_cache: Dict[str, Tuple[str, str]] = {}

    def _render(text: str) -> Tuple[str, List[int]]:
        rendered = render_dory2_chat_prompt(
            tokenizer, text, enable_thinking=False
        )
        ids = _encode(tokenizer, rendered, encode_cache)
        return rendered, ids

    def _write_formalizer(
        name: str, split: str, items: Sequence[Mapping[str, Any]]
    ) -> Dict[str, Any]:
        path = DATA / name
        prompt_tokens: List[int] = []
        target_tokens: List[int] = []
        sentence_hits = 0
        story_hits = 0
        prompt_hits = 0
        think_false_violations = 0
        seen_prompts = set()
        with path.open("w", encoding="utf-8") as fh:
            for idx, item in enumerate(items):
                sid = str(item["story_id"])
                vocab = story_vocabs[sid]
                sentence = str(item["sentence"])
                prompt = formalizer_prompt(sentence, vocab)
                rendered, prompt_ids = _render(prompt)
                target_text = ast_to_json(item["ast"])
                target_ids = _encode(tokenizer, target_text, encode_cache) + [eos_id]
                if sid not in schema_cache:
                    schema = build_fol_ast_schema(
                        vocab,
                        max_depth=MAX_DEPTH,
                        max_quantifier_depth=MAX_QUANTIFIER_DEPTH,
                    )
                    schema_text = json.dumps(
                        schema, sort_keys=False, separators=(",", ":")
                    )
                    schema_cache[sid] = (schema_text, _sha256_text(schema_text))
                schema_text, schema_sha = schema_cache[sid]
                row = {
                    "id": f"{split}_formalizer_{idx}",
                    "split": split,
                    "task": "formalizer_fol_ast",
                    "story_id": item["story_id"],
                    "kind": item["kind"],
                    "example_id": item.get("example_id"),
                    "sentence": sentence,
                    "prompt": prompt,
                    "prompt_rendered": rendered,
                    "prompt_ids": prompt_ids,
                    "target_text": target_text,
                    "target_ids": target_ids,
                    "eos_token_id": eos_id,
                    "enable_thinking": False,
                    "vocab": vocab,
                    "schema_options": schema_options,
                    "schema_sha256": schema_sha,
                }
                fh.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
                prompt_tokens.append(len(prompt_ids))
                target_tokens.append(len(target_ids))
                if norm_text(sentence) in val_sentences:
                    sentence_hits += 1
                if str(item["story_id"]) in {str(x) for x in val_story_ids}:
                    story_hits += 1
                if norm_text(prompt) in val_prompt_norms:
                    prompt_hits += 1
                if "<think>\n" in rendered[-20:] or rendered.rstrip().endswith("<think>"):
                    think_false_violations += 1
                seen_prompts.add(norm_text(prompt))
        return {
            "path": str(path.relative_to(REPO_ROOT)),
            "split": split,
            "n_items": len(items),
            "sentence_overlap_validation": sentence_hits,
            "story_id_overlap_validation": story_hits,
            "prompt_overlap_validation": prompt_hits,
            "enable_thinking_false_violations": think_false_violations,
            "unique_prompts": len(seen_prompts),
            "prompt_tokens": {
                "min": min(prompt_tokens) if prompt_tokens else 0,
                "mean": round(sum(prompt_tokens) / max(1, len(prompt_tokens)), 2),
                "max": max(prompt_tokens) if prompt_tokens else 0,
            },
            "target_tokens": {
                "min": min(target_tokens) if target_tokens else 0,
                "mean": round(sum(target_tokens) / max(1, len(target_tokens)), 2),
                "max": max(target_tokens) if target_tokens else 0,
            },
        }

    def _write_verifier(
        name: str, split: str, pairs: Sequence[Mapping[str, Any]]
    ) -> Dict[str, Any]:
        path = DATA / name
        prompt_tokens: List[int] = []
        target_tokens: List[int] = []
        sentence_hits = 0
        story_hits = 0
        prompt_hits = 0
        think_false_violations = 0
        label_counts: collections.Counter = collections.Counter()
        with path.open("w", encoding="utf-8") as fh:
            for idx, pair in enumerate(pairs):
                vocab = pair["vocab"]
                sentence = str(pair["sentence"])
                prompt = verifier_prompt_linear(sentence, vocab, pair["ast"])
                rendered, prompt_ids = _render(prompt)
                label = str(pair["label"]).upper()
                target_text = "YES" if label == "YES" else "NO"
                target_ids = _encode(tokenizer, target_text, encode_cache) + [eos_id]
                row = {
                    "id": f"{split}_verifier_{idx}",
                    "split": split,
                    "task": "inverse_verifier",
                    "story_id": pair["story_id"],
                    "sentence": sentence,
                    "vocab": vocab,
                    "ast": pair["ast"],
                    "label": target_text,
                    "label_id": 1 if target_text == "YES" else 0,
                    "prompt": prompt,
                    "prompt_rendered": rendered,
                    "prompt_ids": prompt_ids,
                    "target_text": target_text,
                    "target_ids": target_ids,
                    "eos_token_id": eos_id,
                    "enable_thinking": False,
                }
                fh.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
                prompt_tokens.append(len(prompt_ids))
                target_tokens.append(len(target_ids))
                label_counts[target_text] += 1
                if norm_text(sentence) in val_sentences:
                    sentence_hits += 1
                try:
                    if int(pair["story_id"]) in val_story_ids:
                        story_hits += 1
                except (TypeError, ValueError):
                    pass
                if norm_text(prompt) in val_prompt_norms:
                    prompt_hits += 1
                if "<think>\n" in rendered[-20:] or rendered.rstrip().endswith("<think>"):
                    think_false_violations += 1
        return {
            "path": str(path.relative_to(REPO_ROOT)),
            "split": split,
            "n_items": len(pairs),
            "label_counts": dict(label_counts),
            "sentence_overlap_validation": sentence_hits,
            "story_id_overlap_validation": story_hits,
            "prompt_overlap_validation": prompt_hits,
            "enable_thinking_false_violations": think_false_violations,
            "prompt_tokens": {
                "min": min(prompt_tokens) if prompt_tokens else 0,
                "mean": round(sum(prompt_tokens) / max(1, len(prompt_tokens)), 2),
                "max": max(prompt_tokens) if prompt_tokens else 0,
            },
            "target_tokens": {
                "min": min(target_tokens) if target_tokens else 0,
                "mean": round(sum(target_tokens) / max(1, len(target_tokens)), 2),
                "max": max(target_tokens) if target_tokens else 0,
            },
        }

    formalizer_train = _write_formalizer(
        "exp006_dory2_formalizer_train.jsonl", "train", prepared["train_items"]
    )
    formalizer_dev = _write_formalizer(
        "exp006_dory2_formalizer_dev.jsonl", "dev_val", prepared["dev_items"]
    )
    verifier_train = _write_verifier(
        "exp006_dory2_verifier_train.jsonl",
        "train",
        prepared["verifier_train_pairs"],
    )
    verifier_dev = _write_verifier(
        "exp006_dory2_verifier_dev.jsonl",
        "dev_val",
        prepared["verifier_dev_pairs"],
    )
    files = {}
    for rel in (
        "exp006_dory2_formalizer_train.jsonl",
        "exp006_dory2_formalizer_dev.jsonl",
        "exp006_dory2_verifier_train.jsonl",
        "exp006_dory2_verifier_dev.jsonl",
    ):
        info = _file_info(DATA / rel)
        files[rel] = info
        assert info["bytes"] > 0 and info["lines"] > 0

    leak_totals = {
        "sentence_overlap_validation": sum(
            block["sentence_overlap_validation"]
            for block in (formalizer_train, formalizer_dev, verifier_train, verifier_dev)
        ),
        "story_id_overlap_validation": sum(
            block["story_id_overlap_validation"]
            for block in (formalizer_train, formalizer_dev, verifier_train, verifier_dev)
        ),
        "prompt_overlap_validation": sum(
            block["prompt_overlap_validation"]
            for block in (formalizer_train, formalizer_dev, verifier_train, verifier_dev)
        ),
        "enable_thinking_false_violations": sum(
            block["enable_thinking_false_violations"]
            for block in (formalizer_train, formalizer_dev, verifier_train, verifier_dev)
        ),
    }
    assert all(v == 0 for v in leak_totals.values()), leak_totals

    # Inspect one rendered example to verify the closed empty think block.
    first_formalizer = json.loads(
        (
            DATA / "exp006_dory2_formalizer_train.jsonl"
        ).read_text(encoding="utf-8").splitlines()[0]
    )
    first_verifier = json.loads(
        (
            DATA / "exp006_dory2_verifier_train.jsonl"
        ).read_text(encoding="utf-8").splitlines()[0]
    )
    stats = {
        "schema": "onb.folio_exp006_dory2_data_prep.v1",
        "exp": "EXP-006",
        "step": "step4_2_dory2_training_jsonl_prep",
        "modal_spend_usd": 0.0,
        "gpu_used": False,
        "model_id": DORY2_MODEL_ID,
        "weight_license": DORY2_WEIGHT_LICENSE,
        "tokenizer_local_dir": model_dir,
        "tokenizer_loaded_local_files_only": True,
        "weights_downloaded": False,
        "enable_thinking": False,
        "chat_template_contract": {
            k: v for k, v in contract.items() if "rendered" not in k
        },
        "eos_token_id": eos_id,
        "schema_options": schema_options,
        "files": files,
        "formalizer": {
            "train": formalizer_train,
            "dev_val": formalizer_dev,
        },
        "verifier": {
            "train": verifier_train,
            "dev_val": verifier_dev,
        },
        "leak_checks": leak_totals,
        "zero_validation_overlap": all(v == 0 for v in leak_totals.values()),
        "examples": {
            "formalizer_first": {
                "id": first_formalizer["id"],
                "story_id": first_formalizer["story_id"],
                "sentence": first_formalizer["sentence"],
                "target_text": first_formalizer["target_text"],
                "prompt_rendered_tail": first_formalizer["prompt_rendered"][-180:],
                "prompt_token_count": len(first_formalizer["prompt_ids"]),
            },
            "verifier_first": {
                "id": first_verifier["id"],
                "label": first_verifier["label"],
                "target_text": first_verifier["target_text"],
                "prompt_rendered_tail": first_verifier["prompt_rendered"][-180:],
                "prompt_token_count": len(first_verifier["prompt_ids"]),
            },
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    stats_path = DATA / "exp006_dory2_prepare_stats.json"
    stats_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "written": str(stats_path),
                "files": files,
                "leak_checks": leak_totals,
                "elapsed_sec": stats["elapsed_sec"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
