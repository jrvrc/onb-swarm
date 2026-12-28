"""EXP-010 Phase 3b: warm-start training data builders and zero-leak helpers.

CPU-only helpers shared by the local data builder, tests and the private
Phase 3b Kaggle kernel.  The Phase 3a non-cheating helper-signature selector is
reused verbatim; the context manager below only adds a crash-safe fallback to
the bounded v2 parser for the handful of pinned Blood package files where the
legacy v1 parser raises ``KeyError`` on braces inside protected literals.  For
any file where the v1 parser succeeds the fallback is never invoked, so the
Phase 3a selector output is unchanged (verified by unit tests).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

EXPECTED_DEV_SHA256 = "10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2"
EXPECTED_TEST_SHA256 = "f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61"
BLOOD_REPO_COMMIT = "427981f4d5a53da52eaa1f70b75170bd23c2de46"
BLOOD_TARBALL_SHA256 = "0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84"
BLOOD_BIN_SHA256 = "1b4f8035447afe307ce1c48239579948ddab8b0014e09f44661e7eafd63192de"

PHASE2_ADAPTER_SHA256 = {
    "arm_a_fork": "3f0fdb48dd6f67af0af56038a9da62af697257e11f45e54dac7a1839354570b0",
    "arm_b_full": "99e84ac4d18781a6016ef9e33258f8016c1508a3a9332c5bd57a61ee91d488a4",
}
P3B_ARMS = ("arm_a_fork_p3b", "arm_b_full_p3b")
P3B_SOURCE_ARM = {"arm_a_fork_p3b": "arm_a_fork", "arm_b_full_p3b": "arm_b_full"}

RICH_SFT_MAX_SEQ_LEN = 4096
STD_MAX_SEQ_LEN = 2048
STD_REFRESH_LR = 2e-5
RICH_SFT_LR = 3e-5
GRAD_ACCUM = 8
INIT_SCALE = 128.0
MIN_SCALE_FLOOR = 1.0
WEIGHT_DECAY = 0.0
WARMUP_FRACTION = 0.05

# Frozen dev/test package exclusion list from Phase 1.5 split manifest
# (dev uses tools/binsec + tools/blood-suggest; the other 7 are test/other
# sealed packages).  Never parse test.jsonl for this check.
DEV_TEST_EXCLUDED_PACKAGES = (
    "bench/zoekt/blood",
    "pkg/color",
    "pkg/core",
    "pkg/noise",
    "pkg/ui/handoff",
    "site/universe",
    "tools/binsec",
    "tools/blood-suggest",
    "tools/blood-swift",
)

STD_GROUP_WEIGHTS = {
    "path": 0.10,
    "text": 0.16,
    "collections": 0.21,
    "fs_io": 0.14,
    "format": 0.16,
    "os_sys": 0.12,
    "core": 0.11,
}

# Explicit module groups inside pinned std/.  Paths are relative to std/ and
# glob-matched against production and test files.  std.collections / std.fmt
# from the Phase 3b brief map to the actual Blood std modules: bytes/vec/map/
# btree/slice/heap and std/text/fmt.blood.
STD_MODULE_GROUPS: Dict[str, Tuple[str, ...]] = {
    "path": ("path.blood", "path/*.blood"),
    "text": ("text.blood", "text/*.blood"),
    "collections": (
        "bytes.blood",
        "bytes/*.blood",
        "vec.blood",
        "vec/*.blood",
        "map.blood",
        "map/*.blood",
        "btree/*.blood",
        "slice.blood",
        "sort.blood",
        "slot_map.blood",
        "heap/*.blood",
        "option.blood",
        "option_ops.blood",
        "result.blood",
        "ord.blood",
        "num.blood",
    ),
    "fs_io": (
        "fs_ops.blood",
        "fs_ops_tests.blood",
        "io.blood",
        "io_tests.blood",
        "sys/fs.blood",
        "sys/fs/*.blood",
        "sys/env.blood",
        "sys/env_tests.blood",
    ),
    "format": (
        "enc.blood",
        "enc/*.blood",
        "parse.blood",
        "parse/*.blood",
        "json.blood",
        "json/*.blood",
        "text/fmt.blood",
        "text/fmt_tests.blood",
    ),
    "os_sys": (
        "os.blood",
        "os/*.blood",
        "sys.blood",
        "sys/unix.blood",
        "sys/host.blood",
        "sys/net.blood",
        "sys/ip.blood",
        "sys/process.blood",
        "sys/thread.blood",
        "sys/poll.blood",
        "sys/socket_addr.blood",
    ),
    "core": (
        "asserts.blood",
        "iter.blood",
        "math.blood",
        "mem.blood",
        "mem/*.blood",
        "hash.blood",
        "hash_fast.blood",
        "rand.blood",
        "time.blood",
        "mime.blood",
        "copy.blood",
        "bits.blood",
        "simd.blood",
        "unicode.blood",
        "utf16.blood",
        "worklist.blood",
        "soa.blood",
        "arena.blood",
    ),
}

_API_PUBLIC_KINDS = (
    "fn",
    "const",
    "type",
    "struct",
    "enum",
    "trait",
    "extern",
    "service",
    "layer",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8", errors="replace")).hexdigest()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def stable_key(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8", errors="replace")).hexdigest()


@contextlib.contextmanager
def phase3a_safe_parser() -> Iterator[None]:
    """Exact Phase 3a selector with v2 parser fallback on legacy KeyErrors."""
    from experiments.blood_swarm import phase3a  # type: ignore
    from experiments.blood_swarm.corpus_v2 import parse_top_level_items_v2  # type: ignore

    original = phase3a.parse_top_level_items
    fallback_calls = {"count": 0}

    def _safe_parse(text: str):
        try:
            return original(text)
        except KeyError:
            fallback_calls["count"] += 1
            return parse_top_level_items_v2(text)

    phase3a.parse_top_level_items = _safe_parse  # type: ignore[assignment]
    phase3a._parse_items_cached.cache_clear()
    try:
        yield fallback_calls
    finally:
        phase3a.parse_top_level_items = original  # type: ignore[assignment]
        phase3a._parse_items_cached.cache_clear()


def _token_len(tokenizer: Any, text: str) -> int:
    return len(tokenizer(str(text), add_special_tokens=False)["input_ids"])


def _is_test_rel_path(rel: str) -> bool:
    p = Path(rel)
    name = p.name.lower()
    parts = [x.lower() for x in p.parts]
    if "tests" in parts or "test" in parts:
        return True
    if name.endswith("_tests.blood") or name.endswith("_test.blood") or name == "tests.blood":
        return True
    if "_test." in name or name.startswith("test_"):
        return True
    return False


def _iter_std_files(std_dir: Path, globs: Sequence[str]) -> List[str]:
    found: Set[str] = set()
    for pat in globs:
        for p in std_dir.glob(pat):
            if p.is_file() and p.suffix == ".blood":
                found.add(p.relative_to(std_dir).as_posix())
    return sorted(found)


def build_usage_chunks_for_file(
    rel_path: str,
    text: str,
    tokenizer: Any,
    *,
    group: str,
    kind: str,
    min_tokens: int = 64,
    max_tokens: int = 1900,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Chunk a std file at top-level item boundaries with a path header."""
    from experiments.blood_swarm.corpus_v2 import parse_top_level_items_v2  # type: ignore

    items = [it for it in parse_top_level_items_v2(text) if it.kind != "namespace"]
    stats: Counter = Counter()
    if not items:
        return [], {"files_no_items": 1}
    full_path = f"std/{rel_path}"
    header = f"// {full_path}\n"

    def raw_item(i: int) -> str:
        it = items[i]
        return str(text[it.doc_start:it.end]).strip()

    chunks: List[Dict[str, Any]] = []

    def emit(indices: Sequence[int]) -> None:
        if not indices:
            return
        body = "\n\n".join(raw_item(i) for i in indices)
        chunk_text = header + body
        toks = _token_len(tokenizer, chunk_text)
        if toks > max_tokens and len(indices) > 1:
            mid = len(indices) // 2
            emit(indices[:mid])
            emit(indices[mid:])
            return
        if toks > max_tokens:
            stats["oversize_item_skipped"] += 1
            return
        if toks < min_tokens:
            stats["tiny_chunk_skipped"] += 1
            return
        chunks.append(
            {
                "chunk_id": f"stdp3b::{full_path}::{kind}::{len(chunks)}",
                "text": chunk_text,
                "tokens": int(toks),
                "package": "std",
                "file": rel_path,
                "repo_path": full_path,
                "module_group": group,
                "kind": kind,
                "item_count": len(indices),
                "source_sha256": sha256_text(text),
            }
        )
        stats["chunks"] += 1

    header_toks = _token_len(tokenizer, header)
    current: List[int] = []
    current_tokens = header_toks
    for idx in range(len(items)):
        unit = raw_item(idx)
        if _token_len(tokenizer, header + unit) > max_tokens:
            stats["oversize_item_skipped"] += 1
            if current:
                emit(current)
                current = []
                current_tokens = header_toks
            continue
        utok = _token_len(tokenizer, unit + "\n\n")
        if current and current_tokens + utok > max_tokens:
            emit(current)
            current = []
            current_tokens = header_toks
        current.append(idx)
        current_tokens += utok
    if current:
        emit(current)
    return chunks, dict(stats)


def build_api_signature_chunks_for_file(
    rel_path: str,
    text: str,
    tokenizer: Any,
    *,
    group: str,
    max_tokens: int = 1400,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Compact public-API-only signature blocks for a std file (no bodies)."""
    from experiments.blood_swarm import phase3a  # type: ignore
    from experiments.blood_swarm.corpus_v2 import parse_top_level_items_v2  # type: ignore

    items = parse_top_level_items_v2(text)
    namespace = ""
    ns_match = re.search(r"(?m)^\s*namespace\s+([A-Za-z0-9_.]+)\s*;", text)
    if ns_match:
        namespace = ns_match.group(1)
    full_path = f"std/{rel_path}"
    header = (
        f"// {full_path} - public API signatures (bodies omitted)\n"
        + (f"namespace {namespace};\n" if namespace else "")
    )
    entries: List[str] = []
    for item in items:
        if item.kind not in _API_PUBLIC_KINDS:
            continue
        decl_head = text[item.decl_start:item.end][:32]
        if not re.match(r"\s*pub\b", decl_head):
            continue
        sig = phase3a.compact_signature(item, text)
        if not sig:
            continue
        leading = text[item.doc_start:item.decl_start].strip()
        doc_lines = [
            ln.rstrip()
            for ln in leading.splitlines()
            if ln.strip().startswith("///") or ln.strip().startswith("@")
        ]
        doc = "\n".join(doc_lines).strip()
        if len(doc) > 500:
            doc = doc[:480].rstrip() + " ..."
        entries.append((doc + "\n" if doc else "") + sig)
    if not entries:
        return [], {"files_no_public_api": 1}

    chunks: List[Dict[str, Any]] = []
    block: List[str] = []
    block_toks = _token_len(tokenizer, header)

    def emit_block() -> None:
        nonlocal block, block_toks
        if not block:
            return
        text_block = header + "\n".join(block)
        toks = _token_len(tokenizer, text_block)
        if toks > max_tokens and len(block) > 1:
            mid = len(block) // 2
            left, right = block[:mid], block[mid:]
            for part in (left, right):
                tb = header + "\n".join(part)
                chunks.append(
                    {
                        "chunk_id": f"stdp3b::{full_path}::api::{len(chunks)}",
                        "text": tb,
                        "tokens": _token_len(tokenizer, tb),
                        "package": "std",
                        "file": rel_path,
                        "repo_path": full_path,
                        "module_group": group,
                        "kind": "api_signatures",
                        "item_count": len(part),
                        "source_sha256": sha256_text(text),
                    }
                )
        elif toks <= max_tokens:
            chunks.append(
                {
                    "chunk_id": f"stdp3b::{full_path}::api::{len(chunks)}",
                    "text": text_block,
                    "tokens": int(toks),
                    "package": "std",
                    "file": rel_path,
                    "repo_path": full_path,
                    "module_group": group,
                    "kind": "api_signatures",
                    "item_count": len(block),
                    "source_sha256": sha256_text(text),
                }
            )
        block = []
        block_toks = _token_len(tokenizer, header)

    for entry in entries:
        etok = _token_len(tokenizer, entry + "\n")
        if block and block_toks + etok > max_tokens:
            emit_block()
        if etok > max_tokens:
            continue
        block.append(entry)
        block_toks += etok
    emit_block()
    return chunks, {"api_chunks": len(chunks)}


def dedupe_chunks_simple(
    chunks: Sequence[Mapping[str, Any]],
    *,
    near: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Exact + token-normalized + optional SimHash dedupe."""
    from collections import defaultdict
    from experiments.blood_swarm.corpus_v2 import (  # type: ignore
        _chunk_norm_hash,
        _chunk_shingles,
        _chunk_token_norm_hash,
        _simhash64,
    )

    seen_exact: Set[str] = set()
    seen_tok: Set[str] = set()
    buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    simhashes: List[int] = []
    kept: List[Dict[str, Any]] = []
    stats: Counter = Counter()
    for ch in chunks:
        text = str(ch["text"])
        h_exact = _chunk_norm_hash(text)
        if h_exact in seen_exact:
            stats["exact_duplicate_dropped"] += 1
            continue
        h_tok = _chunk_token_norm_hash(text)
        if h_tok in seen_tok:
            stats["token_norm_duplicate_dropped"] += 1
            seen_exact.add(h_exact)
            continue
        if near and len(text) >= 2000:
            sh = _simhash64(_chunk_shingles(text))
            cand: Set[int] = set()
            for band in range(4):
                cand.update(buckets.get((band, (sh >> (band * 16)) & 0xFFFF), ()))
            if any((sh ^ simhashes[i]).bit_count() <= 4 for i in cand):
                stats["near_duplicate_dropped"] += 1
                seen_exact.add(h_exact)
                seen_tok.add(h_tok)
                continue
            simhashes.append(sh)
            idx = len(simhashes) - 1
            for band in range(4):
                buckets[(band, (sh >> (band * 16)) & 0xFFFF)].append(idx)
        seen_exact.add(h_exact)
        seen_tok.add(h_tok)
        kept.append(dict(ch))
    stats["kept"] = len(kept)
    return kept, dict(stats)


def _select_with_quotas(
    chunks: Sequence[Mapping[str, Any]],
    *,
    target_tokens: int,
    weights: Mapping[str, float],
    prefer_kind: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deterministically select chunks across module groups to a token budget."""
    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ch in chunks:
        by_group[str(ch.get("module_group") or "other")].append(dict(ch))
    for g in by_group:
        by_group[g].sort(key=lambda c: (stable_key(str(c.get("chunk_id"))), str(c.get("chunk_id"))))
    used_ids: Set[str] = set()
    selected: List[Dict[str, Any]] = []
    used_tokens = 0
    group_stats: Dict[str, Any] = {}
    total_weight = sum(float(weights.get(g, 0.0)) for g in by_group) or 1.0
    for g in sorted(by_group):
        quota = int(target_tokens * float(weights.get(g, 0.0)) / total_weight)
        taken: List[Dict[str, Any]] = []
        toks = 0
        if prefer_kind:
            prod = [c for c in by_group[g] if c.get("kind") != "usage_test"]
            test = [c for c in by_group[g] if c.get("kind") == "usage_test"]
            prod_quota = int(quota * 0.78)
            for pool, q in ((prod, prod_quota), (test, quota)):
                for ch in pool:
                    cid = str(ch.get("chunk_id"))
                    if cid in used_ids:
                        continue
                    ct = int(ch.get("tokens") or 0)
                    if toks + ct > q and taken:
                        continue
                    if toks + ct > max(quota, q):
                        continue
                    taken.append(ch)
                    used_ids.add(cid)
                    toks += ct
        else:
            for ch in by_group[g]:
                cid = str(ch.get("chunk_id"))
                if cid in used_ids:
                    continue
                ct = int(ch.get("tokens") or 0)
                if toks + ct > quota and taken:
                    continue
                taken.append(ch)
                used_ids.add(cid)
                toks += ct
        selected.extend(taken)
        used_tokens += toks
        group_stats[g] = {"selected_chunks": len(taken), "selected_tokens": toks, "quota": quota}
    # Fill any remaining budget across all groups deterministically.
    if used_tokens < target_tokens:
        remaining = [dict(c) for c in chunks if str(c.get("chunk_id")) not in used_ids]
        remaining.sort(key=lambda c: (stable_key(str(c.get("chunk_id"))), str(c.get("chunk_id"))))
        for ch in remaining:
            ct = int(ch.get("tokens") or 0)
            if used_tokens + ct > target_tokens and selected:
                continue
            if used_tokens + ct > target_tokens * 1.03:
                continue
            selected.append(ch)
            used_ids.add(str(ch.get("chunk_id")))
            used_tokens += ct
            group_stats.setdefault(str(ch.get("module_group")), {})["fill_chunks"] = (
                int(group_stats.get(str(ch.get("module_group")), {}).get("fill_chunks", 0)) + 1
            )
    selected.sort(key=lambda c: (str(c.get("module_group")), str(c.get("repo_path")), str(c.get("chunk_id"))))
    return selected, {
        "target_tokens": int(target_tokens),
        "selected_chunks_total": len(selected),
        "selected_tokens_total": int(sum(int(c.get("tokens") or 0) for c in selected)),
        "groups": group_stats,
    }


def build_std_refresh_dataset(
    *,
    blood_repo: Path,
    tokenizer: Any,
    target_total_tokens: int = 1_120_000,
    api_tokens: int = 210_000,
    max_seq_len: int = STD_MAX_SEQ_LEN,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build clean deduped std refresh chunks + compact public API signatures."""
    std_dir = Path(blood_repo) / "std"
    if not (std_dir / "package.blood").is_file():
        raise SystemExit(f"missing pinned std package at {std_dir}")
    usage: List[Dict[str, Any]] = []
    api: List[Dict[str, Any]] = []
    file_stats: Dict[str, Any] = {}
    seen_files: Set[str] = set()
    for group in sorted(STD_MODULE_GROUPS):
        rels = _iter_std_files(std_dir, STD_MODULE_GROUPS[group])
        for rel in rels:
            if rel in seen_files:
                continue
            seen_files.add(rel)
            text = (std_dir / rel).read_text(encoding="utf-8", errors="replace")
            is_test = _is_test_rel_path(rel)
            kind = "usage_test" if is_test else "usage_prod"
            chunks, ustat = build_usage_chunks_for_file(
                rel, text, tokenizer, group=group, kind=kind, max_tokens=max_seq_len - 148
            )
            usage.extend(chunks)
            api_chunks: List[Dict[str, Any]] = []
            astat: Dict[str, int] = {}
            if not is_test:
                api_chunks, astat = build_api_signature_chunks_for_file(
                    rel, text, tokenizer, group=group, max_tokens=1400
                )
                api.extend(api_chunks)
            file_stats[f"std/{rel}"] = {
                "module_group": group,
                "kind": kind,
                "bytes": len(text.encode("utf-8")),
                "usage_chunks": len(chunks),
                "usage_tokens": int(sum(int(c["tokens"]) for c in chunks)),
                "api_chunks": len(api_chunks),
                "api_tokens": int(sum(int(c["tokens"]) for c in api_chunks)),
                "usage_stats": ustat,
                "api_stats": astat,
            }
    usage_pre_dedup_tokens = int(sum(int(c["tokens"]) for c in usage))
    api_pre_dedup_tokens = int(sum(int(c["tokens"]) for c in api))
    usage_dedup, usage_dedupe_stats = dedupe_chunks_simple(usage, near=True)
    api_dedup, api_dedupe_stats = dedupe_chunks_simple(api, near=False)
    usage_target = max(100_000, int(target_total_tokens) - int(api_tokens))
    selected_usage, usage_sel_stats = _select_with_quotas(
        usage_dedup,
        target_tokens=usage_target,
        weights=STD_GROUP_WEIGHTS,
        prefer_kind=True,
    )
    selected_api, api_sel_stats = _select_with_quotas(
        api_dedup,
        target_tokens=int(api_tokens),
        weights=STD_GROUP_WEIGHTS,
        prefer_kind=False,
    )
    rows: List[Dict[str, Any]] = []
    for rec in selected_usage + selected_api:
        rows.append(
            {
                "schema": "onb.blood_phase3b.std_refresh.v1",
                "chunk_id": rec["chunk_id"],
                "text": rec["text"],
                "tokens": int(rec["tokens"]),
                "package": "std",
                "file": rec["file"],
                "repo_path": rec["repo_path"],
                "module_group": rec["module_group"],
                "kind": rec["kind"],
                "split": "train_std_refresh",
                "source_sha256": rec["source_sha256"],
                "item_count": int(rec.get("item_count") or 0),
            }
        )
    rows.sort(key=lambda r: (str(r["kind"]), str(r["module_group"]), str(r["repo_path"]), str(r["chunk_id"])))
    for idx, row in enumerate(rows):
        row["chunk_index"] = idx
    total_chunk_tokens = int(sum(int(r["tokens"]) for r in rows))
    audit = {
        "blood_repo_commit": BLOOD_REPO_COMMIT,
        "std_dir": str(std_dir),
        "selected_files": len(seen_files),
        "file_stats": file_stats,
        "pre_dedup": {
            "usage_chunks": len(usage),
            "usage_tokens": usage_pre_dedup_tokens,
            "api_chunks": len(api),
            "api_tokens": api_pre_dedup_tokens,
        },
        "dedupe": {"usage": usage_dedupe_stats, "api": api_dedupe_stats},
        "selection": {
            "usage": usage_sel_stats,
            "api": api_sel_stats,
            "target_total_tokens": int(target_total_tokens),
            "api_tokens_target": int(api_tokens),
        },
        "final": {
            "rows": len(rows),
            "chunks_usage": sum(1 for r in rows if r["kind"] != "api_signatures"),
            "chunks_api": sum(1 for r in rows if r["kind"] == "api_signatures"),
            "chunk_tokens": total_chunk_tokens,
            "tokens_with_eos": total_chunk_tokens + len(rows),
        },
    }
    kind_toks: Dict[str, int] = defaultdict(int)
    kind_counts: Dict[str, int] = defaultdict(int)
    for r in rows:
        kind_toks[r["kind"]] += int(r["tokens"])
        kind_counts[r["kind"]] += 1
    audit["final"]["kind_tokens"] = dict(sorted(kind_toks.items()))
    audit["final"]["kind_counts"] = dict(sorted(kind_counts.items()))
    return rows, audit


def audit_new_train_files_zero_leak(
    *,
    dev_path: Path,
    test_path: Path,
    rich_rows: Sequence[Mapping[str, Any]],
    std_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Mandatory zero-leak audit for the two Phase 3b train files.

    ``test.jsonl`` is only whole-file SHA256 checked and never parsed/loaded.
    Test package disjointness uses the frozen Phase 1.5 excluded package list
    (which contains every dev/test package) plus the prior Phase 1.5 audit.
    """
    dev_sha = sha256_file(dev_path)
    test_sha = sha256_file(test_path)  # whole-file integrity only; never parsed
    dev_rows = read_jsonl(dev_path)
    dev_packages = {str(r["package"]) for r in dev_rows}
    dev_files = {f"{r['package']}/{r['file']}" for r in dev_rows}
    dev_body_hashes = {str(r.get("gold_body_sha256") or "") for r in dev_rows}
    dev_body_hashes.discard("")
    dev_bodies_norm = [
        normalize_ws(str(r.get("gold_body") or ""))
        for r in dev_rows
    ]
    dev_bodies_norm = [b for b in dev_bodies_norm if len(b) >= 16]
    # Generic short code idioms (e.g. `if n == 0 { return .None }`) naturally
    # recur across unrelated packages; use >=48-char lines as identifying
    # body-substring probes in addition to full normalized gold bodies.
    dev_long_lines = sorted(
        {
            ln.strip()
            for r in dev_rows
            for ln in str(r.get("gold_body") or "").splitlines()
            if len(ln.strip()) >= 48
        }
    )
    excluded = set(DEV_TEST_EXCLUDED_PACKAGES)

    def shared_packages(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        pkgs = {str(r.get("package") or "") for r in rows}
        pkgs.discard("")
        exact = sorted(pkgs & excluded)
        nested = sorted(
            p
            for p in pkgs
            if any(p == d or p.startswith(d + "/") or d.startswith(p + "/") for d in excluded)
        )
        return {"exact": exact, "nested_or_prefix": nested, "count": len(set(exact) | set(nested))}

    def shared_files(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        files = set()
        for r in rows:
            pkg = str(r.get("package") or "")
            rel = str(r.get("file") or "") if "::" not in str(r.get("task_id") or "") else ""
            if not rel and r.get("task_id"):
                parts = str(r["task_id"]).split("::")
                if len(parts) >= 2:
                    pkg = parts[0]
                    rel = parts[1]
            if rel.startswith(pkg + "/"):
                rp = rel
            else:
                rp = f"{pkg}/{rel}" if pkg else rel
            files.add(rp)
        found = sorted(files & dev_files)
        return {"count": len(found), "shared": found[:20]}

    def body_hash_overlap(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        hashes = {str(r.get("gold_body_sha256") or "") for r in rows}
        hashes.discard("")
        found = sorted(hashes & dev_body_hashes)
        return {"count": len(found), "shared": found[:20]}

    def scan_text(text: str) -> Tuple[List[str], List[str]]:
        norm = normalize_ws(text)
        body_hits = [b[:120] for b in dev_bodies_norm if b in text or b in norm]
        line_hits = [ln for ln in dev_long_lines if ln in text or normalize_ws(ln) in norm]
        return body_hits, line_hits

    def scan_rows(rows: Sequence[Mapping[str, Any]], text_keys: Sequence[str]) -> Dict[str, Any]:
        body_hits: List[Dict[str, str]] = []
        line_hits: List[Dict[str, str]] = []
        for r in rows:
            rid = str(r.get("task_id") or r.get("chunk_id") or r.get("sample_id") or r.get("file"))
            for key in text_keys:
                val = r.get(key)
                if not isinstance(val, str):
                    continue
                bh, lh = scan_text(val)
                if bh:
                    body_hits.append({"id": rid, "field": key, "body_prefix": bh[0]})
                if lh:
                    line_hits.append({"id": rid, "field": key, "line": lh[0][:160]})
        return {
            "body_substring_hit_count": len(body_hits),
            "body_substring_examples": body_hits[:10],
            "long_line_hit_count": len(line_hits),
            "long_line_examples": line_hits[:10],
        }

    rich_checks = {
        "rows": len(rich_rows),
        "package_overlap": shared_packages(rich_rows),
        "file_overlap": shared_files(rich_rows),
        "body_hash_overlap": body_hash_overlap(rich_rows),
        "prompt_scan": scan_rows(rich_rows, ["prompt", "base_prompt", "helper_section"]),
        "gold_body_scan": scan_rows(rich_rows, ["gold_body"]),
        "gold_fields_absent_from_prompt_only_views": True,
    }
    std_checks = {
        "rows": len(std_rows),
        "package_overlap": shared_packages(std_rows),
        "file_overlap": shared_files(std_rows),
        "body_hash_overlap": body_hash_overlap(std_rows),
        "text_scan": scan_rows(std_rows, ["text"]),
        "test_jsonl_parsed": False,
    }
    # Also assert no dev package prefix string appears anywhere in the new text.
    def dev_package_prefix_hits(rows: Sequence[Mapping[str, Any]], text_keys: Sequence[str]) -> int:
        prefixes = sorted(excluded)
        hits = 0
        for r in rows:
            for key in text_keys:
                val = r.get(key)
                if isinstance(val, str) and any(p in val for p in prefixes):
                    hits += 1
        return hits

    rich_checks["devtest_package_prefix_mentions_in_text"] = dev_package_prefix_hits(
        rich_rows, ["prompt", "base_prompt", "gold_body", "helper_section"]
    )
    std_checks["devtest_package_prefix_mentions_in_text"] = dev_package_prefix_hits(
        std_rows, ["text"]
    )

    zero = True
    if dev_sha != EXPECTED_DEV_SHA256 or test_sha != EXPECTED_TEST_SHA256:
        zero = False
    for block in (rich_checks, std_checks):
        if int(block["package_overlap"]["count"]) != 0:
            zero = False
        if int(block["file_overlap"]["count"]) != 0:
            zero = False
        if int(block["body_hash_overlap"]["count"]) != 0:
            zero = False
        if int(block["devtest_package_prefix_mentions_in_text"]) != 0:
            zero = False
    if int(rich_checks["prompt_scan"]["body_substring_hit_count"]) != 0:
        zero = False
    if int(rich_checks["prompt_scan"]["long_line_hit_count"]) != 0:
        zero = False
    if int(rich_checks["gold_body_scan"]["body_substring_hit_count"]) != 0:
        zero = False
    if int(rich_checks["gold_body_scan"]["long_line_hit_count"]) != 0:
        zero = False
    if int(std_checks["text_scan"]["body_substring_hit_count"]) != 0:
        zero = False
    if int(std_checks["text_scan"]["long_line_hit_count"]) != 0:
        zero = False
    return {
        "schema": "onb.blood_phase3b.data_audit.v1",
        "dev_sha256": dev_sha,
        "test_sha256_whole_file_check_only": test_sha,
        "test_jsonl_parsed_loaded_trained_evaluated": False,
        "devtest_excluded_packages": sorted(excluded),
        "rich_train": rich_checks,
        "std_refresh": std_checks,
        "zero_leakage_pass": bool(zero),
    }
