#!/usr/bin/env python3
"""EXP-003 CPU benchmark: arity/scope XGrammar schema compile latency."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb_swarm.fol_compiler import build_fol_ast_schema  # noqa: E402


def main() -> None:
    data = json.loads(
        (REPO_ROOT / "experiments/folio_loop/data/exp003_prepared_v2.json").read_text()
    )
    vocabs = list(data["story_vocabs"].values())
    # Pick largest and a spread of stories by predicate count.
    vocabs_sorted = sorted(vocabs, key=lambda v: (len(v["predicates"]), len(v["constants"])))
    sample = []
    for idx in [0, len(vocabs_sorted) // 4, len(vocabs_sorted) // 2, 3 * len(vocabs_sorted) // 4, -1]:
        sample.append(vocabs_sorted[idx])
    sample.extend(vocabs_sorted[-15:-5])
    times = []
    builtin_ms = []
    out = []
    try:
        from transformers import AutoTokenizer
        import xgrammar as xgr

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
        tok_info = xgr.TokenizerInfo.from_huggingface(tok)
        for v in sample:
            schema = build_fol_ast_schema(v, max_depth=6, max_quantifier_depth=3)
            schema_text = json.dumps(schema, sort_keys=False, separators=(",", ":"))
            t0 = time.perf_counter()
            compiler = xgr.GrammarCompiler(tok_info)
            compiled = compiler.compile_json_schema(
                schema_text, any_whitespace=False, separators=(",", ":")
            )
            ms = (time.perf_counter() - t0) * 1000.0
            matcher = xgr.GrammarMatcher(compiled)
            times.append(ms)
            out.append(
                {
                    "predicates": len(v["predicates"]),
                    "constants": len(v["constants"]),
                    "schema_bytes": len(schema_text),
                    "compile_ms": round(ms, 2),
                }
            )
            del matcher, compiled
        # Builtin schema prefix grammar construction timing as fallback metric.
        from onb.backends.constrained_json import JSONSchemaPrefixGrammar

        for v in sample:
            schema = build_fol_ast_schema(v, max_depth=6, max_quantifier_depth=3)
            t0 = time.perf_counter()
            JSONSchemaPrefixGrammar(schema)
            builtin_ms.append((time.perf_counter() - t0) * 1000.0)
        result = {
            "schema": "onb.exp003_schema_benchmark.v1",
            "xgrammar_available": True,
            "n_schemas": len(times),
            "compile_ms_mean": round(statistics.mean(times), 2),
            "compile_ms_median": round(statistics.median(times), 2),
            "compile_ms_max": round(max(times), 2),
            "compile_ms_min": round(min(times), 2),
            "builtin_grammar_ms_mean": round(statistics.mean(builtin_ms), 2),
            "under_50ms": bool(max(times) < 50.0),
            "per_story": out,
        }
    except Exception as exc:
        result = {
            "schema": "onb.exp003_schema_benchmark.v1",
            "xgrammar_available": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    path = REPO_ROOT / "experiments/folio_loop/exp003_schema_benchmark.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_story"}, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
