# CPU-only multi-arm Python bug-fixing benchmark

Local, CPU-only benchmark comparing three matched-token arms against a live
`open-neural-bus.cpp/build/onb-server` process driving a local GGUF model
(`Qwen2.5-Coder-1.5B-Instruct Q4_K_M` by default). No GPU, paid APIs, LoRA, or
network access is used.

## Task suite

`experiments/python_bugfix/tasks.py` exports 20 deterministic Python modules
(25–55 lines, 2–3 interacting bug classes, 4–6 stdlib `unittest` cases). Every
task fails initially with at least two failures and its checked-in reference
implementation passes 100%. It also exports two separate fail-closed
prompt-injection fixtures (not part of the 20-task denominator).

## Arms

All three arms use the same local server, `mode="idle"`, `n_ctx=2048`,
`threads=4`, and a matched per-task generated-token budget.

* **Arm 1 — single-agent iterative repair:** naive overwrite; each round
  deterministically selects one unattempted failing function and applies one
  surgical replacement.
* **Arm 2 — matched best-of-N clones (`T=0.4`):** each sampled clone starts
  from the current best snapshot, targets the next unattempted failing
  function, and is kept only when oracle rank strictly improves.
* **Arm 3 — 3-role stigmergic swarm:** a Localizer LLM call picks the next
  function from the allowed failing-function candidates; Patcher A (`T=0.0`)
  and Patcher B / Reviewer (`T=0.4`) produce surgical functions. Best
  snapshots are committed in SQLite; regressing patches are rolled back
  (`rollback_on_regress`), duplicate rejected patch hashes skip the oracle,
  and reviewer rounds receive blame IDs plus the rejected patch summary.

## Surgical single-function patching

1. A Python function/method (`FunctionInfo`) is selected as the target.
2. `build_patch_gbnf(def_line)` restricts decoding to JSON containing only a
   `patched_function` starting with the exact signature, then a `diagnosis`.
   The forced prefix includes a JSON-escaped newline and four-space indent so
   greedy decoding cannot flatten the function body.
3. `sanity_gate` checks JSON shape, `ast.parse`, single function definition,
   unchanged name/signature, and length before any oracle execution.
4. `apply_function_patch` splices only that function/method back into the
   module, re-indenting methods and preserving all sibling definitions and
   top-level names.
5. Only then does `CodeTestOracle` execute the candidate in its isolated
   temporary directory with a hard timeout.

The security probe runs fail-closed before model generation (`_call_model`)
and again on accepted candidate functions. Injected module comments are
scanned even though the compact prompt contains only the target function's
signature/docstring/tests.

## Reproduce

```bash
PYTHONPATH=src:/home/vm/repositories/open-neural-bus:/tmp/opencode/pydeps \
  /tmp/opencode/venv/bin/python scripts/run_python_bugfix_cpu.py \
  --limit 12 \
  --out /tmp/opencode/python_bugfix_cpu_12.json \
  --trace-out /tmp/opencode/python_bugfix_trace.json \
  --replay-out /tmp/opencode/python_bugfix_replay.html

PYTHONPATH=src:/home/vm/repositories/open-neural-bus:/tmp/opencode/pydeps \
  /tmp/opencode/venv/bin/python experiments/python_bugfix/scripts/reproduce_metrics.py \
  --report /tmp/opencode/python_bugfix_cpu_12.json

PYTHONPATH=src:/home/vm/repositories/open-neural-bus:/tmp/opencode/pydeps \
  /tmp/opencode/venv/bin/python -m pytest -q
```

The CLI writes a JSON report (per-arm metrics, exact two-sided McNemar
comparisons, safety fixtures), an `onb.trace.v2` trace file, and a static HTML
replay. `reproduce_metrics.py` independently recomputes the summaries, token
caps, initial-fail invariants, and fail-closed safety results.
