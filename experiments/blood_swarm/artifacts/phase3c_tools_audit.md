# EXP-010 Phase 3c — Deterministic Blood Autofix + SymbolIndex CPU Audit

- CPU only (`0` GPU jobs, `0` LLM tokens for autofix, Modal spend `$0.00`); `test.jsonl` never opened/parsed/loaded/evaluated; `dev.jsonl` SHA256 `10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2` unchanged.
- Commit source `4c84f85ddb2ecb6e6139f390c4e1c6decc4691c9` · pytest: **141 passed** · oracle `1b4f8035447afe307ce1c48239579948ddab8b0014e09f44661e7eafd63192de` (Blood `427981f4d5a53da52eaa1f70b75170bd23c2de46`).

## 1. Diagnostic patterns & deterministic autofix rules

- Distinct diagnostic codes observed across saved Phase 3b dev outputs: {'argument_arity_mismatch': 2, 'convention_mismatch': 2, 'dot_call': 10, 'invalid_operator': 5, 'moved_read_param': 4, 'non_exhaustive_match': 2, 'syntax_error': 9, 'trait_impl': 2, 'type_mismatch': 12, 'unbound_name': 113, 'unclosed_delimiter': 2, 'unhandled_failure': 7, 'unknown_field': 5, 'unsupported_pattern': 2, 'unterminated_string': 1, 'view_escapes': 6}
- Lint rules observed: {'manual_for_else': 105, 'swappable_str_params': 107, 'unsafe_text_push_byte': 1, 'unused_fails': 3, 'unused_local': 20, 'unwired_export': 2}
- Deterministically autofixable: `unbound_name`/`dot_call`/`unknown_field` `did you mean <X>?` on exact span; `moved_read_param` `<param>.clone()` when compiler hint explicitly suggests it; bare `Ok(x)`/`Err(x)` with foreign hint `Ok(x)` is `.Ok(x)` / `Err(x)` is `.Err(x)`; fixable `blood lint --json` copy removal (`redundant_self_copy` / `needless_clone`) and `needless_get_cloned` -> `get_view`. `unhandled_failure` needs a signature/type-level edit and is intentionally not autofixed; no ambiguous multi-suggestion edits.

## 2. Live `blood_autofix` benchmark (CPU, 0 LLM tokens, strict monotonic rollback)

| Set | Before ranks 0/0.25/0.60/1.00 | After ranks 0/0.25/0.60/1.00 | Compile before→after | Full pass before→after | Fixed→compile | Fixed→pass | Errors before→after | Rules fired | Rollbacks | Regressions | McNemar compile p | McNemar pass p |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :--- | ---: | ---: | ---: | ---: |
| `arm_a_fork_p3b_pass1` | 6/24/3/7 | 6/23/3/8 | 10/40 (25.0%) → 11/40 (27.5%) | 7/40 (17.5%) → 8/40 (20.0%) | 1 | 1 | 75→74 (1 tasks) | moved_read_param_field_clone=1 | 0 | 0 | 1.0000 | 1.0000 |
| `arm_a_fork_p3b_final` | 0/26/3/11 | 0/25/3/12 | 14/40 (35.0%) → 15/40 (37.5%) | 11/40 (27.5%) → 12/40 (30.0%) | 1 | 1 | 29→28 (1 tasks) | moved_read_param_field_clone=1 | 0 | 0 | 1.0000 | 1.0000 |
| `arm_b_full_p3b_pass1` | 6/24/2/8 | 6/23/2/9 | 10/40 (25.0%) → 11/40 (27.5%) | 8/40 (20.0%) → 9/40 (22.5%) | 1 | 1 | 65→64 (1 tasks) | moved_read_param_field_clone=1 | 2 | 0 | 1.0000 | 1.0000 |
| `arm_b_full_p3b_final` | 0/22/4/14 | 0/21/4/15 | 18/40 (45.0%) → 19/40 (47.5%) | 14/40 (35.0%) → 15/40 (37.5%) | 1 | 1 | 29→28 (1 tasks) | moved_read_param_field_clone=1 | 2 | 0 | 1.0000 | 1.0000 |

No final regressions are possible by construction: every candidate is re-checked in the pinned `BloodOracle` sandbox and reverted unless `new_rank > old_rank` or (`new_rank == old_rank and new_errors < old_errors and new_rank < 0.60`).

### Autofix before→after trace examples (accepted + strict-rollback)

- `arm_a_fork_p3b_pass1` `tools/binsec::src/verdict.blood::empty_verdict::604`: 0.25 → 1.00 · **ACCEPTED** · rule `moved_read_param_field_clone` · `note` → `note: note.clone()` (candidate rank/errors 1.0/0)
  - Before: `se_pass: 0, se_total: 0, note, }`
  - Attempt: `se_pass: 0, se_total: 0, note: note.clone(), }`
- `arm_b_full_p3b_pass1` `tools/binsec::src/build.blood::copy_tree_clean::279`: 0.25 → 0.25 · **ROLLED BACK (non_monotonic_rollback)** · rule `did_you_mean_unbound` · `std.path.is_absolute` → `std.path.OsPath.is_absolute` (candidate rank/errors 0.25/1)
  - Before: `if !std.path.is_absolute(dst) || !dst.ends_with("/") { fail DriverError.Usage { messag`
  - Attempt: `if !std.path.OsPath.is_absolute(dst) || !dst.ends_with("/") { fail DriverError.Usage { messag`
- `arm_b_full_p3b_pass1` `tools/binsec::src/spec_scan.blood::extract_yaml_block_kv::16375`: 0.25 → 0.25 · **ROLLED BACK (non_monotonic_rollback)** · rule `did_you_mean_unbound` · `std.text.find_byte` → `std.bytes.find_byte` (candidate rank/errors 0.25/6)
  - Before: `trimmed.len { return .None } let colon: u64 = std.text.find_byte(trimmed, col + 1, trimmed.len, ':') if colon >= trimmed.len { ret`
  - Attempt: `trimmed.len { return .None } let colon: u64 = std.bytes.find_byte(trimmed, col + 1, trimmed.len, ':') if colon >= trimmed.len { ret`

## 3. `BloodSymbolIndex` recall audit (Bucket B + unbound/unknown/arity)

- Diagnostics audited: **32** · returned ≥1 real `std.*`/package signature: **30 (93.8%)**; API-lookup codes (argument_arity_mismatch, dot_call, type_mismatch, unbound_name, unknown_field): **30/30 = 100.0%**
- Compiler hint/exact target Hit@8: **8 / 8 = 100.0%** (all targets in top-8: 8/8)
- Post-hoc dev gold-referenced target Hit@8 (any gold API in top-8): **4 / 29 = 13.8%**; gold targets absent from prompt: **3 / 29 = 10.3%**; combined hint-or-gold Hit@8: **10/31 = 32.3%**
- Added retry block tokens (exact Qwen tokenizer): mean **194.56**, median **210.0**, p90 **241.0**, max **255** (budget 256); ~3.2% of the 6,000-token `SKILL.md` block.

| Arm | Bucket B + extra diagnostics | Coverage ≥1 sig | Hint target Hit@8 | Gold target Hit@8 | Token mean/p90/max |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `arm_a_fork_p3b` | 17 (B=14, extra=3) | 94.1% (API 100.0%) | 4/4 (100.0%) | 1/15 (6.7%) | 198.88/247.0/255 |
| `arm_b_full_p3b` | 15 (B=15, extra=0) | 93.3% (API 100.0%) | 4/4 (100.0%) | 3/14 (21.4%) | 189.67/241.0/247 |

### Concrete lookup examples

#### `arm_b_full_p3b` · `tools/binsec::src/build.blood::copy_tree_clean::279` · `unbound_name` (tokens=158)
- Diagnostic: `std.path.is_absolute is not bound; did you mean std.path.OsPath.is_absolute? (src/build.blood) at src/build.blood:14:5`
- Query: `['std.path.is_absolute', 'std.path.OsPath.is_absolute']`
- Top-8: `std.path.OsPath.is_absolute`, `std.path.OsPath.is_absolute_in`, `std.path.OsPath.is_dash`, `std.path.OsPath.is_empty`, `std.path.OsPath.is_valid_utf8`, `std.path.is_abs`, `std.path.is_abs_in`, `std.path.is_fully_qualified_win`
- Hint target hit@8: `True` · gold hit@8: `False`
```text
Relevant Blood API signatures:
- pub fn std.path.OsPath.is_absolute(p: OsPath) -> bool
- pub fn std.path.OsPath.is_absolute_in(p: OsPath, flavor: PathFlavor) -> bool
- pub fn std.path.OsPath.is_dash(p: OsPath) -> bool
- pub fn std.path.OsPath.is_empty(p: OsPath) -> bool
- pub fn std.path.OsPath.is_valid_utf8(p: OsPath) -> bool
- pub fn std.path.is_abs(p: str) -> bool
- pub fn std.path.is_abs_in(flavor: PathFlavor, p: str) -> bool
- pub fn std.path.is_fully_qualified_win(p: str) -> bool
```

#### `arm_a_fork_p3b` · `tools/binsec::src/build.blood::copy_tree_clean::279` · `dot_call` (tokens=222)
- Diagnostic: `no method `list_entries` on `std.sys.Fs` (available: `read`, `read_into`, `read_text`, `write`, `list`, `list_lossless`, ...) (blood_binsec.copy_tree_clean) at src/build.blood:15:9 (expr 3)`
- Query: `['std.sys.Fs.list_entries', 'std.sys.Fs.read', 'std.sys.Fs.read_into', 'std.sys.Fs.read_text', 'std.sys.Fs.write', 'std.sys.Fs.list', 'std.sys.Fs.list_lossless', 'std.sys.Fs', 'list_entries']`
- Top-8: `std.sys.Fs.read_into`, `std.sys.Fs.read_text`, `std.sys.Fs.list_lossless`, `std.sys.Fs.read`, `std.sys.Fs.list`, `std.sys.Fs.write`, `std.sys.Fs`, `std.sys.Fs.read_text_os`
- Hint target hit@8: `True` · gold hit@8: `True`
```text
Relevant Blood API signatures:
- fn std.sys.Fs.read_into(path: str, mut into: std.bytes.Bytes) fails { std.sys.IoError }
- fn std.sys.Fs.read_text(path: str) -> str fails { std.sys.IoError, std.Malformed }
- fn std.sys.Fs.list_lossless(dir: str) -> std.os.DirListing fails { std.sys.IoError }
- fn std.sys.Fs.read(path: str) -> std.Vec<u8> fails { std.sys.IoError }
- fn std.sys.Fs.list(dir: str) -> std.Vec<std.sys.DirEntry> fails { std.sys.IoError }
- fn std.sys.Fs.write(path: str, bytes: std.Vec<u8>) fails { std.sys.IoError }
- pub shareable service std.sys.Fs default std.sys.SystemFs
- pub fn std.sys.Fs.read_text_os(path: std.path.OsPath) -> str needs { std.sys.Fs } fails { std.sys.IoError, std.Malformed }
```

#### `arm_a_fork_p3b` · `tools/binsec::src/elf_model.blood::format_objdump_window::15525` · `argument_arity_mismatch` (tokens=235)
- Diagnostic: `expected 4 arguments, got 3: match the signature — a parameter's default (`= value`) counts only if `blood check` accepts it (blood_binsec.format_objdump_window) at src/elf_model.blood:400:18 (expr 1)`
- Query: `['std.bytes.find_byte', 'std.bytes', 'find_byte']`
- Top-5: `std.bytes.find_byte`, `std.bytes.find_byte2`, `std.bytes.find_byte3`, `std.bytes.rfind_byte`, `std.bytes.Bytes.byte`
- Hint target hit@8: `True` · gold hit@8: `False`
```text
Relevant Blood API signatures:
- pub fn std.bytes.find_byte(buf: [u8], from: u64, to: u64, needle: u8) -> u64 requires from <= to && to <= buf.len ensures { r => r >= from && r <= to }
- pub fn std.bytes.find_byte2(buf: [u8], from: u64, to: u64, a: u8, b: u8) -> u64 requires from <= to && to <= buf.len ensures { r => r >= from && r <= to }
- pub fn std.bytes.find_byte3(buf: [u8], from: u64, to: u64, a: u8, b: u8, c: u8) -> u64 requires from <= to && to <= buf.len ensures { r => r >= from && r <= to }
- pub fn std.bytes.rfind_byte(d: [u8], c: u8) -> Option<u64>
- pub fn std.bytes.Bytes.byte(b: std.bytes.Bytes, i: u64) -> u8
```

#### `arm_b_full_p3b` · `tools/binsec::src/elf_model.blood::push_memmove_stub::6097` · `unbound_name` (tokens=247)
- Diagnostic: `std.bytes.to_hex (src/elf_model.blood) at src/elf_model.blood:168:14`
- Query: `['std.bytes.to_hex', 'std.enc', 'std.enc.hex_str', 'std.enc.hex_decode_vec', 'std.enc.base64_str', 'std.enc.base64_decode_vec']`
- Top-8: `std.enc.hex_decode_vec`, `std.enc.base64_decode_vec`, `std.enc.hex_str`, `std.enc.base64_str`, `std.enc.base32_decode_vec`, `std.enc.base32_str`, `std.enc.base64_decode_vec_with`, `std.enc.hex_decode`
- Hint target hit@8: `True` · gold hit@8: `None`
```text
Relevant Blood API signatures:
- pub fn std.enc.hex_decode_vec(s: str) -> Vec<u8> fails { std.Malformed }
- pub fn std.enc.base64_decode_vec(s: [u8], alphabet: std.enc.Base64) -> Vec<u8> fails { std.Malformed }
- pub fn std.enc.hex_str(bs: [u8]) -> str
- pub fn std.enc.base64_str(bs: [u8], alphabet: std.enc.Base64) -> str
- pub fn std.enc.base32_decode_vec(s: [u8], alphabet: std.enc.Base32) -> Vec<u8> fails { std.Malformed }
- pub fn std.enc.base32_str(bs: [u8], alphabet: std.enc.Base32) -> str
- pub fn std.enc.base64_decode_vec_with( s: [u8], alphabet: std.enc.Base64, mode: std.enc.Base64Mode, ) -> Vec<u8> fails { std.Malformed }
- pub fn std.enc.hex_decode(s: str, mut out: [u8]) -> u64 fails { std.Malformed }
```

#### `arm_b_full_p3b` · `tools/binsec::src/runner.blood::query_binsec_version::6585` · `unknown_field` (tokens=230)
- Diagnostic: `no `stderr` field on this type: use one of the type's fields, and `show` the type to list them (blood_binsec.query_binsec_version) at src/runner.blood:190:87 (expr 18)`
- Query: `['stderr']`
- Top-8: `std.r`, `std.r`, `std.os.write_stderr`, `std.sys.IoChild.read_stderr_some`, `std.sys.IoChild.read_stderr_within`, `std.sys.PipeChild.read_stderr_some`, `bind.byte`, `bind.charge`
- Hint target hit@8: `None` · gold hit@8: `False`
```text
Relevant Blood API signatures:
- pub service std.r#test.Asserts
- pub layer std.r#test.RecordAsserts: std.r#test.Asserts
- pub fn std.os.write_stderr(bytes: [u8]) needs { std.os.Libc }
- pub fn std.sys.IoChild.read_stderr_some(mut c: std.sys.IoChild, mut into: std.bytes.Bytes) -> u64 fails { std.sys.IoError }
- pub fn std.sys.IoChild.read_stderr_within(mut c: std.sys.IoChild, mut into: std.bytes.Bytes, timeout_ns: u64) -> u64 fails { std.sys.IoError }
- pub fn std.sys.PipeChild.read_stderr_some(mut c: std.sys.PipeChild, mut into: std.bytes.Bytes) -> u64 needs { std.sys.Process } fails { std.sys.IoError }
- pub fn bind.byte(bytes: [u8], mut r: Reader) -> u8 fails { Malformed }
- pub fn bind.charge(mut r: Reader, n: u64) fails { Malformed }
```

## 4. Recommendation for final sealed `test.jsonl` (n=102)

Run the final sealed test evaluation on T4×2 (~2.5–3.5h budget) with the primary `arm_b_full_p3b` pipeline (rich single → deterministic autofix → SymbolIndex-augmented BloodOracle ≤3 + deterministic autofix), keep `arm_a_fork_p3b` as the concurrent second trained arm for the paired comparison, and include Base single-pass only if the runner's measured projection stays ≤3.5h; do not spend GPU time on extra repair variants beyond these decomposition points.

- **arm_b_full_p3b (primary)**: rich single → +blood_autofix → if rank<1.00: rich + BloodSymbolIndex top-8 block + BloodOracle ≤3 retries → final +blood_autofix — Best Phase 3b dev arm (14/40 pass, 18/40 compile; dev autofix adds +1 compile/+1 pass, 0 regressions); autofix is 0-LLM and strictly monotonic; SymbolIndex has 100% compiler-hint target Hit@8 and compact ≤255-token blocks (gold-any recall is lower, so use it conditionally on hint/name-relevant retries). Record single, +autofix, and full repaired metrics for decomposition.
- **arm_a_fork_p3b (secondary/comparison)**: same pipeline as arm_b_full_p3b on GPU1 concurrently — Forked-layer trained arm; runs in parallel with arm_b on T4×2 with no extra wall-clock beyond the longer arm, preserving paired arm A/B comparison on sealed test.
- **Base (Qwen2.5-Coder-1.5B-Instruct, no adapter)**: rich single pass (optionally +blood_autofix, no LLM repair) — Include only as a single-pass reference if measured runner projection remains ≤3.5h; otherwise omit Base to protect the 7.24h quota and prioritize the two trained arms plus their single/+autofix/repair decomposition.

## 5. Safety / sealed-test confirmation

- `test.jsonl` NOT opened/parsed/loaded/trained/evaluated; sealed hash remains `f04ae1480efd1c35a784f451e78ecbebaebb68aa5f7a96ce9e1901f006415d61`.
- `dev.jsonl` unchanged `10c263b18152951846009920705a857fdc0ec04b7341724d0155f49d9506f4d2`; Phase 2/3b adapters untouched; `EXP-009` and `main` untouched; Kaggle GPU used **0**; Modal spend **$0.00**.
- Zero-leak: both tools receive sanitized non-gold task metadata only; `BloodSymbolIndex` indexes `std/` + task's own package with target body air-gapped; stub/gold body invariance test PASS; autofix/0-LLM trace logs saved locally.
