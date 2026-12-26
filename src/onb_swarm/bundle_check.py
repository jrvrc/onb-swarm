"""Pre-upload release & license validator for CPU/GPU-swarm bundles.

Checks (all local, dependency-light, zero network):

* ``LICENSE`` and ``NOTICE`` / ``THIRD_PARTY_NOTICES.md`` presence;
* ``OpenMDW-1.1`` attribution when a config/manifest references a Dory2 or
  Nemotron base model;
* adapter-only packaging (disallowed full-model shard names or unexpectedly
  large weight files);
* accidental redistribution of FOLIO data (filenames or data markers such as
  ``folio_train`` / ``tasksource/folio`` / ``Yale-LILY/FOLIO``) unless placed
  under an explicitly CC-BY-SA-4.0-marked directory;
* finite values in safetensors tensors (when ``safetensors``/``numpy`` are
  installed) and JSON/JSONL numbers (rejects NaN/Infinity);
* optional SHA256 manifest verification when ``--check-hashes`` is requested.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

BUNDLE_CHECK_SCHEMA = "onb.bundle_check.v1"
DEFAULT_MAX_WEIGHT_MB = 50.0
DEFAULT_MAX_WEIGHT_BYTES = int(DEFAULT_MAX_WEIGHT_MB * 1024 * 1024)

_WEIGHT_SUFFIXES = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".gguf",
    ".onnx",
    ".h5",
    ".msgpack",
)
_DISALLOWED_SHARD_PATTERNS = (
    re.compile(r"^model(?:-\d{5}-of-\d{5})?\.(?:safetensors|bin|pt|pth)$", re.IGNORECASE),
    re.compile(r"^pytorch_model(?:-\d{5}-of-\d{5})?\.bin$", re.IGNORECASE),
    re.compile(r"^pytorch_model\.bin\.index\.json$", re.IGNORECASE),
    re.compile(r"^model\.safetensors\.index\.json$", re.IGNORECASE),
    re.compile(r"^consolidated(?:\.[\w-]+)?\.(?:pth|pt|bin)$", re.IGNORECASE),
    re.compile(r"^.*\.gguf$", re.IGNORECASE),
)

_FOLIO_FILENAME_MARKERS = (
    "folio_train",
    "folio_validation",
    "folio_test",
    "folio_dev",
    "tasksource_folio",
    "yale-lily_folio",
    "tasksource/folio",
    "yale-lily/folio",
)
_FOLIO_CONTENT_MARKERS = (
    b"tasksource/folio",
    b"yale-lily/folio",
    b"folio_train",
    b"folio_validation",
)
_TEXT_SUFFIXES = (
    ".json",
    ".jsonl",
    ".ndjson",
    ".csv",
    ".tsv",
    ".txt",
    ".md",
    ".yaml",
    ".yml",
    ".toml",
    ".py",
    ".cfg",
    ".ini",
)
_CC_BY_SA_DIR_RE = re.compile(
    r"(?:cc[-_ ]?by[-_ ]?sa[-_ ]?4[._-]?0|cc_by_sa_4_0)", re.IGNORECASE
)
_HASH_MANIFEST_NAMES = frozenset(
    {
        "sha256sums",
        "sha256sums.txt",
        "sha256sum",
        "sha256sum.txt",
        "checksums.sha256",
        "checksums.txt",
        "manifest.sha256",
        "sha256_manifest.txt",
    }
)
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_MANIFEST_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")


class _NonFiniteJSONError(ValueError):
    pass


@dataclass(frozen=True)
class BundleIssue:
    code: str
    message: str
    path: Optional[str] = None
    severity: str = "error"

    def format_line(self) -> str:
        location = f" ({self.path})" if self.path else ""
        return f"[{self.severity.upper()}] {self.code}{location}: {self.message}"


@dataclass
class BundleCheckResult:
    bundle_dir: str
    issues: List[BundleIssue] = field(default_factory=list)
    files_checked: int = 0
    safetensors_checked: int = 0
    json_checked: int = 0
    hashes_checked: int = 0
    allowed_cc_by_sa_files: int = 0
    schema: str = BUNDLE_CHECK_SCHEMA

    @property
    def errors(self) -> List[BundleIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> List[BundleIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def add(self, code: str, message: str, path: Optional[str] = None, *, severity: str = "error") -> None:
        self.issues.append(BundleIssue(code=code, message=message, path=path, severity=severity))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "bundle_dir": self.bundle_dir,
            "ok": self.ok,
            "errors": [
                {"code": x.code, "message": x.message, "path": x.path}
                for x in self.errors
            ],
            "warnings": [
                {"code": x.code, "message": x.message, "path": x.path}
                for x in self.warnings
            ],
            "files_checked": self.files_checked,
            "safetensors_checked": self.safetensors_checked,
            "json_checked": self.json_checked,
            "hashes_checked": self.hashes_checked,
            "allowed_cc_by_sa_files": self.allowed_cc_by_sa_files,
        }


def _root_files(files: Sequence[Path], root: Path) -> List[Path]:
    return [p for p in files if p.parent == root]


def _find_license(root: Path, files: Sequence[Path]) -> Optional[Path]:
    for path in _root_files(files, root):
        name = path.name.lower()
        if name == "license" or name.startswith("license."):
            return path
    return None


def _find_notice(root: Path, files: Sequence[Path]) -> Optional[Path]:
    for path in _root_files(files, root):
        name = path.name.lower()
        if name in ("notice", "notice.txt", "notice.md", "third_party_notices.md"):
            return path
        if name.startswith("notice.") or name.startswith("third_party_notice"):
            return path
    return None


def _cc_by_sa_marked_ancestors(rel_path: Path) -> bool:
    for part in rel_path.parts[:-1]:
        if _CC_BY_SA_DIR_RE.search(part):
            return True
    return False


def _directory_has_cc_by_sa_marker(directory: Path, cache: Dict[Path, bool]) -> bool:
    if directory in cache:
        return cache[directory]
    marked = False
    try:
        children = list(directory.iterdir())
    except OSError:
        children = []
    for child in children:
        if not child.is_file():
            continue
        name = child.name.lower()
        if "cc-by-sa" in name or "cc_by_sa" in name:
            marked = True
            break
    cache[directory] = marked
    return marked


def _is_cc_by_sa_marked(bundle_dir: Path, rel_path: Path, cache: Dict[Path, bool]) -> bool:
    if _cc_by_sa_marked_ancestors(rel_path):
        return True
    current = bundle_dir
    if _directory_has_cc_by_sa_marker(current, cache):
        return True
    for part in rel_path.parts[:-1]:
        current = current / part
        if _directory_has_cc_by_sa_marker(current, cache):
            return True
    return False


def _is_root_license_or_notice(rel_path: Path) -> bool:
    if len(rel_path.parts) != 1:
        return False
    name = rel_path.name.lower()
    return (
        name == "license"
        or name.startswith("license.")
        or name == "notice"
        or name.startswith("notice.")
        or name.startswith("third_party_notice")
    )


def _looks_like_config_manifest(path: Path) -> bool:
    if path.suffix.lower() not in (".json", ".yaml", ".yml", ".toml"):
        return False
    name = path.name.lower()
    return "config" in name or "manifest" in name


def _check_config_model_mentions(
    bundle_dir: Path,
    files: Sequence[Path],
    result: BundleCheckResult,
) -> None:
    mentions: List[Tuple[str, str]] = []
    for path in files:
        if not _looks_like_config_manifest(path):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        lowered = text.lower()
        for marker in ("dory2", "nemotron"):
            if marker in lowered:
                mentions.append((path.relative_to(bundle_dir).as_posix(), marker))
                break
    if not mentions:
        return
    notice_files: List[Path] = []
    for path in files:
        if len(path.relative_to(bundle_dir).parts) != 1:
            continue
        lower = path.name.lower()
        if (
            lower == "license"
            or lower.startswith("license.")
            or lower == "notice"
            or lower.startswith("notice.")
            or lower.startswith("third_party_notice")
        ):
            notice_files.append(path)
    combined = ""
    for path in notice_files:
        try:
            combined += "\n" + path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
    if "openmdw-1.1" not in combined.lower():
        referenced = ", ".join(sorted({name for name, _ in mentions}))
        result.add(
            "missing_openmdw_notice",
            "config references a Dory2/Nemotron base model but LICENSE/NOTICE/"
            "THIRD_PARTY_NOTICES do not mention OpenMDW-1.1",
            referenced,
        )


def _reject_json_constant(constant: str) -> Any:
    raise _NonFiniteJSONError(f"non-finite JSON constant {constant}")


def _assert_finite_json_value(value: Any, path: str = "$") -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _NonFiniteJSONError(f"non-finite number at {path}: {value!r}")
    elif isinstance(value, Mapping):
        for key, child in value.items():
            _assert_finite_json_value(child, f"{path}.{key}")
    elif isinstance(value, list):
        for idx, child in enumerate(value):
            _assert_finite_json_value(child, f"{path}[{idx}]")


def _check_json_file(path: Path, rel: str, result: BundleCheckResult) -> None:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        result.add("invalid_json", f"could not read JSON file: {exc}", rel)
        return
    try:
        if path.suffix.lower() == ".jsonl" or path.suffix.lower() == ".ndjson":
            for line_no, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                value = json.loads(line, parse_constant=_reject_json_constant)
                _assert_finite_json_value(value, f"{rel}:{line_no}")
        else:
            value = json.loads(text, parse_constant=_reject_json_constant)
            _assert_finite_json_value(value, rel)
    except _NonFiniteJSONError as exc:
        result.add("non_finite_json", str(exc), rel)
        return
    except (ValueError, TypeError) as exc:
        result.add("invalid_json", f"invalid JSON: {exc}", rel)
        return
    result.json_checked += 1


def _check_safetensors_file(path: Path, rel: str, result: BundleCheckResult) -> None:
    try:
        import numpy as np  # type: ignore
        from safetensors import safe_open  # type: ignore
    except Exception:
        result.add(
            "safetensors_check_skipped",
            "safetensors/numpy not installed; tensor finiteness check skipped",
            rel,
            severity="warning",
        )
        return
    try:
        with safe_open(str(path), framework="numpy") as handle:
            keys = list(handle.keys())
            for key in keys:
                tensor = handle.get_tensor(key)
                array = np.asarray(tensor)
                if array.dtype.kind in ("f", "c") and not bool(np.all(np.isfinite(array))):
                    result.add(
                        "non_finite_tensor",
                        f"tensor {key!r} contains NaN or Inf",
                        rel,
                    )
    except Exception as exc:
        result.add("safetensors_unreadable", f"could not inspect safetensors: {exc}", rel)
        return
    result.safetensors_checked += 1


def _find_hash_manifest(bundle_dir: Path, files: Sequence[Path]) -> Optional[Path]:
    for path in _root_files(files, bundle_dir):
        lower = path.name.lower()
        if lower in _HASH_MANIFEST_NAMES or lower.startswith("sha256sums"):
            return path
        if lower.endswith(".json") and "sha256" in lower:
            return path
    return None


def _parse_hash_manifest(path: Path, rel: str, result: BundleCheckResult) -> Dict[str, str]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        result.add("invalid_hash_manifest", f"could not read manifest: {exc}", rel)
        return {}
    entries: Dict[str, str] = {}
    if path.suffix.lower() == ".json":
        try:
            value = json.loads(text, parse_constant=_reject_json_constant)
        except (ValueError, TypeError) as exc:
            result.add("invalid_hash_manifest", f"invalid JSON manifest: {exc}", rel)
            return {}
        raw_map: Mapping[str, Any]
        if isinstance(value, Mapping) and isinstance(value.get("files"), Mapping):
            raw_map = value["files"]
        elif isinstance(value, Mapping):
            raw_map = value
        else:
            raw_map = {}
        for key, val in raw_map.items():
            digest = val.get("sha256") if isinstance(val, Mapping) else val
            if not isinstance(digest, str) or not _HEX64_RE.match(digest.strip()):
                result.add("invalid_hash_manifest", f"invalid sha256 for {key!r}", rel)
                continue
            entries[str(key)] = digest.strip().lower()
        if not entries:
            result.add("invalid_hash_manifest", "JSON manifest has no sha256 entries", rel)
        return entries
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _MANIFEST_LINE_RE.match(line)
        if not match:
            result.add(
                "invalid_hash_manifest",
                f"line {line_no} is not '<sha256>  <path>'",
                rel,
            )
            continue
        entries[match.group(2)] = match.group(1).lower()
    return entries


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_bundle(
    bundle_dir: str | Path,
    *,
    require_adapter_only: bool = False,
    check_hashes: bool = False,
    max_weight_bytes: int = DEFAULT_MAX_WEIGHT_BYTES,
) -> BundleCheckResult:
    root = Path(bundle_dir)
    result = BundleCheckResult(bundle_dir=str(root))
    if not root.exists():
        result.add("missing_bundle_dir", "bundle directory does not exist", str(root))
        return result
    if not root.is_dir():
        result.add("not_a_directory", "bundle path is not a directory", str(root))
        return result

    files = sorted(path for path in root.rglob("*") if path.is_file())
    result.files_checked = len(files)
    rel_by_path = {path: path.relative_to(root) for path in files}

    # 1. LICENSE + NOTICE/THIRD_PARTY_NOTICES, plus Dory2/Nemotron OpenMDW note.
    if _find_license(root, files) is None:
        result.add(
            "missing_license",
            "bundle root must contain LICENSE (Apache-2.0 for repo code/adapters)",
        )
    if _find_notice(root, files) is None:
        result.add(
            "missing_notice",
            "bundle root must contain NOTICE or THIRD_PARTY_NOTICES.md",
        )
    _check_config_model_mentions(root, files, result)

    # 2. Adapter-only packaging, JSON finiteness, safetensors finiteness, FOLIO.
    cc_cache: Dict[Path, bool] = {}
    for path in files:
        rel_path = rel_by_path[path]
        rel = rel_path.as_posix()
        name_lower = path.name.lower()

        if require_adapter_only:
            disallowed_shard = any(
                pattern.match(path.name) for pattern in _DISALLOWED_SHARD_PATTERNS
            )
            is_weight = name_lower.endswith(_WEIGHT_SUFFIXES)
            if disallowed_shard:
                result.add(
                    "disallowed_base_model_shard",
                    "full base-model shard/index is not allowed in an adapter-only bundle",
                    rel,
                )
            elif is_weight:
                try:
                    size = path.stat().st_size
                except OSError:
                    size = 0
                if size > max_weight_bytes:
                    result.add(
                        "oversized_weight_in_adapter_bundle",
                        f"weight file is {size} bytes, above adapter-only limit "
                        f"{max_weight_bytes} bytes (possible full base model)",
                        rel,
                    )

        # FOLIO filename markers.
        rel_lower = rel.lower()
        folio_filename_flagged = False
        if any(marker in name_lower or marker in rel_lower for marker in _FOLIO_FILENAME_MARKERS):
            if _is_cc_by_sa_marked(root, rel_path, cc_cache):
                result.allowed_cc_by_sa_files += 1
            else:
                result.add(
                    "folio_data_in_apache_bundle",
                    "FOLIO filename/marker detected outside an explicitly "
                    "CC-BY-SA-4.0-marked directory",
                    rel,
                )
                folio_filename_flagged = True

        # Content-marker scan for text-like files (license/notice attribution allowed).
        is_text = name_lower.endswith(_TEXT_SUFFIXES)
        size = 0
        try:
            size = path.stat().st_size
        except OSError:
            pass
        if is_text and size <= 8 * 1024 * 1024 and not _is_root_license_or_notice(rel_path):
            try:
                data = path.read_bytes()
            except OSError:
                data = b""
            lowered = data.lower()
            if any(marker in lowered for marker in _FOLIO_CONTENT_MARKERS):
                if _is_cc_by_sa_marked(root, rel_path, cc_cache):
                    result.allowed_cc_by_sa_files += 1
                elif not folio_filename_flagged:
                    result.add(
                        "folio_data_in_apache_bundle",
                        "FOLIO data marker (e.g. tasksource/folio, Yale-LILY/FOLIO) "
                        "detected outside an explicitly CC-BY-SA-4.0-marked directory",
                        rel,
                    )

        suffix = path.suffix.lower()
        if suffix in (".json", ".jsonl", ".ndjson"):
            _check_json_file(path, rel, result)
        if suffix == ".safetensors":
            _check_safetensors_file(path, rel, result)

    # 3. Optional SHA256 manifest verification.
    if check_hashes:
        manifest = _find_hash_manifest(root, files)
        if manifest is None:
            result.add(
                "hash_manifest_missing",
                "no SHA256 manifest found (expected e.g. SHA256SUMS)",
                severity="warning",
            )
        else:
            manifest_rel = manifest.relative_to(root).as_posix()
            entries = _parse_hash_manifest(manifest, manifest_rel, result)
            resolved_root = root.resolve()
            for listed, expected in sorted(entries.items()):
                listed_path = Path(listed)
                if listed_path.is_absolute() or ".." in listed_path.parts:
                    result.add(
                        "invalid_hash_manifest_path",
                        f"manifest entry escapes bundle: {listed!r}",
                        manifest_rel,
                    )
                    continue
                target = root / listed_path
                try:
                    target.resolve().relative_to(resolved_root)
                except ValueError:
                    result.add(
                        "invalid_hash_manifest_path",
                        f"manifest entry escapes bundle: {listed!r}",
                        manifest_rel,
                    )
                    continue
                if not target.is_file():
                    result.add(
                        "hash_missing_file",
                        f"manifest lists missing file {listed!r}",
                        manifest_rel,
                    )
                    continue
                actual = _sha256_file(target)
                result.hashes_checked += 1
                if actual.lower() != expected.lower():
                    result.add(
                        "hash_mismatch",
                        f"{listed!r} sha256 mismatch: expected {expected}, got {actual}",
                        manifest_rel,
                    )
    return result


def format_bundle_result(result: BundleCheckResult) -> str:
    status = "PASS" if result.ok else "FAIL"
    lines = [
        f"{status}: bundle {result.bundle_dir} "
        f"(files={result.files_checked}, safetensors={result.safetensors_checked}, "
        f"json={result.json_checked}, hashes={result.hashes_checked}, "
        f"errors={len(result.errors)}, warnings={len(result.warnings)})"
    ]
    for issue in result.issues:
        lines.append("  " + issue.format_line())
    return "\n".join(lines)


__all__ = [
    "BUNDLE_CHECK_SCHEMA",
    "DEFAULT_MAX_WEIGHT_BYTES",
    "DEFAULT_MAX_WEIGHT_MB",
    "BundleCheckResult",
    "BundleIssue",
    "check_bundle",
    "format_bundle_result",
]
