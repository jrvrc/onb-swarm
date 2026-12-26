"""Zero-dependency client for the ``open-neural-bus.cpp`` ``onb-server`` HTTP API.

The C++ server exposes two endpoints (verified against
``open-neural-bus.cpp/src/server.cpp`` / ``src/api.cpp``):

* ``GET /health`` -> ``{"status":"ok","service":"onb-server",
  "onb_spec_version":"ONB-0.1.0","model_loaded":true}``
* ``POST /v1/onb/generate`` with JSON body fields ``prompt`` (required),
  ``mode`` (``idle``/``active``), ``cartridge``, ``gbnf``, ``gbnf_path``,
  ``max_tokens``, ``temperature``, ``seed`` -> structured generation result.

This module uses only the Python standard library.  :class:`CppServerBackend`
also conforms to :class:`onb_swarm.escalation.TierBackend` (``name`` attribute
and ``propose_batch(items, tier=...)``) so ``EscalationPolicy`` can drive it
directly.
"""

from __future__ import annotations

import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence


class CppServerError(RuntimeError):
    """Base error raised by :class:`CppServerBackend`."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        body: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class CppServerHTTPError(CppServerError):
    """Non-200 HTTP response from ``onb-server``."""


class CppServerTimeout(CppServerError):
    """Request to ``onb-server`` timed out."""


def _extract_error_message(payload: Any, fallback: str = "") -> str:
    if isinstance(payload, Mapping):
        for key in ("error", "message", "detail"):
            value = payload.get(key)
            if value:
                return str(value)
    if isinstance(payload, str) and payload.strip():
        return payload.strip()
    return fallback


def _choose_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class CppServerBackend:
    """HTTP client (and optional managed subprocess) for ``onb-server``.

    Parameters
    ----------
    base_url:
        Server root URL, e.g. ``http://127.0.0.1:8080``.  If omitted and
        ``server_bin`` + ``model_path`` are supplied, it is derived from
        ``host``/``port``.
    server_bin, model_path, cartridges, host, port, n_ctx, threads:
        Optional managed-subprocess configuration used by the context manager
        (``with CppServerBackend(...) as backend:``).  ``port=0`` chooses a free
        loopback port.  On exit the server is terminated and, if needed,
        killed so its RAM is always released.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        *,
        timeout: float = 120.0,
        mode: str = "idle",
        cartridge: Optional[str] = None,
        gbnf: Optional[str] = None,
        max_tokens: int = 64,
        temperature: float = 0.0,
        seed: int = 42,
        top_logprobs: Optional[int] = None,
        target_token_ids: Optional[Sequence[int]] = None,
        target_tokens: Optional[Sequence[str]] = None,
        headers: Optional[Mapping[str, str]] = None,
        name: str = "cpp_server",
        # Optional managed subprocess configuration.
        server_bin: Optional[str | Path] = None,
        model_path: Optional[str | Path] = None,
        cartridges: Optional[Sequence[str | Path] | str | Path] = None,
        host: str = "127.0.0.1",
        port: int = 8080,
        n_ctx: int = 2048,
        threads: Optional[int] = None,
        startup_timeout: float = 120.0,
        startup_poll_interval: float = 0.1,
        server_log: Optional[str | Path] = None,
        # TierBackend hooks.
        prompt_builder: Optional[Callable[[Any, int], str]] = None,
        proposal_parser: Optional[Callable[[Any, int, Mapping[str, Any]], Any]] = None,
        proposal_mode: Optional[str] = None,
        proposal_cartridge: Optional[str] = None,
        proposal_gbnf: Optional[str] = None,
        proposal_max_tokens: Optional[int] = None,
        proposal_temperature: Optional[float] = None,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.server_bin = Path(server_bin) if server_bin is not None else None
        self.model_path = Path(model_path) if model_path is not None else None
        if isinstance(cartridges, (str, Path)):
            cartridge_list = [str(cartridges)]
        else:
            cartridge_list = [str(c) for c in (cartridges or [])]
        self.cartridges = cartridge_list
        self.n_ctx = int(n_ctx)
        self.threads = None if threads is None else int(threads)
        self.startup_timeout = float(startup_timeout)
        self.startup_poll_interval = float(startup_poll_interval)
        self._server_log = Path(server_log) if server_log is not None else None
        self._log_fh = None
        self._proc: Optional[subprocess.Popen] = None
        self._started_here = False

        if not base_url:
            if self.port == 0:
                self.port = _choose_free_port(self.host)
            base_url = f"http://{self.host}:{self.port}"
        self.base_url = str(base_url).rstrip("/")

        self.timeout = float(timeout)
        self.mode = self._normalize_mode(mode)
        self.cartridge = cartridge
        self.gbnf = gbnf
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.top_logprobs = None if top_logprobs is None else int(top_logprobs)
        self.target_token_ids = (
            None if target_token_ids is None else [int(t) for t in target_token_ids]
        )
        self.target_tokens = (
            None if target_tokens is None else [str(t) for t in target_tokens]
        )
        self.headers = dict(headers or {})
        self.name = str(name)

        self.prompt_builder = prompt_builder
        self.proposal_parser = proposal_parser
        self.proposal_mode = (
            self.mode if proposal_mode is None else self._normalize_mode(proposal_mode)
        )
        self.proposal_cartridge = proposal_cartridge
        self.proposal_gbnf = proposal_gbnf
        self.proposal_max_tokens = proposal_max_tokens
        self.proposal_temperature = proposal_temperature
        self.unload_calls = 0

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_mode(mode: Optional[str]) -> str:
        value = "idle" if mode is None else str(mode).strip().lower()
        if value not in ("idle", "active"):
            raise ValueError(f"mode must be 'idle' or 'active', got {mode!r}")
        return value

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        url = self.base_url + path
        data = None
        headers = {"Accept": "application/json", **self.headers}
        if body is not None:
            data = json.dumps(body, separators=(",", ":")).encode("utf-8")
            headers.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        per_request_timeout = self.timeout if timeout is None else float(timeout)
        try:
            with urllib.request.urlopen(req, timeout=per_request_timeout) as resp:
                raw = resp.read()
                status = int(getattr(resp, "status", 200))
        except urllib.error.HTTPError as exc:
            raw_err = b""
            try:
                raw_err = exc.read()
            except Exception:
                pass
            text = raw_err.decode("utf-8", errors="replace") if raw_err else ""
            parsed: Any = None
            if text:
                try:
                    parsed = json.loads(text)
                except Exception:
                    parsed = text
            message = _extract_error_message(parsed, text or str(exc))
            raise CppServerHTTPError(
                f"onb-server HTTP {exc.code} for {method} {path}: {message}",
                status_code=int(exc.code),
                body=parsed if parsed is not None else text,
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise CppServerTimeout(
                f"onb-server request timed out after {per_request_timeout:g}s: {method} {path}"
            ) from exc
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, (TimeoutError, socket.timeout)):
                raise CppServerTimeout(
                    f"onb-server request timed out after {per_request_timeout:g}s: {method} {path}"
                ) from exc
            raise CppServerError(
                f"onb-server connection error for {method} {path}: {reason}"
            ) from exc
        except OSError as exc:
            raise CppServerError(
                f"onb-server connection error for {method} {path}: {exc}"
            ) from exc

        if status < 200 or status >= 300:
            text = raw.decode("utf-8", errors="replace")
            raise CppServerHTTPError(
                f"onb-server HTTP {status} for {method} {path}",
                status_code=status,
                body=text,
            )
        try:
            parsed = json.loads(raw.decode("utf-8") if raw else "{}")
        except Exception as exc:
            raise CppServerError(
                f"onb-server returned invalid JSON for {method} {path}: {exc}",
                status_code=status,
                body=raw.decode("utf-8", errors="replace"),
            ) from exc
        if not isinstance(parsed, dict):
            raise CppServerError(
                f"onb-server returned non-object JSON for {method} {path}",
                status_code=status,
                body=parsed,
            )
        return parsed

    def health(self, *, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Call ``GET /health`` and return the parsed status object."""
        result = self._request_json("GET", "/health", timeout=timeout)
        if "status" not in result:
            raise CppServerError("onb-server /health response missing 'status'")
        return result

    def wait_until_ready(
        self,
        *,
        timeout: Optional[float] = None,
        poll_interval: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Poll ``/health`` until ready or ``timeout`` expires."""
        deadline = time.monotonic() + (
            self.startup_timeout if timeout is None else float(timeout)
        )
        interval = (
            self.startup_poll_interval
            if poll_interval is None
            else float(poll_interval)
        )
        last_error: Optional[BaseException] = None
        while True:
            if self._proc is not None and self._proc.poll() is not None:
                raise CppServerError(
                    f"onb-server exited early with code {self._proc.returncode}"
                )
            try:
                return self.health(timeout=min(2.0, max(0.1, interval * 10)))
            except Exception as exc:  # connection/timeout while booting
                last_error = exc
            if time.monotonic() >= deadline:
                raise CppServerTimeout(
                    f"onb-server not ready within {timeout if timeout is not None else self.startup_timeout:g}s: {last_error}"
                )
            time.sleep(max(0.01, interval))

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        *,
        mode: Optional[str] = None,
        cartridge: Optional[str] = None,
        gbnf: Optional[str] = None,
        gbnf_path: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        top_logprobs: Optional[int] = None,
        target_token_ids: Optional[Sequence[int]] = None,
        target_tokens: Optional[Sequence[str]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Call ``POST /v1/onb/generate`` and return the structured result.

        Optional ``top_logprobs`` / ``target_token_ids`` / ``target_tokens``
        are forwarded to ``onb-server``; the response's
        ``first_token_logprobs`` object is returned unchanged in the result.

        ``status == "security_override"`` is a normal 200 response carrying
        ``tokens_generated == 0`` and metadata; it is returned (never raised).
        Non-200 HTTP, connection errors, and timeouts raise subclasses of
        :class:`CppServerError`.
        """
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        selected_mode = self._normalize_mode(self.mode if mode is None else mode)
        selected_cartridge = self.cartridge if cartridge is None else cartridge
        selected_gbnf = self.gbnf if gbnf is None else gbnf
        selected_max_tokens = self.max_tokens if max_tokens is None else int(max_tokens)
        selected_temperature = (
            self.temperature if temperature is None else float(temperature)
        )
        selected_seed = self.seed if seed is None else int(seed)
        selected_top_logprobs = (
            self.top_logprobs if top_logprobs is None else int(top_logprobs)
        )
        selected_target_token_ids = (
            self.target_token_ids
            if target_token_ids is None
            else [int(t) for t in target_token_ids]
        )
        selected_target_tokens = (
            self.target_tokens
            if target_tokens is None
            else [str(t) for t in target_tokens]
        )

        body: Dict[str, Any] = {
            "prompt": prompt,
            "mode": selected_mode,
            "max_tokens": selected_max_tokens,
            "temperature": selected_temperature,
            "seed": selected_seed,
        }
        if selected_cartridge is not None:
            body["cartridge"] = str(selected_cartridge)
        if selected_gbnf is not None:
            body["gbnf"] = str(selected_gbnf)
        if gbnf_path is not None:
            body["gbnf_path"] = str(gbnf_path)
        if selected_top_logprobs is not None:
            body["top_logprobs"] = selected_top_logprobs
        if selected_target_token_ids is not None:
            body["target_token_ids"] = selected_target_token_ids
        if selected_target_tokens is not None:
            body["target_tokens"] = selected_target_tokens

        result = self._request_json(
            "POST", "/v1/onb/generate", body=body, timeout=timeout
        )
        if result.get("status") == "security_override":
            # Security override must surface zero content tokens + metadata.
            result["tokens_generated"] = 0
            result["text"] = ""
            if "token_ids" in result:
                result["token_ids"] = []
        elif result.get("status") == "ok":
            result.setdefault("tokens_generated", 0)
        elif result.get("status") == "error":
            raise CppServerError(
                "onb-server generation error: "
                + str(result.get("error") or "unknown error"),
                status_code=500,
                body=result,
            )
        return result

    def idle(self, prompt: str, **kwargs: Any) -> Dict[str, Any]:
        kwargs.pop("mode", None)
        return self.generate(prompt, mode="idle", **kwargs)

    def active(self, prompt: str, **kwargs: Any) -> Dict[str, Any]:
        kwargs.pop("mode", None)
        return self.generate(prompt, mode="active", **kwargs)

    # ------------------------------------------------------------------
    # Managed subprocess lifecycle
    # ------------------------------------------------------------------

    @property
    def pid(self) -> Optional[int]:
        return int(self._proc.pid) if self._proc is not None else None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _build_command(self) -> List[str]:
        if self.server_bin is None:
            raise CppServerError("server_bin is not configured")
        if self.model_path is None:
            raise CppServerError("model_path is not configured")
        cmd = [
            str(self.server_bin),
            "--model",
            str(self.model_path),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--n-ctx",
            str(self.n_ctx),
        ]
        if self.threads is not None:
            cmd += ["--threads", str(self.threads)]
        for cartridge in self.cartridges:
            cmd += ["--cartridge", str(cartridge)]
        return cmd

    def start(self) -> "CppServerBackend":
        """Launch ``onb-server`` and wait for ``/health`` readiness."""
        if self.is_running:
            return self
        if self.server_bin is None or self.model_path is None:
            raise CppServerError(
                "managed start requires server_bin and model_path"
            )
        if not self.server_bin.is_file():
            raise CppServerError(f"onb-server binary not found: {self.server_bin}")
        if not self.model_path.is_file():
            raise CppServerError(f"model file not found: {self.model_path}")
        cmd = self._build_command()
        if self._server_log is not None:
            self._server_log.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = self._server_log.open("wb")
            stderr_target = self._log_fh
            stdout_target = self._log_fh
        else:
            # onb-server is quiet by default (only ONB startup/error lines);
            # keep stderr inherited so real failures stay visible.
            stderr_target = None
            stdout_target = subprocess.DEVNULL
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=stdout_target,
            stderr=stderr_target,
        )
        self._started_here = True
        try:
            self.wait_until_ready(timeout=self.startup_timeout)
        except BaseException:
            self.stop()
            raise
        return self

    launch = start

    def stop(self, *, terminate_timeout: float = 5.0) -> None:
        """Terminate (then kill if needed) the managed subprocess."""
        proc = self._proc
        try:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=float(terminate_timeout))
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            self._proc = None
            self._started_here = False
            if self._log_fh is not None:
                try:
                    self._log_fh.close()
                finally:
                    self._log_fh = None

    close = stop

    def __enter__(self) -> "CppServerBackend":
        if self.server_bin is not None or self.model_path is not None:
            self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def __del__(self) -> None:  # pragma: no cover - best-effort safety net
        try:
            if getattr(self, "_proc", None) is not None and self._proc.poll() is None:
                self.stop(terminate_timeout=2.0)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # TierBackend protocol (EscalationPolicy)
    # ------------------------------------------------------------------

    def unload(self) -> None:
        self.unload_calls += 1

    def _prompt_for_item(self, item: Any, tier: int) -> str:
        if self.prompt_builder is not None:
            return str(self.prompt_builder(item, int(tier)))
        state = getattr(item, "state", None)
        if isinstance(state, Mapping):
            if isinstance(state.get("prompt"), str) and state["prompt"].strip():
                return str(state["prompt"])
        return (
            "Return a JSON escalation proposal for the following item state:\n"
            + json.dumps(
                {
                    "item_id": getattr(item, "item_id", ""),
                    "state": dict(state) if isinstance(state, Mapping) else state,
                    "blame_ids": list(getattr(item, "blame_ids", ()) or ()),
                    "locked_clues": list(getattr(item, "locked_clues", ()) or ()),
                    "tier": int(tier),
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        )

    def _default_proposal_payload(
        self,
        item: Any,
        tier: int,
        result: Mapping[str, Any],
    ) -> Dict[str, Any]:
        item_id = str(getattr(item, "item_id", ""))
        tokens = float(result.get("tokens_generated", 0) or 0)
        status = str(result.get("status", "error"))
        meta = {
            "cpp_server_status": status,
            "tokens_generated": int(result.get("tokens_generated", 0) or 0),
            "prefill_ms": float(result.get("prefill_ms", 0.0) or 0.0),
            "decode_ms": float(result.get("decode_ms", 0.0) or 0.0),
            "tok_per_s": float(result.get("tok_per_s", 0.0) or 0.0),
            "cartridge": result.get("cartridge"),
            "prefill_mode": result.get("prefill_mode"),
            "callback_detached_for_decode": bool(
                result.get("callback_detached_for_decode", False)
            ),
        }
        if status == "security_override":
            meta["probe_score"] = result.get("probe_score")
            meta["probe_ran"] = bool(result.get("probe_ran", False))
            return {
                "item_id": item_id,
                "status": "verifier_veto",
                "escalation_reason": "verifier_veto",
                "tokens": 0.0,
                "tool_feedback": meta,
            }
        if status != "ok":
            meta["error"] = result.get("error") or f"unexpected status {status!r}"
            return {
                "item_id": item_id,
                "status": "parse_fail",
                "escalation_reason": "parse_fail",
                "tokens": tokens,
                "tool_feedback": meta,
            }
        text = str(result.get("text", "") or "").strip()
        try:
            parsed = json.loads(text) if text else None
        except Exception as exc:
            meta["error"] = f"invalid JSON output: {exc}"
            meta["raw_text"] = text[:400]
            return {
                "item_id": item_id,
                "status": "parse_fail",
                "escalation_reason": "parse_fail",
                "tokens": tokens,
                "tool_feedback": meta,
            }
        if not isinstance(parsed, Mapping):
            meta["error"] = "model output JSON is not an object"
            meta["raw_text"] = text[:400]
            return {
                "item_id": item_id,
                "status": "parse_fail",
                "escalation_reason": "parse_fail",
                "tokens": tokens,
                "tool_feedback": meta,
            }
        proposal_fields = {
            "status",
            "patch",
            "state",
            "rank",
            "verified",
            "blame_ids",
            "escalation_reason",
            "tool_feedback",
            "attempt_hash",
        }
        if proposal_fields & set(parsed.keys()):
            payload = {str(k): v for k, v in parsed.items() if k in proposal_fields}
            payload.setdefault("item_id", item_id)
            payload.setdefault("status", "proposed")
            payload.setdefault("tokens", tokens)
            feedback = dict(payload.get("tool_feedback") or {})
            feedback.setdefault("cpp_server", meta)
            payload["tool_feedback"] = feedback
            return payload
        return {
            "item_id": item_id,
            "patch": dict(parsed),
            "status": "proposed",
            "tokens": tokens,
            "tool_feedback": {"cpp_server": meta},
        }

    def propose_batch(
        self,
        items: Sequence[Any],
        *,
        tier: int,
    ) -> List[Any]:
        """Run each escalation item through ``/v1/onb/generate``.

        Returns ``TierProposal`` objects (imported lazily so this module stays
        stdlib-only at import time).  HTTP/timeouts become ``parse_fail``
        proposals with error diagnostics rather than aborting the whole batch.
        """
        from .escalation import TierProposal, coerce_proposal

        mode = self.proposal_mode
        cartridge = (
            self.cartridge
            if self.proposal_cartridge is None
            else self.proposal_cartridge
        )
        gbnf = self.gbnf if self.proposal_gbnf is None else self.proposal_gbnf
        max_tokens = (
            self.max_tokens
            if self.proposal_max_tokens is None
            else int(self.proposal_max_tokens)
        )
        temperature = (
            self.temperature
            if self.proposal_temperature is None
            else float(self.proposal_temperature)
        )

        out: List[Any] = []
        for item in items:
            item_id = str(getattr(item, "item_id", ""))
            prompt = self._prompt_for_item(item, int(tier))
            try:
                result = self.generate(
                    prompt,
                    mode=mode,
                    cartridge=cartridge,
                    gbnf=gbnf,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except CppServerError as exc:
                out.append(
                    TierProposal(
                        item_id=item_id,
                        status="parse_fail",
                        escalation_reason="parse_fail",
                        tokens=0.0,
                        tool_feedback={
                            "error": str(exc),
                            "status_code": getattr(exc, "status_code", None),
                            "kind": type(exc).__name__,
                        },
                    )
                )
                continue
            if self.proposal_parser is not None:
                parsed = self.proposal_parser(item, int(tier), result)
            else:
                parsed = self._default_proposal_payload(item, int(tier), result)
            if isinstance(parsed, TierProposal):
                out.append(parsed)
            elif isinstance(parsed, Mapping):
                out.append(coerce_proposal(item_id, parsed))
            else:
                out.append(
                    TierProposal(
                        item_id=item_id,
                        status="parse_fail",
                        escalation_reason="parse_fail",
                        tokens=0.0,
                        tool_feedback={
                            "error": "proposal_parser returned unsupported type",
                            "type": type(parsed).__name__,
                        },
                    )
                )
        return out


__all__ = [
    "CppServerBackend",
    "CppServerError",
    "CppServerHTTPError",
    "CppServerTimeout",
]
