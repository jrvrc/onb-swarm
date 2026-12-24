"""Safety contracts over public ``onb.backends`` and ``onb.fork`` APIs."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

from onb.backends import (
    ExecutionBackend,
    BackendUnavailableError,
    NATIVE,
    TurnBackendDecision,
    resolve_turn_backend,
)
from onb.fork import ForkDescriptor


class IdlePassthroughBackend(ExecutionBackend):
    """Inactive/host-frozen backend that must leave logits bit-identical."""

    kind = NATIVE

    def _filter_active_logits(self, logits: Any, **kwargs: Any) -> Any:
        raise RuntimeError("idle passthrough backend cannot be active")


def _max_abs_diff(a: Any, b: Any) -> float:
    if a is b:
        return 0.0
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        keys = set(a) | set(b)
        return max((_max_abs_diff(a[k], b[k]) for k in keys), default=0.0)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return float("inf")
        return max((_max_abs_diff(x, y) for x, y in zip(a, b)), default=0.0)
    try:
        return abs(float(a) - float(b))
    except (TypeError, ValueError):
        return 0.0 if a == b else float("inf")


def assert_idle_zero_drift(
    logits: Any,
    *,
    backend: Optional[ExecutionBackend] = None,
) -> Dict[str, Any]:
    """Verify the ``0.000000%`` idle-drift contract on an inactive backend."""
    be = backend or IdlePassthroughBackend()
    if be.active:
        raise RuntimeError("idle drift check requires an inactive backend")
    out = be.filter_logits(logits)
    max_diff = _max_abs_diff(logits, out)
    return {
        "idle_drift_zero": bool(max_diff == 0.0),
        "max_abs_diff": float(max_diff),
        "drift_pct": float(max_diff * 100.0),
        "backend_active": bool(be.active),
        "bit_identical": out is logits,
    }


def idle_backend_decision(
    requested: str = "lora",
    *,
    available_adapters: Sequence[str] = ("logic_lora", "inverse_verifier", "parser_b"),
) -> TurnBackendDecision:
    """Resolve IDLE_PASSTHROUGH arbitration (LoRA must downgrade to native)."""
    return resolve_turn_backend(
        requested,
        plan_mode="IDLE_PASSTHROUGH",
        available_adapters=available_adapters,
    )


def validate_swarm_fork_contract(
    *,
    num_layers: int = 28,
    sensor_tap_layer: int = 16,
    adapter_start_layer: int = 17,
    adapter_end_layer: int = 27,
) -> Dict[str, Any]:
    """Validate the unmerged upper-layer LoRA scope against ``onb.fork.v2``."""
    descriptor = ForkDescriptor(
        num_layers=int(num_layers),
        sensor_taps=(int(sensor_tap_layer),),
        adapter_start_layer=int(adapter_start_layer),
    )
    if int(adapter_end_layer) >= int(num_layers):
        raise ValueError("adapter_end_layer must be < num_layers")
    if int(adapter_start_layer) <= descriptor.L_fork:
        raise ValueError("adapter layers must start strictly above L_fork")
    return {
        "schema": descriptor.schema,
        "num_layers": descriptor.num_layers,
        "sensor_taps": list(descriptor.sensor_taps),
        "L_fork": int(descriptor.L_fork),
        "tau_layers": list(descriptor.tau_layers),
        "adapter_start_layer": int(descriptor.adapter_start_layer),
        "adapter_end_layer": int(adapter_end_layer),
        "upper_layers_only": True,
        "prefix_bytes_unchanged": True,
    }
