"""Blackboard replication helpers over ``onb.sync.v1`` public APIs."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Union

from onb.sync import (
    SYNC_SCHEMA,
    export_packet,
    import_packet,
    packet_to_json,
    replicate_packet,
)

from .pheromone import CluePheromoneBoard


def export_board_packet(
    board: CluePheromoneBoard,
    *,
    job_id: Optional[str] = None,
    source: str = "onb-swarm",
    metadata: Optional[Mapping[str, Any]] = None,
    private_key: Optional[Union[bytes, str]] = None,
    key_id: Optional[str] = None,
) -> dict[str, Any]:
    return export_packet(
        board.governor,
        private_key=private_key,
        key_id=key_id,
        job_id=job_id,
        source=source,
        metadata={"clue_pheromone_rows": len(board.get(job_id)) if job_id else None, **(dict(metadata or {}))},
    )


def import_board_packet(
    board: CluePheromoneBoard,
    packet_or_json: Union[Mapping[str, Any], str, bytes],
    *,
    trusted_public_keys: Optional[Any] = None,
    require_signature: bool = False,
) -> dict[str, Any]:
    return import_packet(
        board.governor,
        packet_or_json,
        trusted_public_keys=trusted_public_keys,
        require_signature=require_signature,
    )


def replicate_board(
    source: CluePheromoneBoard,
    target: CluePheromoneBoard,
    *,
    job_id: Optional[str] = None,
) -> dict[str, Any]:
    return replicate_packet(
        source.governor,
        target.governor,
        job_id=job_id,
        private_key=None,
    )


__all__ = [
    "SYNC_SCHEMA",
    "export_board_packet",
    "import_board_packet",
    "packet_to_json",
    "replicate_board",
]
