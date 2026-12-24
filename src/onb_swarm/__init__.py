"""onb-swarm: stigmergic multi-role swarm lab built on ``open-neural-bus``.

Public surface for the day-one ZebraLogic benchmark:

* :mod:`onb_swarm.pheromone` — SQLite pheromone blackboard over
  ``onb.blackboard.v1`` with decay ``rho``, ``rollback_on_regress`` and the
  post-certification ``unique_sat``-only replacement guard;
* :mod:`onb_swarm.orchestrator` — four-role (Parser A, Inverse Verifier,
  Canonical Rewriter, Parser B) stigmergic loop with ``onb.trace.v2`` spans;
* :mod:`onb_swarm.mcnemar` — exact discordant-pair McNemar statistics;
* :mod:`onb_swarm.safety` — frozen-host idle-drift and fork-contract checks;
* :mod:`onb_swarm.tool`, :mod:`onb_swarm.grounding`, :mod:`onb_swarm.sync` —
  thin adapters over the public ONB tool/grounding/replication contracts.
"""

from .grounding import ClueGroundingAdapter
from .mcnemar import (
    PAIR_DEFINITIONS,
    analyze_cases,
    exact_mcnemar,
    exact_mcnemar_counts,
)
from .orchestrator import (
    DEFAULT_MAX_ROUNDS,
    DEFAULT_REWRITER_MAX_TOKENS,
    DEFAULT_RHO,
    DEFAULT_TAU_PHEROMONE,
    ROLE_BLACKBOARD,
    ROLE_PARSER_A,
    ROLE_PARSER_B,
    ROLE_REWRITER,
    ROLE_VERIFIER,
    STATUS_MULTI_SAT,
    STATUS_UNIQUE_SAT,
    STATUS_UNSAT,
    PuzzleSpec,
    clean_nodes,
    default_suspect_selector,
    emit_role_span,
    facts_from_state,
    run_swarm_puzzle,
    sanitize_rewriter_output,
    validate_trace_v2,
)
from .pheromone import (
    CluePheromoneBoard,
    calibrate_verifier_threshold,
    p_yes_from_logits,
    sigmoid,
    strict_entailment_validator,
)
from .safety import (
    IdlePassthroughBackend,
    assert_idle_zero_drift,
    idle_backend_decision,
    validate_swarm_fork_contract,
)
from .sync import export_board_packet, import_board_packet, replicate_board
from .tool import CallableSolverTool

__version__ = "0.1.0"

__all__ = [
    "ClueGroundingAdapter",
    "CluePheromoneBoard",
    "CallableSolverTool",
    "DEFAULT_MAX_ROUNDS",
    "DEFAULT_REWRITER_MAX_TOKENS",
    "DEFAULT_RHO",
    "DEFAULT_TAU_PHEROMONE",
    "IdlePassthroughBackend",
    "PAIR_DEFINITIONS",
    "PuzzleSpec",
    "ROLE_BLACKBOARD",
    "ROLE_PARSER_A",
    "ROLE_PARSER_B",
    "ROLE_REWRITER",
    "ROLE_VERIFIER",
    "STATUS_MULTI_SAT",
    "STATUS_UNIQUE_SAT",
    "STATUS_UNSAT",
    "analyze_cases",
    "assert_idle_zero_drift",
    "calibrate_verifier_threshold",
    "clean_nodes",
    "default_suspect_selector",
    "emit_role_span",
    "exact_mcnemar",
    "exact_mcnemar_counts",
    "export_board_packet",
    "facts_from_state",
    "idle_backend_decision",
    "import_board_packet",
    "p_yes_from_logits",
    "replicate_board",
    "run_swarm_puzzle",
    "sanitize_rewriter_output",
    "sigmoid",
    "strict_entailment_validator",
    "validate_swarm_fork_contract",
    "validate_trace_v2",
]
