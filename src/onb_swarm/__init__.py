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

from .fol_compiler import (
    EQ_PRED,
    FolParseError,
    FolPolicy,
    FolZ3Tool,
    LABELS as FOL_LABELS,
    STATUS_CONSISTENT as FOL_STATUS_CONSISTENT,
    STATUS_INCONSISTENT_PREMISES,
    STATUS_SANITY_REJECTED,
    STATUS_SOLVER_UNKNOWN,
    ast_to_json as fol_ast_to_json,
    build_fol_ast_schema,
    canonical_node as canonical_fol_node,
    ensure_policy_db,
    load_policy_db,
    parse_fol_formula,
    parse_fol_row,
    sanity_gate as fol_sanity_gate,
    solve_fol,
)
from .fol_loop import (
    ROLE_BLACKBOARD as FOL_ROLE_BLACKBOARD,
    ROLE_FORMALIZER_A,
    ROLE_FORMALIZER_B,
    ROLE_REWRITER as FOL_ROLE_REWRITER,
    ROLE_VERIFIER as FOL_ROLE_VERIFIER,
    ROLE_VOCAB_EXTRACTOR,
    fol_consistency_validator,
    fol_facts_from_state,
    run_fol_swarm_corpus,
)
from .escalation import (
    ESCALATION_REASONS,
    EscalationItem,
    EscalationPolicy,
    LocalTierBackend,
    RemoteHttpTierBackend,
    StageBatchedBackend,
    TierBackend,
    TierProposal,
    list_escalation_rows,
    matched_random_control,
    monotonic_rank_validator,
    run_escalation,
)
from .cpp_backend import (
    CppServerBackend,
    CppServerError,
    CppServerHTTPError,
    CppServerTimeout,
)
from .gbnf import (
    build_zebralogic_gbnf,
    build_zebralogic_single_clue_gbnf,
    gbnf_escape,
    gbnf_json_string_literal,
    gbnf_literal,
)
from .dory2_fork import (
    Dory2ForkAdapter,
    Dory2Layout,
    inspect_dory2_config,
)
from .grounding import ClueGroundingAdapter
from .knowledge_tool import (
    BridgeConsistencyFilter,
    WordNetKnowledgeTool,
    collect_unary_predicates_from_asts,
)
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
from .oracle import Oracle, OracleTool, Verdict, proposal_from_oracle
from .code_oracle import CodeTestOracle
from .sql_oracle import (
    SqlOracle,
    check_identifier_grounding,
    compare_result_rows,
    execution_accuracy,
    has_top_level_order_by,
    ordered_schema_tokens,
    sanity_gate as sql_sanity_gate,
    schema_grounding_prompt,
    schema_info_from_context,
)
from .pipeline import (
    CartridgeStatus,
    RoleSpec,
    SwarmPipeline,
    FailFastGradScaler,
    assert_finite_pre_backward,
    audit_trainable_lora_scope,
    cleanup_gpu_memory,
    frozen_prefill_continuation_logits,
    mix_within_lengths,
    monotonic_role_validator,
    pure_label_microbatch_rate,
    sanitize_task_input,
    select_compute_dtype,
    train_lora_cartridge,
    verify_cartridge,
)
from .arg_order_check import check_argument_order
from .bundle_check import check_bundle, format_bundle_result
from .safety import (
    IdlePassthroughBackend,
    assert_idle_zero_drift,
    idle_backend_decision,
    validate_swarm_fork_contract,
)
from .schema_repair import (
    DEFAULT_BROKEN_POLICY,
    DEFAULT_POLICY_RULES,
    DEFAULT_VALID_POLICY,
    PolicyRepairOracle,
    PolicyRule,
)
from .sync import export_board_packet, import_board_packet, replicate_board
from .tool import CallableSolverTool

__version__ = "0.1.0"

_BENCH_STATS_EXPORTS = frozenset(
    {"format_bench_stats", "summarize_escalation_runs", "summarize_zebralogic"}
)


def __getattr__(name: str):
    # Lazy import keeps ``python -m onb_swarm.bench_stats`` warning-free.
    if name in _BENCH_STATS_EXPORTS:
        from . import bench_stats

        return getattr(bench_stats, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ClueGroundingAdapter",
    "CluePheromoneBoard",
    "CppServerBackend",
    "CppServerError",
    "CppServerHTTPError",
    "CppServerTimeout",
    "build_zebralogic_gbnf",
    "build_zebralogic_single_clue_gbnf",
    "gbnf_escape",
    "gbnf_json_string_literal",
    "gbnf_literal",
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
    # EXP-006: WordNet bridge tool + Dory2 coda LoRA / GDP fork prep
    "WordNetKnowledgeTool",
    "BridgeConsistencyFilter",
    "collect_unary_predicates_from_asts",
    "Dory2ForkAdapter",
    "Dory2Layout",
    "inspect_dory2_config",
    # FOLIO safe FOL compiler / 4-role loop
    "EQ_PRED",
    "FolParseError",
    "FolPolicy",
    "FolZ3Tool",
    "FOL_LABELS",
    "FOL_STATUS_CONSISTENT",
    "STATUS_INCONSISTENT_PREMISES",
    "STATUS_SANITY_REJECTED",
    "STATUS_SOLVER_UNKNOWN",
    "fol_ast_to_json",
    "build_fol_ast_schema",
    "canonical_fol_node",
    "ensure_policy_db",
    "load_policy_db",
    "parse_fol_formula",
    "parse_fol_row",
    "fol_sanity_gate",
    "solve_fol",
    "FOL_ROLE_BLACKBOARD",
    "ROLE_FORMALIZER_A",
    "ROLE_FORMALIZER_B",
    "FOL_ROLE_REWRITER",
    "FOL_ROLE_VERIFIER",
    "ROLE_VOCAB_EXTRACTOR",
    "fol_consistency_validator",
    "fol_facts_from_state",
    "run_fol_swarm_corpus",
    # CPU upgrades: escalation / oracle / bench stats
    "ESCALATION_REASONS",
    "EscalationItem",
    "EscalationPolicy",
    "LocalTierBackend",
    "RemoteHttpTierBackend",
    "StageBatchedBackend",
    "TierBackend",
    "TierProposal",
    "list_escalation_rows",
    "matched_random_control",
    "monotonic_rank_validator",
    "run_escalation",
    "Oracle",
    "OracleTool",
    "Verdict",
    "proposal_from_oracle",
    "CodeTestOracle",
    "check_argument_order",
    "check_bundle",
    "format_bundle_result",
    "DEFAULT_BROKEN_POLICY",
    "DEFAULT_POLICY_RULES",
    "DEFAULT_VALID_POLICY",
    "PolicyRepairOracle",
    "PolicyRule",
    "format_bench_stats",
    "summarize_escalation_runs",
    "summarize_zebralogic",
    # EXP-009: Unified RoleSpec pipeline + read-only SQL oracle
    "RoleSpec",
    "CartridgeStatus",
    "SwarmPipeline",
    "verify_cartridge",
    "cleanup_gpu_memory",
    "mix_within_lengths",
    "pure_label_microbatch_rate",
    "assert_finite_pre_backward",
    "FailFastGradScaler",
    "train_lora_cartridge",
    "monotonic_role_validator",
    "sanitize_task_input",
    "audit_trainable_lora_scope",
    "frozen_prefill_continuation_logits",
    "select_compute_dtype",
    "SqlOracle",
    "sql_sanity_gate",
    "has_top_level_order_by",
    "compare_result_rows",
    "execution_accuracy",
    "schema_info_from_context",
    "ordered_schema_tokens",
    "schema_grounding_prompt",
    "check_identifier_grounding",
]
