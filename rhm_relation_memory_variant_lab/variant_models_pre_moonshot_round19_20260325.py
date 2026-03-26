from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class VariantSpec:
    name: str
    hidden_size: int | None = None
    num_entities: int | None = None
    num_relation_cells: int | None = None
    role_dim: int | None = None
    num_bands: int = 2
    read_topk: int = 4
    read_sharpness: float = 1.45
    read_floor_fraction: float = 0.30
    generic_usage_mix: float = 0.28
    generic_coherence_mix: float = 0.20
    phase_mix: float = 0.08
    role_mix: float = 0.22
    relation_gate_scale: float = 0.0
    relation_gate_bias: float = 0.0
    recent_mix: float = 0.0
    recent_decay: float = 0.92
    refresh_scale: float = 0.12
    retention_bonus: float = 0.0
    stale_penalty: float = 0.0
    surprise_write_boost: float = 0.35
    stable_penalty_scale: float = 0.20
    relation_role_mix: float = 1.0
    memory_blend_base: float = 0.18
    memory_blend_scale: float = 0.55
    memory_blend_max: float = 0.90
    memory_update_interval: int = 1
    skip_memory_blend: float = 0.06
    skip_recency_decay: float = 0.98
    force_update_novelty_threshold: float = 10.0
    force_update_surprise_threshold: float = 10.0
    lazy_entity_updates: bool = False
    skip_entity_blend: float = 0.06
    chunk_memory_updates: bool = False
    chunk_summary_decay: float = 1.0
    chunk_update_gate_scale: float = 0.0
    chunk_update_gate_bias: float = 0.0
    chunk_update_min: float = 1.0
    fast_assoc_mix: float = 0.0
    fast_assoc_decay: float = 0.96
    hopfield_refine_mix: float = 0.0
    slow_chunk_mix: float = 0.0
    slow_chunk_decay: float = 0.95
    chunk_skip_threshold: float = 0.0
    chunk_skip_recency_decay: float = 0.992
    memory_conf_gate_scale: float = 0.0
    memory_conf_gate_bias: float = 0.0
    assoc_conf_gate_scale: float = 0.0
    assoc_conf_gate_bias: float = 0.0
    delta_write_mix: float = 0.0
    exp_memory_gate_scale: float = 0.0
    exp_memory_gate_bias: float = 0.0
    adaptive_retention_mix: float = 0.0
    final_query_chunk_mix: float = 0.0
    transport_delta_mix: float = 0.0
    transport_post_gate_scale: float = 0.0
    transport_post_gate_bias: float = 0.0
    transport_residual_mix: float = 0.0
    relation_on_demand_floor: float = 1.0
    fused_input_delta_proj: bool = False
    role_score_rank: int = 0
    contrastive_read_mix: float = 0.0
    chunk_proto_mix: float = 0.0
    chunk_proto_decay: float = 0.90
    write_budget_scale: float = 0.0
    utility_read_mix: float = 0.0
    utility_retention_mix: float = 0.0
    utility_decay: float = 0.96
    semantic_trace_mix: float = 0.0
    semantic_trace_decay: float = 0.96
    semantic_query_mix: float = 0.0
    semantic_skip_mix: float = 0.0
    orthogonal_semantic_mix: float = 0.0
    persistent_trace_mix: float = 0.0
    persistent_trace_decay: float = 0.98
    persistent_query_mix: float = 0.0
    correction_memory_mix: float = 0.0
    uncertainty_skip_mix: float = 0.0
    consensus_memory_mix: float = 0.0
    reweave_trace_mix: float = 0.0
    reweave_trace_decay: float = 0.97
    reweave_query_mix: float = 0.0
    anti_trace_mix: float = 0.0
    anti_trace_decay: float = 0.97
    anti_query_mix: float = 0.0
    episodic_trace_mix: float = 0.0
    episodic_trace_decay: float = 0.98
    episodic_query_mix: float = 0.0
    consistency_trace_mix: float = 0.0
    consistency_trace_decay: float = 0.97
    consistency_query_mix: float = 0.0
    innovation_trace_mix: float = 0.0
    innovation_trace_decay: float = 0.97
    innovation_query_mix: float = 0.0
    residual_trace_mix: float = 0.0
    residual_trace_decay: float = 0.97
    residual_query_mix: float = 0.0
    repair_trace_mix: float = 0.0
    repair_trace_decay: float = 0.97
    repair_query_mix: float = 0.0
    skip_replay_mix: float = 0.0
    utility_trace_mix: float = 0.0
    utility_trace_decay: float = 0.97
    utility_query_mix: float = 0.0
    compress_trace_mix: float = 0.0
    compress_trace_decay: float = 0.97
    compress_query_mix: float = 0.0
    cache_trace_mix: float = 0.0
    cache_trace_decay: float = 0.97
    cache_query_mix: float = 0.0
    stability_trace_mix: float = 0.0
    stability_trace_decay: float = 0.98
    stability_query_mix: float = 0.0
    overwrite_guard_mix: float = 0.0
    checkpoint_trace_mix: float = 0.0
    checkpoint_trace_decay: float = 0.98
    checkpoint_query_mix: float = 0.0
    bridge_trace_mix: float = 0.0
    bridge_trace_decay: float = 0.97
    bridge_query_mix: float = 0.0
    surprise_cache_mix: float = 0.0
    surprise_cache_decay: float = 0.97
    surprise_query_mix: float = 0.0
    poison_shield_mix: float = 0.0
    rewrite_trace_mix: float = 0.0
    rewrite_trace_decay: float = 0.97
    rewrite_query_mix: float = 0.0
    patch_trace_mix: float = 0.0
    patch_trace_decay: float = 0.97
    patch_query_mix: float = 0.0
    erase_trace_mix: float = 0.0
    erase_trace_decay: float = 0.97
    erase_query_mix: float = 0.0
    bridge_delta_mix: float = 0.0
    orthopatch_mix: float = 0.0
    conflict_rewrite_mix: float = 0.0
    preserve_edit_mix: float = 0.0
    delta_repair_mix: float = 0.0
    selective_edit_mix: float = 0.0
    reconstruct_mix: float = 0.0


VARIANT_SPECS: dict[str, VariantSpec] = {
    "retentive_soft": VariantSpec(
        name="retentive_soft",
        read_topk=6,
        read_sharpness=1.20,
        read_floor_fraction=0.55,
        refresh_scale=0.18,
        retention_bonus=0.018,
        stale_penalty=-0.01,
        surprise_write_boost=0.28,
        role_mix=0.14,
        phase_mix=0.10,
    ),
    "gated_role": VariantSpec(
        name="gated_role",
        read_topk=5,
        read_sharpness=1.35,
        read_floor_fraction=0.35,
        role_mix=0.52,
        relation_gate_scale=3.0,
        relation_gate_bias=-0.55,
        refresh_scale=0.10,
        retention_bonus=0.008,
        relation_role_mix=1.15,
    ),
    "recent_shortlist": VariantSpec(
        name="recent_shortlist",
        read_topk=4,
        read_sharpness=1.45,
        read_floor_fraction=0.28,
        recent_mix=0.60,
        recent_decay=0.95,
        refresh_scale=0.20,
        role_mix=0.18,
    ),
    "surprise_writer": VariantSpec(
        name="surprise_writer",
        read_topk=5,
        read_sharpness=1.35,
        read_floor_fraction=0.42,
        refresh_scale=0.08,
        retention_bonus=0.010,
        stale_penalty=0.040,
        surprise_write_boost=0.62,
        stable_penalty_scale=0.10,
        role_mix=0.18,
    ),
    "hybrid_gate_cache": VariantSpec(
        name="hybrid_gate_cache",
        read_topk=5,
        read_sharpness=1.30,
        read_floor_fraction=0.38,
        role_mix=0.34,
        relation_gate_scale=2.4,
        relation_gate_bias=-0.40,
        recent_mix=0.28,
        recent_decay=0.94,
        refresh_scale=0.16,
        retention_bonus=0.012,
        stale_penalty=0.015,
        surprise_write_boost=0.45,
        relation_role_mix=0.85,
    ),
    "surprise_role_gate": VariantSpec(
        name="surprise_role_gate",
        read_topk=5,
        read_sharpness=1.34,
        read_floor_fraction=0.40,
        role_mix=0.26,
        relation_gate_scale=1.8,
        relation_gate_bias=-0.30,
        recent_mix=0.08,
        recent_decay=0.93,
        refresh_scale=0.10,
        retention_bonus=0.010,
        stale_penalty=0.025,
        surprise_write_boost=0.60,
        stable_penalty_scale=0.12,
        relation_role_mix=0.72,
    ),
    "surprise_role_gate_fast": VariantSpec(
        name="surprise_role_gate_fast",
        hidden_size=32,
        num_entities=10,
        num_relation_cells=12,
        role_dim=12,
        read_topk=4,
        read_sharpness=1.28,
        read_floor_fraction=0.34,
        role_mix=0.22,
        relation_gate_scale=1.6,
        relation_gate_bias=-0.34,
        recent_mix=0.06,
        recent_decay=0.93,
        refresh_scale=0.08,
        retention_bonus=0.008,
        stale_penalty=0.020,
        surprise_write_boost=0.56,
        stable_penalty_scale=0.12,
        relation_role_mix=0.66,
    ),
    "surprise_role_gate_strided": VariantSpec(
        name="surprise_role_gate_strided",
        read_topk=5,
        read_sharpness=1.34,
        read_floor_fraction=0.40,
        role_mix=0.24,
        relation_gate_scale=1.8,
        relation_gate_bias=-0.30,
        recent_mix=0.08,
        recent_decay=0.93,
        refresh_scale=0.10,
        retention_bonus=0.010,
        stale_penalty=0.025,
        surprise_write_boost=0.60,
        stable_penalty_scale=0.12,
        relation_role_mix=0.72,
        memory_update_interval=2,
        skip_memory_blend=0.08,
        skip_recency_decay=0.985,
    ),
    "surprise_role_gate_strided_lowrank": VariantSpec(
        name="surprise_role_gate_strided_lowrank",
        num_entities=10,
        num_relation_cells=12,
        role_dim=12,
        read_topk=4,
        read_sharpness=1.30,
        read_floor_fraction=0.38,
        role_mix=0.22,
        relation_gate_scale=1.6,
        relation_gate_bias=-0.30,
        recent_mix=0.06,
        recent_decay=0.93,
        refresh_scale=0.08,
        retention_bonus=0.010,
        stale_penalty=0.025,
        surprise_write_boost=0.58,
        stable_penalty_scale=0.12,
        relation_role_mix=0.68,
        memory_update_interval=2,
        skip_memory_blend=0.08,
        skip_recency_decay=0.985,
    ),
    "surprise_role_gate_adaptive_sparse": VariantSpec(
        name="surprise_role_gate_adaptive_sparse",
        num_entities=10,
        num_relation_cells=10,
        role_dim=10,
        read_topk=3,
        read_sharpness=1.28,
        read_floor_fraction=0.34,
        role_mix=0.20,
        relation_gate_scale=1.5,
        relation_gate_bias=-0.32,
        recent_mix=0.05,
        recent_decay=0.93,
        refresh_scale=0.07,
        retention_bonus=0.010,
        stale_penalty=0.020,
        surprise_write_boost=0.56,
        stable_penalty_scale=0.12,
        relation_role_mix=0.64,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.988,
        force_update_novelty_threshold=0.58,
        force_update_surprise_threshold=0.56,
    ),
    "surprise_role_gate_strided_microcells": VariantSpec(
        name="surprise_role_gate_strided_microcells",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.26,
        read_floor_fraction=0.34,
        role_mix=0.18,
        relation_gate_scale=1.4,
        relation_gate_bias=-0.34,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.06,
        retention_bonus=0.010,
        stale_penalty=0.018,
        surprise_write_boost=0.56,
        stable_penalty_scale=0.12,
        relation_role_mix=0.60,
        memory_update_interval=2,
        skip_memory_blend=0.08,
        skip_recency_decay=0.988,
    ),
    "surprise_role_gate_microcells_balanced": VariantSpec(
        name="surprise_role_gate_microcells_balanced",
        num_entities=8,
        num_relation_cells=8,
        role_dim=10,
        read_topk=4,
        read_sharpness=1.24,
        read_floor_fraction=0.40,
        role_mix=0.16,
        relation_gate_scale=1.3,
        relation_gate_bias=-0.36,
        recent_mix=0.05,
        recent_decay=0.93,
        refresh_scale=0.08,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.56,
        memory_update_interval=2,
        skip_memory_blend=0.08,
        skip_recency_decay=0.988,
    ),
    "surprise_role_gate_microcells_stride3": VariantSpec(
        name="surprise_role_gate_microcells_stride3",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
    ),
    "surprise_role_gate_microcells_stride3_lazyentities": VariantSpec(
        name="surprise_role_gate_microcells_stride3_lazyentities",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
    ),
    "research_act_halting": VariantSpec(
        name="research_act_halting",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.1,
        chunk_update_min=0.28,
    ),
    "research_retentive_chunk": VariantSpec(
        name="research_retentive_chunk",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_summary_decay=0.72,
    ),
    "research_fast_assoc": VariantSpec(
        name="research_fast_assoc",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        fast_assoc_mix=0.22,
        fast_assoc_decay=0.965,
    ),
    "research_hopfield_refine": VariantSpec(
        name="research_hopfield_refine",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        hopfield_refine_mix=0.55,
    ),
    "research_multiscale_slow": VariantSpec(
        name="research_multiscale_slow",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        slow_chunk_mix=0.18,
        slow_chunk_decay=0.94,
    ),
    "research_combo_halting_assoc": VariantSpec(
        name="research_combo_halting_assoc",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.1,
        chunk_update_min=0.28,
        fast_assoc_mix=0.18,
        fast_assoc_decay=0.965,
    ),
    "research_combo_halting_assoc_skip": VariantSpec(
        name="research_combo_halting_assoc_skip",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.1,
        chunk_update_min=0.28,
        fast_assoc_mix=0.18,
        fast_assoc_decay=0.965,
        chunk_skip_threshold=0.50,
        chunk_skip_recency_decay=0.994,
    ),
    "research_combo_halting_assoc_skip_tuned": VariantSpec(
        name="research_combo_halting_assoc_skip_tuned",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.6,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.22,
        fast_assoc_mix=0.14,
        fast_assoc_decay=0.968,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
    ),
    "research_combo_confgate": VariantSpec(
        name="research_combo_confgate",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.1,
        chunk_update_min=0.28,
        fast_assoc_mix=0.18,
        fast_assoc_decay=0.965,
        memory_conf_gate_scale=4.0,
        memory_conf_gate_bias=-1.6,
        assoc_conf_gate_scale=4.5,
        assoc_conf_gate_bias=-2.0,
    ),
    "research_combo_confgate_tuned": VariantSpec(
        name="research_combo_confgate_tuned",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.5,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.24,
        fast_assoc_mix=0.14,
        fast_assoc_decay=0.968,
        memory_conf_gate_scale=5.0,
        memory_conf_gate_bias=-2.0,
        assoc_conf_gate_scale=5.5,
        assoc_conf_gate_bias=-2.5,
    ),
    "research_delta_write": VariantSpec(
        name="research_delta_write",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.1,
        chunk_update_min=0.28,
        fast_assoc_mix=0.18,
        fast_assoc_decay=0.965,
        delta_write_mix=0.55,
    ),
    "research_xgate_memory": VariantSpec(
        name="research_xgate_memory",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.1,
        chunk_update_min=0.28,
        fast_assoc_mix=0.18,
        fast_assoc_decay=0.965,
        exp_memory_gate_scale=2.0,
        exp_memory_gate_bias=-1.1,
    ),
    "research_adaptive_retention": VariantSpec(
        name="research_adaptive_retention",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.1,
        chunk_update_min=0.28,
        fast_assoc_mix=0.18,
        fast_assoc_decay=0.965,
        adaptive_retention_mix=0.08,
    ),
    "research_sparse_admission": VariantSpec(
        name="research_sparse_admission",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.18,
        generic_usage_mix=0.30,
        generic_coherence_mix=0.22,
        phase_mix=0.08,
        role_mix=0.12,
        relation_gate_scale=1.1,
        relation_gate_bias=-0.48,
        recent_mix=0.06,
        recent_decay=0.94,
        refresh_scale=0.03,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.12,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=3,
        skip_memory_blend=0.04,
        skip_recency_decay=0.992,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.4,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.20,
        fast_assoc_mix=0.12,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
    ),
    "research_query_residual": VariantSpec(
        name="research_query_residual",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.1,
        chunk_update_min=0.28,
        fast_assoc_mix=0.18,
        fast_assoc_decay=0.965,
        final_query_chunk_mix=0.18,
    ),
    "research_delta_xgate_combo": VariantSpec(
        name="research_delta_xgate_combo",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.1,
        chunk_update_min=0.28,
        fast_assoc_mix=0.18,
        fast_assoc_decay=0.965,
        delta_write_mix=0.45,
        exp_memory_gate_scale=1.6,
        exp_memory_gate_bias=-0.9,
    ),
    "research_transport_delta": VariantSpec(
        name="research_transport_delta",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.1,
        chunk_update_min=0.28,
        fast_assoc_mix=0.18,
        fast_assoc_decay=0.965,
        adaptive_retention_mix=0.08,
        transport_delta_mix=0.30,
    ),
    "research_transport_xgate": VariantSpec(
        name="research_transport_xgate",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.1,
        chunk_update_min=0.28,
        fast_assoc_mix=0.18,
        fast_assoc_decay=0.965,
        adaptive_retention_mix=0.08,
        transport_delta_mix=0.24,
        transport_post_gate_scale=3.0,
        transport_post_gate_bias=-1.0,
        transport_residual_mix=0.10,
    ),
    "research_hierarchical_query": VariantSpec(
        name="research_hierarchical_query",
        num_entities=8,
        num_relation_cells=8,
        role_dim=8,
        read_topk=3,
        read_sharpness=1.24,
        read_floor_fraction=0.32,
        role_mix=0.16,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.40,
        recent_mix=0.04,
        recent_decay=0.93,
        refresh_scale=0.05,
        retention_bonus=0.010,
        stale_penalty=0.016,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.11,
        relation_role_mix=0.54,
        memory_update_interval=3,
        skip_memory_blend=0.07,
        skip_recency_decay=0.990,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_summary_decay=0.82,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.1,
        chunk_update_min=0.28,
        fast_assoc_mix=0.18,
        fast_assoc_decay=0.965,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.96,
        final_query_chunk_mix=0.22,
    ),
    "research_conditional_relation": VariantSpec(
        name="research_conditional_relation",
        num_entities=8,
        num_relation_cells=7,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.20,
        generic_usage_mix=0.30,
        generic_coherence_mix=0.22,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.6,
        relation_gate_bias=-0.75,
        recent_mix=0.03,
        recent_decay=0.94,
        refresh_scale=0.04,
        retention_bonus=0.010,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.14,
        memory_blend_scale=0.48,
        memory_blend_max=0.76,
        memory_update_interval=3,
        skip_memory_blend=0.05,
        skip_recency_decay=0.992,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.24,
        fast_assoc_mix=0.14,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
    ),
    "research_relation_on_demand": VariantSpec(
        name="research_relation_on_demand",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.32,
        read_floor_fraction=0.18,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.5,
        relation_gate_bias=-0.68,
        recent_mix=0.03,
        recent_decay=0.94,
        refresh_scale=0.035,
        retention_bonus=0.010,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.42,
        memory_blend_base=0.12,
        memory_blend_scale=0.40,
        memory_blend_max=0.72,
        memory_update_interval=3,
        skip_memory_blend=0.04,
        skip_recency_decay=0.992,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.22,
        fast_assoc_mix=0.12,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        relation_on_demand_floor=0.18,
    ),
    "research_deep_synthesis": VariantSpec(
        name="research_deep_synthesis",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.30,
        read_floor_fraction=0.18,
        generic_usage_mix=0.24,
        generic_coherence_mix=0.18,
        phase_mix=0.06,
        role_mix=0.11,
        relation_gate_scale=1.2,
        relation_gate_bias=-0.60,
        recent_mix=0.03,
        recent_decay=0.94,
        refresh_scale=0.035,
        retention_bonus=0.010,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.42,
        memory_blend_base=0.12,
        memory_blend_scale=0.40,
        memory_blend_max=0.74,
        memory_update_interval=3,
        skip_memory_blend=0.04,
        skip_recency_decay=0.992,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_summary_decay=0.84,
        chunk_update_gate_scale=3.4,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.24,
        fast_assoc_mix=0.14,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.06,
        slow_chunk_decay=0.96,
        final_query_chunk_mix=0.18,
        transport_delta_mix=0.24,
    ),
    "research_sparse_conditional": VariantSpec(
        name="research_sparse_conditional",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.18,
        generic_usage_mix=0.30,
        generic_coherence_mix=0.22,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.45,
        relation_gate_bias=-0.68,
        recent_mix=0.05,
        recent_decay=0.94,
        refresh_scale=0.032,
        retention_bonus=0.011,
        stale_penalty=0.014,
        surprise_write_boost=0.51,
        stable_penalty_scale=0.11,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.44,
        memory_blend_max=0.72,
        memory_update_interval=3,
        skip_memory_blend=0.04,
        skip_recency_decay=0.992,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.3,
        chunk_update_gate_bias=-1.25,
        chunk_update_min=0.20,
        fast_assoc_mix=0.12,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
    ),
    "research_sparse_deeplite": VariantSpec(
        name="research_sparse_deeplite",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.30,
        read_floor_fraction=0.18,
        generic_usage_mix=0.26,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.11,
        relation_gate_scale=1.20,
        relation_gate_bias=-0.58,
        recent_mix=0.04,
        recent_decay=0.94,
        refresh_scale=0.030,
        retention_bonus=0.010,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.42,
        memory_blend_base=0.12,
        memory_blend_scale=0.40,
        memory_blend_max=0.72,
        memory_update_interval=3,
        skip_memory_blend=0.04,
        skip_recency_decay=0.992,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_summary_decay=0.88,
        chunk_update_gate_scale=3.3,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.22,
        fast_assoc_mix=0.12,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.04,
        slow_chunk_decay=0.97,
        final_query_chunk_mix=0.10,
    ),
    "research_sparse_assoclite": VariantSpec(
        name="research_sparse_assoclite",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.32,
        read_floor_fraction=0.18,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.21,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.18,
        relation_gate_bias=-0.50,
        recent_mix=0.05,
        recent_decay=0.94,
        refresh_scale=0.03,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.11,
        relation_role_mix=0.48,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=3,
        skip_memory_blend=0.04,
        skip_recency_decay=0.992,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.4,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.20,
        fast_assoc_mix=0.16,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
    ),
    "research_sparse_assoclite_skiplight": VariantSpec(
        name="research_sparse_assoclite_skiplight",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.32,
        read_floor_fraction=0.18,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.21,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.18,
        relation_gate_bias=-0.50,
        recent_mix=0.05,
        recent_decay=0.94,
        refresh_scale=0.03,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.11,
        relation_role_mix=0.48,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=3,
        skip_memory_blend=0.04,
        skip_recency_decay=0.992,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.4,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.20,
        fast_assoc_mix=0.16,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        chunk_skip_threshold=0.50,
        chunk_skip_recency_decay=0.994,
    ),
    "research_sparse_assoclite_condfloor": VariantSpec(
        name="research_sparse_assoclite_condfloor",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.32,
        read_floor_fraction=0.18,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.21,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.44,
        relation_gate_bias=-0.70,
        recent_mix=0.05,
        recent_decay=0.94,
        refresh_scale=0.03,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.11,
        relation_role_mix=0.48,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=3,
        skip_memory_blend=0.04,
        skip_recency_decay=0.992,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.4,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.20,
        fast_assoc_mix=0.16,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        relation_on_demand_floor=0.18,
    ),
    "research_sparse_assoclite_relsharp": VariantSpec(
        name="research_sparse_assoclite_relsharp",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.42,
        read_floor_fraction=0.16,
        generic_usage_mix=0.26,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.13,
        relation_gate_scale=1.34,
        relation_gate_bias=-0.58,
        recent_mix=0.05,
        recent_decay=0.94,
        refresh_scale=0.03,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.11,
        relation_role_mix=0.52,
        memory_blend_base=0.11,
        memory_blend_scale=0.40,
        memory_blend_max=0.70,
        memory_update_interval=3,
        skip_memory_blend=0.04,
        skip_recency_decay=0.992,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.4,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.18,
        fast_assoc_mix=0.16,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
    ),
    "research_sparse_assoclite_chunkresid": VariantSpec(
        name="research_sparse_assoclite_chunkresid",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.32,
        read_floor_fraction=0.18,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.21,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.18,
        relation_gate_bias=-0.50,
        recent_mix=0.05,
        recent_decay=0.94,
        refresh_scale=0.03,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.11,
        relation_role_mix=0.48,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=4,
        skip_memory_blend=0.05,
        skip_recency_decay=0.993,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.1,
        chunk_update_gate_bias=-1.1,
        chunk_update_min=0.20,
        fast_assoc_mix=0.16,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.05,
        slow_chunk_decay=0.97,
        final_query_chunk_mix=0.10,
    ),
    "research_sparse_assoclite_assocfallback": VariantSpec(
        name="research_sparse_assoclite_assocfallback",
        num_entities=8,
        num_relation_cells=5,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.28,
        read_floor_fraction=0.22,
        generic_usage_mix=0.32,
        generic_coherence_mix=0.24,
        phase_mix=0.05,
        role_mix=0.08,
        relation_gate_scale=1.55,
        relation_gate_bias=-0.78,
        recent_mix=0.04,
        recent_decay=0.94,
        refresh_scale=0.028,
        retention_bonus=0.010,
        stale_penalty=0.013,
        surprise_write_boost=0.48,
        stable_penalty_scale=0.10,
        relation_role_mix=0.34,
        memory_blend_base=0.14,
        memory_blend_scale=0.38,
        memory_blend_max=0.68,
        memory_update_interval=3,
        skip_memory_blend=0.04,
        skip_recency_decay=0.992,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.22,
        fast_assoc_mix=0.22,
        fast_assoc_decay=0.974,
        adaptive_retention_mix=0.08,
        relation_on_demand_floor=0.16,
    ),
    "research_sparse_assoclite_condskip": VariantSpec(
        name="research_sparse_assoclite_condskip",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.18,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.21,
        phase_mix=0.06,
        role_mix=0.11,
        relation_gate_scale=1.44,
        relation_gate_bias=-0.70,
        recent_mix=0.04,
        recent_decay=0.94,
        refresh_scale=0.032,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.42,
        memory_blend_base=0.13,
        memory_blend_scale=0.44,
        memory_blend_max=0.74,
        memory_update_interval=3,
        skip_memory_blend=0.04,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.3,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.20,
        fast_assoc_mix=0.16,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        chunk_skip_threshold=0.50,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.18,
    ),
    "compute_fusedpair_assoclite": VariantSpec(
        name="compute_fusedpair_assoclite",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.32,
        read_floor_fraction=0.18,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.21,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.18,
        relation_gate_bias=-0.50,
        recent_mix=0.05,
        recent_decay=0.94,
        refresh_scale=0.03,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.11,
        relation_role_mix=0.48,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=3,
        skip_memory_blend=0.04,
        skip_recency_decay=0.992,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.4,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.20,
        fast_assoc_mix=0.16,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        fused_input_delta_proj=True,
    ),
    "compute_lowrankrole_assoclite": VariantSpec(
        name="compute_lowrankrole_assoclite",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.32,
        read_floor_fraction=0.18,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.21,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.18,
        relation_gate_bias=-0.50,
        recent_mix=0.05,
        recent_decay=0.94,
        refresh_scale=0.03,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.11,
        relation_role_mix=0.48,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=3,
        skip_memory_blend=0.04,
        skip_recency_decay=0.992,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.4,
        chunk_update_gate_bias=-1.2,
        chunk_update_min=0.20,
        fast_assoc_mix=0.16,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        role_score_rank=4,
    ),
    "compute_celllite_condskip": VariantSpec(
        name="compute_celllite_condskip",
        num_entities=7,
        num_relation_cells=4,
        role_dim=6,
        read_topk=1,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.48,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.40,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=4,
        skip_memory_blend=0.05,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.15,
        chunk_update_min=0.20,
        fast_assoc_mix=0.12,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.16,
    ),
    "compute_entitylite_chunkresid": VariantSpec(
        name="compute_entitylite_chunkresid",
        num_entities=6,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.30,
        read_floor_fraction=0.18,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.11,
        relation_gate_scale=1.18,
        relation_gate_bias=-0.50,
        recent_mix=0.05,
        recent_decay=0.94,
        refresh_scale=0.028,
        retention_bonus=0.011,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.11,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.40,
        memory_blend_max=0.70,
        memory_update_interval=4,
        skip_memory_blend=0.05,
        skip_recency_decay=0.993,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.1,
        chunk_update_gate_bias=-1.1,
        chunk_update_min=0.20,
        fast_assoc_mix=0.12,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.05,
        slow_chunk_decay=0.97,
        final_query_chunk_mix=0.10,
    ),
    "compute_combo_fastbase": VariantSpec(
        name="compute_combo_fastbase",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.18,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.21,
        phase_mix=0.06,
        role_mix=0.11,
        relation_gate_scale=1.40,
        relation_gate_bias=-0.68,
        recent_mix=0.04,
        recent_decay=0.94,
        refresh_scale=0.032,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.42,
        memory_blend_base=0.13,
        memory_blend_scale=0.44,
        memory_blend_max=0.74,
        memory_update_interval=4,
        skip_memory_blend=0.05,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.15,
        chunk_update_gate_bias=-1.12,
        chunk_update_min=0.20,
        fast_assoc_mix=0.14,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.05,
        slow_chunk_decay=0.97,
        final_query_chunk_mix=0.10,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.18,
        fused_input_delta_proj=True,
    ),
    "moonshot_celllite_confgate": VariantSpec(
        name="moonshot_celllite_confgate",
        num_entities=7,
        num_relation_cells=4,
        role_dim=6,
        read_topk=1,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.48,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.40,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=4,
        skip_memory_blend=0.05,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.15,
        chunk_update_min=0.20,
        fast_assoc_mix=0.12,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.16,
        memory_conf_gate_scale=4.0,
        memory_conf_gate_bias=-1.0,
        assoc_conf_gate_scale=4.0,
        assoc_conf_gate_bias=-1.0,
        exp_memory_gate_scale=1.4,
        exp_memory_gate_bias=-0.4,
    ),
    "moonshot_celllite_delta": VariantSpec(
        name="moonshot_celllite_delta",
        num_entities=7,
        num_relation_cells=4,
        role_dim=6,
        read_topk=1,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.48,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.38,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=4,
        skip_memory_blend=0.05,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.15,
        chunk_update_min=0.20,
        fast_assoc_mix=0.12,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.16,
        delta_write_mix=0.35,
    ),
    "moonshot_celllite_transport": VariantSpec(
        name="moonshot_celllite_transport",
        num_entities=7,
        num_relation_cells=4,
        role_dim=6,
        read_topk=1,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.48,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.40,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=4,
        skip_memory_blend=0.05,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.15,
        chunk_update_min=0.20,
        fast_assoc_mix=0.12,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.16,
        transport_delta_mix=0.18,
        transport_post_gate_scale=2.6,
        transport_post_gate_bias=-0.2,
        transport_residual_mix=0.05,
    ),
    "moonshot_celllite_refine": VariantSpec(
        name="moonshot_celllite_refine",
        num_entities=7,
        num_relation_cells=4,
        role_dim=6,
        read_topk=1,
        read_sharpness=1.32,
        read_floor_fraction=0.12,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.54,
        relation_gate_bias=-0.76,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.40,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=4,
        skip_memory_blend=0.05,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.15,
        chunk_update_min=0.20,
        fast_assoc_mix=0.12,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.14,
        hopfield_refine_mix=0.18,
    ),
    "moonshot_combo_conftransport": VariantSpec(
        name="moonshot_combo_conftransport",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.18,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.21,
        phase_mix=0.06,
        role_mix=0.11,
        relation_gate_scale=1.42,
        relation_gate_bias=-0.70,
        recent_mix=0.04,
        recent_decay=0.94,
        refresh_scale=0.032,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.42,
        memory_blend_base=0.13,
        memory_blend_scale=0.44,
        memory_blend_max=0.74,
        memory_update_interval=4,
        skip_memory_blend=0.05,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.15,
        chunk_update_gate_bias=-1.12,
        chunk_update_min=0.20,
        fast_assoc_mix=0.14,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.05,
        slow_chunk_decay=0.97,
        final_query_chunk_mix=0.10,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.18,
        fused_input_delta_proj=True,
        memory_conf_gate_scale=4.0,
        memory_conf_gate_bias=-0.8,
        assoc_conf_gate_scale=4.0,
        assoc_conf_gate_bias=-0.8,
        transport_delta_mix=0.16,
        transport_post_gate_scale=2.2,
        transport_post_gate_bias=-0.15,
        transport_residual_mix=0.04,
    ),
    "moonshot_delta_transport_hybrid": VariantSpec(
        name="moonshot_delta_transport_hybrid",
        num_entities=7,
        num_relation_cells=4,
        role_dim=6,
        read_topk=1,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.48,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.38,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=4,
        skip_memory_blend=0.05,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.15,
        chunk_update_gate_bias=-1.10,
        chunk_update_min=0.20,
        fast_assoc_mix=0.12,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.16,
        delta_write_mix=0.35,
        transport_delta_mix=0.16,
        transport_post_gate_scale=2.2,
        transport_post_gate_bias=-0.12,
        transport_residual_mix=0.05,
    ),
    "moonshot_retnet_chunk": VariantSpec(
        name="moonshot_retnet_chunk",
        num_entities=7,
        num_relation_cells=4,
        role_dim=6,
        read_topk=1,
        read_sharpness=1.34,
        read_floor_fraction=0.14,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.46,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.40,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.88,
        chunk_update_gate_scale=3.0,
        chunk_update_gate_bias=-1.05,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.975,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.50,
        chunk_skip_recency_decay=0.995,
        relation_on_demand_floor=0.16,
        delta_write_mix=0.28,
    ),
    "moonshot_retnet_fusedpair": VariantSpec(
        name="moonshot_retnet_fusedpair",
        num_entities=7,
        num_relation_cells=4,
        role_dim=6,
        read_topk=1,
        read_sharpness=1.34,
        read_floor_fraction=0.14,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.46,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.40,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.0,
        chunk_update_gate_bias=-1.05,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.975,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.50,
        chunk_skip_recency_decay=0.995,
        relation_on_demand_floor=0.16,
        delta_write_mix=0.28,
        fused_input_delta_proj=True,
    ),
    "moonshot_retnet_transportdelta": VariantSpec(
        name="moonshot_retnet_transportdelta",
        num_entities=7,
        num_relation_cells=4,
        role_dim=6,
        read_topk=1,
        read_sharpness=1.34,
        read_floor_fraction=0.14,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.46,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.40,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.88,
        chunk_update_gate_scale=3.0,
        chunk_update_gate_bias=-1.05,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.975,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.50,
        chunk_skip_recency_decay=0.995,
        relation_on_demand_floor=0.16,
        delta_write_mix=0.28,
        transport_delta_mix=0.12,
        transport_post_gate_scale=1.8,
        transport_post_gate_bias=-0.18,
        transport_residual_mix=0.04,
    ),
    "moonshot_retnet_micromemory": VariantSpec(
        name="moonshot_retnet_micromemory",
        num_entities=6,
        num_relation_cells=3,
        role_dim=5,
        read_topk=1,
        read_sharpness=1.32,
        read_floor_fraction=0.12,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.18,
        phase_mix=0.05,
        role_mix=0.08,
        relation_gate_scale=1.40,
        relation_gate_bias=-0.76,
        recent_mix=0.03,
        recent_decay=0.948,
        refresh_scale=0.024,
        retention_bonus=0.012,
        stale_penalty=0.012,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.10,
        relation_role_mix=0.36,
        memory_blend_base=0.11,
        memory_blend_scale=0.38,
        memory_blend_max=0.68,
        memory_update_interval=6,
        skip_memory_blend=0.05,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.12,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.1,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.20,
        fast_assoc_mix=0.08,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.06,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.978,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.14,
        delta_write_mix=0.26,
    ),
    "moonshot_retnet_relboost": VariantSpec(
        name="moonshot_retnet_relboost",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.16,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.54,
        relation_gate_bias=-0.70,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.032,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.48,
        memory_blend_base=0.12,
        memory_blend_scale=0.44,
        memory_blend_max=0.74,
        memory_update_interval=4,
        skip_memory_blend=0.06,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.87,
        chunk_update_gate_scale=3.1,
        chunk_update_gate_bias=-1.00,
        chunk_update_min=0.24,
        fast_assoc_mix=0.11,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.975,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.20,
        delta_write_mix=0.30,
    ),
    "moonshot_relboost_contrastive": VariantSpec(
        name="moonshot_relboost_contrastive",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.38,
        read_floor_fraction=0.14,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.56,
        relation_gate_bias=-0.68,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.032,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.50,
        memory_blend_base=0.12,
        memory_blend_scale=0.44,
        memory_blend_max=0.74,
        memory_update_interval=4,
        skip_memory_blend=0.06,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.87,
        chunk_update_gate_scale=3.1,
        chunk_update_gate_bias=-1.00,
        chunk_update_min=0.24,
        fast_assoc_mix=0.11,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.975,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.20,
        delta_write_mix=0.30,
        contrastive_read_mix=0.18,
    ),
    "moonshot_relboost_proto": VariantSpec(
        name="moonshot_relboost_proto",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.16,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.54,
        relation_gate_bias=-0.70,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.032,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.48,
        memory_blend_base=0.12,
        memory_blend_scale=0.44,
        memory_blend_max=0.74,
        memory_update_interval=4,
        skip_memory_blend=0.06,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.87,
        chunk_update_gate_scale=3.1,
        chunk_update_gate_bias=-1.00,
        chunk_update_min=0.24,
        fast_assoc_mix=0.11,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.975,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.20,
        delta_write_mix=0.30,
        chunk_proto_mix=0.14,
        chunk_proto_decay=0.88,
    ),
    "moonshot_relboost_budget": VariantSpec(
        name="moonshot_relboost_budget",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.16,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.54,
        relation_gate_bias=-0.70,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.032,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.48,
        memory_blend_base=0.12,
        memory_blend_scale=0.44,
        memory_blend_max=0.74,
        memory_update_interval=4,
        skip_memory_blend=0.06,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.87,
        chunk_update_gate_scale=3.1,
        chunk_update_gate_bias=-1.00,
        chunk_update_min=0.24,
        fast_assoc_mix=0.11,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.975,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.20,
        delta_write_mix=0.30,
        write_budget_scale=0.42,
    ),
    "moonshot_relboost_contrastive_proto": VariantSpec(
        name="moonshot_relboost_contrastive_proto",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.38,
        read_floor_fraction=0.14,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.56,
        relation_gate_bias=-0.68,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.032,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.50,
        memory_blend_base=0.12,
        memory_blend_scale=0.44,
        memory_blend_max=0.74,
        memory_update_interval=4,
        skip_memory_blend=0.06,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.87,
        chunk_update_gate_scale=3.1,
        chunk_update_gate_bias=-1.00,
        chunk_update_min=0.24,
        fast_assoc_mix=0.11,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.975,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.20,
        delta_write_mix=0.30,
        contrastive_read_mix=0.14,
        chunk_proto_mix=0.10,
        chunk_proto_decay=0.89,
    ),
    "moonshot_relboost_condbudget": VariantSpec(
        name="moonshot_relboost_condbudget",
        num_entities=7,
        num_relation_cells=4,
        role_dim=6,
        read_topk=1,
        read_sharpness=1.38,
        read_floor_fraction=0.12,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.72,
        relation_gate_bias=-0.90,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.42,
        memory_blend_base=0.10,
        memory_blend_scale=0.40,
        memory_blend_max=0.70,
        memory_update_interval=6,
        skip_memory_blend=0.05,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.5,
        chunk_update_gate_bias=-1.20,
        chunk_update_min=0.18,
        fast_assoc_mix=0.08,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.09,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.56,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.08,
        delta_write_mix=0.30,
        write_budget_scale=0.34,
        contrastive_read_mix=0.08,
    ),
    "moonshot_relboost_utility": VariantSpec(
        name="moonshot_relboost_utility",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.16,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.54,
        relation_gate_bias=-0.70,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.032,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.48,
        memory_blend_base=0.12,
        memory_blend_scale=0.44,
        memory_blend_max=0.74,
        memory_update_interval=4,
        skip_memory_blend=0.06,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.87,
        chunk_update_gate_scale=3.1,
        chunk_update_gate_bias=-1.00,
        chunk_update_min=0.24,
        fast_assoc_mix=0.11,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.975,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.20,
        delta_write_mix=0.30,
        utility_read_mix=0.18,
        utility_retention_mix=0.08,
        utility_decay=0.968,
    ),
    "moonshot_relboost_semtrace": VariantSpec(
        name="moonshot_relboost_semtrace",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.16,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.54,
        relation_gate_bias=-0.70,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.032,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.48,
        memory_blend_base=0.12,
        memory_blend_scale=0.44,
        memory_blend_max=0.74,
        memory_update_interval=4,
        skip_memory_blend=0.06,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.87,
        chunk_update_gate_scale=3.1,
        chunk_update_gate_bias=-1.00,
        chunk_update_min=0.24,
        fast_assoc_mix=0.11,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.975,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.20,
        delta_write_mix=0.30,
        semantic_trace_mix=0.12,
        semantic_trace_decay=0.972,
        semantic_query_mix=0.10,
    ),
    "moonshot_relboost_utility_semtrace": VariantSpec(
        name="moonshot_relboost_utility_semtrace",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.16,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.54,
        relation_gate_bias=-0.70,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.032,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.48,
        memory_blend_base=0.12,
        memory_blend_scale=0.44,
        memory_blend_max=0.74,
        memory_update_interval=4,
        skip_memory_blend=0.06,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.87,
        chunk_update_gate_scale=3.1,
        chunk_update_gate_bias=-1.00,
        chunk_update_min=0.24,
        fast_assoc_mix=0.11,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.975,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.20,
        delta_write_mix=0.30,
        utility_read_mix=0.14,
        utility_retention_mix=0.06,
        utility_decay=0.968,
        semantic_trace_mix=0.10,
        semantic_trace_decay=0.972,
        semantic_query_mix=0.08,
    ),
    "moonshot_relboost_semantic_ortho": VariantSpec(
        name="moonshot_relboost_semantic_ortho",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.16,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.54,
        relation_gate_bias=-0.70,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.032,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.48,
        memory_blend_base=0.12,
        memory_blend_scale=0.44,
        memory_blend_max=0.74,
        memory_update_interval=4,
        skip_memory_blend=0.06,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.87,
        chunk_update_gate_scale=3.1,
        chunk_update_gate_bias=-1.00,
        chunk_update_min=0.24,
        fast_assoc_mix=0.11,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.975,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.20,
        delta_write_mix=0.30,
        semantic_trace_mix=0.12,
        semantic_trace_decay=0.972,
        semantic_query_mix=0.10,
        orthogonal_semantic_mix=0.18,
    ),
    "moonshot_relboost_skipsemantic": VariantSpec(
        name="moonshot_relboost_skipsemantic",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.12,
        semantic_skip_mix=0.10,
    ),
    "moonshot_skipsemantic_resid": VariantSpec(
        name="moonshot_skipsemantic_resid",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        residual_trace_mix=0.10,
        residual_trace_decay=0.978,
        residual_query_mix=0.12,
    ),
    "moonshot_skipsemantic_repairtrace": VariantSpec(
        name="moonshot_skipsemantic_repairtrace",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        repair_trace_mix=0.10,
        repair_trace_decay=0.978,
        repair_query_mix=0.12,
    ),
    "moonshot_skipsemantic_skipreplay": VariantSpec(
        name="moonshot_skipsemantic_skipreplay",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.12,
        semantic_skip_mix=0.10,
        skip_replay_mix=0.16,
    ),
    "moonshot_skipsemantic_utilitytrace": VariantSpec(
        name="moonshot_skipsemantic_utilitytrace",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        utility_trace_mix=0.10,
        utility_trace_decay=0.980,
        utility_query_mix=0.10,
    ),
    "moonshot_skipsemantic_compress": VariantSpec(
        name="moonshot_skipsemantic_compress",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.12,
        compress_trace_decay=0.982,
        compress_query_mix=0.12,
    ),
    "moonshot_skipsemantic_cache": VariantSpec(
        name="moonshot_skipsemantic_cache",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        cache_trace_mix=0.12,
        cache_trace_decay=0.984,
        cache_query_mix=0.10,
    ),
    "moonshot_skipsemantic_stability": VariantSpec(
        name="moonshot_skipsemantic_stability",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        stability_trace_mix=0.10,
        stability_trace_decay=0.986,
        stability_query_mix=0.10,
    ),
    "moonshot_skipsemantic_compresscache": VariantSpec(
        name="moonshot_skipsemantic_compresscache",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
    ),
    "moonshot_skipsemantic_overwriteguard": VariantSpec(
        name="moonshot_skipsemantic_overwriteguard",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        overwrite_guard_mix=0.12,
    ),
    "moonshot_compresscache_checkpoint": VariantSpec(
        name="moonshot_compresscache_checkpoint",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        checkpoint_trace_mix=0.10,
        checkpoint_trace_decay=0.986,
        checkpoint_query_mix=0.10,
    ),
    "moonshot_compresscache_bridge": VariantSpec(
        name="moonshot_compresscache_bridge",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        bridge_trace_mix=0.12,
        bridge_trace_decay=0.980,
        bridge_query_mix=0.10,
    ),
    "moonshot_compresscache_surprisecache": VariantSpec(
        name="moonshot_compresscache_surprisecache",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        surprise_cache_mix=0.12,
        surprise_cache_decay=0.980,
        surprise_query_mix=0.10,
    ),
    "moonshot_compresscache_poisonshield": VariantSpec(
        name="moonshot_compresscache_poisonshield",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        poison_shield_mix=0.12,
    ),
    "moonshot_compresscache_checkpointbridge": VariantSpec(
        name="moonshot_compresscache_checkpointbridge",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        checkpoint_trace_mix=0.08,
        checkpoint_trace_decay=0.986,
        checkpoint_query_mix=0.08,
        bridge_trace_mix=0.08,
        bridge_trace_decay=0.980,
        bridge_query_mix=0.08,
    ),
    "moonshot_compresscache_rewrite": VariantSpec(
        name="moonshot_compresscache_rewrite",
        **{
            **{
                "num_entities": 7,
                "num_relation_cells": 5,
                "role_dim": 6,
                "read_topk": 2,
                "read_sharpness": 1.34,
                "read_floor_fraction": 0.15,
                "generic_usage_mix": 0.28,
                "generic_coherence_mix": 0.20,
                "phase_mix": 0.06,
                "role_mix": 0.12,
                "relation_gate_scale": 1.50,
                "relation_gate_bias": -0.72,
                "recent_mix": 0.04,
                "recent_decay": 0.945,
                "refresh_scale": 0.030,
                "retention_bonus": 0.012,
                "stale_penalty": 0.014,
                "surprise_write_boost": 0.52,
                "stable_penalty_scale": 0.10,
                "relation_role_mix": 0.46,
                "memory_blend_base": 0.12,
                "memory_blend_scale": 0.42,
                "memory_blend_max": 0.72,
                "memory_update_interval": 5,
                "skip_memory_blend": 0.06,
                "skip_recency_decay": 0.995,
                "lazy_entity_updates": True,
                "skip_entity_blend": 0.11,
                "chunk_memory_updates": True,
                "chunk_summary_decay": 0.89,
                "chunk_update_gate_scale": 3.2,
                "chunk_update_gate_bias": -1.08,
                "chunk_update_min": 0.22,
                "fast_assoc_mix": 0.10,
                "fast_assoc_decay": 0.968,
                "adaptive_retention_mix": 0.08,
                "slow_chunk_mix": 0.08,
                "slow_chunk_decay": 0.976,
                "final_query_chunk_mix": 0.18,
                "chunk_skip_threshold": 0.54,
                "chunk_skip_recency_decay": 0.996,
                "relation_on_demand_floor": 0.18,
                "delta_write_mix": 0.30,
                "semantic_trace_mix": 0.08,
                "semantic_trace_decay": 0.975,
                "semantic_query_mix": 0.10,
                "semantic_skip_mix": 0.08,
                "compress_trace_mix": 0.08,
                "compress_trace_decay": 0.982,
                "compress_query_mix": 0.08,
                "cache_trace_mix": 0.08,
                "cache_trace_decay": 0.984,
                "cache_query_mix": 0.08,
            },
            "rewrite_trace_mix": 0.12,
            "rewrite_trace_decay": 0.980,
            "rewrite_query_mix": 0.10,
        },
    ),
    "moonshot_compresscache_patch": VariantSpec(
        name="moonshot_compresscache_patch",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        patch_trace_mix=0.12,
        patch_trace_decay=0.980,
        patch_query_mix=0.10,
    ),
    "moonshot_compresscache_erase": VariantSpec(
        name="moonshot_compresscache_erase",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        erase_trace_mix=0.10,
        erase_trace_decay=0.982,
        erase_query_mix=0.08,
    ),
    "moonshot_compresscache_bridgedelta": VariantSpec(
        name="moonshot_compresscache_bridgedelta",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        bridge_delta_mix=0.14,
    ),
    "moonshot_compresscache_rewritepatch": VariantSpec(
        name="moonshot_compresscache_rewritepatch",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        rewrite_trace_mix=0.08,
        rewrite_trace_decay=0.980,
        rewrite_query_mix=0.06,
        patch_trace_mix=0.08,
        patch_trace_decay=0.980,
        patch_query_mix=0.06,
        bridge_delta_mix=0.08,
    ),
    "moonshot_compresscache_orthopatch": VariantSpec(
        name="moonshot_compresscache_orthopatch",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        patch_trace_mix=0.06,
        patch_trace_decay=0.980,
        patch_query_mix=0.04,
        orthopatch_mix=0.12,
    ),
    "moonshot_compresscache_conflictrewrite": VariantSpec(
        name="moonshot_compresscache_conflictrewrite",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        rewrite_trace_mix=0.06,
        rewrite_trace_decay=0.980,
        rewrite_query_mix=0.04,
        conflict_rewrite_mix=0.14,
    ),
    "moonshot_compresscache_preserveedit": VariantSpec(
        name="moonshot_compresscache_preserveedit",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        rewrite_trace_mix=0.06,
        rewrite_trace_decay=0.980,
        rewrite_query_mix=0.04,
        preserve_edit_mix=0.12,
    ),
    "moonshot_compresscache_deltarepair": VariantSpec(
        name="moonshot_compresscache_deltarepair",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        bridge_delta_mix=0.10,
        delta_repair_mix=0.12,
    ),
    "moonshot_compresscache_selectivecombo": VariantSpec(
        name="moonshot_compresscache_selectivecombo",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        rewrite_trace_mix=0.05,
        rewrite_trace_decay=0.980,
        rewrite_query_mix=0.03,
        patch_trace_mix=0.05,
        patch_trace_decay=0.980,
        patch_query_mix=0.03,
        bridge_delta_mix=0.06,
        orthopatch_mix=0.08,
        conflict_rewrite_mix=0.08,
        preserve_edit_mix=0.08,
        delta_repair_mix=0.08,
    ),
    "moonshot_compresscache_sparsecombo": VariantSpec(
        name="moonshot_compresscache_sparsecombo",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        orthopatch_mix=0.05,
        conflict_rewrite_mix=0.05,
        preserve_edit_mix=0.05,
        delta_repair_mix=0.05,
        selective_edit_mix=0.14,
    ),
    "moonshot_compresscache_orthodelta": VariantSpec(
        name="moonshot_compresscache_orthodelta",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        orthopatch_mix=0.08,
        delta_repair_mix=0.10,
        selective_edit_mix=0.08,
    ),
    "moonshot_compresscache_preservebridge": VariantSpec(
        name="moonshot_compresscache_preservebridge",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        preserve_edit_mix=0.10,
        bridge_delta_mix=0.08,
        selective_edit_mix=0.10,
    ),
    "moonshot_compresscache_reconstruct": VariantSpec(
        name="moonshot_compresscache_reconstruct",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        reconstruct_mix=0.12,
        selective_edit_mix=0.08,
    ),
    "moonshot_compresscache_sparsecombo_reconstruct": VariantSpec(
        name="moonshot_compresscache_sparsecombo_reconstruct",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        orthopatch_mix=0.04,
        conflict_rewrite_mix=0.04,
        preserve_edit_mix=0.04,
        delta_repair_mix=0.04,
        selective_edit_mix=0.12,
        reconstruct_mix=0.08,
    ),
    "moonshot_skipsemantic_residrepair": VariantSpec(
        name="moonshot_skipsemantic_residrepair",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        residual_trace_mix=0.08,
        residual_trace_decay=0.978,
        residual_query_mix=0.08,
        repair_trace_mix=0.08,
        repair_trace_decay=0.978,
        repair_query_mix=0.08,
        skip_replay_mix=0.10,
    ),
    "moonshot_skipsemantic_reweave": VariantSpec(
        name="moonshot_skipsemantic_reweave",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        reweave_trace_mix=0.10,
        reweave_trace_decay=0.978,
        reweave_query_mix=0.12,
    ),
    "moonshot_skipsemantic_antitrace": VariantSpec(
        name="moonshot_skipsemantic_antitrace",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.12,
        semantic_skip_mix=0.10,
        anti_trace_mix=0.10,
        anti_trace_decay=0.978,
        anti_query_mix=0.12,
    ),
    "moonshot_skipsemantic_antitrace_episodic": VariantSpec(
        name="moonshot_skipsemantic_antitrace_episodic",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.12,
        semantic_skip_mix=0.10,
        anti_trace_mix=0.10,
        anti_trace_decay=0.978,
        anti_query_mix=0.10,
        episodic_trace_mix=0.08,
        episodic_trace_decay=0.985,
        episodic_query_mix=0.08,
    ),
    "moonshot_skipsemantic_antitrace_consistency": VariantSpec(
        name="moonshot_skipsemantic_antitrace_consistency",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.12,
        semantic_skip_mix=0.10,
        anti_trace_mix=0.10,
        anti_trace_decay=0.978,
        anti_query_mix=0.10,
        consistency_trace_mix=0.08,
        consistency_trace_decay=0.980,
        consistency_query_mix=0.08,
    ),
    "moonshot_skipsemantic_episodic": VariantSpec(
        name="moonshot_skipsemantic_episodic",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        episodic_trace_mix=0.12,
        episodic_trace_decay=0.985,
        episodic_query_mix=0.10,
    ),
    "moonshot_skipsemantic_consistency": VariantSpec(
        name="moonshot_skipsemantic_consistency",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        consistency_trace_mix=0.10,
        consistency_trace_decay=0.980,
        consistency_query_mix=0.10,
    ),
    "moonshot_skipsemantic_innovation": VariantSpec(
        name="moonshot_skipsemantic_innovation",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        innovation_trace_mix=0.10,
        innovation_trace_decay=0.980,
        innovation_query_mix=0.12,
    ),
    "moonshot_skipsemantic_persistent": VariantSpec(
        name="moonshot_skipsemantic_persistent",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.10,
        persistent_trace_mix=0.08,
        persistent_trace_decay=0.985,
        persistent_query_mix=0.08,
    ),
    "moonshot_skipsemantic_corrective": VariantSpec(
        name="moonshot_skipsemantic_corrective",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.12,
        semantic_skip_mix=0.10,
        correction_memory_mix=0.14,
    ),
    "moonshot_skipsemantic_uncertainty": VariantSpec(
        name="moonshot_skipsemantic_uncertainty",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.12,
        semantic_skip_mix=0.10,
        uncertainty_skip_mix=0.12,
    ),
    "moonshot_skipsemantic_consensus": VariantSpec(
        name="moonshot_skipsemantic_consensus",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.12,
        semantic_skip_mix=0.10,
        consensus_memory_mix=0.10,
    ),
    "moonshot_skipsemantic_persistent_corrective": VariantSpec(
        name="moonshot_skipsemantic_persistent_corrective",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.10,
        persistent_trace_mix=0.06,
        persistent_trace_decay=0.985,
        persistent_query_mix=0.06,
        correction_memory_mix=0.10,
    ),
    "moonshot_retnet_condfloor": VariantSpec(
        name="moonshot_retnet_condfloor",
        num_entities=7,
        num_relation_cells=4,
        role_dim=6,
        read_topk=1,
        read_sharpness=1.38,
        read_floor_fraction=0.12,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.72,
        relation_gate_bias=-0.92,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.42,
        memory_blend_base=0.10,
        memory_blend_scale=0.40,
        memory_blend_max=0.70,
        memory_update_interval=6,
        skip_memory_blend=0.05,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.4,
        chunk_update_gate_bias=-1.18,
        chunk_update_min=0.18,
        fast_assoc_mix=0.08,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.09,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.56,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.08,
        delta_write_mix=0.30,
    ),
    "moonshot_confdelta": VariantSpec(
        name="moonshot_confdelta",
        num_entities=7,
        num_relation_cells=4,
        role_dim=6,
        read_topk=1,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.48,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.53,
        stable_penalty_scale=0.10,
        relation_role_mix=0.40,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=4,
        skip_memory_blend=0.05,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.15,
        chunk_update_min=0.20,
        fast_assoc_mix=0.12,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.16,
        delta_write_mix=0.30,
        memory_conf_gate_scale=4.5,
        memory_conf_gate_bias=-1.0,
        assoc_conf_gate_scale=4.5,
        assoc_conf_gate_bias=-1.0,
        exp_memory_gate_scale=1.6,
        exp_memory_gate_bias=-0.4,
    ),
    "moonshot_hopdelta": VariantSpec(
        name="moonshot_hopdelta",
        num_entities=7,
        num_relation_cells=4,
        role_dim=6,
        read_topk=1,
        read_sharpness=1.34,
        read_floor_fraction=0.12,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.52,
        relation_gate_bias=-0.76,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.53,
        stable_penalty_scale=0.10,
        relation_role_mix=0.38,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=4,
        skip_memory_blend=0.05,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.15,
        chunk_update_min=0.20,
        fast_assoc_mix=0.12,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.14,
        delta_write_mix=0.30,
        hopfield_refine_mix=0.18,
    ),
    "moonshot_fused_lowrank_delta": VariantSpec(
        name="moonshot_fused_lowrank_delta",
        num_entities=7,
        num_relation_cells=4,
        role_dim=6,
        read_topk=1,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.48,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.53,
        stable_penalty_scale=0.10,
        relation_role_mix=0.40,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=4,
        skip_memory_blend=0.05,
        skip_recency_decay=0.994,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.15,
        chunk_update_min=0.20,
        fast_assoc_mix=0.12,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        chunk_skip_threshold=0.48,
        chunk_skip_recency_decay=0.994,
        relation_on_demand_floor=0.16,
        delta_write_mix=0.28,
        fused_input_delta_proj=True,
        role_score_rank=4,
    ),
    "research_sparse_microrelation": VariantSpec(
        name="research_sparse_microrelation",
        num_entities=8,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.38,
        read_floor_fraction=0.16,
        generic_usage_mix=0.30,
        generic_coherence_mix=0.22,
        phase_mix=0.06,
        role_mix=0.10,
        relation_gate_scale=1.18,
        relation_gate_bias=-0.52,
        recent_mix=0.05,
        recent_decay=0.94,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.49,
        stable_penalty_scale=0.11,
        relation_role_mix=0.42,
        memory_blend_base=0.11,
        memory_blend_scale=0.40,
        memory_blend_max=0.70,
        memory_update_interval=3,
        skip_memory_blend=0.035,
        skip_recency_decay=0.993,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_update_gate_scale=3.45,
        chunk_update_gate_bias=-1.25,
        chunk_update_min=0.18,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
    ),
    "research_sparse_conditional_deep": VariantSpec(
        name="research_sparse_conditional_deep",
        num_entities=8,
        num_relation_cells=6,
        role_dim=8,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.18,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.11,
        relation_gate_scale=1.35,
        relation_gate_bias=-0.65,
        recent_mix=0.04,
        recent_decay=0.94,
        refresh_scale=0.03,
        retention_bonus=0.011,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.44,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=3,
        skip_memory_blend=0.04,
        skip_recency_decay=0.992,
        lazy_entity_updates=True,
        skip_entity_blend=0.10,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.35,
        chunk_update_gate_bias=-1.25,
        chunk_update_min=0.20,
        fast_assoc_mix=0.14,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.03,
        slow_chunk_decay=0.97,
        final_query_chunk_mix=0.08,
    ),
    "moonshot_compresscache_preservebridge_lite": VariantSpec(
        name="moonshot_compresscache_preservebridge_lite",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.34,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        preserve_edit_mix=0.07,
        bridge_delta_mix=0.05,
        selective_edit_mix=0.06,
        reconstruct_mix=0.03,
    ),
    "moonshot_compresscache_semanticrepair": VariantSpec(
        name="moonshot_compresscache_semanticrepair",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.22,
        phase_mix=0.06,
        role_mix=0.13,
        relation_gate_scale=1.56,
        relation_gate_bias=-0.74,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.013,
        stale_penalty=0.015,
        surprise_write_boost=0.53,
        stable_penalty_scale=0.10,
        relation_role_mix=0.48,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.30,
        semantic_trace_mix=0.11,
        semantic_trace_decay=0.976,
        semantic_query_mix=0.12,
        semantic_skip_mix=0.09,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        utility_read_mix=0.08,
        utility_retention_mix=0.04,
        utility_decay=0.970,
        delta_repair_mix=0.07,
        reconstruct_mix=0.05,
    ),
    "moonshot_compresscache_budgetutility": VariantSpec(
        name="moonshot_compresscache_budgetutility",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.35,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.28,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        write_budget_scale=0.24,
        utility_read_mix=0.12,
        utility_retention_mix=0.06,
        utility_decay=0.970,
        exp_memory_gate_scale=1.0,
        exp_memory_gate_bias=-0.55,
    ),
    "moonshot_compresscache_protoedit": VariantSpec(
        name="moonshot_compresscache_protoedit",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.33,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.08,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.20,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.28,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        chunk_proto_mix=0.08,
        chunk_proto_decay=0.90,
        preserve_edit_mix=0.04,
        selective_edit_mix=0.06,
    ),
    "moonshot_compresscache_bridgepatch": VariantSpec(
        name="moonshot_compresscache_bridgepatch",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.35,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.52,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.16,
        delta_write_mix=0.30,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        bridge_trace_mix=0.06,
        bridge_trace_decay=0.977,
        bridge_query_mix=0.05,
        patch_trace_mix=0.05,
        patch_trace_decay=0.976,
        patch_query_mix=0.04,
    ),
    "moonshot_compresscache_utilitybridge": VariantSpec(
        name="moonshot_compresscache_utilitybridge",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.35,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.52,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.17,
        delta_write_mix=0.29,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        utility_read_mix=0.10,
        utility_retention_mix=0.05,
        utility_decay=0.970,
        bridge_trace_mix=0.04,
        bridge_trace_decay=0.978,
        bridge_query_mix=0.03,
        preserve_edit_mix=0.03,
    ),
    "moonshot_compresscache_budgetrepair": VariantSpec(
        name="moonshot_compresscache_budgetrepair",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.35,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.18,
        delta_write_mix=0.28,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        write_budget_scale=0.18,
        utility_read_mix=0.08,
        utility_retention_mix=0.04,
        utility_decay=0.970,
        delta_repair_mix=0.05,
        selective_edit_mix=0.04,
    ),
    "moonshot_compresscache_factorcache": VariantSpec(
        name="moonshot_compresscache_factorcache",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.30,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.11,
        relation_gate_scale=1.48,
        relation_gate_bias=-0.76,
        recent_mix=0.03,
        recent_decay=0.948,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.10,
        relation_role_mix=0.44,
        memory_blend_base=0.11,
        memory_blend_scale=0.40,
        memory_blend_max=0.70,
        memory_update_interval=6,
        skip_memory_blend=0.07,
        skip_recency_decay=0.996,
        lazy_entity_updates=True,
        skip_entity_blend=0.12,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.45,
        chunk_update_gate_bias=-1.22,
        chunk_update_min=0.18,
        fast_assoc_mix=0.08,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.06,
        slow_chunk_decay=0.978,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.58,
        chunk_skip_recency_decay=0.997,
        relation_on_demand_floor=0.15,
        delta_write_mix=0.26,
        semantic_trace_mix=0.07,
        semantic_trace_decay=0.976,
        semantic_query_mix=0.09,
        semantic_skip_mix=0.09,
        compress_trace_mix=0.10,
        compress_trace_decay=0.984,
        compress_query_mix=0.10,
        cache_trace_mix=0.06,
        cache_trace_decay=0.986,
        cache_query_mix=0.06,
        chunk_proto_mix=0.07,
        chunk_proto_decay=0.91,
        utility_read_mix=0.08,
        utility_retention_mix=0.05,
        utility_decay=0.972,
    ),
    "moonshot_compresscache_surprisebudget": VariantSpec(
        name="moonshot_compresscache_surprisebudget",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.35,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.54,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.17,
        delta_write_mix=0.28,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        write_budget_scale=0.16,
        surprise_cache_mix=0.05,
        surprise_cache_decay=0.978,
        surprise_query_mix=0.04,
        exp_memory_gate_scale=0.8,
        exp_memory_gate_bias=-0.40,
    ),
    "moonshot_compresscache_utilitybridge_reconstruct": VariantSpec(
        name="moonshot_compresscache_utilitybridge_reconstruct",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.35,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.52,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.17,
        delta_write_mix=0.29,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        utility_read_mix=0.08,
        utility_retention_mix=0.04,
        utility_decay=0.970,
        bridge_trace_mix=0.04,
        bridge_trace_decay=0.978,
        bridge_query_mix=0.03,
        reconstruct_mix=0.04,
        selective_edit_mix=0.04,
    ),
    "moonshot_compresscache_factorrepair": VariantSpec(
        name="moonshot_compresscache_factorrepair",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.30,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.11,
        relation_gate_scale=1.48,
        relation_gate_bias=-0.76,
        recent_mix=0.03,
        recent_decay=0.948,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.51,
        stable_penalty_scale=0.10,
        relation_role_mix=0.44,
        memory_blend_base=0.11,
        memory_blend_scale=0.40,
        memory_blend_max=0.70,
        memory_update_interval=6,
        skip_memory_blend=0.07,
        skip_recency_decay=0.996,
        lazy_entity_updates=True,
        skip_entity_blend=0.12,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.45,
        chunk_update_gate_bias=-1.22,
        chunk_update_min=0.18,
        fast_assoc_mix=0.08,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.06,
        slow_chunk_decay=0.978,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.58,
        chunk_skip_recency_decay=0.997,
        relation_on_demand_floor=0.16,
        delta_write_mix=0.27,
        semantic_trace_mix=0.07,
        semantic_trace_decay=0.976,
        semantic_query_mix=0.09,
        semantic_skip_mix=0.09,
        compress_trace_mix=0.10,
        compress_trace_decay=0.984,
        compress_query_mix=0.10,
        cache_trace_mix=0.06,
        cache_trace_decay=0.986,
        cache_query_mix=0.06,
        chunk_proto_mix=0.06,
        chunk_proto_decay=0.91,
        utility_read_mix=0.08,
        utility_retention_mix=0.05,
        utility_decay=0.972,
        delta_repair_mix=0.04,
        selective_edit_mix=0.03,
    ),
    "moonshot_compresscache_factorutility": VariantSpec(
        name="moonshot_compresscache_factorutility",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.30,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.11,
        relation_gate_scale=1.48,
        relation_gate_bias=-0.76,
        recent_mix=0.03,
        recent_decay=0.948,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.10,
        relation_role_mix=0.44,
        memory_blend_base=0.11,
        memory_blend_scale=0.40,
        memory_blend_max=0.70,
        memory_update_interval=6,
        skip_memory_blend=0.07,
        skip_recency_decay=0.996,
        lazy_entity_updates=True,
        skip_entity_blend=0.12,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.45,
        chunk_update_gate_bias=-1.22,
        chunk_update_min=0.18,
        fast_assoc_mix=0.08,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.06,
        slow_chunk_decay=0.978,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.58,
        chunk_skip_recency_decay=0.997,
        relation_on_demand_floor=0.15,
        delta_write_mix=0.26,
        semantic_trace_mix=0.07,
        semantic_trace_decay=0.976,
        semantic_query_mix=0.09,
        semantic_skip_mix=0.09,
        compress_trace_mix=0.10,
        compress_trace_decay=0.984,
        compress_query_mix=0.10,
        cache_trace_mix=0.06,
        cache_trace_decay=0.986,
        cache_query_mix=0.06,
        utility_read_mix=0.10,
        utility_retention_mix=0.06,
        utility_decay=0.973,
        write_budget_scale=0.10,
    ),
    "moonshot_compresscache_surpriserepair": VariantSpec(
        name="moonshot_compresscache_surpriserepair",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.35,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.55,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.17,
        delta_write_mix=0.28,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        surprise_cache_mix=0.06,
        surprise_cache_decay=0.979,
        surprise_query_mix=0.05,
        delta_repair_mix=0.05,
        write_budget_scale=0.10,
    ),
    "moonshot_compresscache_forgetrepair": VariantSpec(
        name="moonshot_compresscache_forgetrepair",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.35,
        read_floor_fraction=0.15,
        generic_usage_mix=0.28,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.72,
        recent_mix=0.04,
        recent_decay=0.945,
        refresh_scale=0.030,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.52,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.12,
        memory_blend_scale=0.42,
        memory_blend_max=0.72,
        memory_update_interval=5,
        skip_memory_blend=0.06,
        skip_recency_decay=0.995,
        lazy_entity_updates=True,
        skip_entity_blend=0.11,
        chunk_memory_updates=True,
        chunk_summary_decay=0.89,
        chunk_update_gate_scale=3.2,
        chunk_update_gate_bias=-1.08,
        chunk_update_min=0.22,
        fast_assoc_mix=0.10,
        fast_assoc_decay=0.968,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.08,
        slow_chunk_decay=0.976,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.54,
        chunk_skip_recency_decay=0.996,
        relation_on_demand_floor=0.17,
        delta_write_mix=0.28,
        semantic_trace_mix=0.08,
        semantic_trace_decay=0.975,
        semantic_query_mix=0.10,
        semantic_skip_mix=0.08,
        compress_trace_mix=0.08,
        compress_trace_decay=0.982,
        compress_query_mix=0.08,
        cache_trace_mix=0.08,
        cache_trace_decay=0.984,
        cache_query_mix=0.08,
        exp_memory_gate_scale=1.1,
        exp_memory_gate_bias=-0.55,
        utility_read_mix=0.08,
        utility_retention_mix=0.04,
        utility_decay=0.970,
        selective_edit_mix=0.04,
        delta_repair_mix=0.04,
    ),
    "moonshot_compresscache_factorbridge_moon": VariantSpec(
        name="moonshot_compresscache_factorbridge_moon",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.30,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.11,
        relation_gate_scale=1.48,
        relation_gate_bias=-0.76,
        recent_mix=0.03,
        recent_decay=0.948,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.10,
        relation_role_mix=0.44,
        memory_blend_base=0.11,
        memory_blend_scale=0.40,
        memory_blend_max=0.70,
        memory_update_interval=6,
        skip_memory_blend=0.07,
        skip_recency_decay=0.996,
        lazy_entity_updates=True,
        skip_entity_blend=0.12,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.45,
        chunk_update_gate_bias=-1.22,
        chunk_update_min=0.18,
        fast_assoc_mix=0.08,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.06,
        slow_chunk_decay=0.978,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.58,
        chunk_skip_recency_decay=0.997,
        relation_on_demand_floor=0.15,
        delta_write_mix=0.26,
        semantic_trace_mix=0.07,
        semantic_trace_decay=0.976,
        semantic_query_mix=0.09,
        semantic_skip_mix=0.09,
        compress_trace_mix=0.10,
        compress_trace_decay=0.984,
        compress_query_mix=0.10,
        cache_trace_mix=0.06,
        cache_trace_decay=0.986,
        cache_query_mix=0.06,
        utility_read_mix=0.08,
        utility_retention_mix=0.05,
        utility_decay=0.972,
        bridge_trace_mix=0.03,
        bridge_trace_decay=0.979,
        bridge_query_mix=0.03,
        chunk_proto_mix=0.05,
        chunk_proto_decay=0.92,
        preserve_edit_mix=0.02,
    ),
    "moonshot_compresscache_factorutility_rolepreserve": VariantSpec(
        name="moonshot_compresscache_factorutility_rolepreserve",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.30,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.75,
        recent_mix=0.03,
        recent_decay=0.948,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.10,
        relation_role_mix=0.46,
        memory_blend_base=0.11,
        memory_blend_scale=0.40,
        memory_blend_max=0.70,
        memory_update_interval=6,
        skip_memory_blend=0.07,
        skip_recency_decay=0.996,
        lazy_entity_updates=True,
        skip_entity_blend=0.12,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.45,
        chunk_update_gate_bias=-1.22,
        chunk_update_min=0.18,
        fast_assoc_mix=0.08,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.06,
        slow_chunk_decay=0.978,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.58,
        chunk_skip_recency_decay=0.997,
        relation_on_demand_floor=0.17,
        delta_write_mix=0.26,
        semantic_trace_mix=0.07,
        semantic_trace_decay=0.976,
        semantic_query_mix=0.09,
        semantic_skip_mix=0.09,
        compress_trace_mix=0.10,
        compress_trace_decay=0.984,
        compress_query_mix=0.10,
        cache_trace_mix=0.06,
        cache_trace_decay=0.986,
        cache_query_mix=0.06,
        utility_read_mix=0.09,
        utility_retention_mix=0.05,
        utility_decay=0.973,
        write_budget_scale=0.08,
        preserve_edit_mix=0.03,
        selective_edit_mix=0.03,
    ),
    "moonshot_compresscache_factorutility_proto": VariantSpec(
        name="moonshot_compresscache_factorutility_proto",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.30,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.11,
        relation_gate_scale=1.48,
        relation_gate_bias=-0.76,
        recent_mix=0.03,
        recent_decay=0.948,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.10,
        relation_role_mix=0.44,
        memory_blend_base=0.11,
        memory_blend_scale=0.40,
        memory_blend_max=0.70,
        memory_update_interval=6,
        skip_memory_blend=0.07,
        skip_recency_decay=0.996,
        lazy_entity_updates=True,
        skip_entity_blend=0.12,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.45,
        chunk_update_gate_bias=-1.22,
        chunk_update_min=0.18,
        fast_assoc_mix=0.08,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.06,
        slow_chunk_decay=0.978,
        final_query_chunk_mix=0.18,
        chunk_skip_threshold=0.58,
        chunk_skip_recency_decay=0.997,
        relation_on_demand_floor=0.16,
        delta_write_mix=0.26,
        semantic_trace_mix=0.07,
        semantic_trace_decay=0.976,
        semantic_query_mix=0.09,
        semantic_skip_mix=0.09,
        compress_trace_mix=0.10,
        compress_trace_decay=0.984,
        compress_query_mix=0.10,
        cache_trace_mix=0.06,
        cache_trace_decay=0.986,
        cache_query_mix=0.06,
        utility_read_mix=0.09,
        utility_retention_mix=0.05,
        utility_decay=0.973,
        write_budget_scale=0.08,
        chunk_proto_mix=0.05,
        chunk_proto_decay=0.92,
    ),
    "moonshot_compresscache_factorutility_bridge": VariantSpec(
        name="moonshot_compresscache_factorutility_bridge",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.30,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.11,
        relation_gate_scale=1.48,
        relation_gate_bias=-0.76,
        recent_mix=0.03,
        recent_decay=0.948,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.10,
        relation_role_mix=0.44,
        memory_blend_base=0.11,
        memory_blend_scale=0.40,
        memory_blend_max=0.70,
        memory_update_interval=6,
        skip_memory_blend=0.07,
        skip_recency_decay=0.996,
        lazy_entity_updates=True,
        skip_entity_blend=0.12,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.45,
        chunk_update_gate_bias=-1.22,
        chunk_update_min=0.18,
        fast_assoc_mix=0.08,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.06,
        slow_chunk_decay=0.978,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.58,
        chunk_skip_recency_decay=0.997,
        relation_on_demand_floor=0.16,
        delta_write_mix=0.26,
        semantic_trace_mix=0.07,
        semantic_trace_decay=0.976,
        semantic_query_mix=0.09,
        semantic_skip_mix=0.09,
        compress_trace_mix=0.10,
        compress_trace_decay=0.984,
        compress_query_mix=0.10,
        cache_trace_mix=0.06,
        cache_trace_decay=0.986,
        cache_query_mix=0.06,
        utility_read_mix=0.09,
        utility_retention_mix=0.05,
        utility_decay=0.973,
        write_budget_scale=0.08,
        bridge_trace_mix=0.03,
        bridge_trace_decay=0.980,
        bridge_query_mix=0.03,
    ),
    "moonshot_compresscache_factorutility_orthorole": VariantSpec(
        name="moonshot_compresscache_factorutility_orthorole",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.30,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.12,
        relation_gate_scale=1.50,
        relation_gate_bias=-0.75,
        recent_mix=0.03,
        recent_decay=0.948,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.10,
        relation_role_mix=0.47,
        memory_blend_base=0.11,
        memory_blend_scale=0.40,
        memory_blend_max=0.70,
        memory_update_interval=6,
        skip_memory_blend=0.07,
        skip_recency_decay=0.996,
        lazy_entity_updates=True,
        skip_entity_blend=0.12,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.45,
        chunk_update_gate_bias=-1.22,
        chunk_update_min=0.18,
        fast_assoc_mix=0.08,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.06,
        slow_chunk_decay=0.978,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.58,
        chunk_skip_recency_decay=0.997,
        relation_on_demand_floor=0.17,
        delta_write_mix=0.26,
        semantic_trace_mix=0.07,
        semantic_trace_decay=0.976,
        semantic_query_mix=0.09,
        semantic_skip_mix=0.09,
        orthogonal_semantic_mix=0.05,
        compress_trace_mix=0.10,
        compress_trace_decay=0.984,
        compress_query_mix=0.10,
        cache_trace_mix=0.06,
        cache_trace_decay=0.986,
        cache_query_mix=0.06,
        utility_read_mix=0.09,
        utility_retention_mix=0.05,
        utility_decay=0.973,
        write_budget_scale=0.08,
    ),
    "moonshot_compresscache_factorutility_checkpoint_moon": VariantSpec(
        name="moonshot_compresscache_factorutility_checkpoint_moon",
        num_entities=7,
        num_relation_cells=5,
        role_dim=6,
        read_topk=2,
        read_sharpness=1.36,
        read_floor_fraction=0.14,
        generic_usage_mix=0.30,
        generic_coherence_mix=0.20,
        phase_mix=0.06,
        role_mix=0.11,
        relation_gate_scale=1.48,
        relation_gate_bias=-0.76,
        recent_mix=0.03,
        recent_decay=0.948,
        refresh_scale=0.028,
        retention_bonus=0.012,
        stale_penalty=0.014,
        surprise_write_boost=0.50,
        stable_penalty_scale=0.10,
        relation_role_mix=0.44,
        memory_blend_base=0.11,
        memory_blend_scale=0.40,
        memory_blend_max=0.70,
        memory_update_interval=6,
        skip_memory_blend=0.07,
        skip_recency_decay=0.996,
        lazy_entity_updates=True,
        skip_entity_blend=0.12,
        chunk_memory_updates=True,
        chunk_summary_decay=0.90,
        chunk_update_gate_scale=3.45,
        chunk_update_gate_bias=-1.22,
        chunk_update_min=0.18,
        fast_assoc_mix=0.08,
        fast_assoc_decay=0.970,
        adaptive_retention_mix=0.08,
        slow_chunk_mix=0.06,
        slow_chunk_decay=0.978,
        final_query_chunk_mix=0.16,
        chunk_skip_threshold=0.58,
        chunk_skip_recency_decay=0.997,
        relation_on_demand_floor=0.15,
        delta_write_mix=0.26,
        semantic_trace_mix=0.07,
        semantic_trace_decay=0.976,
        semantic_query_mix=0.09,
        semantic_skip_mix=0.09,
        compress_trace_mix=0.10,
        compress_trace_decay=0.984,
        compress_query_mix=0.10,
        cache_trace_mix=0.06,
        cache_trace_decay=0.986,
        cache_query_mix=0.06,
        utility_read_mix=0.09,
        utility_retention_mix=0.05,
        utility_decay=0.973,
        write_budget_scale=0.08,
        checkpoint_trace_mix=0.03,
        checkpoint_trace_decay=0.982,
        checkpoint_query_mix=0.03,
    ),
}


class VariantRHMModel(nn.Module):
    def __init__(
        self,
        *,
        input_size: int,
        context_size: int,
        spec: VariantSpec,
        hidden_size: int = 48,
        num_entities: int = 12,
        num_relation_cells: int = 16,
        num_roles: int = 3,
        entity_decay: float = 0.92,
        cell_decay: float = 0.95,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.context_size = int(context_size)
        self.hidden_size = int(hidden_size)
        self.num_entities = int(num_entities)
        self.num_relation_cells = int(num_relation_cells)
        self.num_roles = int(num_roles)
        self.entity_decay = float(entity_decay)
        self.cell_decay = float(cell_decay)
        self.spec = spec
        self.num_bands = int(spec.num_bands)
        self.role_dim = int(spec.role_dim or hidden_size)

        self.input_norm = nn.LayerNorm(self.input_size)
        self.input_proj = nn.Linear(self.input_size, self.hidden_size)
        self.delta_proj = nn.Linear(self.input_size, self.hidden_size)
        self.input_pair_proj = nn.Linear(self.input_size * 2, self.hidden_size * 2)
        self.front_mix = nn.Linear(self.hidden_size * 3, self.hidden_size)
        self.context_proj = nn.Linear(self.context_size, self.hidden_size)
        self.transport_update_gate = nn.Linear(self.hidden_size * 3, self.hidden_size)
        self.transport_reset_gate = nn.Linear(self.hidden_size * 3, self.hidden_size)
        self.transport_candidate = nn.Linear(self.hidden_size * 3, self.hidden_size)
        self.transport_memory_gate = nn.Linear(self.hidden_size * 2, self.hidden_size)
        self.transport_memory_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.entity_router = nn.Linear(self.hidden_size, self.num_entities)
        self.entity_value = nn.Linear(self.hidden_size, self.hidden_size)
        self.entity_phase_drive = nn.Linear(self.hidden_size, self.num_bands * 2)

        self.cell_query = nn.Linear(self.hidden_size, self.hidden_size)
        self.cell_router = nn.Linear(self.hidden_size, self.num_relation_cells)
        self.role_writers = nn.ModuleList(nn.Linear(self.hidden_size, self.role_dim) for _ in range(self.num_roles))
        self.write_gate = nn.Linear(self.hidden_size, 1)
        self.band_router = nn.Linear(self.hidden_size, self.num_bands)

        self.role_phase_templates = nn.Parameter(torch.randn(self.num_roles, self.num_bands, 2) * 0.15)
        self.cell_anchor = nn.Parameter(torch.randn(self.num_relation_cells, self.hidden_size) * 0.08)
        self.role_query_head = nn.Linear(self.hidden_size, self.num_roles * self.role_dim)
        self.role_score_proj = (
            nn.Linear(self.role_dim, int(self.spec.role_score_rank), bias=False)
            if int(self.spec.role_score_rank) > 0
            else None
        )
        self.mask_head = nn.Linear(self.hidden_size, self.num_roles)
        self.candidate_head = nn.Linear(self.hidden_size, self.role_dim)
        self.completion_state_mix = nn.Linear((self.role_dim * 2) + self.hidden_size + self.num_roles, self.hidden_size)
        self.sequence_memory_mix = nn.Linear((self.hidden_size * 3) + self.role_dim, self.hidden_size)
        self.read_mix = nn.Linear((self.hidden_size * 4) + self.role_dim + 4, self.hidden_size)
        self.relation_gate_head = nn.Linear(self.hidden_size * 2 + self.num_roles, 1)
        self.output_head = nn.Sequential(
            nn.LayerNorm(self.hidden_size),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, 1),
        )

    @staticmethod
    def _normalize_phase(phase: Tensor) -> Tensor:
        return phase / (phase.norm(dim=-1, keepdim=True) + 1e-6)

    def _phase_match(self, entity_phase_summary: Tensor, band_weights: Tensor) -> Tensor:
        entity_phase_summary = self._normalize_phase(entity_phase_summary)
        template = self._normalize_phase(self.role_phase_templates)
        alignment = (entity_phase_summary.unsqueeze(1) * template.unsqueeze(0)).sum(dim=-1)
        weighted = (alignment * band_weights.unsqueeze(1)).sum(dim=-1)
        return weighted.mean(dim=-1)

    def _read_from_cells(
        self,
        *,
        query: Tensor,
        phase_summary: Tensor,
        cell_keys: Tensor,
        cell_roles: Tensor,
        cell_usage: Tensor,
        cell_coherence: Tensor,
        cell_phase: Tensor,
        cell_recency: Tensor,
        cell_utility: Tensor | None = None,
        memory_read_scale: float,
    ) -> dict[str, Tensor]:
        role_queries = self.role_query_head(query).view(query.shape[0], self.num_roles, self.role_dim)
        role_select = torch.softmax(self.mask_head(query), dim=-1)
        if self.role_score_proj is not None:
            projected_role_queries = self.role_score_proj(role_queries)
            projected_cell_roles = self.role_score_proj(cell_roles)
            role_logits = (projected_cell_roles * projected_role_queries.unsqueeze(1)).sum(dim=-1) / math.sqrt(
                float(projected_role_queries.shape[-1])
            )
        else:
            role_logits = (cell_roles * role_queries.unsqueeze(1)).sum(dim=-1) / math.sqrt(float(self.hidden_size))
        role_address_scores = (role_logits * role_select.unsqueeze(1)).sum(dim=-1)

        phase_scores = (cell_phase * self._normalize_phase(phase_summary).unsqueeze(1)).sum(dim=(-1, -2))
        phase_scores = phase_scores / float(max(self.num_bands, 1))
        generic_scores = (
            (cell_keys * query.unsqueeze(1)).sum(dim=-1)
            + (self.spec.generic_usage_mix * cell_usage)
            + (self.spec.generic_coherence_mix * cell_coherence)
            + (self.spec.phase_mix * phase_scores)
            + (self.spec.recent_mix * cell_recency)
        )
        if cell_utility is not None and self.spec.utility_read_mix > 0.0:
            generic_scores = generic_scores + (self.spec.utility_read_mix * cell_utility)
        read_scores = generic_scores + (self.spec.role_mix * role_address_scores)

        centered_scores = (read_scores - read_scores.mean(dim=-1, keepdim=True)) * self.spec.read_sharpness
        dense_read_attn = torch.softmax(centered_scores, dim=-1)
        topk = min(self.spec.read_topk, int(centered_scores.shape[-1]))
        if topk < int(centered_scores.shape[-1]):
            top_scores, top_indices = torch.topk(centered_scores, k=topk, dim=-1)
            sparse_logits = torch.full_like(centered_scores, -1.0e9)
            sparse_logits.scatter_(dim=-1, index=top_indices, src=top_scores)
            sparse_read_attn = torch.softmax(sparse_logits, dim=-1)
            read_attn = (self.spec.read_floor_fraction * dense_read_attn) + (
                (1.0 - self.spec.read_floor_fraction) * sparse_read_attn
            )
        else:
            read_attn = dense_read_attn

        read_roles = (read_attn.unsqueeze(-1).unsqueeze(-1) * cell_roles).sum(dim=1)
        read_key = (read_attn.unsqueeze(-1) * cell_keys).sum(dim=1)
        read_usage = (read_attn * cell_usage).sum(dim=-1, keepdim=True)
        read_coherence = (read_attn * cell_coherence).sum(dim=-1, keepdim=True)
        read_recency = (read_attn * cell_recency).sum(dim=-1, keepdim=True)
        read_focus = read_attn.max(dim=-1, keepdim=True).values
        foil_roles = None
        foil_key = None
        if self.spec.contrastive_read_mix > 0.0:
            foil_attn = torch.clamp(dense_read_attn - read_attn, min=0.0)
            foil_attn = foil_attn / foil_attn.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
            foil_roles = (foil_attn.unsqueeze(-1).unsqueeze(-1) * cell_roles).sum(dim=1)
            foil_key = (foil_attn.unsqueeze(-1) * cell_keys).sum(dim=1)

        candidate = torch.tanh(self.candidate_head(query))
        candidate_role_match = (candidate.unsqueeze(1) * read_roles).sum(dim=-1)
        role_summary = (role_select.unsqueeze(-1) * read_roles).sum(dim=1)
        known_role_summary = ((1.0 - role_select).unsqueeze(-1) * read_roles).sum(dim=1) / float(max(self.num_roles - 1, 1))
        if self.spec.contrastive_read_mix > 0.0 and foil_roles is not None and foil_key is not None:
            foil_role_summary = (role_select.unsqueeze(-1) * foil_roles).sum(dim=1)
            foil_known_role_summary = ((1.0 - role_select).unsqueeze(-1) * foil_roles).sum(dim=1) / float(
                max(self.num_roles - 1, 1)
            )
            role_summary = role_summary - (self.spec.contrastive_read_mix * foil_role_summary)
            known_role_summary = known_role_summary - (0.5 * self.spec.contrastive_read_mix * foil_known_role_summary)
            read_key = read_key - (self.spec.contrastive_read_mix * foil_key)
        masked_completion = (role_select * candidate_role_match).sum(dim=-1, keepdim=True)
        completion_state = torch.tanh(
            self.completion_state_mix(torch.cat([role_summary, known_role_summary, read_key, role_select], dim=-1))
        )
        role_focus = role_select.max(dim=-1, keepdim=True).values
        role_address = (read_attn * role_address_scores).sum(dim=-1, keepdim=True)

        relation_gate_input = torch.cat([query, completion_state, role_select], dim=-1)
        relation_gate = torch.sigmoid(
            self.spec.relation_gate_scale * self.relation_gate_head(relation_gate_input)
            + self.spec.relation_gate_bias
        )
        if self.spec.relation_gate_scale == 0.0:
            relation_gate = torch.ones_like(relation_gate)
        relation_activity = self.spec.relation_on_demand_floor + (
            (1.0 - self.spec.relation_on_demand_floor) * relation_gate
        )

        read_strength = float(memory_read_scale) * torch.clamp(
            0.20 + read_focus + (0.30 * read_coherence) + (0.10 * read_recency),
            min=0.0,
            max=1.70,
        )
        read_strength = read_strength * relation_activity
        if memory_read_scale <= 0.0:
            read_strength = torch.zeros_like(read_strength)

        gated_role_scale = relation_gate * self.spec.relation_role_mix
        role_summary = role_summary * gated_role_scale * read_strength
        known_role_summary = known_role_summary * gated_role_scale * read_strength
        completion_state = completion_state * gated_role_scale * read_strength
        masked_completion = masked_completion * gated_role_scale * read_strength
        role_address = role_address * gated_role_scale * read_strength
        read_key = read_key * read_strength
        read_usage = read_usage * read_strength
        read_coherence = read_coherence * read_strength
        read_recency = read_recency * read_strength

        return {
            "read_attn": read_attn,
            "read_key": read_key,
            "read_usage": read_usage,
            "read_coherence": read_coherence,
            "read_recency": read_recency,
            "role_summary": role_summary,
            "known_role_summary": known_role_summary,
            "completion_state": completion_state,
            "masked_completion": masked_completion,
            "read_strength": read_strength,
            "read_focus": read_focus,
            "role_focus": role_focus,
            "role_address": role_address,
            "relation_gate": relation_gate,
            "relation_activity": relation_activity,
        }

    @staticmethod
    def _blend_read_bundles(primary: dict[str, Tensor], secondary: dict[str, Tensor], blend: float) -> dict[str, Tensor]:
        blend = float(max(0.0, min(1.0, blend)))
        if blend <= 0.0:
            return primary
        if blend >= 1.0:
            return secondary
        return {key: ((1.0 - blend) * primary[key]) + (blend * secondary[key]) for key in primary}

    def _maybe_refine_read(
        self,
        *,
        query: Tensor,
        phase_summary: Tensor,
        read_bundle: dict[str, Tensor],
        cell_keys: Tensor,
        cell_roles: Tensor,
        cell_usage: Tensor,
        cell_coherence: Tensor,
        cell_phase: Tensor,
        cell_recency: Tensor,
        memory_read_scale: float,
    ) -> dict[str, Tensor]:
        if self.spec.hopfield_refine_mix <= 0.0:
            return read_bundle
        refine_query = torch.tanh(
            query + (self.spec.hopfield_refine_mix * read_bundle["read_key"]) + (0.5 * read_bundle["completion_state"])
        )
        refined = self._read_from_cells(
            query=refine_query,
            phase_summary=phase_summary,
            cell_keys=cell_keys,
            cell_roles=cell_roles,
            cell_usage=cell_usage,
            cell_coherence=cell_coherence,
            cell_phase=cell_phase,
            cell_recency=cell_recency,
            memory_read_scale=memory_read_scale,
        )
        return self._blend_read_bundles(read_bundle, refined, 0.5)

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        return_sequence_features: bool = False,
        return_diagnostics: bool = False,
        memory_read_scale: float = 1.0,
    ) -> dict[str, Tensor]:
        batch_size, seq_len, _ = x.shape
        device = x.device

        entity_state = torch.zeros(batch_size, self.num_entities, self.hidden_size, device=device)
        entity_phase = torch.zeros(batch_size, self.num_entities, self.num_bands, 2, device=device)
        entity_phase[..., 0] = 1.0
        entity_summary = torch.zeros(batch_size, self.hidden_size, device=device)
        entity_phase_summary = torch.zeros(batch_size, self.num_bands, 2, device=device)
        entity_phase_summary[..., 0] = 1.0

        cell_keys = self.cell_anchor.unsqueeze(0).expand(batch_size, -1, -1).clone()
        cell_roles = torch.zeros(batch_size, self.num_relation_cells, self.num_roles, self.role_dim, device=device)
        cell_usage = torch.zeros(batch_size, self.num_relation_cells, device=device)
        cell_coherence = torch.zeros(batch_size, self.num_relation_cells, device=device)
        cell_recency = torch.zeros(batch_size, self.num_relation_cells, device=device)
        cell_utility = torch.zeros(batch_size, self.num_relation_cells, device=device)
        cell_phase = torch.zeros(batch_size, self.num_relation_cells, self.num_bands, 2, device=device)
        cell_phase[..., 0] = 1.0

        context_bias = torch.tanh(self.context_proj(context))
        write_total = torch.zeros((), device=device)
        coherence_total = torch.zeros((), device=device)
        router_total = torch.zeros((), device=device)
        active_total = torch.zeros((), device=device)
        sequence_features: list[Tensor] | None = [] if return_sequence_features else None
        diagnostics: dict[str, list[Tensor]] | None = None
        if return_diagnostics:
            diagnostics = {
                "write_gate_trace": [],
                "phase_match_trace": [],
                "read_focus_trace": [],
                "role_focus_trace": [],
                "role_address_trace": [],
                "relation_gate_trace": [],
                "active_cell_fraction_trace": [],
                "novelty_trace": [],
                "memory_surprise_trace": [],
                "retention_trace": [],
                "stale_write_trace": [],
                "recency_trace": [],
            }

        previous_token = torch.zeros(batch_size, self.input_size, device=device)
        previous_memory = torch.zeros(batch_size, self.hidden_size, device=device)
        previous_transport = torch.zeros(batch_size, self.hidden_size, device=device)
        slow_chunk_state = torch.zeros(batch_size, self.hidden_size, device=device)
        assoc_memory = torch.zeros(batch_size, self.hidden_size, self.role_dim, device=device)
        proto_chunk_state = torch.zeros(batch_size, self.hidden_size, device=device)
        semantic_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        persistent_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        reweave_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        anti_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        episodic_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        consistency_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        innovation_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        residual_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        repair_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        utility_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        compress_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        cache_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        stability_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        checkpoint_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        bridge_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        surprise_cache = torch.zeros(batch_size, self.hidden_size, device=device)
        checkpoint_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        bridge_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        surprise_cache = torch.zeros(batch_size, self.hidden_size, device=device)
        rewrite_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        patch_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        erase_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        last_phase_summary = torch.zeros(batch_size, self.num_bands, 2, device=device)
        last_phase_summary[..., 0] = 1.0
        last_read_key = torch.zeros(batch_size, self.hidden_size, device=device)
        last_role_summary = torch.zeros(batch_size, self.role_dim, device=device)
        last_completion_state = torch.zeros(batch_size, self.hidden_size, device=device)
        last_read_usage = torch.zeros(batch_size, 1, device=device)
        last_read_coherence = torch.zeros(batch_size, 1, device=device)
        last_relation_gate = torch.ones(batch_size, 1, device=device)
        last_read_focus = torch.full((batch_size,), 1.0 / float(max(self.num_relation_cells, 1)), device=device)
        last_role_focus = torch.full((batch_size,), 1.0 / float(max(self.num_roles, 1)), device=device)
        last_role_address = torch.zeros(batch_size, device=device)
        last_write_gate = torch.zeros(batch_size, device=device)
        last_phase_match = torch.zeros(batch_size, device=device)
        last_active_step = torch.zeros(batch_size, device=device)
        last_router_step = torch.zeros(batch_size, device=device)
        last_chunk_summary = torch.zeros(batch_size, self.hidden_size, device=device)

        for step in range(seq_len):
            token_input = self.input_norm(x[:, step])
            delta_input = token_input - previous_token
            if self.spec.fused_input_delta_proj:
                pair_feat = self.input_pair_proj(torch.cat([token_input, delta_input], dim=-1))
                base_raw, delta_raw = pair_feat.chunk(2, dim=-1)
                base_feat = torch.tanh(base_raw)
                delta_feat = torch.tanh(delta_raw)
            else:
                base_feat = torch.tanh(self.input_proj(token_input))
                delta_feat = torch.tanh(self.delta_proj(delta_input))
            pre_feat = torch.tanh(
                self.front_mix(torch.cat([base_feat, delta_feat, previous_transport], dim=-1)) + (0.35 * context_bias)
            )

            transport_input = torch.cat([pre_feat, previous_transport, previous_memory], dim=-1)
            transport_update = torch.sigmoid(self.transport_update_gate(transport_input))
            transport_reset = torch.sigmoid(self.transport_reset_gate(transport_input))
            transport_candidate = torch.tanh(
                self.transport_candidate(torch.cat([pre_feat, transport_reset * previous_transport, previous_memory], dim=-1))
                + (0.20 * context_bias)
            )
            transport_state = (transport_update * previous_transport) + ((1.0 - transport_update) * transport_candidate)
            feat = torch.tanh(pre_feat + (0.45 * transport_state) + (0.15 * previous_memory))
            previous_token = token_input

            novelty = delta_input.square().mean(dim=-1).sqrt()
            memory_surprise = 1.0 - torch.sigmoid((feat * previous_memory).sum(dim=-1) / math.sqrt(float(self.hidden_size)))
            scheduled_update = (step % max(1, int(self.spec.memory_update_interval))) == 0
            adaptive_update = bool(
                (novelty.mean().item() > self.spec.force_update_novelty_threshold)
                or (memory_surprise.mean().item() > self.spec.force_update_surprise_threshold)
            )
            do_memory_update = scheduled_update or adaptive_update

            if do_memory_update or (not self.spec.lazy_entity_updates):
                entity_logits = self.entity_router(feat)
                entity_attn = torch.softmax(entity_logits, dim=-1)
                entity_candidate = torch.tanh(self.entity_value(feat))
                entity_state = (self.entity_decay * entity_state) + entity_attn.unsqueeze(-1) * entity_candidate.unsqueeze(1)

                phase_drive = self.entity_phase_drive(feat).view(batch_size, self.num_bands, 2)
                entity_phase = self._normalize_phase(
                    (0.90 * entity_phase) + entity_attn.unsqueeze(-1).unsqueeze(-1) * phase_drive.unsqueeze(1)
                )
                entity_phase_summary = (entity_attn.unsqueeze(-1).unsqueeze(-1) * entity_phase).sum(dim=1)
                entity_summary = entity_state.mean(dim=1)
            else:
                entity_candidate = torch.tanh(self.entity_value(feat))
                entity_summary = ((1.0 - self.spec.skip_entity_blend) * entity_summary) + (self.spec.skip_entity_blend * entity_candidate)
                entity_attn = None

            if do_memory_update:
                cell_query = torch.tanh(self.cell_query(feat))
                cell_logits = (cell_keys * cell_query.unsqueeze(1)).sum(dim=-1) + self.cell_router(feat)
                cell_attn = torch.softmax(cell_logits, dim=-1)
                band_weights = torch.softmax(1.25 * self.band_router(feat), dim=-1)
                phase_match = self._phase_match(entity_phase_summary, band_weights)
                coherence = torch.sigmoid(1.20 * phase_match)

                usage_centered = cell_usage - cell_usage.mean(dim=-1, keepdim=True)
                coherence_centered = cell_coherence - cell_coherence.mean(dim=-1, keepdim=True)
                stable_score = torch.sigmoid((0.9 * usage_centered) + (0.8 * coherence_centered))
                stale_score = torch.sigmoid((-1.1 * usage_centered) - (0.7 * coherence_centered))
                retention_gate = torch.clamp(
                    self.cell_decay
                    + self.spec.retention_bonus
                    + (0.035 * stable_score)
                    - ((0.055 + self.spec.stale_penalty) * stale_score * novelty.unsqueeze(-1)),
                    0.82,
                    0.995,
                )

                role_payloads = torch.stack([torch.tanh(layer(feat)) for layer in self.role_writers], dim=1)
                write_gate = torch.sigmoid(
                    self.write_gate(feat).squeeze(-1)
                    + phase_match
                    + (0.45 * novelty)
                    + (self.spec.surprise_write_boost * memory_surprise)
                    - (self.spec.stable_penalty_scale * (cell_attn * stable_score).sum(dim=-1))
                )
                write_priority = cell_attn * (1.0 + (0.80 * stale_score)) * (1.0 - (0.45 * stable_score))
                write_priority = write_priority / write_priority.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
                cell_write = write_priority * write_gate.unsqueeze(-1)
                effective_write = cell_write * (0.5 + (0.5 * coherence.unsqueeze(-1)))

                write_key = torch.tanh(cell_query + (0.5 * entity_candidate))
                cell_keys = retention_gate.unsqueeze(-1) * cell_keys + effective_write.unsqueeze(-1) * write_key.unsqueeze(1)
                cell_roles = retention_gate.unsqueeze(-1).unsqueeze(-1) * cell_roles + (
                    effective_write.unsqueeze(-1).unsqueeze(-1) * role_payloads.unsqueeze(1)
                )
                cell_usage = retention_gate * cell_usage + cell_write
                cell_coherence = retention_gate * cell_coherence + effective_write
                cell_recency = torch.clamp((self.spec.recent_decay * cell_recency) + effective_write, min=0.0, max=1.5)
                cell_phase = self._normalize_phase(
                    (retention_gate.unsqueeze(-1).unsqueeze(-1) * cell_phase)
                    + effective_write.unsqueeze(-1).unsqueeze(-1) * entity_phase_summary.unsqueeze(1)
                )

                read_bundle = self._read_from_cells(
                    query=feat,
                    phase_summary=entity_phase_summary,
                    cell_keys=cell_keys,
                    cell_roles=cell_roles,
                    cell_usage=cell_usage,
                    cell_coherence=cell_coherence,
                    cell_phase=cell_phase,
                    cell_recency=cell_recency,
                    memory_read_scale=memory_read_scale,
                )
                read_refresh = (
                    self.spec.refresh_scale
                    * read_bundle["read_attn"]
                    * read_bundle["relation_activity"]
                )
                cell_usage = cell_usage + read_refresh
                cell_coherence = cell_coherence + (0.05 * read_bundle["read_attn"] * coherence.unsqueeze(-1))
                cell_recency = torch.clamp(cell_recency + read_refresh, min=0.0, max=1.5)

                memory_candidate = torch.tanh(
                    self.sequence_memory_mix(
                        torch.cat(
                            [
                                read_bundle["read_key"],
                                read_bundle["role_summary"],
                                read_bundle["completion_state"],
                                entity_summary,
                            ],
                            dim=-1,
                        )
                    )
                )
                if memory_read_scale <= 0.0:
                    memory_trace = torch.zeros_like(previous_memory)
                else:
                    memory_blend = torch.clamp(
                        self.spec.memory_blend_base + (self.spec.memory_blend_scale * read_bundle["read_strength"]),
                        min=0.0,
                        max=self.spec.memory_blend_max,
                    )
                    memory_blend = memory_blend * read_bundle["relation_activity"]
                    memory_trace = ((1.0 - memory_blend) * previous_memory) + (memory_blend * memory_candidate)

                active_threshold = cell_coherence.mean(dim=-1, keepdim=True) + (
                    0.5 * cell_coherence.std(dim=-1, keepdim=True, unbiased=False)
                )
                active_cells = (cell_coherence > active_threshold).float()

                last_read_key = read_bundle["read_key"]
                last_role_summary = read_bundle["role_summary"]
                last_completion_state = read_bundle["completion_state"]
                last_read_usage = read_bundle["read_usage"]
                last_read_coherence = read_bundle["read_coherence"]
                last_relation_gate = read_bundle["relation_gate"]
                last_read_focus = read_bundle["read_focus"].squeeze(-1)
                last_role_focus = read_bundle["role_focus"].squeeze(-1)
                last_role_address = read_bundle["role_address"].squeeze(-1)
                last_write_gate = write_gate
                last_phase_match = phase_match
                last_active_step = active_cells.mean(dim=-1)
                assert entity_attn is not None
                last_router_step = 0.5 * (entity_attn.max(dim=-1).values + cell_attn.max(dim=-1).values)
            else:
                phase_match = last_phase_match
                coherence = torch.sigmoid(1.20 * phase_match)
                cell_recency = self.spec.skip_recency_decay * cell_recency
                memory_candidate = torch.tanh(
                    self.sequence_memory_mix(
                        torch.cat(
                            [
                                last_read_key,
                                last_role_summary,
                                last_completion_state,
                                entity_summary,
                            ],
                            dim=-1,
                        )
                    )
                )
                if memory_read_scale <= 0.0:
                    memory_trace = torch.zeros_like(previous_memory)
                else:
                    memory_blend = torch.full_like(last_read_usage, self.spec.skip_memory_blend)
                    memory_trace = ((1.0 - memory_blend) * previous_memory) + (memory_blend * memory_candidate)
                read_bundle = {
                    "read_usage": last_read_usage,
                    "read_coherence": last_read_coherence,
                    "relation_gate": last_relation_gate,
                }
                active_cells = None

            memory_injection = torch.sigmoid(self.transport_memory_gate(torch.cat([transport_state, memory_trace], dim=-1)))
            transport_delta = self.transport_memory_proj(memory_trace)
            if self.spec.transport_delta_mix > 0.0:
                transport_delta = transport_delta + (
                    self.spec.transport_delta_mix * self.transport_memory_proj(memory_trace - previous_memory)
                )
            transport_state = torch.tanh(transport_state + memory_injection * transport_delta)
            previous_memory = memory_trace
            previous_transport = transport_state

            write_total = write_total + last_write_gate.mean()
            coherence_total = coherence_total + coherence.mean()
            router_total = router_total + last_router_step.mean()
            active_total = active_total + last_active_step.mean()
            last_phase_summary = entity_phase_summary

            if sequence_features is not None:
                sequence_features.append(
                    torch.cat(
                        [
                            transport_state,
                            memory_trace,
                            read_bundle["read_usage"],
                            read_bundle["read_coherence"],
                        ],
                        dim=-1,
                    )
                )
            if diagnostics is not None:
                diagnostics["write_gate_trace"].append(last_write_gate)
                diagnostics["phase_match_trace"].append(last_phase_match)
                diagnostics["read_focus_trace"].append(last_read_focus)
                diagnostics["role_focus_trace"].append(last_role_focus)
                diagnostics["role_address_trace"].append(last_role_address)
                diagnostics["relation_gate_trace"].append(last_relation_gate.squeeze(-1))
                diagnostics["active_cell_fraction_trace"].append(last_active_step)
                diagnostics["novelty_trace"].append(novelty)
                diagnostics["memory_surprise_trace"].append(memory_surprise)
                if do_memory_update:
                    diagnostics["retention_trace"].append(retention_gate.mean(dim=-1))
                    diagnostics["stale_write_trace"].append(
                        (cell_write * stale_score).sum(dim=-1) / cell_write.sum(dim=-1).clamp_min(1.0e-6)
                    )
                else:
                    diagnostics["retention_trace"].append(torch.full_like(last_write_gate, self.cell_decay))
                    diagnostics["stale_write_trace"].append(torch.zeros_like(last_write_gate))
                diagnostics["recency_trace"].append(cell_recency.mean(dim=-1))

        query = torch.tanh(context_bias + (0.30 * previous_transport) + (0.20 * previous_memory))
        read_bundle = self._read_from_cells(
            query=query,
            phase_summary=last_phase_summary,
            cell_keys=cell_keys,
            cell_roles=cell_roles,
            cell_usage=cell_usage,
            cell_coherence=cell_coherence,
            cell_phase=cell_phase,
            cell_recency=cell_recency,
            memory_read_scale=memory_read_scale,
        )

        entity_summary = entity_state.mean(dim=1)
        combined = torch.cat(
            [
                query,
                read_bundle["read_key"],
                read_bundle["role_summary"],
                read_bundle["completion_state"],
                entity_summary,
                read_bundle["masked_completion"],
                read_bundle["read_usage"],
                read_bundle["read_coherence"],
                read_bundle["relation_gate"],
            ],
            dim=-1,
        )
        fused = torch.tanh(self.read_mix(combined))
        logits = self.output_head(fused).squeeze(-1)
        output = {
            "logits": logits,
            "event_rate": write_total / float(max(seq_len, 1)),
            "active_fraction": active_total / float(max(seq_len, 1)),
            "coherence": coherence_total / float(max(seq_len, 1)),
            "router_sparsity": router_total / float(max(seq_len, 1)),
        }
        if sequence_features is not None:
            output["sequence_features"] = torch.stack(sequence_features, dim=1)
        if diagnostics is not None:
            output["diagnostics"] = {key: torch.stack(value, dim=1) for key, value in diagnostics.items()}
            output["diagnostics"]["cell_usage"] = cell_usage
            output["diagnostics"]["cell_coherence"] = cell_coherence
            output["diagnostics"]["cell_recency"] = cell_recency
        return output


class ChunkedVariantRHMModel(VariantRHMModel):
    def forward(
        self,
        x: Tensor,
        context: Tensor,
        return_sequence_features: bool = False,
        return_diagnostics: bool = False,
        memory_read_scale: float = 1.0,
    ) -> dict[str, Tensor]:
        batch_size, seq_len, _ = x.shape
        device = x.device
        chunk_size = max(1, int(self.spec.memory_update_interval))

        entity_state = torch.zeros(batch_size, self.num_entities, self.hidden_size, device=device)
        entity_phase = torch.zeros(batch_size, self.num_entities, self.num_bands, 2, device=device)
        entity_phase[..., 0] = 1.0
        entity_summary = torch.zeros(batch_size, self.hidden_size, device=device)
        entity_phase_summary = torch.zeros(batch_size, self.num_bands, 2, device=device)
        entity_phase_summary[..., 0] = 1.0

        cell_keys = self.cell_anchor.unsqueeze(0).expand(batch_size, -1, -1).clone()
        cell_roles = torch.zeros(batch_size, self.num_relation_cells, self.num_roles, self.role_dim, device=device)
        cell_usage = torch.zeros(batch_size, self.num_relation_cells, device=device)
        cell_coherence = torch.zeros(batch_size, self.num_relation_cells, device=device)
        cell_recency = torch.zeros(batch_size, self.num_relation_cells, device=device)
        cell_utility = torch.zeros(batch_size, self.num_relation_cells, device=device)
        cell_phase = torch.zeros(batch_size, self.num_relation_cells, self.num_bands, 2, device=device)
        cell_phase[..., 0] = 1.0

        context_bias = torch.tanh(self.context_proj(context))
        write_total = torch.zeros((), device=device)
        coherence_total = torch.zeros((), device=device)
        router_total = torch.zeros((), device=device)
        active_total = torch.zeros((), device=device)
        sequence_features: list[Tensor] | None = [] if return_sequence_features else None
        diagnostics: dict[str, list[Tensor]] | None = None
        if return_diagnostics:
            diagnostics = {
                "write_gate_trace": [],
                "phase_match_trace": [],
                "read_focus_trace": [],
                "role_focus_trace": [],
                "role_address_trace": [],
                "relation_gate_trace": [],
                "active_cell_fraction_trace": [],
                "novelty_trace": [],
                "memory_surprise_trace": [],
                "retention_trace": [],
                "stale_write_trace": [],
                "recency_trace": [],
            }

        previous_token = torch.zeros(batch_size, self.input_size, device=device)
        previous_memory = torch.zeros(batch_size, self.hidden_size, device=device)
        previous_transport = torch.zeros(batch_size, self.hidden_size, device=device)
        slow_chunk_state = torch.zeros(batch_size, self.hidden_size, device=device)
        assoc_memory = torch.zeros(batch_size, self.hidden_size, self.role_dim, device=device)
        proto_chunk_state = torch.zeros(batch_size, self.hidden_size, device=device)
        semantic_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        persistent_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        reweave_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        anti_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        episodic_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        consistency_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        innovation_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        residual_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        repair_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        utility_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        compress_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        cache_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        stability_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        checkpoint_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        bridge_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        surprise_cache = torch.zeros(batch_size, self.hidden_size, device=device)
        rewrite_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        patch_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        erase_trace = torch.zeros(batch_size, self.hidden_size, device=device)
        last_phase_summary = torch.zeros(batch_size, self.num_bands, 2, device=device)
        last_phase_summary[..., 0] = 1.0
        last_read_key = torch.zeros(batch_size, self.hidden_size, device=device)
        last_role_summary = torch.zeros(batch_size, self.role_dim, device=device)
        last_completion_state = torch.zeros(batch_size, self.hidden_size, device=device)
        last_read_usage = torch.zeros(batch_size, 1, device=device)
        last_read_coherence = torch.zeros(batch_size, 1, device=device)
        last_relation_gate = torch.ones(batch_size, 1, device=device)
        last_read_focus = torch.full((batch_size,), 1.0 / float(max(self.num_relation_cells, 1)), device=device)
        last_role_focus = torch.full((batch_size,), 1.0 / float(max(self.num_roles, 1)), device=device)
        last_role_address = torch.zeros(batch_size, device=device)
        last_write_gate = torch.zeros(batch_size, device=device)
        last_phase_match = torch.zeros(batch_size, device=device)
        last_active_step = torch.zeros(batch_size, device=device)
        last_router_step = torch.zeros(batch_size, device=device)

        for chunk_start in range(0, seq_len, chunk_size):
            chunk_end = min(seq_len, chunk_start + chunk_size)
            chunk_feats: list[Tensor] = []
            chunk_novelty: list[Tensor] = []
            chunk_surprise: list[Tensor] = []

            for step in range(chunk_start, chunk_end):
                token_input = self.input_norm(x[:, step])
                delta_input = token_input - previous_token
                if self.spec.fused_input_delta_proj:
                    pair_feat = self.input_pair_proj(torch.cat([token_input, delta_input], dim=-1))
                    base_raw, delta_raw = pair_feat.chunk(2, dim=-1)
                    base_feat = torch.tanh(base_raw)
                    delta_feat = torch.tanh(delta_raw)
                else:
                    base_feat = torch.tanh(self.input_proj(token_input))
                    delta_feat = torch.tanh(self.delta_proj(delta_input))
                pre_feat = torch.tanh(
                    self.front_mix(torch.cat([base_feat, delta_feat, previous_transport], dim=-1)) + (0.35 * context_bias)
                )

                transport_input = torch.cat([pre_feat, previous_transport, previous_memory], dim=-1)
                transport_update = torch.sigmoid(self.transport_update_gate(transport_input))
                transport_reset = torch.sigmoid(self.transport_reset_gate(transport_input))
                transport_candidate = torch.tanh(
                    self.transport_candidate(
                        torch.cat([pre_feat, transport_reset * previous_transport, previous_memory], dim=-1)
                    )
                    + (0.20 * context_bias)
                )
                transport_state = (transport_update * previous_transport) + ((1.0 - transport_update) * transport_candidate)
                feat = torch.tanh(
                    pre_feat
                    + (0.45 * transport_state)
                    + (0.15 * previous_memory)
                    + (self.spec.slow_chunk_mix * slow_chunk_state)
                    + (self.spec.semantic_query_mix * semantic_trace)
                    + (self.spec.persistent_query_mix * persistent_trace)
                    + (self.spec.reweave_query_mix * reweave_trace)
                    - (self.spec.anti_query_mix * anti_trace)
                    + (self.spec.episodic_query_mix * episodic_trace)
                    + (self.spec.consistency_query_mix * consistency_trace)
                    + (self.spec.innovation_query_mix * innovation_trace)
                )
                previous_token = token_input

                novelty = delta_input.square().mean(dim=-1).sqrt()
                memory_surprise = 1.0 - torch.sigmoid(
                    (feat * previous_memory).sum(dim=-1) / math.sqrt(float(self.hidden_size))
                )

                entity_candidate = torch.tanh(self.entity_value(feat))
                entity_summary = ((1.0 - self.spec.skip_entity_blend) * entity_summary) + (
                    self.spec.skip_entity_blend * entity_candidate
                )

                phase_match = last_phase_match
                coherence = torch.sigmoid(1.20 * phase_match)
                cell_recency = self.spec.skip_recency_decay * cell_recency
                memory_candidate = torch.tanh(
                    self.sequence_memory_mix(
                        torch.cat(
                            [
                                last_read_key,
                                last_role_summary,
                                last_completion_state,
                                entity_summary,
                            ],
                            dim=-1,
                        )
                    )
                )
                if memory_read_scale <= 0.0:
                    memory_trace = torch.zeros_like(previous_memory)
                else:
                    memory_blend = torch.full_like(last_read_usage, self.spec.skip_memory_blend)
                    memory_trace = ((1.0 - memory_blend) * previous_memory) + (memory_blend * memory_candidate)

                memory_injection = torch.sigmoid(
                    self.transport_memory_gate(torch.cat([transport_state, memory_trace], dim=-1))
                )
                transport_delta = self.transport_memory_proj(memory_trace)
                if self.spec.transport_delta_mix > 0.0:
                    transport_delta = transport_delta + (
                        self.spec.transport_delta_mix * self.transport_memory_proj(memory_trace - previous_memory)
                    )
                if (
                    self.spec.transport_post_gate_scale != 0.0
                    or self.spec.transport_post_gate_bias != 0.0
                    or self.spec.transport_residual_mix != 0.0
                ):
                    transport_signal = (
                        memory_injection.mean(dim=-1, keepdim=True)
                        + last_read_usage
                        + novelty.unsqueeze(-1)
                    )
                    transport_post_gate = torch.sigmoid(
                        (self.spec.transport_post_gate_scale * transport_signal)
                        + self.spec.transport_post_gate_bias
                    )
                    transport_candidate_state = torch.tanh(
                        transport_state
                        + (memory_injection * transport_delta)
                        + (self.spec.transport_residual_mix * previous_memory)
                    )
                    transport_state = torch.tanh(
                        ((1.0 - transport_post_gate) * previous_transport)
                        + (transport_post_gate * transport_candidate_state)
                    )
                else:
                    transport_state = torch.tanh(transport_state + memory_injection * transport_delta)
                previous_memory = memory_trace
                previous_transport = transport_state
                if self.spec.chunk_proto_mix > 0.0:
                    proto_chunk_state = (
                        (self.spec.chunk_proto_decay * proto_chunk_state)
                        + ((1.0 - self.spec.chunk_proto_decay) * feat)
                    )
                if self.spec.semantic_skip_mix > 0.0:
                    semantic_trace = (
                        (self.spec.semantic_trace_decay * semantic_trace)
                        + (self.spec.semantic_skip_mix * feat)
                    )

                chunk_feats.append(feat)
                chunk_novelty.append(novelty)
                chunk_surprise.append(memory_surprise)

                if sequence_features is not None:
                    sequence_features.append(
                        torch.cat(
                            [
                                transport_state,
                                memory_trace,
                                last_read_usage,
                                last_read_coherence,
                            ],
                            dim=-1,
                        )
                    )
                if diagnostics is not None:
                    diagnostics["write_gate_trace"].append(last_write_gate)
                    diagnostics["phase_match_trace"].append(last_phase_match)
                    diagnostics["read_focus_trace"].append(last_read_focus)
                    diagnostics["role_focus_trace"].append(last_role_focus)
                    diagnostics["role_address_trace"].append(last_role_address)
                    diagnostics["relation_gate_trace"].append(last_relation_gate.squeeze(-1))
                    diagnostics["active_cell_fraction_trace"].append(last_active_step)
                    diagnostics["novelty_trace"].append(novelty)
                    diagnostics["memory_surprise_trace"].append(memory_surprise)
                    diagnostics["retention_trace"].append(torch.full_like(last_write_gate, self.cell_decay))
                    diagnostics["stale_write_trace"].append(torch.zeros_like(last_write_gate))
                    diagnostics["recency_trace"].append(cell_recency.mean(dim=-1))

            chunk_feat_tensor = torch.stack(chunk_feats, dim=1)
            chunk_novelty_tensor = torch.stack(chunk_novelty, dim=1)
            chunk_surprise_tensor = torch.stack(chunk_surprise, dim=1)
            if self.spec.chunk_summary_decay < 0.999:
                distances = torch.arange(chunk_end - chunk_start - 1, -1, -1, device=device, dtype=chunk_feat_tensor.dtype)
                weights = torch.pow(torch.full_like(distances, self.spec.chunk_summary_decay), distances)
                weights = weights / weights.sum().clamp_min(1.0e-6)
                update_feat = (chunk_feat_tensor * weights.view(1, -1, 1)).sum(dim=1)
                update_novelty = (chunk_novelty_tensor * weights.view(1, -1)).sum(dim=1)
                update_surprise = (chunk_surprise_tensor * weights.view(1, -1)).sum(dim=1)
            else:
                update_feat = chunk_feat_tensor.mean(dim=1)
                update_novelty = chunk_novelty_tensor.amax(dim=1)
                update_surprise = chunk_surprise_tensor.mean(dim=1)
            if self.spec.chunk_proto_mix > 0.0:
                update_feat = torch.tanh(update_feat + (self.spec.chunk_proto_mix * proto_chunk_state))
            update_entity_candidate = torch.tanh(self.entity_value(update_feat))
            last_chunk_summary = update_feat
            if self.spec.chunk_update_gate_scale != 0.0 or self.spec.chunk_update_min < 0.999:
                update_scale = self.spec.chunk_update_min + (
                    (1.0 - self.spec.chunk_update_min)
                    * torch.sigmoid(
                        (self.spec.chunk_update_gate_scale * (update_novelty + update_surprise))
                        + self.spec.chunk_update_gate_bias
                    )
                )
            else:
                update_scale = torch.ones_like(update_novelty)
            chunk_update_strength = float(update_scale.mean().item())
            if self.spec.chunk_skip_threshold > 0.0 and chunk_update_strength < self.spec.chunk_skip_threshold:
                phase_match = last_phase_match
                coherence = torch.sigmoid(1.20 * phase_match)
                cell_recency = self.spec.chunk_skip_recency_decay * cell_recency
                if self.spec.utility_read_mix > 0.0 or self.spec.utility_retention_mix > 0.0:
                    cell_utility = self.spec.utility_decay * cell_utility
                if self.spec.slow_chunk_mix > 0.0:
                    slow_chunk_state = (self.spec.slow_chunk_decay * slow_chunk_state) + (
                        (1.0 - self.spec.slow_chunk_decay) * update_feat
                    )
                if self.spec.semantic_skip_mix > 0.0:
                    uncertainty = torch.clamp(
                        1.0 - (0.5 * (last_relation_gate.squeeze(-1) + last_read_focus)),
                        min=0.0,
                        max=1.0,
                    )
                    semantic_trace = (
                        (self.spec.semantic_trace_decay * semantic_trace)
                        + ((self.spec.semantic_skip_mix + (self.spec.uncertainty_skip_mix * uncertainty)).unsqueeze(-1) * update_feat)
                    )
                    if self.spec.skip_replay_mix > 0.0:
                        replay_source = torch.tanh(0.5 * (last_read_key + last_completion_state))
                        semantic_trace = torch.tanh(
                            semantic_trace + (self.spec.skip_replay_mix * uncertainty.unsqueeze(-1) * replay_source)
                        )
                if self.spec.compress_trace_mix > 0.0:
                    compress_source = torch.tanh(0.5 * (update_feat + semantic_trace))
                    compress_trace = (
                        (self.spec.compress_trace_decay * compress_trace)
                        + (self.spec.compress_trace_mix * compress_source)
                    )
                if self.spec.cache_trace_mix > 0.0:
                    cache_source = torch.tanh(0.5 * (last_read_key + last_completion_state))
                    cache_trace = (
                        (self.spec.cache_trace_decay * cache_trace)
                        + (self.spec.cache_trace_mix * uncertainty.unsqueeze(-1) * cache_source)
                    )
                if self.spec.stability_trace_mix > 0.0:
                    low_novelty = torch.sigmoid(-3.0 * (update_novelty.unsqueeze(-1) - 0.30))
                    stability_trace = (
                        (self.spec.stability_trace_decay * stability_trace)
                        + (self.spec.stability_trace_mix * low_novelty * previous_memory)
                    )
                if self.spec.checkpoint_trace_mix > 0.0:
                    checkpoint_trace = (
                        (self.spec.checkpoint_trace_decay * checkpoint_trace)
                        + (self.spec.checkpoint_trace_mix * previous_memory)
                    )
                if self.spec.bridge_trace_mix > 0.0:
                    bridge_source = torch.tanh(0.5 * (last_read_key + last_completion_state))
                    bridge_gate = 0.5 * (last_relation_gate + last_read_usage)
                    bridge_trace = (
                        (self.spec.bridge_trace_decay * bridge_trace)
                        + (self.spec.bridge_trace_mix * bridge_gate * bridge_source)
                    )
                if self.spec.surprise_cache_mix > 0.0:
                    surprise_gate = torch.sigmoid(3.0 * (update_surprise.unsqueeze(-1) - 0.45))
                    surprise_cache = (
                        (self.spec.surprise_cache_decay * surprise_cache)
                        + (self.spec.surprise_cache_mix * surprise_gate * update_feat)
                    )
                if self.spec.rewrite_trace_mix > 0.0:
                    rewrite_trace = self.spec.rewrite_trace_decay * rewrite_trace
                if self.spec.patch_trace_mix > 0.0:
                    patch_trace = self.spec.patch_trace_decay * patch_trace
                if self.spec.erase_trace_mix > 0.0:
                    erase_trace = self.spec.erase_trace_decay * erase_trace
                if self.spec.reweave_trace_mix > 0.0:
                    reweave_source = torch.tanh(update_feat - (0.5 * (previous_memory + semantic_trace)))
                    reweave_trace = (
                        (self.spec.reweave_trace_decay * reweave_trace)
                        + (self.spec.reweave_trace_mix * reweave_source)
                    )
                if self.spec.episodic_trace_mix > 0.0:
                    episodic_gate = torch.sigmoid(3.5 * (update_surprise.unsqueeze(-1) - 0.45))
                    episodic_trace = (
                        (self.spec.episodic_trace_decay * episodic_trace)
                        + (self.spec.episodic_trace_mix * episodic_gate * update_feat)
                    )
                if self.spec.innovation_trace_mix > 0.0:
                    semantic_unit = semantic_trace / semantic_trace.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
                    innovation_source = update_feat - ((update_feat * semantic_unit).sum(dim=-1, keepdim=True) * semantic_unit)
                    innovation_trace = (
                        (self.spec.innovation_trace_decay * innovation_trace)
                        + (self.spec.innovation_trace_mix * innovation_source)
                    )
                chunk_len = chunk_end - chunk_start
                update_factor = update_scale.mean()
                write_total = write_total + (update_factor * last_write_gate.mean() * chunk_len)
                coherence_total = coherence_total + (coherence.mean() * chunk_len)
                router_total = router_total + (update_factor * last_router_step.mean() * chunk_len)
                active_total = active_total + (update_factor * last_active_step.mean() * chunk_len)
                if diagnostics is not None:
                    diagnostics["write_gate_trace"][-1] = update_factor * last_write_gate
                    diagnostics["phase_match_trace"][-1] = last_phase_match
                    diagnostics["read_focus_trace"][-1] = last_read_focus
                    diagnostics["role_focus_trace"][-1] = last_role_focus
                    diagnostics["role_address_trace"][-1] = last_role_address
                    diagnostics["relation_gate_trace"][-1] = last_relation_gate.squeeze(-1)
                    diagnostics["active_cell_fraction_trace"][-1] = update_factor * last_active_step
                    diagnostics["retention_trace"][-1] = torch.full_like(last_write_gate, self.cell_decay)
                    diagnostics["stale_write_trace"][-1] = torch.zeros_like(last_write_gate)
                    diagnostics["recency_trace"][-1] = cell_recency.mean(dim=-1)
                continue

            entity_logits = self.entity_router(update_feat)
            entity_attn = torch.softmax(entity_logits, dim=-1)
            entity_state = (self.entity_decay * entity_state) + entity_attn.unsqueeze(-1) * update_entity_candidate.unsqueeze(1)

            phase_drive = self.entity_phase_drive(update_feat).view(batch_size, self.num_bands, 2)
            entity_phase = self._normalize_phase(
                (0.90 * entity_phase) + entity_attn.unsqueeze(-1).unsqueeze(-1) * phase_drive.unsqueeze(1)
            )
            entity_phase_summary = (entity_attn.unsqueeze(-1).unsqueeze(-1) * entity_phase).sum(dim=1)
            entity_summary = entity_state.mean(dim=1)

            cell_query = torch.tanh(self.cell_query(update_feat))
            cell_logits = (cell_keys * cell_query.unsqueeze(1)).sum(dim=-1) + self.cell_router(update_feat)
            cell_attn = torch.softmax(cell_logits, dim=-1)
            band_weights = torch.softmax(1.25 * self.band_router(update_feat), dim=-1)
            phase_match = self._phase_match(entity_phase_summary, band_weights)
            coherence = torch.sigmoid(1.20 * phase_match)

            usage_centered = cell_usage - cell_usage.mean(dim=-1, keepdim=True)
            coherence_centered = cell_coherence - cell_coherence.mean(dim=-1, keepdim=True)
            stable_score = torch.sigmoid((0.9 * usage_centered) + (0.8 * coherence_centered))
            stale_score = torch.sigmoid((-1.1 * usage_centered) - (0.7 * coherence_centered))
            retention_gate = torch.clamp(
                self.cell_decay
                + self.spec.retention_bonus
                + (0.035 * stable_score)
                - ((0.055 + self.spec.stale_penalty) * stale_score * update_novelty.unsqueeze(-1)),
                0.82,
                0.995,
            )
            if self.spec.adaptive_retention_mix > 0.0:
                novelty_keep = torch.sigmoid(-3.0 * (update_novelty.unsqueeze(-1) - 0.35))
                retention_gate = torch.clamp(
                    retention_gate + (self.spec.adaptive_retention_mix * (novelty_keep - 0.5)),
                    0.82,
                    0.995,
                )
            if self.spec.utility_retention_mix > 0.0:
                utility_centered = cell_utility - cell_utility.mean(dim=-1, keepdim=True)
                utility_keep = torch.sigmoid(1.6 * utility_centered)
                retention_gate = torch.clamp(
                    retention_gate + (self.spec.utility_retention_mix * (utility_keep - 0.5)),
                    0.82,
                    0.995,
                )

            role_payloads = torch.stack([torch.tanh(layer(update_feat)) for layer in self.role_writers], dim=1)
            write_gate = torch.sigmoid(
                self.write_gate(update_feat).squeeze(-1)
                + phase_match
                + (0.45 * update_novelty)
                + (self.spec.surprise_write_boost * update_surprise)
                - (self.spec.stable_penalty_scale * (cell_attn * stable_score).sum(dim=-1))
            )
            write_priority = cell_attn * (1.0 + (0.80 * stale_score)) * (1.0 - (0.45 * stable_score))
            write_priority = write_priority / write_priority.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
            cell_write = write_priority * write_gate.unsqueeze(-1)
            effective_write = cell_write * (0.5 + (0.5 * coherence.unsqueeze(-1))) * update_scale.unsqueeze(-1)
            if self.spec.write_budget_scale > 0.0:
                write_budget = self.spec.write_budget_scale * (0.5 + (0.5 * update_scale.unsqueeze(-1)))
                budget_factor = torch.clamp(
                    write_budget / effective_write.sum(dim=-1, keepdim=True).clamp_min(1.0e-6),
                    max=1.0,
                )
                write_gate = write_gate * budget_factor.squeeze(-1)
                cell_write = cell_write * budget_factor
                effective_write = effective_write * budget_factor

            write_key = torch.tanh(cell_query + (0.5 * update_entity_candidate))
            if self.spec.delta_write_mix > 0.0:
                key_delta = write_key.unsqueeze(1) - cell_keys
                role_delta = role_payloads.unsqueeze(1) - cell_roles
                key_update = ((1.0 - self.spec.delta_write_mix) * write_key.unsqueeze(1)) + (
                    self.spec.delta_write_mix * key_delta
                )
                role_update = ((1.0 - self.spec.delta_write_mix) * role_payloads.unsqueeze(1)) + (
                    self.spec.delta_write_mix * role_delta
                )
            else:
                key_update = write_key.unsqueeze(1)
                role_update = role_payloads.unsqueeze(1)
            cell_keys = retention_gate.unsqueeze(-1) * cell_keys + effective_write.unsqueeze(-1) * key_update
            cell_roles = retention_gate.unsqueeze(-1).unsqueeze(-1) * cell_roles + (
                effective_write.unsqueeze(-1).unsqueeze(-1) * role_update
            )
            cell_usage = retention_gate * cell_usage + cell_write
            cell_coherence = retention_gate * cell_coherence + effective_write
            cell_recency = torch.clamp((self.spec.recent_decay * cell_recency) + effective_write, min=0.0, max=1.5)
            cell_phase = self._normalize_phase(
                (retention_gate.unsqueeze(-1).unsqueeze(-1) * cell_phase)
                + effective_write.unsqueeze(-1).unsqueeze(-1) * entity_phase_summary.unsqueeze(1)
            )

            read_bundle = self._read_from_cells(
                query=update_feat,
                phase_summary=entity_phase_summary,
                cell_keys=cell_keys,
                cell_roles=cell_roles,
                cell_usage=cell_usage,
                cell_coherence=cell_coherence,
                cell_phase=cell_phase,
                cell_recency=cell_recency,
                cell_utility=cell_utility,
                memory_read_scale=memory_read_scale,
            )
            if self.spec.orthogonal_semantic_mix > 0.0:
                semantic_unit = semantic_trace / semantic_trace.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
                key_proj = (read_bundle["read_key"] * semantic_unit).sum(dim=-1, keepdim=True)
                state_proj = (read_bundle["completion_state"] * semantic_unit).sum(dim=-1, keepdim=True)
                read_bundle["read_key"] = read_bundle["read_key"] - (
                    self.spec.orthogonal_semantic_mix * key_proj * semantic_unit
                )
                read_bundle["completion_state"] = read_bundle["completion_state"] - (
                    0.5 * self.spec.orthogonal_semantic_mix * state_proj * semantic_unit
                )
            conf_signal = (
                read_bundle["read_focus"]
                + read_bundle["relation_gate"]
                + read_bundle["read_coherence"]
            ) / 3.0
            read_consistency = torch.sigmoid(
                (
                    (read_bundle["read_key"] * last_read_key).sum(dim=-1, keepdim=True)
                    / math.sqrt(float(self.hidden_size))
                )
                + (
                    (read_bundle["role_summary"] * last_role_summary).mean(dim=-1, keepdim=True)
                    / math.sqrt(float(max(self.role_dim, 1)))
                )
            )
            if self.spec.memory_conf_gate_scale != 0.0:
                memory_conf_gate = torch.sigmoid(
                    (self.spec.memory_conf_gate_scale * conf_signal) + self.spec.memory_conf_gate_bias
                )
            else:
                memory_conf_gate = torch.ones_like(conf_signal)
            if self.spec.consistency_trace_mix > 0.0:
                consistency_source = 0.5 * (read_bundle["read_key"] + read_bundle["completion_state"])
                consistency_trace = (
                    (self.spec.consistency_trace_decay * consistency_trace)
                    + (self.spec.consistency_trace_mix * read_consistency * consistency_source)
                )
            if self.spec.fast_assoc_mix > 0.0:
                assoc_role = torch.tanh(torch.einsum("bd,bdr->br", update_feat, assoc_memory))
                if self.spec.assoc_conf_gate_scale != 0.0:
                    assoc_conf_gate = torch.sigmoid(
                        (self.spec.assoc_conf_gate_scale * conf_signal) + self.spec.assoc_conf_gate_bias
                    )
                else:
                    assoc_conf_gate = torch.ones_like(conf_signal)
                assoc_scale = self.spec.fast_assoc_mix * read_bundle["read_strength"] * assoc_conf_gate
                read_bundle["role_summary"] = read_bundle["role_summary"] + (assoc_scale * assoc_role)
                read_bundle["known_role_summary"] = read_bundle["known_role_summary"] + (0.5 * assoc_scale * assoc_role)
            read_bundle = self._maybe_refine_read(
                query=update_feat,
                phase_summary=entity_phase_summary,
                read_bundle=read_bundle,
                cell_keys=cell_keys,
                cell_roles=cell_roles,
                cell_usage=cell_usage,
                cell_coherence=cell_coherence,
                cell_phase=cell_phase,
                cell_recency=cell_recency,
                memory_read_scale=memory_read_scale,
            )
            read_refresh = (
                self.spec.refresh_scale
                * update_scale.unsqueeze(-1)
                * read_bundle["read_attn"]
                * read_bundle["relation_activity"]
            )
            cell_usage = cell_usage + read_refresh
            cell_coherence = cell_coherence + (0.05 * read_bundle["read_attn"] * coherence.unsqueeze(-1))
            cell_recency = torch.clamp(cell_recency + read_refresh, min=0.0, max=1.5)
            if self.spec.utility_read_mix > 0.0 or self.spec.utility_retention_mix > 0.0:
                cell_utility = (
                    (self.spec.utility_decay * cell_utility)
                    + effective_write * read_bundle["relation_activity"]
                    + (0.5 * read_refresh)
                )

            memory_candidate = torch.tanh(
                self.sequence_memory_mix(
                    torch.cat(
                        [
                            read_bundle["read_key"],
                            read_bundle["role_summary"],
                            read_bundle["completion_state"],
                            entity_summary,
                        ],
                        dim=-1,
                    )
                ) + (self.spec.slow_chunk_mix * slow_chunk_state) + (self.spec.semantic_trace_mix * semantic_trace)
            )
            if self.spec.overwrite_guard_mix > 0.0:
                overwrite_similarity = torch.sigmoid(
                    (memory_candidate * previous_memory).sum(dim=-1, keepdim=True) / math.sqrt(float(self.hidden_size))
                )
                guarded_candidate = memory_candidate - (self.spec.overwrite_guard_mix * overwrite_similarity * previous_memory)
                repair_candidate = (1.0 - overwrite_similarity) * read_bundle["read_key"]
                memory_candidate = torch.tanh(guarded_candidate + (0.5 * self.spec.overwrite_guard_mix * repair_candidate))
            if self.spec.poison_shield_mix > 0.0:
                checkpoint_unit = checkpoint_trace / checkpoint_trace.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
                candidate_proj = (memory_candidate * checkpoint_unit).sum(dim=-1, keepdim=True)
                shield = torch.sigmoid(-3.0 * candidate_proj)
                memory_candidate = torch.tanh(memory_candidate - (self.spec.poison_shield_mix * shield * checkpoint_unit))
            if self.spec.reweave_trace_mix > 0.0:
                reweave_source = torch.tanh(update_feat - (0.5 * (previous_memory + semantic_trace)))
                reweave_trace = (
                    (self.spec.reweave_trace_decay * reweave_trace)
                    + (self.spec.reweave_trace_mix * reweave_source)
                )
                memory_candidate = torch.tanh(memory_candidate + (0.25 * self.spec.reweave_trace_mix * reweave_trace))
            if self.spec.episodic_trace_mix > 0.0:
                episodic_gate = torch.sigmoid(3.5 * (update_surprise.unsqueeze(-1) - 0.45))
                episodic_trace = (
                    (self.spec.episodic_trace_decay * episodic_trace)
                    + (self.spec.episodic_trace_mix * episodic_gate * memory_candidate)
                )
            if self.spec.innovation_trace_mix > 0.0:
                semantic_unit = semantic_trace / semantic_trace.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
                innovation_source = update_feat - ((update_feat * semantic_unit).sum(dim=-1, keepdim=True) * semantic_unit)
                innovation_trace = (
                    (self.spec.innovation_trace_decay * innovation_trace)
                    + (self.spec.innovation_trace_mix * innovation_source)
                )
                memory_candidate = torch.tanh(memory_candidate + (0.20 * self.spec.innovation_trace_mix * innovation_trace))
            if self.spec.consensus_memory_mix > 0.0:
                consensus_source = (read_bundle["read_key"] + entity_summary + update_feat) / 3.0
                memory_candidate = torch.tanh(memory_candidate + (self.spec.consensus_memory_mix * consensus_source))
            if memory_read_scale <= 0.0:
                memory_trace = torch.zeros_like(previous_memory)
            else:
                if self.spec.exp_memory_gate_scale != 0.0:
                    exp_gate = torch.exp(
                        torch.clamp(
                            (self.spec.exp_memory_gate_scale * (memory_conf_gate - 0.5)) + self.spec.exp_memory_gate_bias,
                            min=-3.0,
                            max=0.0,
                        )
                    )
                else:
                    exp_gate = torch.ones_like(memory_conf_gate)
                memory_blend = torch.clamp(
                    self.spec.memory_blend_base
                    + (
                        self.spec.memory_blend_scale
                        * read_bundle["read_strength"]
                        * update_scale.unsqueeze(-1)
                        * memory_conf_gate
                        * exp_gate
                    ),
                    min=0.0,
                    max=self.spec.memory_blend_max,
                )
                memory_blend = memory_blend * read_bundle["relation_activity"]
                memory_trace = ((1.0 - memory_blend) * previous_memory) + (memory_blend * memory_candidate)
            if self.spec.correction_memory_mix > 0.0:
                correction = self.spec.correction_memory_mix * (memory_candidate - previous_memory)
                memory_trace = torch.tanh(memory_trace + correction)
            if self.spec.anti_trace_mix > 0.0:
                conflict_source = torch.tanh(read_bundle["read_key"] - memory_candidate)
                anti_trace = (
                    (self.spec.anti_trace_decay * anti_trace)
                    + (self.spec.anti_trace_mix * read_bundle["relation_activity"] * conflict_source)
                )
                memory_trace = torch.tanh(memory_trace - (0.20 * self.spec.anti_trace_mix * anti_trace))
            if self.spec.residual_trace_mix > 0.0:
                residual_source = torch.tanh(update_feat - previous_memory)
                residual_trace = (
                    (self.spec.residual_trace_decay * residual_trace)
                    + (self.spec.residual_trace_mix * residual_source)
                )
                memory_candidate = torch.tanh(memory_candidate + (0.15 * self.spec.residual_trace_mix * residual_trace))
            if self.spec.repair_trace_mix > 0.0:
                repair_source = torch.tanh(read_bundle["completion_state"] - read_bundle["read_key"])
                repair_gate = (1.0 - read_consistency) * read_bundle["relation_gate"]
                repair_trace = (
                    (self.spec.repair_trace_decay * repair_trace)
                    + (self.spec.repair_trace_mix * repair_gate * repair_source)
                )
                memory_candidate = torch.tanh(memory_candidate + (0.15 * self.spec.repair_trace_mix * repair_trace))
            if self.spec.semantic_trace_mix > 0.0:
                semantic_source = 0.5 * (read_bundle["read_key"] + memory_candidate)
                semantic_trace = (
                    (self.spec.semantic_trace_decay * semantic_trace)
                    + (self.spec.semantic_trace_mix * semantic_source)
                )
            if self.spec.compress_trace_mix > 0.0:
                compress_source = torch.tanh(0.5 * (memory_candidate + semantic_trace))
                compress_trace = (
                    (self.spec.compress_trace_decay * compress_trace)
                    + (self.spec.compress_trace_mix * compress_source)
                )
                memory_trace = torch.tanh(memory_trace + (0.10 * self.spec.compress_trace_mix * compress_trace))
            if self.spec.cache_trace_mix > 0.0:
                cache_source = torch.tanh(0.5 * (read_bundle["read_key"] + read_bundle["completion_state"]))
                cache_gate = 0.5 * (read_bundle["read_focus"] + read_bundle["read_strength"])
                cache_trace = (
                    (self.spec.cache_trace_decay * cache_trace)
                    + (self.spec.cache_trace_mix * cache_gate * cache_source)
                )
                memory_trace = torch.tanh(memory_trace + (0.08 * self.spec.cache_trace_mix * cache_trace))
            if self.spec.utility_trace_mix > 0.0:
                utility_source = torch.tanh(read_bundle["read_key"] + memory_candidate)
                utility_gate = 0.5 * (read_bundle["read_strength"] + read_bundle["read_focus"])
                utility_trace = (
                    (self.spec.utility_trace_decay * utility_trace)
                    + (self.spec.utility_trace_mix * utility_gate * utility_source)
                )
                memory_trace = torch.tanh(memory_trace + (0.10 * self.spec.utility_trace_mix * utility_trace))
            if self.spec.persistent_trace_mix > 0.0:
                low_novelty = torch.sigmoid(-3.0 * (update_novelty.unsqueeze(-1) - 0.30))
                persistent_trace = (
                    (self.spec.persistent_trace_decay * persistent_trace)
                    + (self.spec.persistent_trace_mix * low_novelty * memory_candidate)
                )
            if self.spec.stability_trace_mix > 0.0:
                low_novelty = torch.sigmoid(-3.0 * (update_novelty.unsqueeze(-1) - 0.30))
                stability_trace = (
                    (self.spec.stability_trace_decay * stability_trace)
                    + (self.spec.stability_trace_mix * low_novelty * memory_candidate)
                )
                memory_trace = torch.tanh(memory_trace + (0.10 * self.spec.stability_trace_mix * stability_trace))
            if self.spec.checkpoint_trace_mix > 0.0:
                checkpoint_trace = (
                    (self.spec.checkpoint_trace_decay * checkpoint_trace)
                    + (self.spec.checkpoint_trace_mix * memory_trace)
                )
                memory_trace = torch.tanh(memory_trace + (0.08 * self.spec.checkpoint_trace_mix * checkpoint_trace))
            if self.spec.bridge_trace_mix > 0.0:
                bridge_source = torch.tanh(read_bundle["read_key"] + read_bundle["completion_state"])
                bridge_gate = 0.5 * (read_bundle["read_strength"] + read_bundle["relation_gate"])
                bridge_trace = (
                    (self.spec.bridge_trace_decay * bridge_trace)
                    + (self.spec.bridge_trace_mix * bridge_gate * bridge_source)
                )
                memory_trace = torch.tanh(memory_trace + (0.08 * self.spec.bridge_trace_mix * bridge_trace))
            if self.spec.surprise_cache_mix > 0.0:
                surprise_gate = torch.sigmoid(3.0 * (update_surprise.unsqueeze(-1) - 0.45))
                surprise_cache = (
                    (self.spec.surprise_cache_decay * surprise_cache)
                    + (self.spec.surprise_cache_mix * surprise_gate * memory_candidate)
                )
                memory_trace = torch.tanh(memory_trace + (0.08 * self.spec.surprise_cache_mix * surprise_cache))
            if self.spec.bridge_delta_mix > 0.0:
                bridge_delta = torch.tanh(read_bundle["read_key"] - previous_memory)
                bridge_delta_gate = read_bundle["relation_activity"] * (
                    0.5 * (read_bundle["read_strength"] + read_bundle["relation_gate"])
                )
                memory_trace = torch.tanh(memory_trace + (self.spec.bridge_delta_mix * bridge_delta_gate * bridge_delta))
            if self.spec.rewrite_trace_mix > 0.0:
                rewrite_source = torch.tanh(memory_candidate - previous_memory)
                rewrite_gate = read_bundle["relation_activity"] * torch.sigmoid(
                    2.5 * ((update_surprise.unsqueeze(-1) + read_bundle["read_strength"]) - 0.80)
                )
                rewrite_trace = (
                    (self.spec.rewrite_trace_decay * rewrite_trace)
                    + (self.spec.rewrite_trace_mix * rewrite_gate * rewrite_source)
                )
                memory_trace = torch.tanh(memory_trace + (0.08 * self.spec.rewrite_trace_mix * rewrite_trace))
            if self.spec.patch_trace_mix > 0.0:
                patch_source = torch.tanh(update_feat + read_bundle["read_key"] - memory_candidate)
                patch_gate = 0.5 * (read_bundle["read_focus"] + read_bundle["relation_gate"])
                patch_trace = (
                    (self.spec.patch_trace_decay * patch_trace)
                    + (self.spec.patch_trace_mix * patch_gate * patch_source)
                )
                memory_trace = torch.tanh(memory_trace + (0.07 * self.spec.patch_trace_mix * patch_trace))
            if self.spec.erase_trace_mix > 0.0:
                erase_source = torch.tanh(previous_memory - memory_candidate)
                erase_gate = (1.0 - read_consistency) * read_bundle["relation_gate"]
                erase_trace = (
                    (self.spec.erase_trace_decay * erase_trace)
                    + (self.spec.erase_trace_mix * erase_gate * erase_source)
                )
                memory_trace = torch.tanh(memory_trace - (0.06 * self.spec.erase_trace_mix * erase_trace))
            if self.spec.orthopatch_mix > 0.0:
                prev_unit = previous_memory / previous_memory.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
                patch_source = torch.tanh(update_feat + read_bundle["read_key"] - memory_candidate)
                patch_proj = (patch_source * prev_unit).sum(dim=-1, keepdim=True) * prev_unit
                patch_resid = patch_source - patch_proj
                orthopatch_gate = 0.5 * (read_bundle["read_focus"] + read_bundle["relation_gate"])
                memory_trace = torch.tanh(memory_trace + (0.06 * self.spec.orthopatch_mix * orthopatch_gate * patch_resid))
            if self.spec.conflict_rewrite_mix > 0.0:
                conflict_gate = (1.0 - read_consistency) * read_bundle["relation_activity"]
                conflict_source = torch.tanh(read_bundle["read_key"] - previous_memory)
                preserve = 1.0 - (0.04 * self.spec.conflict_rewrite_mix * conflict_gate)
                inject = 0.06 * self.spec.conflict_rewrite_mix * conflict_gate * conflict_source
                memory_trace = torch.tanh((preserve * memory_trace) + inject)
            if self.spec.preserve_edit_mix > 0.0:
                low_surprise = torch.sigmoid(-3.0 * (update_surprise.unsqueeze(-1) - 0.35))
                preserve_gate = read_consistency * low_surprise
                memory_trace = torch.tanh(memory_trace + (0.05 * self.spec.preserve_edit_mix * preserve_gate * previous_memory))
            if self.spec.delta_repair_mix > 0.0:
                delta_source = torch.tanh(read_bundle["read_key"] + compress_trace - cache_trace - previous_memory)
                delta_gate = read_bundle["read_strength"] * torch.sigmoid(2.5 * (update_surprise.unsqueeze(-1) - 0.30))
                memory_trace = torch.tanh(memory_trace + (0.05 * self.spec.delta_repair_mix * delta_gate * delta_source))
            if self.spec.reconstruct_mix > 0.0:
                reconstruct_source = torch.tanh(compress_trace + cache_trace - previous_memory)
                reconstruct_gate = read_bundle["relation_activity"] * (
                    0.5 * (read_bundle["read_strength"] + torch.sigmoid(2.5 * (update_surprise.unsqueeze(-1) - 0.30)))
                )
                memory_trace = torch.tanh(memory_trace + (0.05 * self.spec.reconstruct_mix * reconstruct_gate * reconstruct_source))
            if self.spec.selective_edit_mix > 0.0:
                edit_signal = torch.sigmoid(3.0 * ((update_surprise.unsqueeze(-1) + read_bundle["read_strength"]) - 0.85))
                preserve_amount = self.spec.selective_edit_mix * (1.0 - edit_signal)
                memory_trace = torch.tanh(
                    ((1.0 - preserve_amount) * memory_trace) + (preserve_amount * previous_memory)
                )

            active_threshold = cell_coherence.mean(dim=-1, keepdim=True) + (
                0.5 * cell_coherence.std(dim=-1, keepdim=True, unbiased=False)
            )
            active_cells = (cell_coherence > active_threshold).float()

            memory_injection = torch.sigmoid(self.transport_memory_gate(torch.cat([previous_transport, memory_trace], dim=-1)))
            transport_delta = self.transport_memory_proj(memory_trace)
            if self.spec.transport_delta_mix > 0.0:
                transport_delta = transport_delta + (
                    self.spec.transport_delta_mix * self.transport_memory_proj(memory_trace - previous_memory)
                )
            if (
                self.spec.transport_post_gate_scale != 0.0
                or self.spec.transport_post_gate_bias != 0.0
                or self.spec.transport_residual_mix != 0.0
            ):
                transport_signal = (
                    memory_injection.mean(dim=-1, keepdim=True)
                    + read_bundle["read_strength"]
                    + update_novelty.unsqueeze(-1)
                )
                transport_post_gate = torch.sigmoid(
                    (self.spec.transport_post_gate_scale * transport_signal)
                    + self.spec.transport_post_gate_bias
                )
                transport_candidate_state = torch.tanh(
                    previous_transport
                    + (memory_injection * transport_delta)
                    + (self.spec.transport_residual_mix * previous_memory)
                )
                previous_transport = torch.tanh(
                    ((1.0 - transport_post_gate) * previous_transport)
                    + (transport_post_gate * transport_candidate_state)
                )
            else:
                previous_transport = torch.tanh(previous_transport + memory_injection * transport_delta)
            previous_memory = memory_trace
            if self.spec.slow_chunk_mix > 0.0:
                slow_chunk_state = (self.spec.slow_chunk_decay * slow_chunk_state) + (
                    (1.0 - self.spec.slow_chunk_decay) * update_feat
                )
            if self.spec.fast_assoc_mix > 0.0:
                assoc_update = torch.einsum("bd,br->bdr", update_feat, read_bundle["role_summary"])
                assoc_memory = (self.spec.fast_assoc_decay * assoc_memory) + (
                    self.spec.fast_assoc_mix
                    * update_scale.unsqueeze(-1).unsqueeze(-1)
                    * memory_conf_gate.unsqueeze(-1)
                    * assoc_update
                )

            last_read_key = read_bundle["read_key"]
            last_role_summary = read_bundle["role_summary"]
            last_completion_state = read_bundle["completion_state"]
            last_read_usage = read_bundle["read_usage"]
            last_read_coherence = read_bundle["read_coherence"]
            last_relation_gate = read_bundle["relation_gate"]
            last_read_focus = read_bundle["read_focus"].squeeze(-1)
            last_role_focus = read_bundle["role_focus"].squeeze(-1)
            last_role_address = read_bundle["role_address"].squeeze(-1)
            last_write_gate = write_gate
            last_phase_match = phase_match
            last_active_step = active_cells.mean(dim=-1)
            last_router_step = 0.5 * (entity_attn.max(dim=-1).values + cell_attn.max(dim=-1).values)
            last_phase_summary = entity_phase_summary

            chunk_len = chunk_end - chunk_start
            write_total = write_total + (last_write_gate.mean() * chunk_len)
            coherence_total = coherence_total + (coherence.mean() * chunk_len)
            router_total = router_total + (last_router_step.mean() * chunk_len)
            active_total = active_total + (last_active_step.mean() * chunk_len)

            if diagnostics is not None:
                diagnostics["write_gate_trace"][-1] = last_write_gate
                diagnostics["phase_match_trace"][-1] = last_phase_match
                diagnostics["read_focus_trace"][-1] = last_read_focus
                diagnostics["role_focus_trace"][-1] = last_role_focus
                diagnostics["role_address_trace"][-1] = last_role_address
                diagnostics["relation_gate_trace"][-1] = last_relation_gate.squeeze(-1)
                diagnostics["active_cell_fraction_trace"][-1] = last_active_step
                diagnostics["retention_trace"][-1] = retention_gate.mean(dim=-1)
                diagnostics["stale_write_trace"][-1] = (
                    (cell_write * stale_score).sum(dim=-1) / cell_write.sum(dim=-1).clamp_min(1.0e-6)
                )
                diagnostics["recency_trace"][-1] = cell_recency.mean(dim=-1)

        query = torch.tanh(
            context_bias
            + (0.30 * previous_transport)
            + (0.20 * previous_memory)
            + (self.spec.slow_chunk_mix * slow_chunk_state)
            + (self.spec.final_query_chunk_mix * last_chunk_summary)
            + (self.spec.semantic_query_mix * semantic_trace)
            + (self.spec.persistent_query_mix * persistent_trace)
            + (self.spec.reweave_query_mix * reweave_trace)
            - (self.spec.anti_query_mix * anti_trace)
            + (self.spec.episodic_query_mix * episodic_trace)
            + (self.spec.consistency_query_mix * consistency_trace)
            + (self.spec.innovation_query_mix * innovation_trace)
            + (self.spec.residual_query_mix * residual_trace)
            + (self.spec.repair_query_mix * repair_trace)
            + (self.spec.utility_query_mix * utility_trace)
            + (self.spec.compress_query_mix * compress_trace)
            + (self.spec.cache_query_mix * cache_trace)
            + (self.spec.stability_query_mix * stability_trace)
            + (self.spec.checkpoint_query_mix * checkpoint_trace)
            + (self.spec.bridge_query_mix * bridge_trace)
            + (self.spec.surprise_query_mix * surprise_cache)
            + (self.spec.rewrite_query_mix * rewrite_trace)
            + (self.spec.patch_query_mix * patch_trace)
            - (self.spec.erase_query_mix * erase_trace)
        )
        read_bundle = self._read_from_cells(
            query=query,
            phase_summary=last_phase_summary,
            cell_keys=cell_keys,
            cell_roles=cell_roles,
            cell_usage=cell_usage,
            cell_coherence=cell_coherence,
            cell_phase=cell_phase,
            cell_recency=cell_recency,
            cell_utility=cell_utility,
            memory_read_scale=memory_read_scale,
        )
        if self.spec.orthogonal_semantic_mix > 0.0:
            semantic_unit = semantic_trace / semantic_trace.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
            key_proj = (read_bundle["read_key"] * semantic_unit).sum(dim=-1, keepdim=True)
            state_proj = (read_bundle["completion_state"] * semantic_unit).sum(dim=-1, keepdim=True)
            read_bundle["read_key"] = read_bundle["read_key"] - (
                self.spec.orthogonal_semantic_mix * key_proj * semantic_unit
            )
            read_bundle["completion_state"] = read_bundle["completion_state"] - (
                0.5 * self.spec.orthogonal_semantic_mix * state_proj * semantic_unit
            )
        if self.spec.fast_assoc_mix > 0.0:
            assoc_role = torch.tanh(torch.einsum("bd,bdr->br", query, assoc_memory))
            assoc_scale = self.spec.fast_assoc_mix * read_bundle["read_strength"]
            read_bundle["role_summary"] = read_bundle["role_summary"] + (assoc_scale * assoc_role)
            read_bundle["known_role_summary"] = read_bundle["known_role_summary"] + (0.5 * assoc_scale * assoc_role)
        read_bundle = self._maybe_refine_read(
            query=query,
            phase_summary=last_phase_summary,
            read_bundle=read_bundle,
            cell_keys=cell_keys,
            cell_roles=cell_roles,
            cell_usage=cell_usage,
            cell_coherence=cell_coherence,
            cell_phase=cell_phase,
            cell_recency=cell_recency,
            memory_read_scale=memory_read_scale,
        )

        entity_summary = entity_state.mean(dim=1)
        combined = torch.cat(
            [
                query,
                read_bundle["read_key"],
                read_bundle["role_summary"],
                read_bundle["completion_state"],
                entity_summary,
                read_bundle["masked_completion"],
                read_bundle["read_usage"],
                read_bundle["read_coherence"],
                read_bundle["relation_gate"],
            ],
            dim=-1,
        )
        fused = torch.tanh(self.read_mix(combined))
        logits = self.output_head(fused).squeeze(-1)
        output = {
            "logits": logits,
            "event_rate": write_total / float(max(seq_len, 1)),
            "active_fraction": active_total / float(max(seq_len, 1)),
            "coherence": coherence_total / float(max(seq_len, 1)),
            "router_sparsity": router_total / float(max(seq_len, 1)),
        }
        if sequence_features is not None:
            output["sequence_features"] = torch.stack(sequence_features, dim=1)
        if diagnostics is not None:
            output["diagnostics"] = {key: torch.stack(value, dim=1) for key, value in diagnostics.items()}
            output["diagnostics"]["cell_usage"] = cell_usage
            output["diagnostics"]["cell_coherence"] = cell_coherence
            output["diagnostics"]["cell_recency"] = cell_recency
        return output


def build_variant_model(
    variant_name: str,
    *,
    input_size: int,
    context_size: int,
    hidden_size: int = 48,
    num_entities: int = 12,
    num_relation_cells: int = 16,
    num_roles: int = 3,
) -> VariantRHMModel:
    if variant_name not in VARIANT_SPECS:
        raise KeyError(f"unknown variant: {variant_name}")
    spec = VARIANT_SPECS[variant_name]
    model_cls: type[VariantRHMModel] = ChunkedVariantRHMModel if spec.chunk_memory_updates else VariantRHMModel
    return model_cls(
        input_size=input_size,
        context_size=context_size,
        spec=spec,
        hidden_size=int(spec.hidden_size or hidden_size),
        num_entities=int(spec.num_entities or num_entities),
        num_relation_cells=int(spec.num_relation_cells or num_relation_cells),
        num_roles=num_roles,
    )
