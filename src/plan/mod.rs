// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Partition planning for the non-uniform engines (`#![no_std]`, zero-alloc, integer-only).
//!
//! This layer decides *how* a filter is split and *when* each piece of work runs; it never
//! touches samples. It is shared by every non-uniform engine (`f32`, Q1.15, Q1.31), which only
//! execute the plan:
//!
//! - [`spec`]: validated, immutable stage description ([`NonUniformPlan`], budgets).
//! - [`optimizer`]: cost-model driven plan search ([`CostModel`], block-mode policy, presets).
//! - [`scheduler`]: deterministic sample-time schedule of the FFT / CMAC / IFFT work items.
//! - [`memory`]: workspace sizing of a plan.
//!
//! Nothing here knows what runs the plan (a plugin, an MCU, a test): the cost models are plain
//! data selected by the caller or by [`crate::auto`].

pub mod memory;
pub mod optimizer;
pub mod scheduler;
pub mod spec;

pub use memory::{
    NonUniformCapabilities, NonUniformMemoryRequirements, compute_f32_memory_requirements,
};
pub use optimizer::{
    BlockModePartition, BlockModePolicy, BlockModeSegment, ClearancePolicy, CostModel,
    MAX_OPTIMIZER_FDL_STAGES, OPTIMIZER_BLOCK_SIZES, OptimizationReport, OptimizerScratchCell,
    block_mode_scratch_len, optimize_block_mode, optimizer_scratch_len, preset_esp32_c6_q15,
    preset_esp32_p4_f32,
};
pub use scheduler::{NonUniformScheduler, StageScheduleState, StageWorkItem, stage_work_item_ops};
pub use spec::{
    BudgetVerdict, MAX_NONUNIFORM_STAGES, NonUniformBudget, NonUniformConfig, NonUniformPlan,
    NonUniformStageConfig, NonUniformStageKind, NonUniformStagePlan,
};
