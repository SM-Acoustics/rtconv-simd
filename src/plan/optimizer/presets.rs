// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Pre-computed MCU NUPC presets (zero optimizer scratch RAM at runtime).

use crate::error::ConvError;
use crate::plan::spec::{
    MAX_NONUNIFORM_STAGES, NonUniformConfig, NonUniformPlan, NonUniformStageConfig,
};

fn build_clipped_plan(
    ir_len: usize,
    host_block_max: usize,
    template: &[(usize, usize, usize)],
) -> Result<NonUniformPlan, ConvError> {
    if ir_len == 0 || host_block_max == 0 {
        return Err(ConvError::InvalidNonUniformConfig);
    }
    let mut stages = [NonUniformStageConfig {
        ir_offset: 0,
        ir_len: 0,
        block_size: 1,
    }; MAX_NONUNIFORM_STAGES];
    let mut count = 0usize;
    for &(off, end_uncapped, b) in template {
        if ir_len <= off {
            break;
        }
        let end = end_uncapped.min(ir_len);
        stages[count] = NonUniformStageConfig {
            ir_offset: off,
            ir_len: end - off,
            block_size: b,
        };
        count += 1;
    }
    NonUniformPlan::validate(NonUniformConfig {
        max_ir_len: ir_len,
        host_block_max,
        stages: &stages[..count],
    })
}

/// Pre-computed Strategy-2 NUPC plan for ESP32-P4 (`f32` scalar, `INFERRED / ESTIMATE`,
/// `DEVICE_VERIFIED = NO`), requiring **0 B** of optimizer scratch RAM.
///
/// Covers any `ir_len >= 1` using optimized stage transitions derived from
/// [`super::CostModel::esp32_p4_f32_estimate`] (`Direct 64 | B=32 | B=256 | B=4096`), clipped cleanly
/// to `ir_len`.
pub fn preset_esp32_p4_f32(
    ir_len: usize,
    host_block_max: usize,
) -> Result<NonUniformPlan, ConvError> {
    if ir_len <= 160 {
        return build_clipped_plan(ir_len, host_block_max, &[(0, usize::MAX, 1)]);
    }
    if ir_len <= 2_048 {
        return build_clipped_plan(ir_len, host_block_max, &[(0, 64, 1), (64, usize::MAX, 32)]);
    }
    if ir_len <= 16_384 {
        return build_clipped_plan(
            ir_len,
            host_block_max,
            &[(0, 64, 1), (64, 384, 32), (384, usize::MAX, 256)],
        );
    }
    build_clipped_plan(
        ir_len,
        host_block_max,
        &[
            (0, 64, 1),
            (64, 384, 32),
            (384, 4_480, 256),
            (4_480, usize::MAX, 4096),
        ],
    )
}

/// Pre-computed Strategy-2 NUPC plan for ESP32-C6 (`Q1.15/BFP`, `B_max <= 1024 / N2048`,
/// `INFERRED / ESTIMATE`, `DEVICE_VERIFIED = NO`), requiring **0 B** of optimizer scratch RAM.
///
/// Derived from [`super::CostModel::esp32_c6_q31_estimate`], strictly obeying `block_size <= 1024`
/// for `Q31NonUniformConvolver` / `Q15NonUniformConvolver`.
pub fn preset_esp32_c6_q31(
    ir_len: usize,
    host_block_max: usize,
) -> Result<NonUniformPlan, ConvError> {
    if ir_len <= 128 {
        return build_clipped_plan(ir_len, host_block_max, &[(0, usize::MAX, 1)]);
    }
    if ir_len <= 1_024 {
        return build_clipped_plan(ir_len, host_block_max, &[(0, 64, 1), (64, usize::MAX, 32)]);
    }
    if ir_len <= 4_096 {
        return build_clipped_plan(
            ir_len,
            host_block_max,
            &[(0, 64, 1), (64, 384, 32), (384, usize::MAX, 256)],
        );
    }
    build_clipped_plan(
        ir_len,
        host_block_max,
        &[
            (0, 64, 1),
            (64, 192, 32),
            (192, 1_216, 128),
            (1_216, usize::MAX, 1024),
        ],
    )
}
