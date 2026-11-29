//! Zero-latency hybrid: a direct-form head plus a uniform FFT tail (`f32`).

pub mod f32;

pub use f32::{HybridConfig, HybridConvolver, HybridMemoryRequirements};
