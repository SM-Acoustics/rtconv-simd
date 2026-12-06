// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Integer-only candidate cost evaluation and selection for [`SelectionProfile`].

use super::{COST_SCALE, Cost, Hints, Objective, SelectionProfile};
use crate::auto::{AUTO_MAX_TAPS, SelectedEngine};

const BLOCKS: [usize; 9] = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192];

const fn block_index(b: usize) -> Option<usize> {
    let mut i = 0;
    while i < BLOCKS.len() {
        if BLOCKS[i] == b {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Largest hybrid block the selection considers for a filter of `taps` taps:
/// `floor_pow2(taps / (6 + taps / 2048))`, at least 32.
pub(crate) const fn hybrid_block_cap(taps: usize) -> usize {
    let limit = taps / (6 + taps / 2048);
    let mut cap = 32;
    while cap * 2 <= limit && cap < 8192 {
        cap *= 2;
    }
    cap
}

const fn min_usize(a: usize, b: usize) -> usize {
    if a < b { a } else { b }
}

const fn max_u64(a: u64, b: u64) -> u64 {
    if a > b { a } else { b }
}

const fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

#[inline(always)]
const fn ceil_div_pow2(a: usize, shift: u32) -> usize {
    let mask = (1usize << shift) - 1;
    (a >> shift) + if (a & mask) != 0 { 1 } else { 0 }
}

#[inline(never)]
const fn sat_add(a: u64, b: u64) -> u64 {
    a.saturating_add(b)
}

#[inline(never)]
const fn sat_fma(base: u64, a: u64, b: u64) -> u64 {
    base.saturating_add(a.saturating_mul(b))
}

#[inline(never)]
const fn pm(x: u64, per_mille: u64) -> u64 {
    let (hi, lo) = if x < per_mille {
        (per_mille, x)
    } else {
        (x, per_mille)
    };
    if lo > u64::MAX / 1000 {
        return u64::MAX;
    }
    let q = hi / 1000;
    let r = hi % 1000;
    sat_fma((r * lo + 500) / 1000, q, lo)
}

#[inline(never)]
const fn mul_div_pow2(l: usize, step: u64, shift: u32) -> u64 {
    let s = shift & 31;
    let p = ((l as u128) * (step as u128)) >> s;
    if p > u64::MAX as u128 {
        u64::MAX
    } else {
        p as u64
    }
}

#[derive(Clone, Copy)]
enum SelDomain {
    F32,
    Q31,
}

#[derive(Clone, Copy)]
enum Candidate {
    Direct,
    Hybrid(usize),
    NonUniform,
}

impl SelectionProfile {
    /// Direct engine: affine in `taps`.
    #[inline(always)]
    pub const fn direct(&self, taps: usize, l: usize) -> Cost {
        let e = &self.engine;
        let per_sample = sat_fma(e.direct_sample, taps as u64, self.kernels.direct_mac);
        let c = sat_fma(e.direct_call, l as u64, per_sample);
        Cost {
            mean: c,
            worst: pm(c, e.w_direct),
        }
    }

    /// Hybrid with `head_len = tail_block_size = b`.
    #[inline(never)]
    pub const fn hybrid(&self, taps: usize, b: usize, l: usize, spread: bool) -> Option<Cost> {
        if taps <= b || l == 0 {
            return None;
        }
        let Some(k) = block_index(b) else {
            return None;
        };
        let sh = k as u32 + 5;
        let k_ = &self.kernels;
        let e = &self.engine;
        let p = ceil_div_pow2(taps - b, sh);
        let scale = pm(e.p_scale[min_usize(p.ilog2() as usize, 13)], e.b_scale[k]);
        let fixed = sat_add(sat_add(k_.fft[k], k_.ifft[k]), k_.add[k]);
        let rep = pm(k_.cmac[k], scale);
        let open = sat_add(fixed, pm(k_.cmul[k], scale));
        let step = sat_fma(open, p as u64 - 1, rep);
        let head_per_sample = sat_fma(e.direct_sample, b as u64, k_.direct_mac);
        let head = sat_fma(
            sat_add(e.direct_call, e.hybrid_call),
            l as u64,
            head_per_sample,
        );
        let mean = sat_add(head, mul_div_pow2(l, step, sh));
        let worst_structure = if l >= b {
            sat_fma(head, ceil_div_pow2(l, sh) as u64, step)
        } else if spread {
            let n = ceil_div(b, l);
            let slice = sat_fma(0, ceil_div(p - 1, n - 1) as u64, rep);
            sat_add(head, max_u64(open, slice))
        } else {
            sat_add(head, step)
        };
        let worst = pm(worst_structure, e.w_hybrid);
        Some(Cost {
            mean,
            worst: max_u64(worst, mean),
        })
    }

    const fn segment(&self, b: usize, p: usize, l: usize) -> Option<u64> {
        let Some(k) = block_index(b) else {
            return None;
        };
        if p == 0 {
            return Some(0);
        }
        let k_ = &self.kernels;
        let step = sat_fma(
            sat_add(
                sat_add(k_.fft[k], k_.cmul[k]),
                sat_add(k_.ifft[k], k_.add[k]),
            ),
            p as u64 - 1,
            k_.cmac[k],
        );
        Some(mul_div_pow2(l, step, k as u32 + 5))
    }

    #[inline(always)]
    const fn nupc_template(&self, taps: usize, l: usize) -> Option<(u64, usize)> {
        let d64 = sat_fma(0, sat_fma(0, l as u64, 64), self.kernels.direct_mac);
        let min_off_256 =
            crate::plan::ClearancePolicy::Strategy2.min_offset_samples(256, min_usize(l, 256));
        if min_off_256 <= 64 {
            return None;
        }
        let p1 = ceil_div(min_off_256 - 64, 32);
        let offset = 64 + 32 * p1;
        let Some(s32) = self.segment(32, p1, l) else {
            return None;
        };
        let mut best: Option<(u64, usize)> = None;
        if taps > offset {
            let p2 = ceil_div(taps - offset, 256);
            if let Some(s256) = self.segment(256, p2, l) {
                best = Some((sat_add(sat_add(d64, s32), s256), 2));
            }
        }
        let mid = offset + 256 * 16;
        let last = self.engine.nupc_last_block;
        if taps > mid && last > 0 {
            let p3 = ceil_div(taps - mid, last);
            if let (Some(s256), Some(s_last)) =
                (self.segment(256, 16, l), self.segment(last, p3, l))
            {
                let c = sat_add(sat_add(d64, s32), sat_add(s256, s_last));
                let better = match best {
                    Some((b, _)) => c < b,
                    None => true,
                };
                if better {
                    best = Some((c, 3));
                }
            }
        }
        best
    }

    /// Cost-optimized non-uniform engine, from the closed-form templates.
    #[inline(never)]
    pub const fn nupc(&self, taps: usize, l: usize) -> Option<Cost> {
        let Some((per_callback, stages)) = self.nupc_template(taps, l) else {
            return None;
        };
        let e = &self.engine;
        let mean = sat_fma(
            sat_add(e.nupc_call, pm(per_callback, e.nupc_scale)),
            l as u64,
            e.nupc_sample,
        );
        Some(Cost {
            mean,
            worst: pm(mean, e.w_nupc[stages - 2]),
        })
    }

    /// Shortest filter for which the non-uniform engine is a candidate under `objective`.
    pub const fn nupc_gate(&self, objective: Objective) -> usize {
        match objective {
            Objective::WorstCallback => self.engine.nupc_min_taps[0],
            Objective::MeanLoad => self.engine.nupc_min_taps[1],
        }
    }

    const fn score(c: Cost, objective: Objective) -> u64 {
        match objective {
            Objective::WorstCallback => c.worst,
            Objective::MeanLoad => c.mean,
        }
    }

    /// Picks the engine for the `f32` domain (hybrid with tail spreading).
    pub const fn select_f32(&self, taps: usize, hints: &Hints) -> SelectedEngine {
        self.select(taps, hints, SelDomain::F32)
    }

    /// Picks the engine for the Q1.31 domain (burst hybrid, tail blocks up to 1,024 samples).
    pub const fn select_q31(&self, taps: usize, hints: &Hints) -> SelectedEngine {
        self.select(taps, hints, SelDomain::Q31)
    }

    /// Picks the engine for the `f32` domain within `deadline_units`.
    pub const fn select_f32_within(
        &self,
        taps: usize,
        hints: &Hints,
        deadline_units: u64,
    ) -> Option<SelectedEngine> {
        self.select_within(taps, hints, SelDomain::F32, deadline_units)
    }

    /// Picks the engine for the Q1.31 domain within `deadline_units`.
    pub const fn select_q31_within(
        &self,
        taps: usize,
        hints: &Hints,
        deadline_units: u64,
    ) -> Option<SelectedEngine> {
        self.select_within(taps, hints, SelDomain::Q31, deadline_units)
    }

    #[inline(always)]
    const fn select(&self, taps: usize, hints: &Hints, domain: SelDomain) -> SelectedEngine {
        let clamped = if taps > AUTO_MAX_TAPS {
            AUTO_MAX_TAPS
        } else {
            taps
        };
        match self.select_within(clamped, hints, domain, u64::MAX) {
            Some(e) => e,
            None => match domain {
                SelDomain::F32 => SelectedEngine::Direct,
                SelDomain::Q31 => SelectedEngine::Q31Direct,
            },
        }
    }

    #[inline(always)]
    const fn fits_deadline(worst: u64, deadline_units: u64, deadline: u64) -> bool {
        deadline_units == u64::MAX || (worst < u64::MAX && worst <= deadline)
    }

    #[inline(never)]
    const fn select_within(
        &self,
        taps: usize,
        hints: &Hints,
        domain: SelDomain,
        deadline_units: u64,
    ) -> Option<SelectedEngine> {
        if taps > AUTO_MAX_TAPS {
            return None;
        }
        let l = hints.callback();
        let objective = hints.objective;
        let deadline = sat_fma(0, deadline_units, COST_SCALE);
        let (spread, max_block) = match domain {
            SelDomain::F32 => (true, 8192),
            SelDomain::Q31 => (false, 1024),
        };
        let mut best: Option<(Candidate, Cost)> = None;
        Self::consider(
            &mut best,
            Candidate::Direct,
            self.direct(taps, l),
            objective,
            deadline_units,
            deadline,
        );
        let limit = min_usize(max_block, hybrid_block_cap(taps));
        let mut b = 32usize;
        while b <= limit {
            if let Some(c) = self.hybrid(taps, b, l, spread) {
                Self::consider(
                    &mut best,
                    Candidate::Hybrid(b),
                    c,
                    objective,
                    deadline_units,
                    deadline,
                );
            }
            b <<= 1;
        }
        if taps >= self.nupc_gate(objective)
            && let Some(c) = self.nupc(taps, l)
        {
            Self::consider(
                &mut best,
                Candidate::NonUniform,
                c,
                objective,
                deadline_units,
                deadline,
            );
        }
        let Some((candidate, _)) = best else {
            return None;
        };
        Some(match (domain, candidate) {
            (SelDomain::F32, Candidate::Direct) => SelectedEngine::Direct,
            (SelDomain::F32, Candidate::Hybrid(b)) => SelectedEngine::Hybrid { block_size: b },
            (SelDomain::F32, Candidate::NonUniform) => SelectedEngine::NonUniform,
            (SelDomain::Q31, Candidate::Direct) => SelectedEngine::Q31Direct,
            (SelDomain::Q31, Candidate::Hybrid(b)) => SelectedEngine::Q31Hybrid { block_size: b },
            (SelDomain::Q31, Candidate::NonUniform) => SelectedEngine::Q31NonUniform,
        })
    }

    #[inline(never)]
    const fn consider(
        best: &mut Option<(Candidate, Cost)>,
        cand: Candidate,
        c: Cost,
        objective: Objective,
        deadline_units: u64,
        deadline: u64,
    ) {
        if !Self::fits_deadline(c.worst, deadline_units, deadline) {
            return;
        }
        let replace = match *best {
            None => true,
            Some((_, ref inc)) => Self::better(&c, inc, objective),
        };
        if replace {
            *best = Some((cand, c));
        }
    }

    #[inline(always)]
    const fn better(c: &Cost, incumbent: &Cost, objective: Objective) -> bool {
        let (sc, si) = (
            Self::score(*c, objective),
            Self::score(*incumbent, objective),
        );
        let margin = si / 20;
        sc < si - margin || (sc <= sat_add(si, margin) && c.mean < incumbent.mean)
    }
}
