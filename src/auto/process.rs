// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Out-of-place audio processing (`f32`, `i16`, `i32`) for [`Convolver`].

use super::convolver::{Convolver, Engine};
#[cfg(not(rtconv_no_fpu))]
use super::{IO_CHUNK, IO_CHUNK_F32, f32_to_q15_sat};
#[cfg(rtconv_q31)]
use super::{IO_CHUNK_Q31, q31_to_q15_rne_sat};
use crate::error::ConvError;
#[cfg(any(not(rtconv_no_fpu), rtconv_q31))]
use crate::formats::numconv::{f32_to_q31_rne, q31_to_f32_rne};

impl<'a> Convolver<'a> {
    pub(super) fn check_len(input: usize, output: usize) -> Result<(), ConvError> {
        if input != output {
            return Err(ConvError::MismatchedBufferLength {
                expected: input,
                actual: output,
            });
        }
        Ok(())
    }

    #[inline]
    pub(super) fn count_conversion(&mut self, sat: bool) {
        if sat {
            self.conversion_saturations = self.conversion_saturations.saturating_add(1);
        }
    }

    /// `true` when the prepared engine is a Q1.31 engine.
    #[cfg(all(not(rtconv_no_fpu), rtconv_q31))]
    #[inline]
    pub(super) fn is_q31(&self) -> bool {
        #[cfg(feature = "q31-approx-direct")]
        if matches!(self.engine, Engine::Q31ApproxDirect(_)) {
            return true;
        }
        matches!(
            self.engine,
            Engine::Q31Direct(_) | Engine::Q31Hybrid(_) | Engine::Q31NonUniform(_)
        )
    }

    /// Processes `f32` samples (full scale `±1.0`), any block length.
    pub fn process_f32(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), ConvError> {
        Self::check_len(input.len(), output.len())?;
        #[cfg(rtconv_no_fpu)]
        {
            self.process_f32_on_q31(input, output)
        }
        #[cfg(not(rtconv_no_fpu))]
        {
            match &mut self.engine {
                Engine::Direct(c) => c.process_block(input, output),
                Engine::Hybrid(c) => c.process_block(input, output),
                Engine::NonUniform(c) => c.process_block(input, output),
                #[cfg(rtconv_q31)]
                _ => self.process_f32_on_q31(input, output),
            }
        }
    }

    /// `f32` I/O on the Q1.31 engines (out of line to keep native stack frames tiny).
    #[cfg(rtconv_q31)]
    #[inline(never)]
    fn process_f32_on_q31(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), ConvError> {
        let mut qi = [0i32; IO_CHUNK_Q31];
        let mut qo = [0i32; IO_CHUNK_Q31];
        for (xi, yo) in input
            .chunks(IO_CHUNK_Q31)
            .zip(output.chunks_mut(IO_CHUNK_Q31))
        {
            let n = xi.len();
            for (d, &x) in qi[..n].iter_mut().zip(xi) {
                let (q, sat) = f32_to_q31_rne(x, 0).unwrap_or((0, false));
                self.count_conversion(sat);
                *d = q;
            }
            self.process_q31_engine(&qi[..n], &mut qo[..n])?;
            for (d, &q) in yo.iter_mut().zip(&qo[..n]) {
                *d = q31_to_f32_rne(q);
            }
        }
        Ok(())
    }

    /// Processes Q1.15 / 16-bit PCM samples, any block length.
    pub fn process_i16(&mut self, input: &[i16], output: &mut [i16]) -> Result<(), ConvError> {
        Self::check_len(input.len(), output.len())?;
        #[cfg(rtconv_no_fpu)]
        {
            self.process_i16_on_q31(input, output)
        }
        #[cfg(not(rtconv_no_fpu))]
        {
            #[cfg(rtconv_q31)]
            if self.is_q31() {
                return self.process_i16_on_q31(input, output);
            }
            self.process_i16_on_f32(input, output)
        }
    }

    #[cfg(rtconv_q31)]
    #[inline(never)]
    fn process_i16_on_q31(&mut self, input: &[i16], output: &mut [i16]) -> Result<(), ConvError> {
        let mut qi = [0i32; IO_CHUNK_Q31];
        let mut qo = [0i32; IO_CHUNK_Q31];
        for (xi, yo) in input
            .chunks(IO_CHUNK_Q31)
            .zip(output.chunks_mut(IO_CHUNK_Q31))
        {
            let n = xi.len();
            for (d, &x) in qi[..n].iter_mut().zip(xi) {
                *d = (x as i32) << 16;
            }
            self.process_q31_engine(&qi[..n], &mut qo[..n])?;
            for (d, &q) in yo.iter_mut().zip(&qo[..n]) {
                let (v, sat) = q31_to_q15_rne_sat(q);
                self.count_conversion(sat);
                *d = v;
            }
        }
        Ok(())
    }

    /// Processes Q1.31 / 24- or 32-bit PCM samples, any block length.
    pub fn process_i32(&mut self, input: &[i32], output: &mut [i32]) -> Result<(), ConvError> {
        Self::check_len(input.len(), output.len())?;
        #[cfg(rtconv_no_fpu)]
        {
            self.process_q31_engine(input, output)
        }
        #[cfg(not(rtconv_no_fpu))]
        {
            #[cfg(rtconv_q31)]
            if self.is_q31() {
                return self.process_q31_engine(input, output);
            }
            self.process_i32_on_f32(input, output)
        }
    }

    #[cfg(not(rtconv_no_fpu))]
    #[inline(never)]
    fn process_i32_on_f32(&mut self, input: &[i32], output: &mut [i32]) -> Result<(), ConvError> {
        let mut fi = [0.0f32; IO_CHUNK_F32];
        let mut fo = [0.0f32; IO_CHUNK_F32];
        for (xi, yo) in input
            .chunks(IO_CHUNK_F32)
            .zip(output.chunks_mut(IO_CHUNK_F32))
        {
            let n = xi.len();
            for (d, &x) in fi[..n].iter_mut().zip(xi) {
                *d = q31_to_f32_rne(x);
            }
            self.process_f32(&fi[..n], &mut fo[..n])?;
            for (d, &y) in yo.iter_mut().zip(&fo[..n]) {
                let (q, sat) = f32_to_q31_rne(y, 0).unwrap_or((0, false));
                self.count_conversion(sat);
                *d = q;
            }
        }
        Ok(())
    }

    #[cfg(not(rtconv_no_fpu))]
    fn process_i16_on_f32(&mut self, input: &[i16], output: &mut [i16]) -> Result<(), ConvError> {
        let mut fi = [0.0f32; IO_CHUNK];
        let mut fo = [0.0f32; IO_CHUNK];
        for (xi, yo) in input.chunks(IO_CHUNK).zip(output.chunks_mut(IO_CHUNK)) {
            let n = xi.len();
            for (d, &s) in fi[..n].iter_mut().zip(xi) {
                *d = (s as f32) / 32768.0;
            }
            match &mut self.engine {
                Engine::Direct(c) => c.process_block(&fi[..n], &mut fo[..n])?,
                Engine::Hybrid(c) => c.process_block(&fi[..n], &mut fo[..n])?,
                Engine::NonUniform(c) => c.process_block(&fi[..n], &mut fo[..n])?,
                #[cfg(rtconv_q31)]
                _ => return Err(ConvError::InvalidStateTransition),
            }
            for (d, &y) in yo.iter_mut().zip(&fo[..n]) {
                let (q, sat) = f32_to_q15_sat(y);
                self.count_conversion(sat);
                *d = q;
            }
        }
        Ok(())
    }

    #[cfg(rtconv_q31)]
    pub(super) fn process_q31_engine(
        &mut self,
        input: &[i32],
        output: &mut [i32],
    ) -> Result<(), ConvError> {
        match &mut self.engine {
            Engine::Q31Direct(c) => c.process_block(input, output)?,
            #[cfg(feature = "q31-approx-direct")]
            Engine::Q31ApproxDirect(c) => c.process_block(input, output)?,
            Engine::Q31Hybrid(c) => c.process_block(input, output)?,
            Engine::Q31NonUniform(c) => c.process_block(input, output)?,
            #[cfg(not(rtconv_no_fpu))]
            _ => return Err(ConvError::InvalidStateTransition),
        }
        let s = self.info.gain_shift;
        if s > 0 {
            for y in output.iter_mut() {
                let v = (*y as i64) << s;
                let c = v.clamp(-(i32::MAX as i64), i32::MAX as i64);
                self.count_conversion(c != v);
                *y = c as i32;
            }
        }
        Ok(())
    }
}
