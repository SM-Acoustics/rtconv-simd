// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Zero-allocation in-place processing (`f32`, `i16`, `i32`) for [`Convolver`].

use super::convolver::Convolver;
#[cfg(not(rtconv_no_fpu))]
use super::convolver::Engine;
#[cfg(not(rtconv_no_fpu))]
use super::{IO_CHUNK, IO_CHUNK_F32, f32_to_q15_sat};
#[cfg(rtconv_q31)]
use super::{IO_CHUNK_Q31, q31_to_q15_rne_sat};
use crate::error::ConvError;
#[cfg(any(not(rtconv_no_fpu), rtconv_q31))]
use crate::formats::numconv::{f32_to_q31_rne, q31_to_f32_rne};

impl<'a> Convolver<'a> {
    /// Processes `buf` in place (`f32`, full scale `±1.0`), any block length, zero allocation.
    pub fn process_f32_in_place(&mut self, buf: &mut [f32]) -> Result<(), ConvError> {
        #[cfg(rtconv_no_fpu)]
        {
            self.process_f32_in_place_on_q31(buf)
        }
        #[cfg(not(rtconv_no_fpu))]
        {
            match &mut self.engine {
                Engine::Direct(c) => c.process_block_in_place(buf),
                Engine::Hybrid(c) => c.process_block_in_place(buf),
                Engine::NonUniform(c) => c.process_block_in_place(buf),
                #[cfg(rtconv_q31)]
                _ => self.process_f32_in_place_on_q31(buf),
            }
        }
    }

    #[cfg(rtconv_q31)]
    #[inline(never)]
    fn process_f32_in_place_on_q31(&mut self, buf: &mut [f32]) -> Result<(), ConvError> {
        let mut qi = [0i32; IO_CHUNK_Q31];
        let mut qo = [0i32; IO_CHUNK_Q31];
        for chunk in buf.chunks_mut(IO_CHUNK_Q31) {
            let n = chunk.len();
            for (d, &x) in qi[..n].iter_mut().zip(chunk.iter()) {
                let (q, sat) = f32_to_q31_rne(x, 0).unwrap_or((0, false));
                self.count_conversion(sat);
                *d = q;
            }
            self.process_q31_engine(&qi[..n], &mut qo[..n])?;
            for (d, &q) in chunk.iter_mut().zip(&qo[..n]) {
                *d = q31_to_f32_rne(q);
            }
        }
        Ok(())
    }

    /// Processes Q1.15 / 16-bit PCM samples in place, any block length, zero allocation.
    pub fn process_i16_in_place(&mut self, buf: &mut [i16]) -> Result<(), ConvError> {
        #[cfg(rtconv_no_fpu)]
        {
            self.process_i16_in_place_on_q31(buf)
        }
        #[cfg(not(rtconv_no_fpu))]
        {
            #[cfg(rtconv_q31)]
            if self.is_q31() {
                return self.process_i16_in_place_on_q31(buf);
            }
            self.process_i16_in_place_on_f32(buf)
        }
    }

    #[cfg(rtconv_q31)]
    #[inline(never)]
    fn process_i16_in_place_on_q31(&mut self, buf: &mut [i16]) -> Result<(), ConvError> {
        let mut qi = [0i32; IO_CHUNK_Q31];
        let mut qo = [0i32; IO_CHUNK_Q31];
        for chunk in buf.chunks_mut(IO_CHUNK_Q31) {
            let n = chunk.len();
            for (d, &x) in qi[..n].iter_mut().zip(chunk.iter()) {
                *d = (x as i32) << 16;
            }
            self.process_q31_engine(&qi[..n], &mut qo[..n])?;
            for (d, &q) in chunk.iter_mut().zip(&qo[..n]) {
                let (v, sat) = q31_to_q15_rne_sat(q);
                self.count_conversion(sat);
                *d = v;
            }
        }
        Ok(())
    }

    #[cfg(not(rtconv_no_fpu))]
    fn process_i16_in_place_on_f32(&mut self, buf: &mut [i16]) -> Result<(), ConvError> {
        let mut fi = [0.0f32; IO_CHUNK];
        for chunk in buf.chunks_mut(IO_CHUNK) {
            let n = chunk.len();
            for (d, &s) in fi[..n].iter_mut().zip(chunk.iter()) {
                *d = (s as f32) / 32768.0;
            }
            match &mut self.engine {
                Engine::Direct(c) => c.process_block_in_place(&mut fi[..n])?,
                Engine::Hybrid(c) => c.process_block_in_place(&mut fi[..n])?,
                Engine::NonUniform(c) => c.process_block_in_place(&mut fi[..n])?,
                #[cfg(rtconv_q31)]
                _ => return Err(ConvError::InvalidStateTransition),
            }
            for (d, &y) in chunk.iter_mut().zip(&fi[..n]) {
                let (q, sat) = f32_to_q15_sat(y);
                self.count_conversion(sat);
                *d = q;
            }
        }
        Ok(())
    }

    /// Processes Q1.31 / 24- or 32-bit PCM samples in place, any block length, zero allocation.
    pub fn process_i32_in_place(&mut self, buf: &mut [i32]) -> Result<(), ConvError> {
        #[cfg(rtconv_no_fpu)]
        {
            self.process_i32_in_place_on_q31(buf)
        }
        #[cfg(not(rtconv_no_fpu))]
        {
            #[cfg(rtconv_q31)]
            if self.is_q31() {
                return self.process_i32_in_place_on_q31(buf);
            }
            self.process_i32_in_place_on_f32(buf)
        }
    }

    #[cfg(rtconv_q31)]
    #[inline(never)]
    fn process_i32_in_place_on_q31(&mut self, buf: &mut [i32]) -> Result<(), ConvError> {
        let mut qi = [0i32; IO_CHUNK_Q31];
        for chunk in buf.chunks_mut(IO_CHUNK_Q31) {
            let n = chunk.len();
            qi[..n].copy_from_slice(chunk);
            self.process_q31_engine(&qi[..n], chunk)?;
        }
        Ok(())
    }

    #[cfg(not(rtconv_no_fpu))]
    #[inline(never)]
    fn process_i32_in_place_on_f32(&mut self, buf: &mut [i32]) -> Result<(), ConvError> {
        let mut fi = [0.0f32; IO_CHUNK_F32];
        for chunk in buf.chunks_mut(IO_CHUNK_F32) {
            let n = chunk.len();
            for (d, &x) in fi[..n].iter_mut().zip(chunk.iter()) {
                *d = q31_to_f32_rne(x);
            }
            self.process_f32_in_place(&mut fi[..n])?;
            for (d, &y) in chunk.iter_mut().zip(&fi[..n]) {
                let (q, sat) = f32_to_q31_rne(y, 0).unwrap_or((0, false));
                self.count_conversion(sat);
                *d = q;
            }
        }
        Ok(())
    }
}
