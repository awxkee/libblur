/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
use crate::stackblur::rows::RowsKernel;
use std::arch::aarch64::*;

/// A sample the float kernel reads and writes four at a time.
pub(crate) trait NeonFloatSample: Copy + Default {
    /// # Safety
    /// `p` is valid for four samples.
    unsafe fn load4(p: *const Self) -> float32x4_t;
    /// # Safety
    /// `p` is valid for four samples.
    unsafe fn store4(p: *mut Self, v: float32x4_t);
}

impl NeonFloatSample for f32 {
    #[inline(always)]
    unsafe fn load4(p: *const f32) -> float32x4_t {
        unsafe { vld1q_f32(p) }
    }

    #[inline(always)]
    unsafe fn store4(p: *mut f32, v: float32x4_t) {
        unsafe { vst1q_f32(p, v) }
    }
}

#[cfg(feature = "nightly_f16")]
impl NeonFloatSample for f16 {
    #[inline(always)]
    unsafe fn load4(p: *const f16) -> float32x4_t {
        unsafe { crate::neon::load_f32_f16::<4>(p) }
    }

    #[inline(always)]
    unsafe fn store4(p: *mut f16, v: float32x4_t) {
        unsafe { crate::neon::store_f32_f16::<4>(p, v) }
    }
}

/// Row-by-row vertical pass for f32 and f16, four samples at a time. The sums
/// are f32 and the stack keeps the samples as they are.
///
/// A float sum depends on the order of its terms, so every sample goes through
/// the operations of the column walk in the same order, the fused
/// multiply-adds of the first rows included.
pub(crate) struct NeonRowsFloat<T, const CN: usize> {
    radius: u32,
    scale: f32,
    sums: Vec<f32>,
    sum_in: Vec<f32>,
    sum_out: Vec<f32>,
    stack: Vec<T>,
}

impl<T: NeonFloatSample, const CN: usize> RowsKernel<T> for NeonRowsFloat<T, CN> {
    /// Whole pixels and whole vectors, so the caller's loop starts on a pixel.
    const BLOCK: usize = if CN % 4 == 0 {
        CN
    } else if CN % 2 == 0 {
        CN * 2
    } else {
        CN * 4
    };

    fn state_per_element(radius: u32) -> usize {
        12 + (radius as usize + 1) * size_of::<T>()
    }

    fn new(radius: u32, n: usize) -> Self {
        NeonRowsFloat {
            radius,
            scale: 1. / ((radius as f32 + 1.) * (radius as f32 + 1.)),
            sums: vec![0.; n],
            sum_in: vec![0.; n],
            sum_out: vec![0.; n],
            stack: vec![T::default(); crate::util::state_len(n, radius as usize + 1)],
        }
    }

    unsafe fn first(&mut self, row: *const T, n: usize) {
        unsafe {
            let radius = self.radius;
            let stack = self.stack.as_mut_ptr();
            for i in 0..=radius as usize {
                std::ptr::copy_nonoverlapping(row, stack.add(i * n), n);
            }
            let (sums, sum_in, sum_out) = (
                self.sums.as_mut_ptr(),
                self.sum_in.as_mut_ptr(),
                self.sum_out.as_mut_ptr(),
            );
            let mut c = 0usize;
            while c < n {
                let px = T::load4(row.add(c));
                let mut sum = vdupq_n_f32(0.);
                let mut out = vdupq_n_f32(0.);
                for i in 0..=radius {
                    sum = vfmaq_n_f32(sum, px, (i + 1) as f32);
                    out = vaddq_f32(out, px);
                }
                vst1q_f32(sums.add(c), sum);
                vst1q_f32(sum_out.add(c), out);
                vst1q_f32(sum_in.add(c), vdupq_n_f32(0.));
                c += 4;
            }
        }
    }

    unsafe fn lead(&mut self, i: u32, row: *const T, n: usize) {
        unsafe {
            let (sums, sum_in) = (self.sums.as_mut_ptr(), self.sum_in.as_mut_ptr());
            let weight = (self.radius + 1 - i) as f32;
            let mut c = 0usize;
            while c < n {
                let px = T::load4(row.add(c));
                vst1q_f32(sums.add(c), vfmaq_n_f32(vld1q_f32(sums.add(c)), px, weight));
                vst1q_f32(sum_in.add(c), vaddq_f32(vld1q_f32(sum_in.add(c)), px));
                c += 4;
            }
        }
    }

    unsafe fn step(&mut self, dst: *mut T, next: *const T, src: *const T, slot: usize, n: usize) {
        unsafe {
            let scale = vdupq_n_f32(self.scale);
            let (sums, sum_in, sum_out) = (
                self.sums.as_mut_ptr(),
                self.sum_in.as_mut_ptr(),
                self.sum_out.as_mut_ptr(),
            );
            let slot = self.stack.as_mut_ptr().add(slot * n);
            let mut c = 0usize;
            while c < n {
                let mut sum = vld1q_f32(sums.add(c));
                T::store4(dst.add(c), vmulq_f32(sum, scale));

                let mut out = vld1q_f32(sum_out.add(c));
                sum = vsubq_f32(sum, out);
                out = vsubq_f32(out, T::load4(slot.add(c)));

                let mut inn = vaddq_f32(vld1q_f32(sum_in.add(c)), T::load4(src.add(c)));
                sum = vaddq_f32(sum, inn);

                let center = T::load4(next.add(c));
                // the samples themselves, not the vector: f16 stays f16 in the stack
                std::ptr::copy_nonoverlapping(next.add(c), slot.add(c), 4);
                out = vaddq_f32(out, center);
                inn = vsubq_f32(inn, center);

                vst1q_f32(sums.add(c), sum);
                vst1q_f32(sum_out.add(c), out);
                vst1q_f32(sum_in.add(c), inn);
                c += 4;
            }
        }
    }

    unsafe fn last(&mut self, dst: *mut T, n: usize) {
        unsafe {
            let scale = vdupq_n_f32(self.scale);
            let sums = self.sums.as_ptr();
            let mut c = 0usize;
            while c < n {
                T::store4(dst.add(c), vmulq_f32(vld1q_f32(sums.add(c)), scale));
                c += 4;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stackblur::rows::testing::check_float;

    #[test]
    fn f32_matches_the_column_loop() {
        let sample = |v: u32| (v % 2048) as f32 / 1024. - 0.5;
        check_float::<f32, NeonRowsFloat<f32, 1>>(true, sample, |v| v, |v| v);
        check_float::<f32, NeonRowsFloat<f32, 3>>(true, sample, |v| v, |v| v);
        check_float::<f32, NeonRowsFloat<f32, 4>>(true, sample, |v| v, |v| v);
    }

    #[cfg(feature = "nightly_f16")]
    #[test]
    fn f16_matches_the_column_loop() {
        let sample = |v: u32| ((v % 2048) as f32 / 1024. - 0.5) as f16;
        check_float::<f16, NeonRowsFloat<f16, 2>>(true, sample, |v| v as f32, |v| v as f16);
        check_float::<f16, NeonRowsFloat<f16, 3>>(true, sample, |v| v as f32, |v| v as f16);
    }
}
