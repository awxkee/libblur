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
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// A sample the float kernel reads and writes four at a time.
pub(crate) trait SseFloatSample: Copy + Default {
    /// Whether reading and writing the sample needs F16C.
    const F16C: bool;
    /// # Safety
    /// `p` is valid for four samples.
    unsafe fn load4(p: *const Self) -> __m128;
    /// # Safety
    /// `p` is valid for four samples.
    unsafe fn store4(p: *mut Self, v: __m128);
}

impl SseFloatSample for f32 {
    const F16C: bool = false;

    #[inline(always)]
    unsafe fn load4(p: *const f32) -> __m128 {
        unsafe { _mm_loadu_ps(p) }
    }

    #[inline(always)]
    unsafe fn store4(p: *mut f32, v: __m128) {
        unsafe { _mm_storeu_ps(p, v) }
    }
}

#[cfg(feature = "nightly_f16")]
impl SseFloatSample for f16 {
    const F16C: bool = true;

    #[inline(always)]
    unsafe fn load4(p: *const f16) -> __m128 {
        crate::sse::load_f32_f16::<4>(p)
    }

    #[inline(always)]
    unsafe fn store4(p: *mut f16, v: __m128) {
        unsafe { crate::sse::store_f32_f16::<4>(p, v) }
    }
}

/// Row-by-row vertical pass for f32 and f16, four samples at a time. The sums
/// are f32 and the stack keeps the samples as they are.
///
/// A float sum depends on the order of its terms, so every sample goes through
/// the operations of the column loops in the same order; nothing is fused.
pub(crate) struct SseRowsFloat<T, const CN: usize> {
    radius: u32,
    scale: f32,
    sums: Vec<f32>,
    sum_in: Vec<f32>,
    sum_out: Vec<f32>,
    stack: Vec<T>,
}

#[inline(always)]
unsafe fn first_impl<T: SseFloatSample, const CN: usize>(
    k: &mut SseRowsFloat<T, CN>,
    row: *const T,
    n: usize,
) {
    unsafe {
        let radius = k.radius;
        let stack = k.stack.as_mut_ptr();
        for i in 0..=radius as usize {
            std::ptr::copy_nonoverlapping(row, stack.add(i * n), n);
        }
        let (sums, sum_in, sum_out) = (
            k.sums.as_mut_ptr(),
            k.sum_in.as_mut_ptr(),
            k.sum_out.as_mut_ptr(),
        );
        let mut c = 0usize;
        while c < n {
            let px = T::load4(row.add(c));
            let mut sum = _mm_setzero_ps();
            let mut out = _mm_setzero_ps();
            for i in 0..=radius {
                sum = _mm_add_ps(sum, _mm_mul_ps(px, _mm_set1_ps((i + 1) as f32)));
                out = _mm_add_ps(out, px);
            }
            _mm_storeu_ps(sums.add(c), sum);
            _mm_storeu_ps(sum_out.add(c), out);
            _mm_storeu_ps(sum_in.add(c), _mm_setzero_ps());
            c += 4;
        }
    }
}

#[inline(always)]
unsafe fn lead_impl<T: SseFloatSample, const CN: usize>(
    k: &mut SseRowsFloat<T, CN>,
    i: u32,
    row: *const T,
    n: usize,
) {
    unsafe {
        let (sums, sum_in) = (k.sums.as_mut_ptr(), k.sum_in.as_mut_ptr());
        let weight = _mm_set1_ps((k.radius + 1 - i) as f32);
        let mut c = 0usize;
        while c < n {
            let px = T::load4(row.add(c));
            _mm_storeu_ps(
                sums.add(c),
                _mm_add_ps(_mm_loadu_ps(sums.add(c)), _mm_mul_ps(px, weight)),
            );
            _mm_storeu_ps(sum_in.add(c), _mm_add_ps(_mm_loadu_ps(sum_in.add(c)), px));
            c += 4;
        }
    }
}

#[inline(always)]
unsafe fn step_impl<T: SseFloatSample, const CN: usize>(
    k: &mut SseRowsFloat<T, CN>,
    dst: *mut T,
    next: *const T,
    src: *const T,
    slot: usize,
    n: usize,
) {
    unsafe {
        let scale = _mm_set1_ps(k.scale);
        let (sums, sum_in, sum_out) = (
            k.sums.as_mut_ptr(),
            k.sum_in.as_mut_ptr(),
            k.sum_out.as_mut_ptr(),
        );
        let slot = k.stack.as_mut_ptr().add(slot * n);
        let mut c = 0usize;
        while c < n {
            let mut sum = _mm_loadu_ps(sums.add(c));
            T::store4(dst.add(c), _mm_mul_ps(sum, scale));

            let mut out = _mm_loadu_ps(sum_out.add(c));
            sum = _mm_sub_ps(sum, out);
            out = _mm_sub_ps(out, T::load4(slot.add(c)));

            let mut inn = _mm_add_ps(_mm_loadu_ps(sum_in.add(c)), T::load4(src.add(c)));
            sum = _mm_add_ps(sum, inn);

            let center = T::load4(next.add(c));
            // the samples themselves, not the vector: f16 stays f16 in the stack
            std::ptr::copy_nonoverlapping(next.add(c), slot.add(c), 4);
            out = _mm_add_ps(out, center);
            inn = _mm_sub_ps(inn, center);

            _mm_storeu_ps(sums.add(c), sum);
            _mm_storeu_ps(sum_out.add(c), out);
            _mm_storeu_ps(sum_in.add(c), inn);
            c += 4;
        }
    }
}

#[inline(always)]
unsafe fn last_impl<T: SseFloatSample, const CN: usize>(
    k: &mut SseRowsFloat<T, CN>,
    dst: *mut T,
    n: usize,
) {
    unsafe {
        let scale = _mm_set1_ps(k.scale);
        let sums = k.sums.as_ptr();
        let mut c = 0usize;
        while c < n {
            T::store4(dst.add(c), _mm_mul_ps(_mm_loadu_ps(sums.add(c)), scale));
            c += 4;
        }
    }
}

/// Each step once for SSE4.1 alone and once with F16C, so that the f16
/// conversions are compiled into the loop instead of called from it.
macro_rules! with_features {
    ($sse:ident, $f16c:ident, $body:ident, ($($arg:ident: $ty:ty),*)) => {
        #[target_feature(enable = "sse4.1")]
        unsafe fn $sse<T: SseFloatSample, const CN: usize>(k: &mut SseRowsFloat<T, CN>, $($arg: $ty),*) {
            unsafe { $body(k, $($arg),*) }
        }

        #[target_feature(enable = "sse4.1", enable = "f16c")]
        unsafe fn $f16c<T: SseFloatSample, const CN: usize>(k: &mut SseRowsFloat<T, CN>, $($arg: $ty),*) {
            unsafe { $body(k, $($arg),*) }
        }
    };
}

with_features!(first_sse, first_f16c, first_impl, (row: *const T, n: usize));
with_features!(lead_sse, lead_f16c, lead_impl, (i: u32, row: *const T, n: usize));
with_features!(step_sse, step_f16c, step_impl, (dst: *mut T, next: *const T, src: *const T, slot: usize, n: usize));
with_features!(last_sse, last_f16c, last_impl, (dst: *mut T, n: usize));

/// Only for a CPU with SSE4.1, and with F16C when the samples are f16.
impl<T: SseFloatSample, const CN: usize> RowsKernel<T> for SseRowsFloat<T, CN> {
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
        SseRowsFloat {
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
            if T::F16C {
                first_f16c(self, row, n)
            } else {
                first_sse(self, row, n)
            }
        }
    }

    unsafe fn lead(&mut self, i: u32, row: *const T, n: usize) {
        unsafe {
            if T::F16C {
                lead_f16c(self, i, row, n)
            } else {
                lead_sse(self, i, row, n)
            }
        }
    }

    unsafe fn step(&mut self, dst: *mut T, next: *const T, src: *const T, slot: usize, n: usize) {
        unsafe {
            if T::F16C {
                step_f16c(self, dst, next, src, slot, n)
            } else {
                step_sse(self, dst, next, src, slot, n)
            }
        }
    }

    unsafe fn last(&mut self, dst: *mut T, n: usize) {
        unsafe {
            if T::F16C {
                last_f16c(self, dst, n)
            } else {
                last_sse(self, dst, n)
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
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return;
        }
        let sample = |v: u32| (v % 2048) as f32 / 1024. - 0.5;
        check_float::<f32, SseRowsFloat<f32, 1>>(false, sample, |v| v, |v| v);
        check_float::<f32, SseRowsFloat<f32, 3>>(false, sample, |v| v, |v| v);
        check_float::<f32, SseRowsFloat<f32, 4>>(false, sample, |v| v, |v| v);
    }

    #[cfg(feature = "nightly_f16")]
    #[test]
    fn f16_matches_the_column_loop() {
        if !std::arch::is_x86_feature_detected!("sse4.1")
            || !std::arch::is_x86_feature_detected!("f16c")
        {
            return;
        }
        let sample = |v: u32| ((v % 2048) as f32 / 1024. - 0.5) as f16;
        check_float::<f16, SseRowsFloat<f16, 2>>(false, sample, |v| v as f32, |v| v as f16);
        check_float::<f16, SseRowsFloat<f16, 3>>(false, sample, |v| v as f32, |v| v as f16);
    }
}
