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
use crate::stackblur::rows::{Lines, RowsKernel};
use std::arch::x86_64::*;

/// Row-by-row vertical pass for f32, eight samples at a time.
///
/// A float sum depends on the order of its terms, so every sample goes through
/// the operations of the column loops in the same order, the fused
/// multiply-adds of the first rows included.
pub(crate) struct AvxRowsF32 {
    radius: u32,
    scale: f32,
    sums: Lines<f32>,
    sum_in: Lines<f32>,
    sum_out: Lines<f32>,
    stack: Lines<f32>,
}

#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn first(k: &mut AvxRowsF32, row: *const f32, n: usize) {
    unsafe {
        let radius = k.radius;
        let (sums, sum_in, sum_out) = (
            k.sums.as_mut_ptr(),
            k.sum_in.as_mut_ptr(),
            k.sum_out.as_mut_ptr(),
        );
        let stack = k.stack.as_mut_ptr();
        let mut c = 0usize;
        while c < n {
            let px = _mm256_loadu_ps(row.add(c));
            let mut sum = _mm256_setzero_ps();
            let mut out = _mm256_setzero_ps();
            for i in 0..=radius {
                _mm256_store_ps(stack.add(i as usize * n + c), px);
                sum = _mm256_fmadd_ps(px, _mm256_set1_ps((i as i32 + 1) as f32), sum);
                out = _mm256_add_ps(out, px);
            }
            _mm256_store_ps(sums.add(c), sum);
            _mm256_store_ps(sum_out.add(c), out);
            _mm256_store_ps(sum_in.add(c), _mm256_setzero_ps());
            c += 8;
        }
    }
}

#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn lead(k: &mut AvxRowsF32, i: u32, row: *const f32, n: usize) {
    unsafe {
        let (sums, sum_in) = (k.sums.as_mut_ptr(), k.sum_in.as_mut_ptr());
        let weight = _mm256_set1_ps((k.radius as i32 + 1 - i as i32) as f32);
        let mut c = 0usize;
        while c < n {
            let px = _mm256_loadu_ps(row.add(c));
            _mm256_store_ps(
                sums.add(c),
                _mm256_fmadd_ps(px, weight, _mm256_load_ps(sums.add(c))),
            );
            _mm256_store_ps(
                sum_in.add(c),
                _mm256_add_ps(_mm256_load_ps(sum_in.add(c)), px),
            );
            c += 8;
        }
    }
}

#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn step(
    k: &mut AvxRowsF32,
    dst: *mut f32,
    next: *const f32,
    src: *const f32,
    slot: usize,
    n: usize,
) {
    unsafe {
        let scale = _mm256_set1_ps(k.scale);
        let (sums, sum_in, sum_out) = (
            k.sums.as_mut_ptr(),
            k.sum_in.as_mut_ptr(),
            k.sum_out.as_mut_ptr(),
        );
        let slot = k.stack.as_mut_ptr().add(slot * n);
        let mut c = 0usize;
        while c < n {
            let mut sum = _mm256_load_ps(sums.add(c));
            _mm256_storeu_ps(dst.add(c), _mm256_mul_ps(sum, scale));

            let mut out = _mm256_load_ps(sum_out.add(c));
            sum = _mm256_sub_ps(sum, out);
            out = _mm256_sub_ps(out, _mm256_load_ps(slot.add(c)));

            let mut inn = _mm256_add_ps(_mm256_load_ps(sum_in.add(c)), _mm256_loadu_ps(src.add(c)));
            sum = _mm256_add_ps(sum, inn);

            let center = _mm256_loadu_ps(next.add(c));
            _mm256_store_ps(slot.add(c), center);
            out = _mm256_add_ps(out, center);
            inn = _mm256_sub_ps(inn, center);

            _mm256_store_ps(sums.add(c), sum);
            _mm256_store_ps(sum_out.add(c), out);
            _mm256_store_ps(sum_in.add(c), inn);
            c += 8;
        }
    }
}

#[target_feature(enable = "avx2", enable = "fma")]
fn last(k: &mut AvxRowsF32, dst: *mut f32, n: usize) {
    unsafe {
        let scale = _mm256_set1_ps(k.scale);
        let sums = k.sums.as_ptr();
        let mut c = 0usize;
        while c < n {
            _mm256_storeu_ps(
                dst.add(c),
                _mm256_mul_ps(_mm256_load_ps(sums.add(c)), scale),
            );
            c += 8;
        }
    }
}

/// Only for a CPU with AVX2 and FMA.
impl RowsKernel<f32> for AvxRowsF32 {
    const BLOCK: usize = 8;

    fn state_per_element(radius: u32) -> usize {
        12 + (radius as usize + 1) * 4
    }

    fn new(radius: u32, n: usize) -> Self {
        AvxRowsF32 {
            radius,
            scale: 1. / ((radius as f32 + 1.) * (radius as f32 + 1.)),
            sums: Lines::zeroed(n),
            sum_in: Lines::zeroed(n),
            sum_out: Lines::zeroed(n),
            stack: Lines::zeroed(crate::util::state_len(n, radius as usize + 1)),
        }
    }

    unsafe fn first(&mut self, row: *const f32, n: usize) {
        unsafe { first(self, row, n) }
    }

    unsafe fn lead(&mut self, i: u32, row: *const f32, n: usize) {
        unsafe { lead(self, i, row, n) }
    }

    unsafe fn step(
        &mut self,
        dst: *mut f32,
        next: *const f32,
        src: *const f32,
        slot: usize,
        n: usize,
    ) {
        unsafe { step(self, dst, next, src, slot, n) }
    }

    unsafe fn last(&mut self, dst: *mut f32, n: usize) {
        unsafe { last(self, dst, n) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stackblur::rows::testing::check_float;

    #[test]
    fn f32_matches_the_column_loop() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let sample = |v: u32| (v % 2048) as f32 / 1024. - 0.5;
        check_float::<f32, AvxRowsF32>(true, sample, |v| v, |v| v);
    }
}
