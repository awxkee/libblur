/*
 * // Copyright (c) Radzivon Bartoshyk. All rights reserved.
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
use crate::primitives::PrimitiveCast;
use crate::stackblur::rows::{RowsKernel, blur_rows};
use crate::stackblur::stack_blur_pass::StackBlurWorkingPass;
use crate::unsafe_slice::UnsafeSlice;
use std::marker::PhantomData;
use std::ops::{AddAssign, Mul, Sub, SubAssign};

pub struct VerticalStackBlurPass<T, J, F, const CN: usize> {
    _phantom_t: PhantomData<T>,
    _phantom_j: PhantomData<J>,
    _phantom_f: PhantomData<F>,
}

impl<T, J, F, const CN: usize> Default for VerticalStackBlurPass<T, J, F, CN> {
    fn default() -> Self {
        VerticalStackBlurPass {
            _phantom_t: Default::default(),
            _phantom_j: Default::default(),
            _phantom_f: Default::default(),
        }
    }
}

/// Row-by-row vertical pass for any sample type: the sums are `J`, the stack
/// keeps the samples as they are, and a sum becomes a sample through `f32`.
pub(crate) struct ScalarRows<T, J> {
    radius: u32,
    scale: f32,
    sums: Vec<J>,
    sum_in: Vec<J>,
    sum_out: Vec<J>,
    stack: Vec<T>,
}

/// One row of [ScalarRows]. Separate slices, so the loop can be vectorized.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn scalar_step<T, J>(
    dst: &mut [T],
    next: &[T],
    src: &[T],
    sums: &mut [J],
    sum_in: &mut [J],
    sum_out: &mut [J],
    slot: &mut [T],
    scale: f32,
) where
    J: Copy + AddAssign<J> + SubAssign + PrimitiveCast<f32> + PrimitiveCast<T>,
    T: Copy + PrimitiveCast<J>,
    f32: PrimitiveCast<J>,
{
    let n = dst.len();
    let (next, src, slot) = (&next[..n], &src[..n], &mut slot[..n]);
    let (sums, sum_in, sum_out) = (&mut sums[..n], &mut sum_in[..n], &mut sum_out[..n]);
    for c in 0..n {
        let sum_f32: f32 = sums[c].cast_();
        let blurred: J = (sum_f32 * scale).cast_();
        dst[c] = blurred.cast_();

        sums[c] -= sum_out[c];
        sum_out[c] -= slot[c].cast_();

        let px: J = src[c].cast_();
        sum_in[c] += px;
        sums[c] += sum_in[c];

        let center = next[c];
        slot[c] = center;
        let center: J = center.cast_();
        sum_out[c] += center;
        sum_in[c] -= center;
    }
}

impl<T, J> RowsKernel<T> for ScalarRows<T, J>
where
    J: Copy
        + 'static
        + AddAssign<J>
        + Mul<Output = J>
        + SubAssign
        + PrimitiveCast<f32>
        + PrimitiveCast<T>
        + Default,
    T: Copy + PrimitiveCast<J> + Default,
    u32: PrimitiveCast<J>,
    f32: PrimitiveCast<J>,
{
    const BLOCK: usize = 1;

    fn state_per_element(radius: u32) -> usize {
        3 * size_of::<J>() + (radius as usize + 1) * size_of::<T>()
    }

    fn new(radius: u32, n: usize) -> Self {
        ScalarRows {
            radius,
            scale: 1. / ((radius as f32 + 1.) * (radius as f32 + 1.)),
            sums: vec![J::default(); n],
            sum_in: vec![J::default(); n],
            sum_out: vec![J::default(); n],
            stack: vec![T::default(); crate::util::state_len(n, radius as usize + 1)],
        }
    }

    unsafe fn first(&mut self, row: *const T, n: usize) {
        let row = unsafe { std::slice::from_raw_parts(row, n) };
        let radius = self.radius;
        for slot in self.stack[..(radius as usize + 1) * n].chunks_exact_mut(n) {
            slot.copy_from_slice(row);
        }
        let (sums, sum_in, sum_out) = (
            &mut self.sums[..n],
            &mut self.sum_in[..n],
            &mut self.sum_out[..n],
        );
        sums.fill(J::default());
        sum_in.fill(J::default());
        sum_out.fill(J::default());
        // added one weight at a time, as a float sum depends on the order
        for i in 0..=radius {
            let weight: J = (i + 1).cast_();
            for c in 0..n {
                let px: J = row[c].cast_();
                sums[c] += px * weight;
                sum_out[c] += px;
            }
        }
    }

    unsafe fn lead(&mut self, i: u32, row: *const T, n: usize) {
        let row = unsafe { std::slice::from_raw_parts(row, n) };
        let (sums, sum_in) = (&mut self.sums[..n], &mut self.sum_in[..n]);
        let weight: J = (self.radius + 1 - i).cast_();
        for c in 0..n {
            let px: J = row[c].cast_();
            sums[c] += px * weight;
            sum_in[c] += px;
        }
    }

    unsafe fn step(&mut self, dst: *mut T, next: *const T, src: *const T, slot: usize, n: usize) {
        let (dst, next, src) = unsafe {
            (
                std::slice::from_raw_parts_mut(dst, n),
                std::slice::from_raw_parts(next, n),
                std::slice::from_raw_parts(src, n),
            )
        };
        scalar_step(
            dst,
            next,
            src,
            &mut self.sums,
            &mut self.sum_in,
            &mut self.sum_out,
            &mut self.stack[slot * n..][..n],
            self.scale,
        );
    }

    unsafe fn last(&mut self, dst: *mut T, n: usize) {
        let dst = unsafe { std::slice::from_raw_parts_mut(dst, n) };
        for (dst, &sum) in dst.iter_mut().zip(self.sums.iter()) {
            let sum_f32: f32 = sum.cast_();
            let blurred: J = (sum_f32 * self.scale).cast_();
            *dst = blurred.cast_();
        }
    }
}

impl<T, J, F, const CN: usize> VerticalStackBlurPass<T, J, F, CN>
where
    J: Copy
        + 'static
        + AddAssign<J>
        + Mul<Output = J>
        + Sub<Output = J>
        + PrimitiveCast<f32>
        + PrimitiveCast<F>
        + SubAssign
        + PrimitiveCast<T>
        + Default,
    T: Copy + PrimitiveCast<J> + Default,
    i32: PrimitiveCast<J>,
    u32: PrimitiveCast<J>,
    f32: PrimitiveCast<T> + PrimitiveCast<J> + PrimitiveCast<F>,
    F: PrimitiveCast<T> + 'static + Mul<Output = F>,
    usize: PrimitiveCast<J>,
{
    #[inline]
    unsafe fn pass_impl(
        &self,
        pixels: &UnsafeSlice<T>,
        stride: u32,
        width: u32,
        height: u32,
        radius: u32,
        thread: usize,
        total_threads: usize,
    ) {
        let min_x = thread * width as usize / total_threads;
        let max_x = (thread + 1) * width as usize / total_threads;
        blur_rows::<T, ScalarRows<T, J>>(
            pixels,
            stride as usize,
            height,
            radius,
            min_x * CN,
            max_x * CN,
        );
    }
}

impl<T, J, F, const CN: usize> StackBlurWorkingPass<T, CN> for VerticalStackBlurPass<T, J, F, CN>
where
    J: Copy
        + 'static
        + AddAssign<J>
        + Mul<Output = J>
        + Sub<Output = J>
        + PrimitiveCast<f32>
        + PrimitiveCast<F>
        + SubAssign
        + PrimitiveCast<T>
        + Default,
    T: Copy + PrimitiveCast<J> + Default,
    i32: PrimitiveCast<J>,
    u32: PrimitiveCast<J>,
    f32: PrimitiveCast<T> + PrimitiveCast<J> + PrimitiveCast<F>,
    F: PrimitiveCast<T> + 'static + Mul<Output = F>,
    usize: PrimitiveCast<J>,
{
    fn pass(
        &self,
        pixels: &UnsafeSlice<T>,
        stride: u32,
        width: u32,
        height: u32,
        radius: u32,
        thread: usize,
        total_threads: usize,
    ) {
        unsafe {
            self.pass_impl(pixels, stride, width, height, radius, thread, total_threads);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stackblur::rows::testing::{check_float, check_integer};

    fn scale(radius: u32) -> f32 {
        1. / ((radius as f32 + 1.) * (radius as f32 + 1.))
    }

    #[test]
    fn integer_sums_are_exact_and_truncated() {
        check_integer::<u8, ScalarRows<u8, i32>>(
            |v| v as u8,
            |sum, radius| (sum as f32 * scale(radius)) as u8,
        );
        check_integer::<u16, ScalarRows<u16, i32>>(
            |v| v as u16 >> 4,
            |sum, radius| (sum as f32 * scale(radius)) as u16,
        );
        check_integer::<u16, ScalarRows<u16, i64>>(
            |v| v as u16,
            |sum, radius| (sum as f32 * scale(radius)) as u16,
        );
    }

    #[test]
    fn f32_matches_the_column_loop() {
        let sample = |v: u32| (v % 2048) as f32 / 1024. - 0.5;
        check_float::<f32, ScalarRows<f32, f32>>(false, sample, |v| v, |v| v);
    }
}
