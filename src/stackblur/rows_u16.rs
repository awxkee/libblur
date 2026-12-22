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
//! The vertical pass of the stack blur for `u16`, row by row, on the vectors
//! of [RowSimd]: the sums are 32-bit and a sum becomes a sample as the scalar
//! pass makes it one, through `f32` with the fraction dropped, so the output
//! is the same to the bit.
use crate::row_simd::{Lines, RowSimd, row_pitch};
use crate::stackblur::rows::RowsKernel;
use std::marker::PhantomData;

/// Only for radii whose sums fit 32 bits, and a CPU that has `S`.
pub(crate) struct RowsU16<S> {
    radius: u32,
    scale: f32,
    /// elements between the rows the stack keeps
    pitch: usize,
    sums: Lines<i32>,
    sum_in: Lines<i32>,
    /// The sum of the rows that leave the window, negated: the vectors add
    /// 32-bit values and have no subtraction for them.
    sum_out: Lines<i32>,
    stack: Lines<u16>,
    simd: PhantomData<S>,
}

impl<S: RowSimd> RowsKernel<u16> for RowsU16<S> {
    const BLOCK: usize = 2 * S::LANES;

    fn state_per_element(radius: u32) -> usize {
        3 * size_of::<i32>() + (radius as usize + 1) * size_of::<u16>()
    }

    fn new(radius: u32, n: usize) -> Self {
        let pitch = row_pitch::<u16>(n, Self::BLOCK);
        RowsU16 {
            radius,
            scale: 1. / ((radius as f32 + 1.) * (radius as f32 + 1.)),
            pitch,
            sums: Lines::staggered(pitch, 1),
            sum_in: Lines::staggered(pitch, 2),
            sum_out: Lines::staggered(pitch, 3),
            stack: Lines::zeroed(crate::util::state_len(pitch, radius as usize + 1)),
            simd: PhantomData,
        }
    }

    unsafe fn first(&mut self, row: *const u16, n: usize) {
        let (radius, pitch) = (self.radius as usize, self.pitch);
        let (sums, sum_in, sum_out, stack) = (
            self.sums.as_mut_ptr(),
            self.sum_in.as_mut_ptr(),
            self.sum_out.as_mut_ptr(),
            self.stack.as_mut_ptr(),
        );
        // the first row stands for the rows above it too: weights 1..=radius + 1
        let weight = ((radius + 1) * (radius + 2) / 2) as i32;
        let leaving = -(radius as i32 + 1);
        unsafe {
            for slot in 0..=radius {
                std::ptr::copy_nonoverlapping(row, stack.add(slot * pitch), n);
            }
            std::slice::from_raw_parts_mut(sum_in, n).fill(0);
            S::run(
                #[inline(always)]
                || {
                    let mut c = 0usize;
                    while c < n {
                        let px = S::widen_u16(S::load_u16(row.add(c)));
                        for (k, px) in px.into_iter().enumerate() {
                            let at = c + k * S::LANES;
                            S::store_i32(sums.add(at), S::mul_i32_n(px, weight));
                            S::store_i32(sum_out.add(at), S::mul_i32_n(px, leaving));
                        }
                        c += 2 * S::LANES;
                    }
                },
            )
        }
    }

    unsafe fn lead(&mut self, i: u32, row: *const u16, n: usize) {
        let (sums, sum_in) = (self.sums.as_mut_ptr(), self.sum_in.as_mut_ptr());
        let weight = (self.radius + 1 - i) as i32;
        unsafe {
            S::run(
                #[inline(always)]
                || {
                    let mut c = 0usize;
                    while c < n {
                        let block = S::load_u16(row.add(c));
                        let px = S::widen_u16(block);
                        let high = c + S::LANES;
                        let weighted = [S::mul_i32_n(px[0], weight), S::mul_i32_n(px[1], weight)];
                        S::store_i32(
                            sums.add(c),
                            S::add_i32(S::load_i32(sums.add(c)), weighted[0]),
                        );
                        S::store_i32(
                            sums.add(high),
                            S::add_i32(S::load_i32(sums.add(high)), weighted[1]),
                        );
                        let entered = S::add_u16_i32(
                            [S::load_i32(sum_in.add(c)), S::load_i32(sum_in.add(high))],
                            block,
                        );
                        S::store_i32(sum_in.add(c), entered[0]);
                        S::store_i32(sum_in.add(high), entered[1]);
                        c += 2 * S::LANES;
                    }
                },
            )
        }
    }

    unsafe fn step(
        &mut self,
        dst: *mut u16,
        next: *const u16,
        src: *const u16,
        slot: usize,
        n: usize,
    ) {
        let (sums, sum_in, sum_out) = (
            self.sums.as_mut_ptr(),
            self.sum_in.as_mut_ptr(),
            self.sum_out.as_mut_ptr(),
        );
        let scale = self.scale;
        unsafe {
            let slot = self.stack.as_mut_ptr().add(slot * self.pitch);
            S::run(
                #[inline(always)]
                || {
                    let mut c = 0usize;
                    while c < n {
                        let high = c + S::LANES;
                        let sum = [S::load_i32(sums.add(c)), S::load_i32(sums.add(high))];
                        S::store_u16(
                            dst.add(c),
                            S::narrow_u16([
                                S::trunc_scale_i32(sum[0], scale),
                                S::trunc_scale_i32(sum[1], scale),
                            ]),
                        );

                        // sum -= sum_out; sum_out -= the row that leaves
                        let out = [S::load_i32(sum_out.add(c)), S::load_i32(sum_out.add(high))];
                        let sum = [S::add_i32(sum[0], out[0]), S::add_i32(sum[1], out[1])];
                        let out = S::add_u16_i32(out, S::load_u16(slot.add(c)));

                        // sum_in += the row that enters; sum += sum_in
                        let entered = S::add_u16_i32(
                            [S::load_i32(sum_in.add(c)), S::load_i32(sum_in.add(high))],
                            S::load_u16(src.add(c)),
                        );
                        S::store_i32(sums.add(c), S::add_i32(sum[0], entered[0]));
                        S::store_i32(sums.add(high), S::add_i32(sum[1], entered[1]));

                        // the next center takes the slot: sum_out += it; sum_in -= it
                        let center = S::load_u16(next.add(c));
                        S::store_u16(slot.add(c), center);
                        let out = S::sub_u16_i32(out, center);
                        let entered = S::sub_u16_i32(entered, center);
                        S::store_i32(sum_out.add(c), out[0]);
                        S::store_i32(sum_out.add(high), out[1]);
                        S::store_i32(sum_in.add(c), entered[0]);
                        S::store_i32(sum_in.add(high), entered[1]);
                        c += 2 * S::LANES;
                    }
                },
            )
        }
    }

    unsafe fn last(&mut self, dst: *mut u16, n: usize) {
        let sums = self.sums.as_mut_ptr();
        let scale = self.scale;
        unsafe {
            S::run(
                #[inline(always)]
                || {
                    let mut c = 0usize;
                    while c < n {
                        S::store_u16(
                            dst.add(c),
                            S::narrow_u16([
                                S::trunc_scale_i32(S::load_i32(sums.add(c)), scale),
                                S::trunc_scale_i32(S::load_i32(sums.add(c + S::LANES)), scale),
                            ]),
                        );
                        c += 2 * S::LANES;
                    }
                },
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stackblur::rows::testing::check_integer;

    fn check<S: RowSimd>() {
        // 12 bits, so that the largest radius of the cases still fits 32 bits
        check_integer::<u16, RowsU16<S>>(
            |v| v as u16 >> 4,
            |sum, radius| {
                (sum as f32 * (1. / ((radius as f32 + 1.) * (radius as f32 + 1.)))) as u16
            },
        );
    }

    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    #[test]
    fn neon_rows_match_the_scalar_pass() {
        check::<crate::neon::Neon>();
    }

    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    #[test]
    fn sse_rows_match_the_scalar_pass() {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            check::<crate::sse::Sse41>();
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    #[test]
    fn avx_rows_match_the_scalar_pass() {
        if std::arch::is_x86_feature_detected!("avx2") {
            check::<crate::avx::Avx2>();
        }
    }
}
