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
use crate::EdgeMode;
use crate::fast_gaussian_rows::{FG_NARROW_RADIUS, FgInt, FgU8Narrow, fg_vertical_rows};
use crate::neon::Neon;
use crate::row_simd::Finish;
use crate::unsafe_slice::UnsafeSlice;
use std::arch::aarch64::*;

/// Both stack blur paths round the product and start with an unbiased sum.
/// The Q0.31 path truncates the reciprocal before the rounding multiply.
#[derive(Clone, Copy)]
pub(super) struct StackScale<const Q31: bool> {
    fixed: i32,
    float: f32,
}

impl<const Q31: bool> Finish<Neon> for StackScale<Q31> {
    fn with_initial(radius: u32) -> (Self, i32) {
        let weights = radius * radius;
        let scale = Self {
            fixed: (i32::MAX as u32 / weights) as i32,
            float: 1. / weights as f32,
        };
        (scale, 0)
    }

    #[inline(always)]
    unsafe fn apply(self, sum: int32x4_t) -> int32x4_t {
        unsafe {
            if Q31 {
                vqrdmulhq_n_s32(sum, self.fixed)
            } else {
                vcvtaq_s32_f32(vmulq_n_f32(vcvtq_f32_s32(sum), self.float))
            }
        }
    }
}

/// A stack of radius r has triangular weights 1, 2, ..., r+1, ..., 2, 1.
/// The fast Gaussian rows have exactly those weights at radius r+1. They
/// keep both rows of a pair in registers and handle a partial last vector.
/// The largest weighted sum here is 255 * 1450², within i32.
pub(super) fn blur_rows<const CN: usize, const Q31: bool>(
    pixels: &UnsafeSlice<u8>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
) {
    if height == 1 {
        return;
    }
    let side = radius + 1;
    let pass = if side <= FG_NARROW_RADIUS {
        fg_vertical_rows::<u8, FgU8Narrow<Neon, StackScale<Q31>>, CN>
    } else {
        fg_vertical_rows::<u8, FgInt<u8, Neon, StackScale<Q31>>, CN>
    };
    pass(
        pixels,
        stride,
        width,
        height,
        side,
        start,
        end,
        EdgeMode::Clamp,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_integer<const Q31: bool>(pixel: impl Fn(i64, u32) -> u8) {
        // Offset RGB strip with a partial block, untouched neighbours and padding.
        let (width, stride) = (23usize, 23 * 3 + 7);
        let mut seed = 0x9e3779b9u32;
        for (radius, height) in [
            (1u32, 1usize),
            (1, 2),
            (1, 9),
            (2, 3),
            (3, 37),
            (7, 5),
            (7, 16),
            (31, 70),
            (126, 9),
            (127, 2),
            (127, 130),
            (128, 2),
            (128, 9),
            (255, 3),
            (256, 20),
            (257, 20),
            (300, 2),
            (700, 4),
            (1449, 5),
        ] {
            let before: Vec<u8> = (0..stride * height)
                .map(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    match i % stride % 4 {
                        0 => 255,
                        1 => {
                            if i / stride < height / 2 {
                                255
                            } else {
                                0
                            }
                        }
                        _ => (seed >> 24) as u8,
                    }
                })
                .collect();
            let mut actual = before.clone();
            blur_rows::<3, Q31>(
                &UnsafeSlice::new(&mut actual),
                stride as u32,
                width as u32,
                height as u32,
                radius,
                1,
                width as u32 - 1,
            );
            let mut expected = before.clone();
            let r = radius as i64;
            for y in 0..height {
                for x in 3..(width - 1) * 3 {
                    let sum = (-r..=r)
                        .map(|k| {
                            let src = (y as i64 + k).clamp(0, height as i64 - 1) as usize;
                            (r + 1 - k.abs()) * before[src * stride + x] as i64
                        })
                        .sum();
                    expected[y * stride + x] = pixel(sum, radius);
                }
            }
            assert_eq!(actual, expected, "radius {radius}, height {height}");
        }
    }

    #[test]
    fn q31_rounding_of_the_exact_sums() {
        check_integer::<true>(|sum, radius| {
            let weights = (radius as f64 + 1.) * (radius as f64 + 1.);
            let scale = (((1i64 << 31) - 1) as f64 / weights) as i64;
            ((2 * sum * scale + (1 << 31)) >> 32).clamp(0, 255) as u8
        });
    }

    #[test]
    fn float_rounding_of_the_exact_sums() {
        check_integer::<false>(|sum, radius| {
            let scale = 1. / ((radius as f32 + 1.) * (radius as f32 + 1.));
            (sum as f32 * scale).round().clamp(0., 255.) as u8
        });
    }
}
