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

/// Row-by-row vertical pass for u8, sixteen columns at a time.
///
/// The stack keeps the raw pixels and `sums` is 32-bit. `sum_in` and `sum_out`
/// only ever reach `sums` as their difference, so that difference is the state:
/// with `diff = sum_in - sum_out` a step is
///
/// ```text
/// sums += diff + entering
/// diff += entering + leaving - 2 * center
/// ```
///
/// `sum_in` holds `radius` rows before a row enters and `sum_out` holds
/// `radius + 1`, so `diff + entering` is within `255 * (radius + 1)` either
/// way: 16-bit up to a radius of 127 and 32-bit past it. Integer sums are exact, so this gives the sums of
/// the column loops.
///
/// `Q31` picks how a sum becomes a pixel, so that each of the two NEON passes
/// keeps its own rounding: a rounding Q0.31 multiply, or a float multiply
/// rounded to nearest.
pub(crate) struct NeonRowsU8<const Q31: bool> {
    radius: u32,
    scale_q31: i32,
    scale_f32: f32,
    sums: Vec<i32>,
    /// i16 when narrow, i32 when not.
    diff: Vec<i32>,
    stack: Vec<u8>,
}

/// Largest radius whose `diff + entering` fits 16 bits.
const NARROW_RADIUS: u32 = 127;

#[inline(always)]
unsafe fn to_pixels<const Q31: bool>(
    s: [int32x4_t; 4],
    scale_q31: int32x4_t,
    scale_f32: float32x4_t,
) -> uint8x16_t {
    unsafe {
        let v: [int32x4_t; 4] = if Q31 {
            [
                vqrdmulhq_s32(s[0], scale_q31),
                vqrdmulhq_s32(s[1], scale_q31),
                vqrdmulhq_s32(s[2], scale_q31),
                vqrdmulhq_s32(s[3], scale_q31),
            ]
        } else {
            [
                vcvtaq_s32_f32(vmulq_f32(vcvtq_f32_s32(s[0]), scale_f32)),
                vcvtaq_s32_f32(vmulq_f32(vcvtq_f32_s32(s[1]), scale_f32)),
                vcvtaq_s32_f32(vmulq_f32(vcvtq_f32_s32(s[2]), scale_f32)),
                vcvtaq_s32_f32(vmulq_f32(vcvtq_f32_s32(s[3]), scale_f32)),
            ]
        };
        let lo = vcombine_u16(vqmovun_s32(v[0]), vqmovun_s32(v[1]));
        let hi = vcombine_u16(vqmovun_s32(v[2]), vqmovun_s32(v[3]));
        vcombine_u8(vqmovn_u16(lo), vqmovn_u16(hi))
    }
}

#[inline(always)]
unsafe fn load4(p: *const i32) -> [int32x4_t; 4] {
    unsafe {
        [
            vld1q_s32(p),
            vld1q_s32(p.add(4)),
            vld1q_s32(p.add(8)),
            vld1q_s32(p.add(12)),
        ]
    }
}

#[inline(always)]
unsafe fn store4(p: *mut i32, s: [int32x4_t; 4]) {
    unsafe {
        vst1q_s32(p, s[0]);
        vst1q_s32(p.add(4), s[1]);
        vst1q_s32(p.add(8), s[2]);
        vst1q_s32(p.add(12), s[3]);
    }
}

/// Bytes to i16, low half and high half.
#[inline(always)]
unsafe fn widen16(px: uint8x16_t) -> [int16x8_t; 2] {
    unsafe {
        [
            vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(px))),
            vreinterpretq_s16_u16(vmovl_high_u8(px)),
        ]
    }
}

/// Two i16 vectors to four i32 vectors.
#[inline(always)]
unsafe fn widen32(v: [int16x8_t; 2]) -> [int32x4_t; 4] {
    unsafe {
        [
            vmovl_s16(vget_low_s16(v[0])),
            vmovl_high_s16(v[0]),
            vmovl_s16(vget_low_s16(v[1])),
            vmovl_high_s16(v[1]),
        ]
    }
}

/// `acc + entering + leaving - 2 * center` in wrapping 16-bit, per half.
#[inline(always)]
unsafe fn slide(
    acc: [int16x8_t; 2],
    entering: uint8x16_t,
    leaving: uint8x16_t,
    center: uint8x16_t,
) -> [int16x8_t; 2] {
    unsafe {
        let two = vdupq_n_u8(2);
        let lo = vaddw_u8(vreinterpretq_u16_s16(acc[0]), vget_low_u8(entering));
        let hi = vaddw_high_u8(vreinterpretq_u16_s16(acc[1]), entering);
        let lo = vaddw_u8(lo, vget_low_u8(leaving));
        let hi = vaddw_high_u8(hi, leaving);
        [
            vreinterpretq_s16_u16(vmlsl_u8(lo, vget_low_u8(center), vget_low_u8(two))),
            vreinterpretq_s16_u16(vmlsl_high_u8(hi, center, two)),
        ]
    }
}

impl<const Q31: bool> NeonRowsU8<Q31> {
    #[inline(always)]
    fn scales(&self) -> (int32x4_t, float32x4_t) {
        unsafe { (vdupq_n_s32(self.scale_q31), vdupq_n_f32(self.scale_f32)) }
    }

    #[inline(always)]
    fn narrow(&self) -> bool {
        self.radius <= NARROW_RADIUS
    }
}

impl<const Q31: bool> RowsKernel<u8> for NeonRowsU8<Q31> {
    const BLOCK: usize = 16;

    fn state_per_element(radius: u32) -> usize {
        let diff = if radius <= NARROW_RADIUS { 2 } else { 4 };
        4 + diff + radius as usize + 1
    }

    fn new(radius: u32, n: usize) -> Self {
        const Q: f64 = ((1i64 << 31i64) - 1) as f64;
        let weights = (radius as f64 + 1.) * (radius as f64 + 1.);
        NeonRowsU8 {
            radius,
            scale_q31: (Q / weights) as i32,
            scale_f32: 1. / ((radius as f32 + 1.) * (radius as f32 + 1.)),
            sums: vec![0; n],
            // i16 pairs share the i32 storage when narrow
            diff: vec![0; if radius <= NARROW_RADIUS { n / 2 } else { n }],
            stack: vec![0; n * (radius as usize + 1)],
        }
    }

    unsafe fn first(&mut self, row: *const u8, n: usize) {
        unsafe {
            let radius = self.radius;
            let narrow = self.narrow();
            let sums = self.sums.as_mut_ptr();
            let diff = self.diff.as_mut_ptr();
            let stack = self.stack.as_mut_ptr();
            // sum of the weights 1..=radius + 1
            let w0 = vdupq_n_s32(((radius + 1) * (radius + 2) / 2) as i32);
            // sum_out starts as radius + 1 times the row, sum_in as nothing
            let out = -(radius as i32 + 1);
            let mut c = 0usize;
            while c < n {
                let px = vld1q_u8(row.add(c));
                for i in 0..=radius as usize {
                    vst1q_u8(stack.add(i * n + c), px);
                }
                let px16 = widen16(px);
                let px32 = widen32(px16);
                store4(
                    sums.add(c),
                    [
                        vmulq_s32(px32[0], w0),
                        vmulq_s32(px32[1], w0),
                        vmulq_s32(px32[2], w0),
                        vmulq_s32(px32[3], w0),
                    ],
                );
                if narrow {
                    let diff = diff as *mut i16;
                    vst1q_s16(diff.add(c), vmulq_n_s16(px16[0], out as i16));
                    vst1q_s16(diff.add(c + 8), vmulq_n_s16(px16[1], out as i16));
                } else {
                    store4(
                        diff.add(c),
                        [
                            vmulq_n_s32(px32[0], out),
                            vmulq_n_s32(px32[1], out),
                            vmulq_n_s32(px32[2], out),
                            vmulq_n_s32(px32[3], out),
                        ],
                    );
                }
                c += 16;
            }
        }
    }

    unsafe fn lead(&mut self, i: u32, row: *const u8, n: usize) {
        unsafe {
            let narrow = self.narrow();
            let sums = self.sums.as_mut_ptr();
            let diff = self.diff.as_mut_ptr();
            let weight = vdupq_n_s32((self.radius + 1 - i) as i32);
            let mut c = 0usize;
            while c < n {
                let px16 = widen16(vld1q_u8(row.add(c)));
                let px32 = widen32(px16);
                let s = load4(sums.add(c));
                store4(
                    sums.add(c),
                    [
                        vmlaq_s32(s[0], px32[0], weight),
                        vmlaq_s32(s[1], px32[1], weight),
                        vmlaq_s32(s[2], px32[2], weight),
                        vmlaq_s32(s[3], px32[3], weight),
                    ],
                );
                if narrow {
                    let diff = diff as *mut i16;
                    vst1q_s16(diff.add(c), vaddq_s16(vld1q_s16(diff.add(c)), px16[0]));
                    vst1q_s16(
                        diff.add(c + 8),
                        vaddq_s16(vld1q_s16(diff.add(c + 8)), px16[1]),
                    );
                } else {
                    let d = load4(diff.add(c));
                    store4(
                        diff.add(c),
                        [
                            vaddq_s32(d[0], px32[0]),
                            vaddq_s32(d[1], px32[1]),
                            vaddq_s32(d[2], px32[2]),
                            vaddq_s32(d[3], px32[3]),
                        ],
                    );
                }
                c += 16;
            }
        }
    }

    unsafe fn step(
        &mut self,
        dst: *mut u8,
        next: *const u8,
        src: *const u8,
        slot: usize,
        n: usize,
    ) {
        unsafe {
            let (scale_q31, scale_f32) = self.scales();
            let sums = self.sums.as_mut_ptr();
            let slot = self.stack.as_mut_ptr().add(slot * n);
            if self.narrow() {
                let diff = self.diff.as_mut_ptr() as *mut i16;
                let mut c = 0usize;
                while c < n {
                    let mut s = load4(sums.add(c));
                    vst1q_u8(dst.add(c), to_pixels::<Q31>(s, scale_q31, scale_f32));

                    let entering = vld1q_u8(src.add(c));
                    let leaving = vld1q_u8(slot.add(c));
                    let center = vld1q_u8(next.add(c));
                    vst1q_u8(slot.add(c), center);

                    // diff + entering
                    let d = [vld1q_s16(diff.add(c)), vld1q_s16(diff.add(c + 8))];
                    let t = [
                        vreinterpretq_s16_u16(vaddw_u8(
                            vreinterpretq_u16_s16(d[0]),
                            vget_low_u8(entering),
                        )),
                        vreinterpretq_s16_u16(vaddw_high_u8(vreinterpretq_u16_s16(d[1]), entering)),
                    ];
                    s[0] = vaddw_s16(s[0], vget_low_s16(t[0]));
                    s[1] = vaddw_high_s16(s[1], t[0]);
                    s[2] = vaddw_s16(s[2], vget_low_s16(t[1]));
                    s[3] = vaddw_high_s16(s[3], t[1]);
                    let d = slide(d, entering, leaving, center);

                    store4(sums.add(c), s);
                    vst1q_s16(diff.add(c), d[0]);
                    vst1q_s16(diff.add(c + 8), d[1]);
                    c += 16;
                }
            } else {
                let diff = self.diff.as_mut_ptr();
                let mut c = 0usize;
                while c < n {
                    let mut s = load4(sums.add(c));
                    vst1q_u8(dst.add(c), to_pixels::<Q31>(s, scale_q31, scale_f32));

                    let entering = vld1q_u8(src.add(c));
                    let leaving = vld1q_u8(slot.add(c));
                    let center = vld1q_u8(next.add(c));
                    vst1q_u8(slot.add(c), center);

                    let mut d = load4(diff.add(c));
                    let px32 = widen32(widen16(entering));
                    // entering + leaving - 2 * center, within 510 either way
                    let change = widen32(slide([vdupq_n_s16(0); 2], entering, leaving, center));
                    for k in 0..4 {
                        s[k] = vaddq_s32(vaddq_s32(s[k], d[k]), px32[k]);
                        d[k] = vaddq_s32(d[k], change[k]);
                    }

                    store4(sums.add(c), s);
                    store4(diff.add(c), d);
                    c += 16;
                }
            }
        }
    }

    unsafe fn last(&mut self, dst: *mut u8, n: usize) {
        unsafe {
            let (scale_q31, scale_f32) = self.scales();
            let sums = self.sums.as_ptr();
            let mut c = 0usize;
            while c < n {
                let s = load4(sums.add(c));
                vst1q_u8(dst.add(c), to_pixels::<Q31>(s, scale_q31, scale_f32));
                c += 16;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stackblur::rows::testing::check_integer;

    #[test]
    fn q31_rounding_of_the_exact_sums() {
        check_integer::<u8, NeonRowsU8<true>>(
            |v| v as u8,
            |sum, radius| {
                let weights = (radius as f64 + 1.) * (radius as f64 + 1.);
                let scale = (((1i64 << 31) - 1) as f64 / weights) as i64;
                ((2 * sum * scale + (1 << 31)) >> 32).clamp(0, 255) as u8
            },
        );
    }

    #[test]
    fn float_rounding_of_the_exact_sums() {
        check_integer::<u8, NeonRowsU8<false>>(
            |v| v as u8,
            |sum, radius| {
                let scale = 1. / ((radius as f32 + 1.) * (radius as f32 + 1.));
                (sum as f32 * scale).round().clamp(0., 255.) as u8
            },
        );
    }
}
