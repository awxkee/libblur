// Copyright (c) Radzivon Bartoshyk. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
// 1.  Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
//
// 2.  Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution.
//
// 3.  Neither the name of the copyright holder nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

use crate::EdgeMode;
use crate::fast_gaussian_rows::{FG_NARROW_RADIUS, HorizontalTail};
use crate::neon::{
    load_u8_rows_x4, load_u8_rows_x4_wide, load_u8_s32_fast, store_u8_rows_x4,
    store_u8_rows_x4_wide, store_u8x8_m4, vdivq_s32,
};
use crate::reciprocal::{SHORT, SHORT_UNSHIFTED, SumDivider};
use crate::unsafe_slice::UnsafeSlice;
use std::arch::aarch64::*;

#[repr(C, align(16))]
#[derive(Copy, Clone, Default)]
pub(crate) struct NeonI32x4(pub(crate) [i32; 4]);

/// Pick the difference width and normalization once for all the worker's rows.
pub(crate) fn fg_horizontal_pass_neon_u8<const CN: usize>(
    bytes: &UnsafeSlice<u8>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    let scale = SumDivider::for_window(radius * radius, 255);
    debug_assert!(scale.has_high);
    let pass = if radius > FG_NARROW_RADIUS {
        fg_horizontal_pass_neon_u8_form::<CN, SHORT, false>
    } else if scale.high_shift == 0 {
        fg_horizontal_pass_neon_u8_form::<CN, SHORT_UNSHIFTED, true>
    } else {
        fg_horizontal_pass_neon_u8_form::<CN, SHORT, true>
    };
    pass(
        bytes,
        stride,
        width,
        radius,
        start,
        end.min(height),
        edge_mode,
        scale,
    );
}

fn fg_horizontal_pass_neon_u8_form<const CN: usize, const FORM: u8, const NARROW: bool>(
    bytes: &UnsafeSlice<u8>,
    stride: u32,
    width: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
    scale: SumDivider,
) {
    triangular_rows_u8::<CN, NARROW, 1024>(
        bytes,
        stride,
        width,
        radius,
        start,
        end,
        edge_mode,
        (radius * radius / 2) as i32,
        |v| unsafe { vdivq_s32::<FORM>(v, scale) },
    );
}

/// A triangular filter of side `radius`. Fast Gaussian and Stack Blur
/// differ in their initial sum and in how they normalize each output.
#[inline(always)]
pub(crate) fn triangular_rows_u8<const CN: usize, const NARROW: bool, const SLOTS: usize>(
    bytes: &UnsafeSlice<u8>,
    stride: u32,
    width: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
    bias: i32,
    finish: impl Fn(int32x4_t) -> int32x4_t,
) {
    debug_assert!(SLOTS.is_power_of_two() && 2 * radius as usize <= SLOTS);
    debug_assert!(!NARROW || radius <= FG_NARROW_RADIUS);
    // The worker owns rows start..end. All loads and stores stay within
    // the active pixels, including the final row without padding.
    unsafe {
        let r = radius as i64;
        let w = width as i64;
        let initial = vdupq_n_s32(bias);
        let zero = vdupq_n_u8(0);
        // A slot holds four packed pixels or four i32 lanes for grayscale
        // and single rows. At most 2 * radius slots are live.
        let mut buffer = [zero; SLOTS];
        let ring = buffer.as_mut_ptr();
        let at = |x: i64| ring.add((x & (SLOTS - 1) as i64) as usize);
        let mut tail = HorizontalTail::<CN>::new(width, radius, edge_mode, 4);
        let mut y = start;
        while end.saturating_sub(y) >= 4 {
            let source = tail.rows::<4>(bytes, stride, y);
            let [row0, row1, row2, row3] =
                std::array::from_fn(|k| bytes.get_ptr((y as usize + k) * stride as usize));
            let mut small = [vdupq_n_s16(0); 2];
            let mut diffs = [vdupq_n_s32(0); 4];
            let mut sums = [initial; 4];

            // The change left + right - 2 * center is in -510..=510.
            // The running difference fits i16 only through radius 128.
            macro_rules! update {
                ($x:expr, $left:expr, $center:expr, $right:expr) => {{
                    let (a, b, c) = ($left, $center, $right);
                    if CN == 1 {
                        // One grayscale sample in the low byte of each row lane.
                        let sample = vandq_s32(vreinterpretq_s32_u8(c), vdupq_n_s32(255));
                        at($x + r).write(vreinterpretq_u8_s32(sample));
                        let change = vsubq_s32(
                            vaddq_s32(sample, vreinterpretq_s32_u8(a)),
                            vshlq_n_s32::<1>(vreinterpretq_s32_u8(b)),
                        );
                        diffs[0] = vaddq_s32(diffs[0], change);
                        sums[0] = vaddq_s32(sums[0], diffs[0]);
                    } else {
                        at($x + r).write(c);
                        let lo = vreinterpretq_s16_u16(vsubq_u16(
                            vaddl_u8(vget_low_u8(a), vget_low_u8(c)),
                            vshll_n_u8::<1>(vget_low_u8(b)),
                        ));
                        let hi = vreinterpretq_s16_u16(vsubq_u16(
                            vaddl_high_u8(a, c),
                            vshll_high_n_u8::<1>(b),
                        ));
                        if NARROW {
                            small[0] = vaddq_s16(small[0], lo);
                            small[1] = vaddq_s16(small[1], hi);
                            sums[0] = vaddw_s16(sums[0], vget_low_s16(small[0]));
                            sums[1] = vaddw_high_s16(sums[1], small[0]);
                            sums[2] = vaddw_s16(sums[2], vget_low_s16(small[1]));
                            sums[3] = vaddw_high_s16(sums[3], small[1]);
                        } else {
                            diffs[0] = vaddw_s16(diffs[0], vget_low_s16(lo));
                            diffs[1] = vaddw_high_s16(diffs[1], lo);
                            diffs[2] = vaddw_s16(diffs[2], vget_low_s16(hi));
                            diffs[3] = vaddw_high_s16(diffs[3], hi);
                            for k in 0..4 {
                                sums[k] = vaddq_s32(sums[k], diffs[k]);
                            }
                        }
                    }
                }};
            }
            macro_rules! emit {
                ($x:expr, $store:ident) => {{
                    let p = $x as usize * CN;
                    if CN == 1 {
                        let result = vreinterpretq_u8_s32(finish(sums[0]));
                        vst1q_lane_u8::<0>(row0.add(p), result);
                        vst1q_lane_u8::<4>(row1.add(p), result);
                        vst1q_lane_u8::<8>(row2.add(p), result);
                        vst1q_lane_u8::<12>(row3.add(p), result);
                    } else {
                        $store::<CN>(
                            (row0.add(p), row1.add(p), row2.add(p), row3.add(p)),
                            int32x4x4_t(
                                finish(sums[0]),
                                finish(sums[1]),
                                finish(sums[2]),
                                finish(sums[3]),
                            ),
                        );
                    }
                }};
            }
            macro_rules! at_edge {
                ($step:expr) => {{
                    let ([a, b, c, d], wide) = source.edge($step);
                    if wide {
                        load_u8_rows_x4_wide::<CN>((a, b, c, d))
                    } else {
                        load_u8_rows_x4::<CN>((a, b, c, d))
                    }
                }};
            }
            if crate::fast_gaussian::reads_far_side(edge_mode) {
                for x in -2 * r..-r {
                    update!(x, zero, zero, at_edge!(x));
                }
            } else {
                // The first r samples are identical and have weights 1..=r.
                let first = at_edge!(-2 * r);
                for x in -r..0 {
                    at(x).write(first);
                }
                let weight = (radius * (radius + 1) / 2) as i32;
                if CN == 1 {
                    let s = vreinterpretq_s32_u8(first);
                    diffs[0] = vmulq_n_s32(s, radius as i32);
                    sums[0] = vmlaq_n_s32(initial, s, weight);
                } else {
                    let lo = vmovl_u8(vget_low_u8(first));
                    let hi = vmovl_high_u8(first);
                    let starts = [
                        vmovl_u16(vget_low_u16(lo)),
                        vmovl_high_u16(lo),
                        vmovl_u16(vget_low_u16(hi)),
                        vmovl_high_u16(hi),
                    ];
                    for k in 0..4 {
                        let s = vreinterpretq_s32_u32(starts[k]);
                        diffs[k] = vmulq_n_s32(s, radius as i32);
                        sums[k] = vmlaq_n_s32(initial, s, weight);
                    }
                    if NARROW {
                        small[0] = vreinterpretq_s16_u16(vmulq_n_u16(lo, radius as u16));
                        small[1] = vreinterpretq_s16_u16(vmulq_n_u16(hi, radius as u16));
                    }
                }
            }
            // Prime the other half of the first window before writing.
            let last = (w - 1 - r).min(0);
            for x in -r..last {
                let [a, b, c, d] = source.interior(x);
                let pixel = load_u8_rows_x4_wide::<CN>((a, b, c, d));
                update!(x, zero, at(x).read(), pixel);
            }
            for x in last..0 {
                update!(x, zero, at(x).read(), at_edge!(x));
            }

            let inner = source.first_tail();
            let mut x = 0;
            if CN == 1 {
                // One word per row holds four consecutive samples. Load
                // them all before any overlapping store at small radii.
                while x + 3 < inner {
                    let [a, b, c, d] = source.interior(x);
                    let v = vreinterpretq_u32_u8(load_u8_rows_x4::<4>((a, b, c, d)));
                    let mut out = vdupq_n_s32(0);
                    for i in 0..4 {
                        let u = x + i;
                        let shift = 8 * i as i32;
                        let pixel = vreinterpretq_u8_u32(vshlq_u32(v, vdupq_n_s32(-shift)));
                        let q = finish(sums[0]);
                        out = vorrq_s32(out, vshlq_s32(q, vdupq_n_s32(shift)));
                        update!(u, at(u - r).read(), at(u).read(), pixel);
                    }
                    let p = x as usize;
                    vst1q_lane_s32::<0>(row0.add(p).cast(), out);
                    vst1q_lane_s32::<1>(row1.add(p).cast(), out);
                    vst1q_lane_s32::<2>(row2.add(p).cast(), out);
                    vst1q_lane_s32::<3>(row3.add(p).cast(), out);
                    x += 4;
                }
            } else {
                // The bound leaves a third pixel after each RGB pair, so
                // the 8-byte loads stay in the row. We load both entering
                // pixels before storing. The next output replaces the two
                // surplus bytes of each RGB store.
                while x + 1 < inner {
                    let [a, b, c, d] = source.interior(x);
                    let mut ab = vld1q_lane_u64::<0>(a.cast(), vdupq_n_u64(0));
                    ab = vld1q_lane_u64::<1>(b.cast(), ab);
                    let mut cd = vld1q_lane_u64::<0>(c.cast(), vdupq_n_u64(0));
                    cd = vld1q_lane_u64::<1>(d.cast(), cd);
                    let p0 = vreinterpretq_u8_u32(vuzp1q_u32(
                        vreinterpretq_u32_u64(ab),
                        vreinterpretq_u32_u64(cd),
                    ));
                    let p1 = if CN == 3 {
                        vreinterpretq_u8_u32(vuzp1q_u32(
                            vreinterpretq_u32_u64(vshrq_n_u64::<24>(ab)),
                            vreinterpretq_u32_u64(vshrq_n_u64::<24>(cd)),
                        ))
                    } else {
                        vreinterpretq_u8_u32(vuzp2q_u32(
                            vreinterpretq_u32_u64(ab),
                            vreinterpretq_u32_u64(cd),
                        ))
                    };
                    let narrow = |sums: [int32x4_t; 4]| {
                        let a =
                            vcombine_s16(vmovn_s32(finish(sums[0])), vmovn_s32(finish(sums[1])));
                        let b =
                            vcombine_s16(vmovn_s32(finish(sums[2])), vmovn_s32(finish(sums[3])));
                        vreinterpretq_u32_s8(vcombine_s8(vmovn_s16(a), vmovn_s16(b)))
                    };
                    let q0 = narrow(sums);
                    update!(x, at(x - r).read(), at(x).read(), p0);
                    let q1 = narrow(sums);
                    update!(x + 1, at(x + 1 - r).read(), at(x + 1).read(), p1);
                    let merge = |v| {
                        let v = vreinterpretq_u64_u32(v);
                        if CN == 3 {
                            vsliq_n_u64::<24>(v, vshrq_n_u64::<32>(v))
                        } else {
                            v
                        }
                    };
                    let a = merge(vzip1q_u32(q0, q1));
                    let b = merge(vzip2q_u32(q0, q1));
                    let p = x as usize * CN;
                    vst1q_lane_u64::<0>(row0.add(p).cast(), a);
                    vst1q_lane_u64::<1>(row1.add(p).cast(), a);
                    vst1q_lane_u64::<0>(row2.add(p).cast(), b);
                    vst1q_lane_u64::<1>(row3.add(p).cast(), b);
                    x += 2;
                }
            }
            for x in x..inner {
                let [a, b, c, d] = source.interior(x);
                let pixel = load_u8_rows_x4_wide::<CN>((a, b, c, d));
                emit!(x, store_u8_rows_x4_wide);
                update!(x, at(x - r).read(), at(x).read(), pixel);
            }
            // Original samples for wrapping and reflection were saved
            // before the first write. For Clamp, load the last pixel once
            // before a wide RGB store can touch its first byte.
            if crate::fast_gaussian::reads_far_side(edge_mode) {
                for x in inner..w - 1 {
                    emit!(x, store_u8_rows_x4_wide);
                    update!(x, at(x - r).read(), at(x).read(), at_edge!(x));
                }
            } else {
                let last = at_edge!(inner);
                for x in inner..w - 1 {
                    emit!(x, store_u8_rows_x4_wide);
                    update!(x, at(x - r).read(), at(x).read(), last);
                }
            }
            emit!(w - 1, store_u8_rows_x4);
            y += 4;
        }

        for y in y..end {
            let source = tail.rows::<1>(bytes, stride, y);
            let mut diff = vdupq_n_s32(0);
            let mut sum = initial;
            let row = bytes.get_ptr(y as usize * stride as usize);
            for x in -2 * r..w {
                if x >= 0 {
                    let q = vreinterpretq_u32_s32(finish(sum));
                    let half = vqmovn_u32(q);
                    let pixel = vqmovn_u16(vcombine_u16(half, half));
                    store_u8x8_m4::<CN>(row.add(x as usize * CN), pixel);
                    let center = vreinterpretq_s32_u8(at(x).read());
                    let leaving = vreinterpretq_s32_u8(at(x - r).read());
                    diff = vaddq_s32(diff, vsubq_s32(leaving, vaddq_s32(center, center)));
                } else if x + r >= 0 {
                    let center = vreinterpretq_s32_u8(at(x).read());
                    diff = vsubq_s32(diff, vshlq_n_s32::<1>(center));
                }
                let ([src], _) = source.edge(x);
                let entering = load_u8_s32_fast::<CN>(src);
                diff = vaddq_s32(diff, entering);
                sum = vaddq_s32(sum, diff);
                at(x + r).write(vreinterpretq_u8_s32(entering));
            }
        }
    }
}
