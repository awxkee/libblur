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
use crate::fast_gaussian_next::{U8_SIGNED_RADIUS, U8_UNSIGNED_RADIUS};
use crate::fast_gaussian_next_rows::ClampedStart;
use crate::fast_gaussian_rows::HorizontalTail;
use crate::neon::{
    load_u8_rows_x4, load_u8_rows_x4_wide, load_u8_s32_fast, store_u8_rows_x4,
    store_u8_rows_x4_wide, store_u8x8_m4, vdivq_s32,
};
use crate::reciprocal::{FULL, SHORT, SHORT_UNSHIFTED, SumDivider, UNSIGNED};
use crate::unsafe_slice::UnsafeSlice;
use std::arch::aarch64::*;

pub(crate) fn fgn_horizontal_pass_neon_u8<const CN: usize>(
    bytes: &UnsafeSlice<u8>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    const {
        assert!(matches!(CN, 1 | 3 | 4));
    }
    debug_assert!((2..=U8_UNSIGNED_RADIUS).contains(&radius));
    let (by, bias) = SumDivider::for_cube(radius, 255);
    let pass = if radius > U8_SIGNED_RADIUS {
        rows::<CN, UNSIGNED>
    } else if !by.has_high {
        rows::<CN, FULL>
    } else if by.high_shift == 0 {
        rows::<CN, SHORT_UNSHIFTED>
    } else {
        rows::<CN, SHORT>
    };
    pass(
        bytes,
        stride,
        width,
        radius,
        start,
        end.min(height),
        edge_mode,
        by,
        bias,
    );
}

fn rows<const CN: usize, const FORM: u8>(
    bytes: &UnsafeSlice<u8>,
    stride: u32,
    width: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
    by: SumDivider,
    bias: i32,
) {
    // The worker owns start..end. Three radii of packed pixels are live
    // in the ring, at most 768 slots. Each step writes slot x+2r.
    unsafe {
        let (r, w) = (radius as i64, width as i64);
        let ahead = 3 * r / 2;
        let clamped = ClampedStart::new(r, edge_mode);
        let initial = vdupq_n_s32(bias);
        let zero = vdupq_n_u8(0);
        let mut buffer = [zero; 1024];
        let ring = buffer.as_mut_ptr();
        let at = |x: i64| ring.add((x & 1023) as usize);
        let finish = |v| vdivq_s32::<FORM>(v, by);
        let mut tail = HorizontalTail::<CN>::new(width, ahead as u32, edge_mode, 4);
        let mut y = start;
        while end.saturating_sub(y) >= 4 {
            let source = tail.rows::<4>(bytes, stride, y);
            let [row0, row1, row2, row3] =
                std::array::from_fn(|k| bytes.get_ptr((y as usize + k) * stride as usize));
            let mut diffs = [vdupq_n_s32(0); 4];
            let mut ders = [vdupq_n_s32(0); 4];
            let mut sums = [initial; 4];

            // entering - leaving + 3 * (center - ahead) is within ±1020.
            // Form it in i16 before widening. The running values need
            // 32 bits, with sums interpreted as unsigned from radius 204.
            macro_rules! update {
                ($x:expr, $pixel:expr) => {
                    update!(
                        $x,
                        at($x - r).read(),
                        at($x).read(),
                        at($x + r).read(),
                        $pixel
                    )
                };
                ($x:expr, $behind:expr, $center:expr, $ahead:expr, $pixel:expr) => {{
                    let (a, b, c, d) = ($behind, $center, $ahead, $pixel);
                    if CN == 1 {
                        let sample = vandq_s32(vreinterpretq_s32_u8(d), vdupq_n_s32(255));
                        at($x + 2 * r).write(vreinterpretq_u8_s32(sample));
                        let sides = vsubq_s32(sample, vreinterpretq_s32_u8(a));
                        let middle = vsubq_s32(vreinterpretq_s32_u8(b), vreinterpretq_s32_u8(c));
                        let change = vmlaq_n_s32(sides, middle, 3);
                        diffs[0] = vaddq_s32(diffs[0], change);
                        ders[0] = vaddq_s32(ders[0], diffs[0]);
                        sums[0] = vaddq_s32(sums[0], ders[0]);
                    } else {
                        at($x + 2 * r).write(d);
                        let lo = vreinterpretq_s16_u16(vmlaq_n_u16(
                            vsubl_u8(vget_low_u8(d), vget_low_u8(a)),
                            vsubl_u8(vget_low_u8(b), vget_low_u8(c)),
                            3,
                        ));
                        let hi = vreinterpretq_s16_u16(vmlaq_n_u16(
                            vsubl_high_u8(d, a),
                            vsubl_high_u8(b, c),
                            3,
                        ));
                        diffs[0] = vaddw_s16(diffs[0], vget_low_s16(lo));
                        diffs[1] = vaddw_high_s16(diffs[1], lo);
                        diffs[2] = vaddw_s16(diffs[2], vget_low_s16(hi));
                        diffs[3] = vaddw_high_s16(diffs[3], hi);
                        for k in 0..4 {
                            ders[k] = vaddq_s32(ders[k], diffs[k]);
                            sums[k] = vaddq_s32(sums[k], ders[k]);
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

            let mut begin = -3 * r;
            if let Some(seed) = clamped {
                let first = at_edge!(begin);
                for x in -r..-r + seed.steps as i64 {
                    at(x).write(first);
                }
                let samples = if CN == 1 {
                    [vreinterpretq_s32_u8(first); 4]
                } else {
                    let lo = vmovl_u8(vget_low_u8(first));
                    let hi = vmovl_high_u8(first);
                    [
                        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo))),
                        vreinterpretq_s32_u32(vmovl_high_u16(lo)),
                        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi))),
                        vreinterpretq_s32_u32(vmovl_high_u16(hi)),
                    ]
                };
                for k in 0..4 {
                    diffs[k] = vmulq_n_s32(samples[k], seed.dif);
                    ders[k] = vmulq_n_s32(samples[k], seed.der);
                    sums[k] = vmlaq_n_s32(initial, samples[k], seed.sum);
                }
                begin += seed.steps as i64;
            }
            // Missing taps are zero until their samples have entered.
            for x in begin..0 {
                let b = if x >= -r { at(x).read() } else { zero };
                let c = if x >= -2 * r { at(x + r).read() } else { zero };
                update!(x, zero, b, c, at_edge!(x));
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
                        update!(u, pixel);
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
                    update!(x, p0);
                    let q1 = narrow(sums);
                    update!(x + 1, p1);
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
                update!(x, pixel);
            }
            // Original samples for wrapping and reflection were saved
            // before the first write. For Clamp, load the last pixel once
            // before a wide RGB store can touch its first byte.
            if crate::fast_gaussian::reads_far_side(edge_mode) {
                for x in inner..w - 1 {
                    emit!(x, store_u8_rows_x4_wide);
                    update!(x, at_edge!(x));
                }
            } else {
                let last = at_edge!(inner);
                for x in inner..w - 1 {
                    emit!(x, store_u8_rows_x4_wide);
                    update!(x, last);
                }
            }
            emit!(w - 1, store_u8_rows_x4);
            y += 4;
        }

        // A final group of fewer than four rows uses one lane per
        // channel. Reuse the same ring, storing a widened pixel per slot.
        for y in y..end {
            let source = tail.rows::<1>(bytes, stride, y);
            let row = bytes.get_ptr(y as usize * stride as usize);
            let mut dif = vdupq_n_s32(0);
            let mut der = vdupq_n_s32(0);
            let mut sum = initial;
            for x in -3 * r..w {
                if x >= 0 {
                    let half = vqmovun_s32(finish(sum));
                    let pixel = vqmovn_u16(vcombine_u16(half, half));
                    store_u8x8_m4::<CN>(row.add(x as usize * CN), pixel);
                    if x + 1 == w {
                        break;
                    }
                    dif = vsubq_s32(dif, vreinterpretq_s32_u8(at(x - r).read()));
                }
                if x >= -r {
                    dif = vmlaq_n_s32(dif, vreinterpretq_s32_u8(at(x).read()), 3);
                }
                if x >= -2 * r {
                    dif = vmlaq_n_s32(dif, vreinterpretq_s32_u8(at(x + r).read()), -3);
                }
                let ([src], _) = source.edge(x);
                let pixel = load_u8_s32_fast::<CN>(src);
                at(x + 2 * r).write(vreinterpretq_u8_s32(pixel));
                dif = vaddq_s32(dif, pixel);
                der = vaddq_s32(der, dif);
                sum = vaddq_s32(sum, der);
            }
        }
    }
}
