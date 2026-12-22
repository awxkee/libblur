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
use crate::edge_mode::clamp_edge;
use crate::neon::fast_gaussian::NeonI32x4;
use crate::neon::{
    load_u8_rows_x4, load_u8_rows_x4_wide, load_u8_s32_fast, load_u8_s32_fast_wide,
    store_u8_rows_x4, store_u8_rows_x4_wide, store_u8_s32_x5, store_u8_s32_x5_wide, store_u8x8_m4,
};
use crate::unsafe_slice::UnsafeSlice;
use crate::util::ScratchBuffer;
use std::arch::aarch64::*;

pub(crate) fn fg_horizontal_pass_neon_u8_rdm<const CN: usize>(
    slice: &UnsafeSlice<u8>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    unsafe {
        fg_horizontal_pass_neon_rdm::<CN>(
            slice, stride, width, height, radius, start, end, edge_mode,
        );
    }
}

#[target_feature(enable = "rdm")]
fn fg_horizontal_pass_neon_rdm<const CN: usize>(
    bytes: &UnsafeSlice<u8>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    unsafe {
        let mut buffer = ScratchBuffer::<[NeonI32x4; 5], 1024>::new(1024);
        let buffer = buffer.as_mut_slice();

        let initial_sum = ((radius * radius) >> 1) as i32;

        let radius_64 = radius as i64;
        let width_wide = width as i64;

        const Q: f64 = ((1i64 << 31i64) - 1) as f64;
        let weight = Q / (radius as f64 * radius as f64);
        let v_weight = vdupq_n_s32(weight as i32);

        let mut yy = start;

        // Narrow path: one pixel from each of 4 rows is packed into a single u8 vector,
        // the ring keeps those raw bytes, `diffs` is i16 (at most 255 * radius in
        // magnitude, so this holds for radius <= 128) and only `summs` is 32-bit.
        // Bit-exact with the 32-bit loops below.
        if radius <= 128 {
            let ring = buffer.as_mut_ptr() as *mut u8;
            let v_initial = vdupq_n_s32(initial_sum);
            let start_x = 0 - 2 * radius_64;
            let last = (width_wide - 1) as usize;

            while yy + 4 <= height.min(end) {
                let mut diffs_lo = vdupq_n_u16(0);
                let mut diffs_hi = vdupq_n_u16(0);

                let mut summs0 = v_initial;
                let mut summs1 = v_initial;
                let mut summs2 = v_initial;
                let mut summs3 = v_initial;

                let current_y0 = ((yy as i64) * (stride as i64)) as usize;
                let current_y1 = ((yy as i64 + 1) * (stride as i64)) as usize;
                let current_y2 = ((yy as i64 + 2) * (stride as i64)) as usize;
                let current_y3 = ((yy as i64 + 3) * (stride as i64)) as usize;

                // Writes output pixel `$x` of each row with `$store` and takes it
                // out of the window.
                macro_rules! emit {
                    ($x:expr, $store:ident) => {{
                        let current_px = $x as usize * CN;

                        let p0 = vqrdmulhq_s32(summs0, v_weight);
                        let p1 = vqrdmulhq_s32(summs1, v_weight);
                        let p2 = vqrdmulhq_s32(summs2, v_weight);
                        let p3 = vqrdmulhq_s32(summs3, v_weight);

                        $store::<CN>(
                            (
                                bytes.get_ptr(current_y0 + current_px),
                                bytes.get_ptr(current_y1 + current_px),
                                bytes.get_ptr(current_y2 + current_px),
                                bytes.get_ptr(current_y3 + current_px),
                            ),
                            int32x4x4_t(p0, p1, p2, p3),
                        );

                        let d_stored = vld1q_u8(ring.add(($x & 1023) as usize * 16));
                        let a_stored = vld1q_u8(ring.add((($x - radius_64) & 1023) as usize * 16));

                        diffs_lo = vsubq_u16(
                            vaddw_u8(diffs_lo, vget_low_u8(a_stored)),
                            vshll_n_u8::<1>(vget_low_u8(d_stored)),
                        );
                        diffs_hi = vsubq_u16(
                            vaddw_high_u8(diffs_hi, a_stored),
                            vshll_high_n_u8::<1>(d_stored),
                        );
                    }};
                }

                // Brings pixel `$px` of each row into the window at step `$x`, read
                // with `$load`.
                macro_rules! enter {
                    ($x:expr, $px:expr, $load:ident) => {{
                        let next_row_px = $px * CN;

                        let pixel_color = $load::<CN>((
                            bytes.get_ptr(current_y0 + next_row_px),
                            bytes.get_ptr(current_y1 + next_row_px),
                            bytes.get_ptr(current_y2 + next_row_px),
                            bytes.get_ptr(current_y3 + next_row_px),
                        ));
                        vst1q_u8(
                            ring.add((($x + radius_64) & 1023) as usize * 16),
                            pixel_color,
                        );

                        diffs_lo = vaddw_u8(diffs_lo, vget_low_u8(pixel_color));
                        diffs_hi = vaddw_high_u8(diffs_hi, pixel_color);

                        let s_lo = vreinterpretq_s16_u16(diffs_lo);
                        let s_hi = vreinterpretq_s16_u16(diffs_hi);

                        summs0 = vaddw_s16(summs0, vget_low_s16(s_lo));
                        summs1 = vaddw_high_s16(summs1, s_lo);
                        summs2 = vaddw_s16(summs2, vget_low_s16(s_hi));
                        summs3 = vaddw_high_s16(summs3, s_hi);
                    }};
                }

                // Brings in the pixel the edge mode picks for step `$x`: 4 bytes at a
                // time unless it is the last pixel of its row.
                macro_rules! enter_at_edge {
                    ($x:expr) => {{
                        let next_row_x = clamp_edge!(edge_mode, $x + radius_64, 0, width_wide);
                        if next_row_x < last {
                            enter!($x, next_row_x, load_u8_rows_x4_wide);
                        } else {
                            enter!($x, next_row_x, load_u8_rows_x4);
                        }
                    }};
                }

                // the window fills up: nothing is written yet
                for x in start_x..0 {
                    if x + radius_64 >= 0 {
                        let stored = vld1q_u8(ring.add((x & 1023) as usize * 16));
                        diffs_lo = vsubq_u16(diffs_lo, vshll_n_u8::<1>(vget_low_u8(stored)));
                        diffs_hi = vsubq_u16(diffs_hi, vshll_high_n_u8::<1>(stored));
                    }
                    enter_at_edge!(x);
                }

                // The pixel coming in lies inside the row and is not its last one, so
                // no edge mode is involved and a 3 channel row is read and written 4
                // bytes at a time: the 4th byte read is ignored, and the 4th byte
                // written is the next pixel's first one, which is written next. That
                // byte must not be the one read in the same step, which it is at
                // radius 1.
                let inner = if radius >= 2 {
                    (width_wide - 1 - radius_64).max(0)
                } else {
                    0
                };
                for x in 0..inner {
                    emit!(x, store_u8_rows_x4_wide);
                    enter!(x, (x + radius_64) as usize, load_u8_rows_x4_wide);
                }

                // the window has reached the row's end
                for x in inner..width_wide {
                    emit!(x, store_u8_rows_x4);
                    enter_at_edge!(x);
                }

                yy += 4;
            }
        }

        while yy + 5 <= height.min(end) {
            let mut diffs0 = vdupq_n_s32(0);
            let mut diffs1 = vdupq_n_s32(0);
            let mut diffs2 = vdupq_n_s32(0);
            let mut diffs3 = vdupq_n_s32(0);
            let mut diffs4 = vdupq_n_s32(0);

            let mut summs0 = vdupq_n_s32(initial_sum);
            let mut summs1 = vdupq_n_s32(initial_sum);
            let mut summs2 = vdupq_n_s32(initial_sum);
            let mut summs3 = vdupq_n_s32(initial_sum);
            let mut summs4 = vdupq_n_s32(initial_sum);

            let current_y0 = ((yy as i64) * (stride as i64)) as usize;
            let current_y1 = ((yy as i64 + 1) * (stride as i64)) as usize;
            let current_y2 = ((yy as i64 + 2) * (stride as i64)) as usize;
            let current_y3 = ((yy as i64 + 3) * (stride as i64)) as usize;
            let current_y4 = ((yy as i64 + 4) * (stride as i64)) as usize;

            let start_x = 0 - 2 * radius_64;
            // Writes output pixel `$x` of each row with `$store` and takes it out of
            // the window.
            macro_rules! emit {
                ($x:expr, $store:ident) => {{
                    let current_px = $x as usize * CN;

                    let prepared_px0 = vqrdmulhq_s32(summs0, v_weight);
                    let prepared_px1 = vqrdmulhq_s32(summs1, v_weight);
                    let prepared_px2 = vqrdmulhq_s32(summs2, v_weight);
                    let prepared_px3 = vqrdmulhq_s32(summs3, v_weight);
                    let prepared_px4 = vqrdmulhq_s32(summs4, v_weight);

                    let dst_ptr0 = bytes.get_ptr(current_y0 + current_px);
                    let dst_ptr1 = bytes.get_ptr(current_y1 + current_px);
                    let dst_ptr2 = bytes.get_ptr(current_y2 + current_px);
                    let dst_ptr3 = bytes.get_ptr(current_y3 + current_px);
                    let dst_ptr4 = bytes.get_ptr(current_y4 + current_px);

                    $store::<CN>(
                        (dst_ptr0, dst_ptr1, dst_ptr2, dst_ptr3, dst_ptr4),
                        int32x4x4_t(prepared_px0, prepared_px1, prepared_px2, prepared_px3),
                        prepared_px4,
                    );

                    let arr_index = (($x - radius_64) & 1023) as usize;
                    let d_arr_index = ($x & 1023) as usize;

                    let da_b = buffer.get_unchecked(d_arr_index);
                    let da = buffer.get_unchecked(arr_index);

                    let d_stored0 = vld1q_s32(da_b.as_ptr().cast());
                    let d_stored1 = vld1q_s32(da_b[1..].as_ptr().cast());
                    let d_stored2 = vld1q_s32(da_b[2..].as_ptr().cast());
                    let d_stored3 = vld1q_s32(da_b[3..].as_ptr().cast());
                    let d_stored4 = vld1q_s32(da_b[4..].as_ptr().cast());

                    let a_stored0 = vld1q_s32(da.as_ptr().cast());
                    let a_stored1 = vld1q_s32(da[1..].as_ptr().cast());
                    let a_stored2 = vld1q_s32(da[2..].as_ptr().cast());
                    let a_stored3 = vld1q_s32(da[3..].as_ptr().cast());
                    let a_stored4 = vld1q_s32(da[4..].as_ptr().cast());

                    diffs0 = vaddq_s32(
                        diffs0,
                        vsubq_s32(a_stored0, vaddq_s32(d_stored0, d_stored0)),
                    );
                    diffs1 = vaddq_s32(
                        diffs1,
                        vsubq_s32(a_stored1, vaddq_s32(d_stored1, d_stored1)),
                    );
                    diffs2 = vaddq_s32(
                        diffs2,
                        vsubq_s32(a_stored2, vaddq_s32(d_stored2, d_stored2)),
                    );
                    diffs3 = vaddq_s32(
                        diffs3,
                        vsubq_s32(a_stored3, vaddq_s32(d_stored3, d_stored3)),
                    );
                    diffs4 = vaddq_s32(
                        diffs4,
                        vsubq_s32(a_stored4, vaddq_s32(d_stored4, d_stored4)),
                    );
                }};
            }

            // Brings pixel `$px` of each row into the window at step `$x`, read with
            // `$load`.
            macro_rules! enter {
                ($x:expr, $px:expr, $load:ident) => {{
                    let next_row_px = $px * CN;
                    let s_ptr0 = bytes.get_ptr(current_y0 + next_row_px);
                    let s_ptr1 = bytes.get_ptr(current_y1 + next_row_px);
                    let s_ptr2 = bytes.get_ptr(current_y2 + next_row_px);
                    let s_ptr3 = bytes.get_ptr(current_y3 + next_row_px);
                    let s_ptr4 = bytes.get_ptr(current_y4 + next_row_px);

                    let pixel_color0 = $load::<CN>(s_ptr0);
                    let pixel_color1 = $load::<CN>(s_ptr1);
                    let pixel_color2 = $load::<CN>(s_ptr2);
                    let pixel_color3 = $load::<CN>(s_ptr3);
                    let pixel_color4 = $load::<CN>(s_ptr4);

                    let arr_index = (($x + radius_64) & 1023) as usize;
                    let da = buffer.get_unchecked_mut(arr_index);

                    vst1q_s32(da.as_mut_ptr().cast(), pixel_color0);
                    vst1q_s32(da[1..].as_mut_ptr().cast(), pixel_color1);
                    vst1q_s32(da[2..].as_mut_ptr().cast(), pixel_color2);
                    vst1q_s32(da[3..].as_mut_ptr().cast(), pixel_color3);
                    vst1q_s32(da[4..].as_mut_ptr().cast(), pixel_color4);

                    diffs0 = vaddq_s32(diffs0, pixel_color0);
                    diffs1 = vaddq_s32(diffs1, pixel_color1);
                    diffs2 = vaddq_s32(diffs2, pixel_color2);
                    diffs3 = vaddq_s32(diffs3, pixel_color3);
                    diffs4 = vaddq_s32(diffs4, pixel_color4);

                    summs0 = vaddq_s32(summs0, diffs0);
                    summs1 = vaddq_s32(summs1, diffs1);
                    summs2 = vaddq_s32(summs2, diffs2);
                    summs3 = vaddq_s32(summs3, diffs3);
                    summs4 = vaddq_s32(summs4, diffs4);
                }};
            }

            // Brings in the pixel the edge mode picks for step `$x`: read wide unless
            // it is the last pixel of its row.
            macro_rules! enter_at_edge {
                ($x:expr) => {{
                    let next_row_x = clamp_edge!(edge_mode, $x + radius_64, 0, width_wide);
                    if next_row_x < (width_wide - 1) as usize {
                        enter!($x, next_row_x, load_u8_s32_fast_wide);
                    } else {
                        enter!($x, next_row_x, load_u8_s32_fast);
                    }
                }};
            }

            // the window fills up: nothing is written yet
            for x in start_x..0 {
                if x + radius_64 >= 0 {
                    let arr_index = (x & 1023) as usize;
                    let da = buffer.get_unchecked(arr_index);
                    let mut stored0 = vld1q_s32(da.as_ptr().cast());
                    let mut stored1 = vld1q_s32(da[1..].as_ptr().cast());
                    let mut stored2 = vld1q_s32(da[2..].as_ptr().cast());
                    let mut stored3 = vld1q_s32(da[3..].as_ptr().cast());
                    let mut stored4 = vld1q_s32(da[4..].as_ptr().cast());

                    stored0 = vshlq_n_s32::<1>(stored0);
                    stored1 = vshlq_n_s32::<1>(stored1);
                    stored2 = vshlq_n_s32::<1>(stored2);
                    stored3 = vshlq_n_s32::<1>(stored3);
                    stored4 = vshlq_n_s32::<1>(stored4);

                    diffs0 = vsubq_s32(diffs0, stored0);
                    diffs1 = vsubq_s32(diffs1, stored1);
                    diffs2 = vsubq_s32(diffs2, stored2);
                    diffs3 = vsubq_s32(diffs3, stored3);
                    diffs4 = vsubq_s32(diffs4, stored4);
                }
                enter_at_edge!(x);
            }

            // The pixel coming in lies inside the row and is not its last one, so no
            // edge mode is involved and a 3 channel pixel is read and written as 4
            // values: the 4th one read is ignored, and the 4th one written is the next
            // pixel's first, which is written next. It must not be the value read in
            // the same step, so the pixel coming in has to be at least 2 ahead.
            let ahead = radius_64;
            let inner = if ahead >= 2 {
                (width_wide - 1 - ahead).max(0)
            } else {
                0
            };
            for x in 0..inner {
                emit!(x, store_u8_s32_x5_wide);
                enter!(x, (x + ahead) as usize, load_u8_s32_fast_wide);
            }

            // the window has reached the row's end
            for x in inner..(width as i64) {
                emit!(x, store_u8_s32_x5);
                enter_at_edge!(x);
            }
            yy += 5;
        }

        for y in yy..height.min(end) {
            let mut diffs: int32x4_t = vdupq_n_s32(0);
            let mut summs: int32x4_t = vdupq_n_s32(initial_sum);

            let current_y = ((y as i64) * (stride as i64)) as usize;

            let start_x = 0 - 2 * radius_64;
            for x in start_x..(width as i64) {
                if x >= 0 {
                    let current_px = (x as u32 * CN as u32) as usize;

                    let prepared_px_s32 = vqrdmulhq_s32(summs, v_weight);
                    let prepared_u16 = vqmovun_s32(prepared_px_s32);
                    let prepared_u8 = vqmovn_u16(vcombine_u16(prepared_u16, prepared_u16));

                    let bytes_offset = current_y + current_px;
                    store_u8x8_m4::<CN>(bytes.get_ptr(bytes_offset), prepared_u8);

                    let arr_index = ((x - radius_64) & 1023) as usize;
                    let d_arr_index = (x & 1023) as usize;

                    let d_buf_ptr = buffer.get_unchecked(d_arr_index);
                    let d_stored = vld1q_s32(d_buf_ptr.as_ptr().cast());

                    let buf_ptr = buffer.get_unchecked(arr_index);
                    let a_stored = vld1q_s32(buf_ptr.as_ptr().cast());

                    diffs = vaddq_s32(diffs, vsubq_s32(a_stored, vaddq_s32(d_stored, d_stored)));
                } else if x + radius_64 >= 0 {
                    let arr_index = (x & 1023) as usize;
                    let buf_ptr = buffer.get_unchecked(arr_index);
                    let mut stored = vld1q_s32(buf_ptr.as_ptr().cast());
                    stored = vshlq_n_s32::<1>(stored);
                    diffs = vsubq_s32(diffs, stored);
                }

                let next_row_x = clamp_edge!(edge_mode, x + radius_64, 0, width_wide);
                let next_row_px = next_row_x * CN;

                let s_ptr = bytes.get_ptr(current_y + next_row_px);
                let pixel_color = load_u8_s32_fast::<CN>(s_ptr);

                let arr_index = ((x + radius_64) & 1023) as usize;
                let buf_ptr = buffer.get_unchecked_mut(arr_index);

                diffs = vaddq_s32(diffs, pixel_color);
                summs = vaddq_s32(summs, diffs);
                vst1q_s32(buf_ptr.as_mut_ptr().cast(), pixel_color);
            }
        }
    }
}
