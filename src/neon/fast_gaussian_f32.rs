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

use crate::neon::{load_f32_fast_wide, store_f32_wide};
use std::arch::aarch64::*;

use crate::EdgeMode;
use crate::edge_mode::clamp_edge;
use crate::neon::{load_f32_fast, store_f32};
use crate::unsafe_slice::UnsafeSlice;
use crate::util::{ScratchBuffer, fast_gaussian_ring};

#[repr(C, align(16))]
#[derive(Copy, Clone, Default)]
pub(crate) struct NeonF32x4(pub(crate) [f32; 4]);

pub(crate) fn fg_horizontal_pass_neon_f32<const CN: usize>(
    bytes: &UnsafeSlice<f32>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    unsafe {
        let (ring, mask) = fast_gaussian_ring(radius, 2);
        let mut buffer = ScratchBuffer::<[NeonF32x4; 4], 1024>::new(ring);
        let buffer = buffer.as_mut_slice();

        let radius_64 = radius as i64;
        let width_wide = width as i64;
        let weight = 1.0f32 / ((radius as f32) * (radius as f32));
        let f_weight = vdupq_n_f32(weight);

        let mut yy = start as usize;

        while yy + 4 <= height.min(end) as usize {
            let mut diffs0 = vdupq_n_f32(0f32);
            let mut diffs1 = vdupq_n_f32(0f32);
            let mut diffs2 = vdupq_n_f32(0f32);
            let mut diffs3 = vdupq_n_f32(0f32);

            let mut sums0 = vdupq_n_f32(0f32);
            let mut sums1 = vdupq_n_f32(0f32);
            let mut sums2 = vdupq_n_f32(0f32);
            let mut sums3 = vdupq_n_f32(0f32);

            let current_y0 = ((yy as i64) * (stride as i64)) as usize;
            let current_y1 = ((yy as i64 + 1) * (stride as i64)) as usize;
            let current_y2 = ((yy as i64 + 2) * (stride as i64)) as usize;
            let current_y3 = ((yy as i64 + 3) * (stride as i64)) as usize;

            let start_x = 0 - 2 * radius_64;
            // Writes output pixel `$x` of each row with `$store` and takes it out of
            // the window.
            macro_rules! emit {
                ($x:expr, $store:ident) => {{
                    let current_px = $x as usize * CN;

                    let prepared_px0 = vmulq_f32(sums0, f_weight);
                    let prepared_px1 = vmulq_f32(sums1, f_weight);
                    let prepared_px2 = vmulq_f32(sums2, f_weight);
                    let prepared_px3 = vmulq_f32(sums3, f_weight);

                    let dst_ptr0 = bytes.get_ptr(current_y0 + current_px);
                    let dst_ptr1 = bytes.get_ptr(current_y1 + current_px);
                    let dst_ptr2 = bytes.get_ptr(current_y2 + current_px);
                    let dst_ptr3 = bytes.get_ptr(current_y3 + current_px);

                    $store::<CN>(dst_ptr0, prepared_px0);
                    $store::<CN>(dst_ptr1, prepared_px1);
                    $store::<CN>(dst_ptr2, prepared_px2);
                    $store::<CN>(dst_ptr3, prepared_px3);

                    let arr_index = (($x - radius_64) & mask) as usize;
                    let d_arr_index = ($x & mask) as usize;
                    let da_b = buffer.get_unchecked(d_arr_index);
                    let da = buffer.get_unchecked(arr_index);

                    let d_s0 = vld1q_f32(da_b.as_ptr().cast());
                    let d_s1 = vld1q_f32(da_b[1..].as_ptr().cast());
                    let d_s2 = vld1q_f32(da_b[2..].as_ptr().cast());
                    let d_s3 = vld1q_f32(da_b[3..].as_ptr().cast());

                    let a_s0 = vld1q_f32(da.as_ptr().cast());
                    let a_s1 = vld1q_f32(da[1..].as_ptr().cast());
                    let a_s2 = vld1q_f32(da[2..].as_ptr().cast());
                    let a_s3 = vld1q_f32(da[3..].as_ptr().cast());

                    diffs0 = vaddq_f32(diffs0, vfmaq_n_f32(a_s0, d_s0, -2f32));
                    diffs1 = vaddq_f32(diffs1, vfmaq_n_f32(a_s1, d_s1, -2f32));
                    diffs2 = vaddq_f32(diffs2, vfmaq_n_f32(a_s2, d_s2, -2f32));
                    diffs3 = vaddq_f32(diffs3, vfmaq_n_f32(a_s3, d_s3, -2f32));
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

                    let px0 = $load::<CN>(s_ptr0);
                    let px1 = $load::<CN>(s_ptr1);
                    let px2 = $load::<CN>(s_ptr2);
                    let px3 = $load::<CN>(s_ptr3);

                    let arr_index = (($x + radius_64) & mask) as usize;
                    let da = buffer.get_unchecked_mut(arr_index);
                    vst1q_f32(da.as_mut_ptr().cast(), px0);
                    vst1q_f32(da[1..].as_mut_ptr().cast(), px1);
                    vst1q_f32(da[2..].as_mut_ptr().cast(), px2);
                    vst1q_f32(da[3..].as_mut_ptr().cast(), px3);

                    diffs0 = vaddq_f32(diffs0, px0);
                    diffs1 = vaddq_f32(diffs1, px1);
                    diffs2 = vaddq_f32(diffs2, px2);
                    diffs3 = vaddq_f32(diffs3, px3);

                    sums0 = vaddq_f32(sums0, diffs0);
                    sums1 = vaddq_f32(sums1, diffs1);
                    sums2 = vaddq_f32(sums2, diffs2);
                    sums3 = vaddq_f32(sums3, diffs3);
                }};
            }

            // Brings in the pixel the edge mode picks for step `$x`: read wide unless
            // it is the last pixel of its row.
            macro_rules! enter_at_edge {
                ($x:expr) => {{
                    let next_row_x = clamp_edge!(edge_mode, $x + radius_64, 0, width_wide);
                    if next_row_x < (width_wide - 1) as usize {
                        enter!($x, next_row_x, load_f32_fast_wide);
                    } else {
                        enter!($x, next_row_x, load_f32_fast);
                    }
                }};
            }

            // the window fills up: nothing is written yet
            for x in start_x..0 {
                if x + radius_64 >= 0 {
                    let arr_index = (x & mask) as usize;
                    let da = buffer.get_unchecked(arr_index);
                    let s0 = vld1q_f32(da.as_ptr().cast());
                    let s1 = vld1q_f32(da[1..].as_ptr().cast());
                    let s2 = vld1q_f32(da[2..].as_ptr().cast());
                    let s3 = vld1q_f32(da[3..].as_ptr().cast());

                    diffs0 = vfmaq_n_f32(diffs0, s0, -2f32);
                    diffs1 = vfmaq_n_f32(diffs1, s1, -2f32);
                    diffs2 = vfmaq_n_f32(diffs2, s2, -2f32);
                    diffs3 = vfmaq_n_f32(diffs3, s3, -2f32);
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
                emit!(x, store_f32_wide);
                enter!(x, (x + ahead) as usize, load_f32_fast_wide);
            }

            // the window has reached the row's end
            for x in inner..(width as i64) {
                emit!(x, store_f32);
                enter_at_edge!(x);
            }
            yy += 4;
        }

        for y in yy..height.min(end) as usize {
            let mut diffs = vdupq_n_f32(0f32);
            let mut summs = vdupq_n_f32(0f32);

            let current_y = ((y as i64) * (stride as i64)) as usize;

            let start_x = 0 - 2 * radius_64;
            for x in start_x..(width as i64) {
                if x >= 0 {
                    let current_px = x as usize * CN;

                    let prepared_px = vmulq_f32(summs, f_weight);

                    store_f32::<CN>(bytes.get_ptr(current_y + current_px), prepared_px);

                    let arr_index = ((x - radius_64) & mask) as usize;
                    let d_arr_index = (x & mask) as usize;

                    let d_buf_ptr = buffer.get_unchecked(d_arr_index);
                    let d_stored = vld1q_f32(d_buf_ptr.as_ptr().cast());

                    let buf_ptr = buffer.get_unchecked(arr_index);
                    let a_stored = vld1q_f32(buf_ptr.as_ptr().cast());

                    diffs = vaddq_f32(diffs, vfmaq_n_f32(a_stored, d_stored, -2f32));
                } else if x + radius_64 >= 0 {
                    let arr_index = (x & mask) as usize;
                    let buf_ptr = buffer.get_unchecked(arr_index);
                    let stored = vld1q_f32(buf_ptr.as_ptr().cast());
                    diffs = vfmaq_n_f32(diffs, stored, -2f32);
                }

                let next_row_y = y * (stride as usize);
                let next_row_x = clamp_edge!(edge_mode, x + radius_64, 0, width_wide);
                let next_row_px = next_row_x * CN;

                let s_ptr = bytes.get_ptr(next_row_y + next_row_px);
                let pixel_color = load_f32_fast::<CN>(s_ptr);

                let arr_index = ((x + radius_64) & mask) as usize;
                let buf_ptr = buffer.get_unchecked_mut(arr_index);

                diffs = vaddq_f32(diffs, pixel_color);
                summs = vaddq_f32(summs, diffs);
                vst1q_f32(buf_ptr.as_mut_ptr().cast(), pixel_color);
            }
        }
    }
}
