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
use crate::sse::fast_gaussian::SseI32x4;
use crate::sse::utils::load_u16_s32_fast;
use crate::sse::{_mm_mul_by_3_epi32, store_u16_u32};
use crate::sse::{load_u16_s32_fast_wide, store_u16_u32_wide};
use crate::unsafe_slice::UnsafeSlice;
use crate::util::ScratchBuffer;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub(crate) fn fgn_horizontal_pass_sse_u16<const CHANNELS_COUNT: usize>(
    bytes: &UnsafeSlice<u16>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    unsafe {
        use crate::reciprocal::{FULL, SHORT, SumDivider};
        // picked once for the pass: the loops are compiled for each form
        if SumDivider::for_cube(radius, 65535).0.has_float {
            fgn_horizontal_pass_sse_u16_def::<CHANNELS_COUNT, SHORT>(
                bytes, stride, width, height, radius, start, end, edge_mode,
            );
        } else {
            fgn_horizontal_pass_sse_u16_def::<CHANNELS_COUNT, FULL>(
                bytes, stride, width, height, radius, start, end, edge_mode,
            );
        }
    }
}

#[target_feature(enable = "sse4.1")]
fn fgn_horizontal_pass_sse_u16_def<const CN: usize, const FORM: u8>(
    bytes: &UnsafeSlice<u16>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    fgn_horizontal_pass_sse_u16_impl::<CN, FORM>(
        bytes, stride, width, height, radius, start, end, edge_mode,
    );
}

#[inline(always)]
fn fgn_horizontal_pass_sse_u16_impl<const CN: usize, const FORM: u8>(
    bytes: &UnsafeSlice<u16>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    unsafe {
        let mut buffer = ScratchBuffer::<[SseI32x4; 4], 1024>::new(1024);
        let buffer = buffer.as_mut_slice();

        let width_wide = width as i64;

        let radius_64 = radius as i64;
        let (by, initial) = crate::reciprocal::SumDivider::for_cube(radius, 65535);
        // the sums start from half of what the weights add up to, which makes
        // the division a rounding to the nearest
        let half = _mm_set1_epi32(initial);

        let mut yy = start;

        while yy + 4 <= height.min(end) {
            let mut diffs0 = _mm_setzero_si128();
            let mut diffs1 = _mm_setzero_si128();
            let mut diffs2 = _mm_setzero_si128();
            let mut diffs3 = _mm_setzero_si128();

            let mut ders0 = _mm_setzero_si128();
            let mut ders1 = _mm_setzero_si128();
            let mut ders2 = _mm_setzero_si128();
            let mut ders3 = _mm_setzero_si128();

            let mut summs0 = half;
            let mut summs1 = half;
            let mut summs2 = half;
            let mut summs3 = half;

            let current_y0 = ((yy as i64) * (stride as i64)) as usize;
            let current_y1 = ((yy as i64 + 1) * (stride as i64)) as usize;
            let current_y2 = ((yy as i64 + 2) * (stride as i64)) as usize;
            let current_y3 = ((yy as i64 + 3) * (stride as i64)) as usize;

            // Writes output pixel `$x` of each row with `$store` and takes it out of
            // the window.
            macro_rules! emit {
                ($x:expr, $store:ident) => {{
                    let current_px = $x as usize * CN;

                    let prepared_px0 = crate::sse::_mm_div_epi32::<FORM>(summs0, by);
                    let prepared_px1 = crate::sse::_mm_div_epi32::<FORM>(summs1, by);
                    let prepared_px2 = crate::sse::_mm_div_epi32::<FORM>(summs2, by);
                    let prepared_px3 = crate::sse::_mm_div_epi32::<FORM>(summs3, by);

                    let dst_ptr0 = bytes.get_ptr(current_y0 + current_px);
                    let dst_ptr1 = bytes.get_ptr(current_y1 + current_px);
                    let dst_ptr2 = bytes.get_ptr(current_y2 + current_px);
                    let dst_ptr3 = bytes.get_ptr(current_y3 + current_px);

                    $store::<CN>(dst_ptr0, prepared_px0);
                    $store::<CN>(dst_ptr1, prepared_px1);
                    $store::<CN>(dst_ptr2, prepared_px2);
                    $store::<CN>(dst_ptr3, prepared_px3);

                    let d_arr_index_1 = (($x + radius_64) & 1023) as usize;
                    let d_arr_index_2 = (($x - radius_64) & 1023) as usize;
                    let d_arr_index = ($x & 1023) as usize;
                    let da_b = buffer.get_unchecked(d_arr_index);
                    let da_b1 = buffer.get_unchecked(d_arr_index_1);
                    let da_b2 = buffer.get_unchecked(d_arr_index_2);

                    let stored0 = _mm_load_si128(da_b.as_ptr().cast());
                    let stored1 = _mm_load_si128(da_b[1..].as_ptr().cast());
                    let stored2 = _mm_load_si128(da_b[2..].as_ptr().cast());
                    let stored3 = _mm_load_si128(da_b[3..].as_ptr().cast());

                    let stored_10 = _mm_load_si128(da_b1.as_ptr().cast());
                    let stored_11 = _mm_load_si128(da_b1[1..].as_ptr().cast());
                    let stored_12 = _mm_load_si128(da_b1[2..].as_ptr().cast());
                    let stored_13 = _mm_load_si128(da_b1[3..].as_ptr().cast());

                    let j0 = _mm_sub_epi32(stored0, stored_10);
                    let j1 = _mm_sub_epi32(stored1, stored_11);
                    let j2 = _mm_sub_epi32(stored2, stored_12);
                    let j3 = _mm_sub_epi32(stored3, stored_13);

                    let stored_20 = _mm_load_si128(da_b2.as_ptr().cast());
                    let stored_21 = _mm_load_si128(da_b2[1..].as_ptr().cast());
                    let stored_22 = _mm_load_si128(da_b2[2..].as_ptr().cast());
                    let stored_23 = _mm_load_si128(da_b2[3..].as_ptr().cast());

                    let k0 = _mm_mul_by_3_epi32(j0);
                    let k1 = _mm_mul_by_3_epi32(j1);
                    let k2 = _mm_mul_by_3_epi32(j2);
                    let k3 = _mm_mul_by_3_epi32(j3);

                    let new_diff0 = _mm_sub_epi32(k0, stored_20);
                    let new_diff1 = _mm_sub_epi32(k1, stored_21);
                    let new_diff2 = _mm_sub_epi32(k2, stored_22);
                    let new_diff3 = _mm_sub_epi32(k3, stored_23);

                    diffs0 = _mm_add_epi32(diffs0, new_diff0);
                    diffs1 = _mm_add_epi32(diffs1, new_diff1);
                    diffs2 = _mm_add_epi32(diffs2, new_diff2);
                    diffs3 = _mm_add_epi32(diffs3, new_diff3);
                }};
            }

            // Brings pixel `$px` of each row into the window at step `$x`, read with
            // `$load`.
            macro_rules! enter {
                ($x:expr, $px:expr, $load:ident) => {{
                    let next_row_px = $px * CN;
                    let pixel_color0 = $load::<CN>(bytes.get_ptr(current_y0 + next_row_px));
                    let pixel_color1 = $load::<CN>(bytes.get_ptr(current_y1 + next_row_px));
                    let pixel_color2 = $load::<CN>(bytes.get_ptr(current_y2 + next_row_px));
                    let pixel_color3 = $load::<CN>(bytes.get_ptr(current_y3 + next_row_px));

                    let arr_index = (($x + 2 * radius_64) & 1023) as usize;
                    let da_b = buffer.get_unchecked_mut(arr_index);

                    diffs0 = _mm_add_epi32(diffs0, pixel_color0);
                    diffs1 = _mm_add_epi32(diffs1, pixel_color1);
                    diffs2 = _mm_add_epi32(diffs2, pixel_color2);
                    diffs3 = _mm_add_epi32(diffs3, pixel_color3);

                    _mm_store_si128(da_b.as_mut_ptr().cast(), pixel_color0);
                    _mm_store_si128(da_b[1..].as_mut_ptr().cast(), pixel_color1);
                    _mm_store_si128(da_b[2..].as_mut_ptr().cast(), pixel_color2);
                    _mm_store_si128(da_b[3..].as_mut_ptr().cast(), pixel_color3);

                    ders0 = _mm_add_epi32(ders0, diffs0);
                    ders1 = _mm_add_epi32(ders1, diffs1);
                    ders2 = _mm_add_epi32(ders2, diffs2);
                    ders3 = _mm_add_epi32(ders3, diffs3);

                    summs0 = _mm_add_epi32(summs0, ders0);
                    summs1 = _mm_add_epi32(summs1, ders1);
                    summs2 = _mm_add_epi32(summs2, ders2);
                    summs3 = _mm_add_epi32(summs3, ders3);
                }};
            }

            // Brings in the pixel the edge mode picks for step `$x`: read wide unless
            // it is the last pixel of its row.
            macro_rules! enter_at_edge {
                ($x:expr) => {{
                    let next_row_x = clamp_edge!(edge_mode, $x + 3 * radius_64 / 2, 0, width_wide);
                    if next_row_x < (width_wide - 1) as usize {
                        enter!($x, next_row_x, load_u16_s32_fast_wide);
                    } else {
                        enter!($x, next_row_x, load_u16_s32_fast);
                    }
                }};
            }

            // the window fills up: nothing is written yet
            for x in (0 - 3 * radius_64)..0 {
                if x + radius_64 >= 0 {
                    let arr_index = (x & 1023) as usize;
                    let arr_index_1 = ((x + radius_64) & 1023) as usize;

                    let da_b = buffer.get_unchecked(arr_index);
                    let da_b1 = buffer.get_unchecked(arr_index_1);

                    let stored0 = _mm_load_si128(da_b.as_ptr().cast());
                    let stored1 = _mm_load_si128(da_b[1..].as_ptr().cast());
                    let stored2 = _mm_load_si128(da_b[2..].as_ptr().cast());
                    let stored3 = _mm_load_si128(da_b[3..].as_ptr().cast());

                    let stored_10 = _mm_load_si128(da_b1.as_ptr().cast());
                    let stored_11 = _mm_load_si128(da_b1[1..].as_ptr().cast());
                    let stored_12 = _mm_load_si128(da_b1[2..].as_ptr().cast());
                    let stored_13 = _mm_load_si128(da_b1[3..].as_ptr().cast());

                    let new_diff0 = _mm_mul_by_3_epi32(_mm_sub_epi32(stored0, stored_10));
                    let new_diff1 = _mm_mul_by_3_epi32(_mm_sub_epi32(stored1, stored_11));
                    let new_diff2 = _mm_mul_by_3_epi32(_mm_sub_epi32(stored2, stored_12));
                    let new_diff3 = _mm_mul_by_3_epi32(_mm_sub_epi32(stored3, stored_13));

                    diffs0 = _mm_add_epi32(diffs0, new_diff0);
                    diffs1 = _mm_add_epi32(diffs1, new_diff1);
                    diffs2 = _mm_add_epi32(diffs2, new_diff2);
                    diffs3 = _mm_add_epi32(diffs3, new_diff3);
                } else if x + 2 * radius_64 >= 0 {
                    let arr_index = ((x + radius_64) & 1023) as usize;
                    let da_b = buffer.get_unchecked(arr_index);

                    let stored0 = _mm_load_si128(da_b.as_ptr().cast());
                    let stored1 = _mm_load_si128(da_b[1..].as_ptr().cast());
                    let stored2 = _mm_load_si128(da_b[2..].as_ptr().cast());
                    let stored3 = _mm_load_si128(da_b[3..].as_ptr().cast());

                    diffs0 = _mm_sub_epi32(diffs0, _mm_mul_by_3_epi32(stored0));
                    diffs1 = _mm_sub_epi32(diffs1, _mm_mul_by_3_epi32(stored1));
                    diffs2 = _mm_sub_epi32(diffs2, _mm_mul_by_3_epi32(stored2));
                    diffs3 = _mm_sub_epi32(diffs3, _mm_mul_by_3_epi32(stored3));
                }
                enter_at_edge!(x);
            }

            // The pixel coming in lies inside the row and is not its last one, so no
            // edge mode is involved and a 3 channel pixel is read and written as 4
            // values: the 4th one read is ignored, and the 4th one written is the next
            // pixel's first, which is written next. It must not be the value read in
            // the same step, so the pixel coming in has to be at least 2 ahead.
            let ahead = 3 * radius_64 / 2;
            let inner = if ahead >= 2 {
                (width_wide - 1 - ahead).max(0)
            } else {
                0
            };
            for x in 0..inner {
                emit!(x, store_u16_u32_wide);
                enter!(x, (x + ahead) as usize, load_u16_s32_fast_wide);
            }

            // the window has reached the row's end
            for x in inner..(width as i64) {
                emit!(x, store_u16_u32);
                enter_at_edge!(x);
            }
            yy += 4;
        }

        for y in yy..height.min(end) {
            let mut diffs = _mm_setzero_si128();
            let mut ders = _mm_setzero_si128();
            let mut summs = half;

            let current_y = ((y as i64) * (stride as i64)) as usize;

            for x in (0 - 3 * radius_64)..(width as i64) {
                if x >= 0 {
                    let current_px = x as usize * CN;

                    let prepared_px_s32 = crate::sse::_mm_div_epi32::<FORM>(summs, by);

                    let bytes_offset = current_y + current_px;

                    store_u16_u32::<CN>(bytes.get_ptr(bytes_offset), prepared_px_s32);

                    let d_arr_index_1 = ((x + radius_64) & 1023) as usize;
                    let d_arr_index_2 = ((x - radius_64) & 1023) as usize;
                    let d_arr_index = (x & 1023) as usize;

                    let buf_ptr = buffer.get_unchecked(d_arr_index);
                    let stored = _mm_load_si128(buf_ptr.as_ptr().cast());

                    let buf_ptr_1 = buffer.get_unchecked(d_arr_index_1);
                    let stored_1 = _mm_load_si128(buf_ptr_1.as_ptr().cast());

                    let buf_ptr_2 = buffer.get_unchecked(d_arr_index_2);
                    let stored_2 = _mm_load_si128(buf_ptr_2.as_ptr().cast());

                    let new_diff = _mm_sub_epi32(
                        _mm_mul_by_3_epi32(_mm_sub_epi32(stored, stored_1)),
                        stored_2,
                    );
                    diffs = _mm_add_epi32(diffs, new_diff);
                } else if x + radius_64 >= 0 {
                    let arr_index = (x & 1023) as usize;
                    let arr_index_1 = ((x + radius_64) & 1023) as usize;
                    let buf_ptr = buffer.get_unchecked(arr_index);
                    let stored = _mm_load_si128(buf_ptr.as_ptr().cast());

                    let buf_ptr_1 = buffer.get_unchecked(arr_index_1);
                    let stored_1 = _mm_load_si128(buf_ptr_1.as_ptr().cast());

                    let new_diff = _mm_mul_by_3_epi32(_mm_sub_epi32(stored, stored_1));

                    diffs = _mm_add_epi32(diffs, new_diff);
                } else if x + 2 * radius_64 >= 0 {
                    let arr_index = ((x + radius_64) & 1023) as usize;
                    let buf_ptr = buffer.get_unchecked(arr_index);
                    let stored = _mm_load_si128(buf_ptr.as_ptr().cast());
                    diffs = _mm_sub_epi32(diffs, _mm_mul_by_3_epi32(stored));
                }

                let next_row_y = (y as usize) * (stride as usize);
                let next_row_x = clamp_edge!(edge_mode, x + 3 * radius_64 / 2, 0, width_wide);
                let next_row_px = next_row_x * CN;

                let s_ptr = bytes.get_ptr(next_row_y + next_row_px);

                let pixel_color = load_u16_s32_fast::<CN>(s_ptr);

                let arr_index = ((x + 2 * radius_64) & 1023) as usize;
                let buf_ptr = buffer.get_unchecked_mut(arr_index);

                diffs = _mm_add_epi32(diffs, pixel_color);
                ders = _mm_add_epi32(ders, diffs);
                summs = _mm_add_epi32(summs, ders);
                _mm_store_si128(buf_ptr.as_mut_ptr().cast(), pixel_color);
            }
        }
    }
}
