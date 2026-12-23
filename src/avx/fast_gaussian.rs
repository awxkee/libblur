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
use crate::avx::fast_gaussian_next::AvxSseI32x8;
use crate::fast_gaussian_rows::HorizontalTail;
use crate::sse::utils::{load_u8_s32_fast, load_u8_s32_fast_wide};
use crate::sse::{store_u8_u32, store_u8_u32_wide};
use crate::unsafe_slice::UnsafeSlice;
use crate::util::ScratchBuffer;
use std::arch::x86_64::*;

pub(crate) fn fg_horizontal_pass_sse_u8<const CN: usize>(
    slice: &UnsafeSlice<u8>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    use crate::reciprocal::{FULL, SHORT, SumDivider};
    // picked once for the pass: the loops are compiled for each form
    let by = SumDivider::for_window(radius * radius, 255);
    unsafe {
        if by.has_float {
            fg_horizontal_pass_avx_def::<CN, SHORT>(
                slice, stride, width, height, radius, start, end, edge_mode,
            );
        } else {
            fg_horizontal_pass_avx_def::<CN, FULL>(
                slice, stride, width, height, radius, start, end, edge_mode,
            );
        }
    }
}

#[target_feature(enable = "avx2")]
fn fg_horizontal_pass_avx_def<const CN: usize, const FORM: u8>(
    bytes: &UnsafeSlice<u8>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    fg_horizontal_pass_avx_u8_impl::<CN, FORM>(
        bytes, stride, width, height, radius, start, end, edge_mode,
    );
}

#[inline(always)]
fn fg_horizontal_pass_avx_u8_impl<const CN: usize, const FORM: u8>(
    bytes: &UnsafeSlice<u8>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    let mut full_buffer = ScratchBuffer::<[AvxSseI32x8; 3], 1024>::new(1024);
    let buffer = full_buffer.as_mut_slice();

    let initial_sum = ((radius * radius) >> 1) as i32;

    let radius_64 = radius as i64;

    unsafe {
        let scale = crate::reciprocal::SumDivider::for_window(radius * radius, 255);

        let mut yy = start;
        let mut tail = HorizontalTail::<CN>::new(width, radius, edge_mode, 6);

        while yy + 6 <= height.min(end) {
            let source = tail.rows::<6>(bytes, stride, yy);
            let mut diffs0 = _mm256_setzero_si256();
            let mut diffs1 = _mm256_setzero_si256();
            let mut diffs2 = _mm256_setzero_si256();

            let mut summs0 = _mm256_set1_epi32(initial_sum);
            let mut summs1 = _mm256_set1_epi32(initial_sum);
            let mut summs2 = _mm256_set1_epi32(initial_sum);

            let current_y0 = ((yy as i64) * (stride as i64)) as usize;
            let current_y1 = ((yy as i64 + 1) * (stride as i64)) as usize;
            let current_y2 = ((yy as i64 + 2) * (stride as i64)) as usize;
            let current_y3 = ((yy as i64 + 3) * (stride as i64)) as usize;
            let current_y4 = ((yy as i64 + 4) * (stride as i64)) as usize;
            let current_y5 = ((yy as i64 + 5) * (stride as i64)) as usize;

            let start_x = 0 - 2 * radius_64;
            // Writes output pixel `$x` of each row with `$store` and takes it out of
            // the window.
            macro_rules! emit {
                ($x:expr, $store:ident) => {{
                    let current_px = $x as usize * CN;

                    let e01 = crate::avx::_mm256_div_epi32::<FORM>(summs0, scale);
                    let e23 = crate::avx::_mm256_div_epi32::<FORM>(summs1, scale);
                    let e45 = crate::avx::_mm256_div_epi32::<FORM>(summs2, scale);

                    let prepared_px0 = _mm256_castsi256_si128(e01);
                    let prepared_px1 = _mm256_extracti128_si256::<1>(e01);
                    let prepared_px2 = _mm256_castsi256_si128(e23);
                    let prepared_px3 = _mm256_extracti128_si256::<1>(e23);
                    let prepared_px4 = _mm256_castsi256_si128(e45);
                    let prepared_px5 = _mm256_extracti128_si256::<1>(e45);

                    let dst_ptr0 = bytes.get_ptr(current_y0 + current_px);
                    let dst_ptr1 = bytes.get_ptr(current_y1 + current_px);
                    let dst_ptr2 = bytes.get_ptr(current_y2 + current_px);
                    let dst_ptr3 = bytes.get_ptr(current_y3 + current_px);
                    let dst_ptr4 = bytes.get_ptr(current_y4 + current_px);
                    let dst_ptr5 = bytes.get_ptr(current_y5 + current_px);

                    $store::<CN>(dst_ptr0, prepared_px0);
                    $store::<CN>(dst_ptr1, prepared_px1);
                    $store::<CN>(dst_ptr2, prepared_px2);
                    $store::<CN>(dst_ptr3, prepared_px3);
                    $store::<CN>(dst_ptr4, prepared_px4);
                    $store::<CN>(dst_ptr5, prepared_px5);

                    let arr_index = (($x - radius_64) & 1023) as usize;
                    let d_arr_index = ($x & 1023) as usize;

                    let da_b = buffer.get_unchecked(d_arr_index);
                    let da = buffer.get_unchecked(arr_index);

                    let mut d_stored0 = _mm256_load_si256(da_b.as_ptr().cast());
                    let mut d_stored1 = _mm256_load_si256(da_b[1..].as_ptr().cast());
                    let mut d_stored2 = _mm256_load_si256(da_b[2..].as_ptr().cast());

                    d_stored0 = _mm256_slli_epi32::<1>(d_stored0);
                    d_stored1 = _mm256_slli_epi32::<1>(d_stored1);
                    d_stored2 = _mm256_slli_epi32::<1>(d_stored2);

                    let a_stored0 = _mm256_load_si256(da.as_ptr().cast());
                    let a_stored1 = _mm256_load_si256(da[1..].as_ptr().cast());
                    let a_stored2 = _mm256_load_si256(da[2..].as_ptr().cast());

                    diffs0 = _mm256_add_epi32(diffs0, _mm256_sub_epi32(a_stored0, d_stored0));
                    diffs1 = _mm256_add_epi32(diffs1, _mm256_sub_epi32(a_stored1, d_stored1));
                    diffs2 = _mm256_add_epi32(diffs2, _mm256_sub_epi32(a_stored2, d_stored2));
                }};
            }

            // Read the entering pixel from each row at step `$x`.
            macro_rules! enter {
                ($x:expr, $ptrs:expr, $load:ident) => {{
                    let [s_ptr0, s_ptr1, s_ptr2, s_ptr3, s_ptr4, s_ptr5] = $ptrs;
                    let pixel_color0 = $load::<CN>(s_ptr0);
                    let pixel_color1 = $load::<CN>(s_ptr1);
                    let pixel_color2 = $load::<CN>(s_ptr2);
                    let pixel_color3 = $load::<CN>(s_ptr3);
                    let pixel_color4 = $load::<CN>(s_ptr4);
                    let pixel_color5 = $load::<CN>(s_ptr5);

                    let arr_index = (($x + radius_64) & 1023) as usize;

                    let px01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(pixel_color0),
                        pixel_color1,
                    );
                    let px23 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(pixel_color2),
                        pixel_color3,
                    );
                    let px45 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(pixel_color4),
                        pixel_color5,
                    );

                    let da_b = buffer.get_unchecked_mut(arr_index);

                    _mm256_store_si256(da_b.as_mut_ptr().cast(), px01);
                    _mm256_store_si256(da_b[1..].as_mut_ptr().cast(), px23);
                    _mm256_store_si256(da_b[2..].as_mut_ptr().cast(), px45);

                    diffs0 = _mm256_add_epi32(diffs0, px01);
                    diffs1 = _mm256_add_epi32(diffs1, px23);
                    diffs2 = _mm256_add_epi32(diffs2, px45);

                    summs0 = _mm256_add_epi32(summs0, diffs0);
                    summs1 = _mm256_add_epi32(summs1, diffs1);
                    summs2 = _mm256_add_epi32(summs2, diffs2);
                }};
            }

            // Read RGB as four bytes only when another sample follows.
            macro_rules! enter_at_edge {
                ($x:expr) => {{
                    let (pixels, wide) = source.edge($x);
                    if wide {
                        enter!($x, pixels, load_u8_s32_fast_wide);
                    } else {
                        enter!($x, pixels, load_u8_s32_fast);
                    }
                }};
            }

            // the window fills up: nothing is written yet
            for x in start_x..0 {
                if x + radius_64 >= 0 {
                    let arr_index = (x & 1023) as usize;
                    let da_b = buffer.get_unchecked(arr_index);
                    let mut stored0 = _mm256_load_si256(da_b.as_ptr().cast());
                    let mut stored1 = _mm256_load_si256(da_b[1..].as_ptr().cast());
                    let mut stored2 = _mm256_load_si256(da_b[2..].as_ptr().cast());

                    stored0 = _mm256_slli_epi32::<1>(stored0);
                    stored1 = _mm256_slli_epi32::<1>(stored1);
                    stored2 = _mm256_slli_epi32::<1>(stored2);

                    diffs0 = _mm256_sub_epi32(diffs0, stored0);
                    diffs1 = _mm256_sub_epi32(diffs1, stored1);
                    diffs2 = _mm256_sub_epi32(diffs2, stored2);
                }
                enter_at_edge!(x);
            }

            // The pixel coming in lies inside the row and is not its last one, so no
            // edge mode is involved and a 3 channel pixel is read and written as 4
            // values: the 4th one read is ignored, and the 4th one written is the next
            // pixel's first, which is written next. It must not be the value read in
            // the same step, so the pixel coming in has to be at least 2 ahead.
            let inner = source.first_tail();
            for x in 0..inner {
                emit!(x, store_u8_u32_wide);
                enter!(x, source.interior(x), load_u8_s32_fast_wide);
            }

            // the window has reached the row's end
            for x in inner..(width as i64) {
                emit!(x, store_u8_u32);
                enter_at_edge!(x);
            }
            yy += 6;
        }

        for y in yy..height.min(end) {
            let source = tail.rows::<1>(bytes, stride, y);
            let mut diffs = _mm_setzero_si128();
            let mut summs = _mm_set1_epi32(initial_sum);

            let current_y = ((y as i64) * (stride as i64)) as usize;

            let start_x = 0 - 2 * radius_64;
            for x in start_x..(width as i64) {
                if x >= 0 {
                    let current_px = (x as u32 * CN as u32) as usize;

                    let pixel_u32 = crate::sse::_mm_div_epi32::<FORM>(summs, scale);

                    let bytes_offset = current_y + current_px;

                    let dst_ptr = bytes.get_ptr(bytes_offset);
                    store_u8_u32::<CN>(dst_ptr, pixel_u32);

                    let arr_index = ((x - radius_64) & 1023) as usize;
                    let d_arr_index = (x & 1023) as usize;

                    let d_buf_ptr = buffer.get_unchecked(d_arr_index);
                    let mut d_stored = _mm_load_si128(d_buf_ptr.as_ptr().cast());
                    d_stored = _mm_slli_epi32::<1>(d_stored);

                    let buf_ptr = buffer.get_unchecked(arr_index);
                    let a_stored = _mm_load_si128(buf_ptr.as_ptr().cast());

                    diffs = _mm_add_epi32(diffs, _mm_sub_epi32(a_stored, d_stored));
                } else if x + radius_64 >= 0 {
                    let arr_index = (x & 1023) as usize;
                    let buf_ptr = buffer.get_unchecked(arr_index);
                    let mut stored = _mm_load_si128(buf_ptr.as_ptr().cast());
                    stored = _mm_slli_epi32::<1>(stored);
                    diffs = _mm_sub_epi32(diffs, stored);
                }

                let ([s_ptr], _) = source.edge(x);
                let pixel_color = load_u8_s32_fast::<CN>(s_ptr);

                let arr_index = ((x + radius_64) & 1023) as usize;
                let buf_ptr = buffer.get_unchecked_mut(arr_index);

                diffs = _mm_add_epi32(diffs, pixel_color);
                summs = _mm_add_epi32(summs, diffs);

                _mm_store_si128(buf_ptr.as_mut_ptr().cast(), pixel_color);
            }
        }
    }
}
