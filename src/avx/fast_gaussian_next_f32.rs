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
use crate::avx::utils::{_mm256_opt_fmlaf_ps, _mm256_opt_fnmlaf_ps, _mm256_opt_fnmlsf_ps};
use crate::edge_mode::clamp_edge;
use crate::sse::{_mm_opt_fmlaf_ps, _mm_opt_fnmlaf_ps, _mm_opt_fnmlsf_ps, load_f32, store_f32};
use crate::sse::{load_f32_wide, store_f32_wide};
use crate::unsafe_slice::UnsafeSlice;
use crate::util::{ScratchBuffer, fast_gaussian_ring};
use std::arch::x86_64::*;

#[repr(C, align(32))]
#[derive(Copy, Clone, Default)]
pub(crate) struct AvxSseF32x8(pub(crate) [f32; 8]);

pub(crate) fn fgn_horizontal_pass_avx_f32<const CN: usize>(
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
        if std::arch::is_x86_feature_detected!("fma") {
            fgn_horizontal_pass_avx_f32_fma::<CN>(
                bytes, stride, width, height, radius, start, end, edge_mode,
            );
        } else {
            fgn_horizontal_pass_avx_f32_def::<CN>(
                bytes, stride, width, height, radius, start, end, edge_mode,
            );
        }
    }
}

#[target_feature(enable = "avx2")]
fn fgn_horizontal_pass_avx_f32_def<const CN: usize>(
    bytes: &UnsafeSlice<f32>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    let executor = HorizontalAvxF32Executor::<CN, false>::default();
    executor.horizontal_pass(bytes, stride, width, height, radius, start, end, edge_mode);
}

#[target_feature(enable = "avx2", enable = "fma")]
fn fgn_horizontal_pass_avx_f32_fma<const CN: usize>(
    bytes: &UnsafeSlice<f32>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    let executor = HorizontalAvxF32Executor::<CN, true>::default();
    executor.horizontal_pass(bytes, stride, width, height, radius, start, end, edge_mode);
}

#[derive(Copy, Clone, Default)]
struct HorizontalAvxF32Executor<const CN: usize, const FMA: bool> {}

impl<const CN: usize, const FMA: bool> HorizontalAvxF32Executor<CN, FMA> {
    #[inline(always)]
    fn horizontal_pass(
        &self,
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
            let (ring, mask) = fast_gaussian_ring(radius, 3);
            let mut full_buffer = ScratchBuffer::<[AvxSseF32x8; 2], 1024>::new(ring);
            let buffer = full_buffer.as_mut_slice();

            let width_wide = width as i64;

            let threes = _mm256_set1_ps(3.);

            let radius_64 = radius as i64;
            let weight = 1.0f32 / ((radius as f32) * (radius as f32) * (radius as f32));
            let v_weight = _mm256_set1_ps(weight);

            let mut yy = start as usize;

            while yy + 4 <= height.min(end) as usize {
                let mut diffs0 = _mm256_setzero_ps();
                let mut diffs1 = _mm256_setzero_ps();

                let mut ders0 = _mm256_setzero_ps();
                let mut ders1 = _mm256_setzero_ps();

                let mut summs0 = _mm256_setzero_ps();
                let mut summs1 = _mm256_setzero_ps();

                let start_x = 0 - 3 * radius_64;

                let current_y0 = ((yy as i64) * (stride as i64)) as usize;
                let current_y1 = (((yy + 1) as i64) * (stride as i64)) as usize;
                let current_y2 = (((yy + 2) as i64) * (stride as i64)) as usize;
                let current_y3 = (((yy + 3) as i64) * (stride as i64)) as usize;

                // Writes output pixel `$x` of each row with `$store` and takes it out of
                // the window.
                macro_rules! emit {
                    ($x:expr, $store:ident) => {{
                        let current_px = $x as usize * CN;

                        let r01 = _mm256_mul_ps(summs0, v_weight);
                        let r23 = _mm256_mul_ps(summs1, v_weight);

                        let dst_ptr0 = bytes.get_ptr(current_y0 + current_px);
                        let dst_ptr1 = bytes.get_ptr(current_y1 + current_px);
                        let dst_ptr2 = bytes.get_ptr(current_y2 + current_px);
                        let dst_ptr3 = bytes.get_ptr(current_y3 + current_px);

                        $store::<CN>(dst_ptr0, _mm256_castps256_ps128(r01));
                        $store::<CN>(dst_ptr1, _mm256_extractf128_ps::<1>(r01));
                        $store::<CN>(dst_ptr2, _mm256_castps256_ps128(r23));
                        $store::<CN>(dst_ptr3, _mm256_extractf128_ps::<1>(r23));

                        let d_a_1 = (($x + radius_64) & mask) as usize;
                        let d_a_2 = (($x - radius_64) & mask) as usize;
                        let d_i = ($x & mask) as usize;

                        let da_b = buffer.get_unchecked(d_i);
                        let da_b1 = buffer.get_unchecked(d_a_1);
                        let da_b2 = buffer.get_unchecked(d_a_2);

                        let sd0 = _mm256_load_ps(da_b.as_ptr().cast());
                        let sd1 = _mm256_load_ps(da_b[1..].as_ptr().cast());

                        let sd_1_0 = _mm256_load_ps(da_b1.as_ptr().cast());
                        let sd_1_1 = _mm256_load_ps(da_b1[1..].as_ptr().cast());

                        let j0 = _mm256_sub_ps(sd0, sd_1_0);
                        let j1 = _mm256_sub_ps(sd1, sd_1_1);

                        let sd_2_0 = _mm256_load_ps(da_b2.as_ptr().cast());
                        let sd_2_1 = _mm256_load_ps(da_b2[1..].as_ptr().cast());

                        let new_diff0 = _mm256_opt_fnmlsf_ps::<FMA>(sd_2_0, j0, threes);
                        let new_diff1 = _mm256_opt_fnmlsf_ps::<FMA>(sd_2_1, j1, threes);

                        diffs0 = _mm256_add_ps(diffs0, new_diff0);
                        diffs1 = _mm256_add_ps(diffs1, new_diff1);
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

                        let pixel_color0 = $load::<CN>(s_ptr0);
                        let pixel_color1 = $load::<CN>(s_ptr1);
                        let pixel_color2 = $load::<CN>(s_ptr2);
                        let pixel_color3 = $load::<CN>(s_ptr3);

                        let a_i = (($x + 2 * radius_64) & mask) as usize;
                        let da_b = buffer.get_unchecked_mut(a_i);

                        let px01 = _mm256_insertf128_ps::<1>(
                            _mm256_castps128_ps256(pixel_color0),
                            pixel_color1,
                        );
                        let px23 = _mm256_insertf128_ps::<1>(
                            _mm256_castps128_ps256(pixel_color2),
                            pixel_color3,
                        );

                        _mm256_store_ps(da_b.as_mut_ptr().cast(), px01);
                        _mm256_store_ps(da_b[1..].as_mut_ptr().cast(), px23);

                        diffs0 = _mm256_add_ps(diffs0, px01);
                        diffs1 = _mm256_add_ps(diffs1, px23);

                        ders0 = _mm256_add_ps(ders0, diffs0);
                        ders1 = _mm256_add_ps(ders1, diffs1);

                        summs0 = _mm256_add_ps(summs0, ders0);
                        summs1 = _mm256_add_ps(summs1, ders1);
                    }};
                }

                // Brings in the pixel the edge mode picks for step `$x`: read wide unless
                // it is the last pixel of its row.
                macro_rules! enter_at_edge {
                    ($x:expr) => {{
                        let next_row_x =
                            clamp_edge!(edge_mode, $x + 3 * radius_64 / 2, 0, width_wide);
                        if next_row_x < (width_wide - 1) as usize {
                            enter!($x, next_row_x, load_f32_wide);
                        } else {
                            enter!($x, next_row_x, load_f32);
                        }
                    }};
                }

                // the window fills up: nothing is written yet
                for x in start_x..0 {
                    if x + radius_64 >= 0 {
                        let a_i = (x & mask) as usize;
                        let a_i_1 = ((x + radius_64) & mask) as usize;
                        let da_b = buffer.get_unchecked(a_i);
                        let da_b1 = buffer.get_unchecked(a_i_1);

                        let sd0 = _mm256_load_ps(da_b.as_ptr().cast());
                        let sd1 = _mm256_load_ps(da_b[1..].as_ptr().cast());

                        let sd_1_0 = _mm256_load_ps(da_b1.as_ptr().cast());
                        let sd_1_1 = _mm256_load_ps(da_b1[1..].as_ptr().cast());

                        diffs0 =
                            _mm256_opt_fmlaf_ps::<FMA>(diffs0, _mm256_sub_ps(sd0, sd_1_0), threes);
                        diffs1 =
                            _mm256_opt_fmlaf_ps::<FMA>(diffs1, _mm256_sub_ps(sd1, sd_1_1), threes);
                    } else if x + 2 * radius_64 >= 0 {
                        let arr_index = ((x + radius_64) & mask) as usize;
                        let da_b = buffer.get_unchecked(arr_index);

                        let sd0 = _mm256_load_ps(da_b.as_ptr().cast());
                        let sd1 = _mm256_load_ps(da_b[1..].as_ptr().cast());

                        diffs0 = _mm256_opt_fnmlaf_ps::<FMA>(diffs0, sd0, threes);
                        diffs1 = _mm256_opt_fnmlaf_ps::<FMA>(diffs1, sd1, threes);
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
                    emit!(x, store_f32_wide);
                    enter!(x, (x + ahead) as usize, load_f32_wide);
                }

                // the window has reached the row's end
                for x in inner..(width as i64) {
                    emit!(x, store_f32);
                    enter_at_edge!(x);
                }
                yy += 4;
            }

            for y in yy..height.min(end) as usize {
                let mut diffs = _mm_setzero_ps();
                let mut ders = _mm_setzero_ps();
                let mut summs = _mm_setzero_ps();

                let current_y = ((y as i64) * (stride as i64)) as usize;

                for x in (0 - 3 * radius_64)..(width as i64) {
                    if x >= 0 {
                        let current_px = x as usize * CN;

                        let bytes_offset = current_y + current_px;

                        let pixel = _mm_mul_ps(summs, _mm256_castps256_ps128(v_weight));
                        let dst_ptr = bytes.get_ptr(bytes_offset);
                        store_f32::<CN>(dst_ptr, pixel);

                        let d_arr_index_1 = ((x + radius_64) & mask) as usize;
                        let d_arr_index_2 = ((x - radius_64) & mask) as usize;
                        let d_arr_index = (x & mask) as usize;

                        let buf_ptr = buffer.get_unchecked(d_arr_index).as_ptr();
                        let stored = _mm_load_ps(buf_ptr.cast());

                        let buf_ptr_1 = buffer.get_unchecked(d_arr_index_1).as_ptr();
                        let stored_1 = _mm_load_ps(buf_ptr_1.cast());

                        let buf_ptr_2 = buffer.get_unchecked(d_arr_index_2).as_ptr();
                        let stored_2 = _mm_load_ps(buf_ptr_2.cast());

                        let new_diff = _mm_opt_fnmlsf_ps::<FMA>(
                            stored_2,
                            _mm_sub_ps(stored, stored_1),
                            _mm256_castps256_ps128(threes),
                        );
                        diffs = _mm_add_ps(diffs, new_diff);
                    } else if x + radius_64 >= 0 {
                        let arr_index = (x & mask) as usize;
                        let arr_index_1 = ((x + radius_64) & mask) as usize;
                        let buf_ptr = buffer.get_unchecked(arr_index).as_ptr();
                        let stored = _mm_load_ps(buf_ptr.cast());

                        let buf_ptr_1 = buffer.get_unchecked(arr_index_1).as_ptr();
                        let stored_1 = _mm_load_ps(buf_ptr_1.cast());

                        diffs = _mm_opt_fmlaf_ps::<FMA>(
                            diffs,
                            _mm_sub_ps(stored, stored_1),
                            _mm256_castps256_ps128(threes),
                        );
                    } else if x + 2 * radius_64 >= 0 {
                        let arr_index = ((x + radius_64) & mask) as usize;
                        let buf_ptr = buffer.get_unchecked(arr_index).as_ptr();
                        let stored = _mm_load_ps(buf_ptr.cast());
                        diffs =
                            _mm_opt_fnmlaf_ps::<FMA>(diffs, stored, _mm256_castps256_ps128(threes));
                    }

                    let next_row_y = y * (stride as usize);
                    let next_row_x = clamp_edge!(edge_mode, x + 3 * radius_64 / 2, 0, width_wide);
                    let next_row_px = next_row_x * CN;

                    let s_ptr = bytes.get_ptr(next_row_y + next_row_px);

                    let pixel_color = load_f32::<CN>(s_ptr);

                    let arr_index = ((x + 2 * radius_64) & mask) as usize;
                    let buf_ptr = buffer.get_unchecked_mut(arr_index).as_mut_ptr();

                    diffs = _mm_add_ps(diffs, pixel_color);
                    ders = _mm_add_ps(ders, diffs);
                    summs = _mm_add_ps(summs, ders);
                    _mm_store_ps(buf_ptr.cast(), pixel_color);
                }
            }
        }
    }
}
