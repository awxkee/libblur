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

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::EdgeMode;
use crate::edge_mode::clamp_edge;
use crate::sse::{load_f32_f16, store_f32_f16};
use crate::unsafe_slice::UnsafeSlice;
use crate::util::{ScratchBuffer, fast_gaussian_ring};
use core::f16;

pub(crate) fn fg_horizontal_pass_sse_f16<const CN: usize>(
    undefined_slice: &UnsafeSlice<f16>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    unsafe {
        fast_gaussian_horizontal_pass_sse_f16_impl::<CN>(
            undefined_slice,
            stride,
            width,
            height,
            radius,
            start,
            end,
            edge_mode,
        );
    }
}

#[inline]
#[target_feature(enable = "sse4.1,f16c")]
fn fast_gaussian_horizontal_pass_sse_f16_impl<const CN: usize>(
    bytes: &UnsafeSlice<f16>,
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
        let mut buffer = ScratchBuffer::<[f32; 4], 1024>::new(ring);
        let buffer = buffer.as_mut_slice();

        let radius_64 = radius as i64;
        let width_wide = width as i64;

        let v_half = _mm_set1_ps(2.);
        let v_weight = _mm_set1_ps(1f32 / (radius as f32 * radius as f32));

        for y in start..std::cmp::min(height, end) {
            let mut diffs = _mm_setzero_ps();
            let mut summs = _mm_setzero_ps();

            let current_y = ((y as i64) * (stride as i64)) as usize;

            let start_x = 0 - 2 * radius_64;
            for x in start_x..(width as i64) {
                if x >= 0 {
                    let current_px = x as usize * CN;

                    let pixel = _mm_mul_ps(summs, v_weight);

                    let bytes_offset = current_y + current_px;

                    let dst_ptr = bytes.get_ptr(bytes_offset);
                    store_f32_f16::<CN>(dst_ptr, pixel);

                    let arr_index = ((x - radius_64) & mask) as usize;
                    let d_arr_index = (x & mask) as usize;

                    let d_buf_ptr = buffer.get_unchecked(d_arr_index).as_ptr();
                    let mut d_stored = _mm_loadu_ps(d_buf_ptr);
                    d_stored = _mm_mul_ps(d_stored, v_half);

                    let buf_ptr = buffer.get_unchecked(arr_index).as_ptr();
                    let a_stored = _mm_loadu_ps(buf_ptr);

                    diffs = _mm_add_ps(diffs, _mm_sub_ps(a_stored, d_stored));
                } else if x + radius_64 >= 0 {
                    let arr_index = (x & mask) as usize;
                    let buf_ptr = buffer.get_unchecked(arr_index).as_ptr();
                    let mut stored = _mm_loadu_ps(buf_ptr);
                    stored = _mm_mul_ps(stored, v_half);
                    diffs = _mm_sub_ps(diffs, stored);
                }

                let next_row_y = (y as usize) * (stride as usize);
                let next_row_x = clamp_edge!(edge_mode, x + radius_64, 0, width_wide);
                let next_row_px = next_row_x * CN;

                let s_ptr = bytes.get_ptr(next_row_y + next_row_px);
                let pixel_color = load_f32_f16::<CN>(s_ptr);

                let arr_index = ((x + radius_64) & mask) as usize;
                let buf_ptr = buffer.get_unchecked_mut(arr_index).as_mut_ptr();

                diffs = _mm_add_ps(diffs, pixel_color);
                summs = _mm_add_ps(summs, diffs);
                _mm_storeu_ps(buf_ptr, pixel_color);
            }
        }
    }
}
