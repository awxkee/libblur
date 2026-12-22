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

use std::arch::aarch64::*;

use core::f16;

use crate::EdgeMode;
use crate::edge_mode::clamp_edge;
use crate::neon::{load_f32_f16, store_f32_f16};
use crate::unsafe_slice::UnsafeSlice;
use crate::util::{ScratchBuffer, fast_gaussian_ring};

pub(crate) fn fgn_horizontal_pass_neon_f16<const CN: usize>(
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
        let (ring, mask) = fast_gaussian_ring(radius, 3);
        let mut buffer = ScratchBuffer::<[f32; 4], 1024>::new(ring);
        let buffer = buffer.as_mut_slice();

        let width_wide = width as i64;

        let radius_64 = radius as i64;
        let weight = 1.0f32 / ((radius as f32) * (radius as f32) * (radius as f32));
        let f_weight = vdupq_n_f32(weight);

        for y in start..std::cmp::min(height, end) {
            let mut diffs: float32x4_t = vdupq_n_f32(0f32);
            let mut ders: float32x4_t = vdupq_n_f32(0f32);
            let mut summs: float32x4_t = vdupq_n_f32(0f32);

            let current_y = ((y as i64) * (stride as i64)) as usize;

            for x in (0 - 3 * radius_64)..(width as i64) {
                if x >= 0 {
                    let current_px = x as usize * CN;

                    let prepared_px = vmulq_f32(summs, f_weight);

                    store_f32_f16::<CN>(bytes.get_ptr(current_y + current_px), prepared_px);

                    let d_arr_index_1 = ((x + radius_64) & mask) as usize;
                    let d_arr_index_2 = ((x - radius_64) & mask) as usize;
                    let d_arr_index = (x & mask) as usize;

                    let buf_ptr = buffer.get_unchecked(d_arr_index).as_ptr();
                    let stored = vld1q_f32(buf_ptr);

                    let buf_ptr_1 = buffer.get_unchecked(d_arr_index_1).as_ptr();
                    let stored_1 = vld1q_f32(buf_ptr_1);

                    let buf_ptr_2 = buffer.get_unchecked(d_arr_index_2).as_ptr();
                    let stored_2 = vld1q_f32(buf_ptr_2);

                    let new_diff =
                        vsubq_f32(vmulq_n_f32(vsubq_f32(stored, stored_1), 3f32), stored_2);
                    diffs = vaddq_f32(diffs, new_diff);
                } else if x + radius_64 >= 0 {
                    let arr_index = (x & mask) as usize;
                    let arr_index_1 = ((x + radius_64) & mask) as usize;

                    let buf_ptr = buffer.get_unchecked(arr_index).as_ptr();
                    let stored = vld1q_f32(buf_ptr);

                    let buf_ptr_1 = buffer.get_unchecked(arr_index_1).as_ptr();
                    let stored_1 = vld1q_f32(buf_ptr_1);

                    let new_diff = vmulq_n_f32(vsubq_f32(stored, stored_1), 3f32);

                    diffs = vaddq_f32(diffs, new_diff);
                } else if x + 2 * radius_64 >= 0 {
                    let arr_index = ((x + radius_64) & mask) as usize;
                    let buf_ptr = buffer.get_unchecked(arr_index).as_ptr();
                    let stored = vld1q_f32(buf_ptr);
                    diffs = vsubq_f32(diffs, vmulq_n_f32(stored, 3f32));
                }

                let next_row_y = (y as usize) * (stride as usize);
                let next_row_x = clamp_edge!(edge_mode, x + 3 * radius_64 / 2, 0, width_wide);
                let next_row_px = next_row_x * CN;

                let s_ptr = bytes.get_ptr(next_row_y + next_row_px);
                let pixel_color = load_f32_f16::<CN>(s_ptr);

                let arr_index = ((x + 2 * radius_64) & mask) as usize;
                let buf_ptr = buffer.get_unchecked_mut(arr_index).as_mut_ptr();

                diffs = vaddq_f32(diffs, pixel_color);
                ders = vaddq_f32(ders, diffs);
                summs = vaddq_f32(summs, ders);
                vst1q_f32(buf_ptr, pixel_color);
            }
        }
    }
}
