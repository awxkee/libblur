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

use crate::box_filter::box_blur::{BoxMean, MEAN_BY_DIVISION, RoundedMean};
use crate::box_filter::neon::rgba16::{MEAN_BY_Q31, by_q31, mean_u32};
use std::arch::aarch64::*;

pub(crate) fn neon_ring_vertical_row_summ16(
    src: &[&[u16]; 2],
    dst: &mut [u16],
    working_row: &mut [u32],
    radius: u32,
) {
    if by_q31(radius) {
        ring_row_summ16::<MEAN_BY_Q31>(src, dst, working_row, radius)
    } else {
        ring_row_summ16::<MEAN_BY_DIVISION>(src, dst, working_row, radius)
    }
}

#[inline(always)]
fn ring_row_summ16<const FORM: u8>(
    src: &[&[u16]; 2],
    dst: &mut [u16],
    working_row: &mut [u32],
    radius: u32,
) {
    let next_row = src[1];
    let previous_row = src[0];
    let mean = RoundedMean::new(radius * 2 + 1);

    let chunks = previous_row.as_chunks::<16>().0.iter().len();

    for (((src_next, src_previous), buffer), dst) in next_row
        .as_chunks::<16>()
        .0
        .iter()
        .zip(previous_row.as_chunks::<16>().0.iter())
        .zip(working_row.as_chunks_mut::<16>().0.iter_mut())
        .zip(dst.as_chunks_mut::<16>().0.iter_mut())
    {
        unsafe {
            let mut weight0 = vld1q_u32(buffer.as_ptr());
            let mut weight1 = vld1q_u32(buffer.get_unchecked(4..).as_ptr());
            let mut weight2 = vld1q_u32(buffer.get_unchecked(8..).as_ptr());
            let mut weight3 = vld1q_u32(buffer.get_unchecked(12..).as_ptr());

            let k0 = mean_u32::<FORM>(weight0, mean);
            let k1 = mean_u32::<FORM>(weight1, mean);
            let k2 = mean_u32::<FORM>(weight2, mean);
            let k3 = mean_u32::<FORM>(weight3, mean);

            let r0 = vcombine_u16(vqmovn_u32(k0), vqmovn_u32(k1));
            let r1 = vcombine_u16(vqmovn_u32(k2), vqmovn_u32(k3));

            vst1q_u16(dst.as_mut_ptr(), r0);
            vst1q_u16(dst.get_unchecked_mut(8..).as_mut_ptr(), r1);

            let next0 = vld1q_u16(src_next.as_ptr());
            let next1 = vld1q_u16(src_next.get_unchecked(8..).as_ptr());
            let previous0 = vld1q_u16(src_previous.as_ptr());
            let previous1 = vld1q_u16(src_previous.get_unchecked(8..).as_ptr());

            weight0 = vaddw_u16(weight0, vget_low_u16(next0));
            weight1 = vaddw_high_u16(weight1, next0);
            weight2 = vaddw_u16(weight2, vget_low_u16(next1));
            weight3 = vaddw_high_u16(weight3, next1);

            weight0 = vsubw_u16(weight0, vget_low_u16(previous0));
            weight1 = vsubw_high_u16(weight1, previous0);
            weight2 = vsubw_u16(weight2, vget_low_u16(previous1));
            weight3 = vsubw_high_u16(weight3, previous1);

            vst1q_u32(buffer.as_mut_ptr(), weight0);
            vst1q_u32(buffer.get_unchecked_mut(4..).as_mut_ptr(), weight1);
            vst1q_u32(buffer.get_unchecked_mut(8..).as_mut_ptr(), weight2);
            vst1q_u32(buffer.get_unchecked_mut(12..).as_mut_ptr(), weight3);
        }
    }

    for (((src_next, src_previous), buffer), dst) in next_row
        .iter()
        .zip(previous_row.iter())
        .zip(working_row.iter_mut())
        .zip(dst.iter_mut())
        .skip(chunks * 16)
    {
        let mut weight0 = *buffer;

        *dst = mean.mean(weight0);

        weight0 += *src_next as u32;
        weight0 -= *src_previous as u32;

        *buffer = weight0;
    }
}
