/*
 * // Copyright (c) Radzivon Bartoshyk 5/2025. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
use num_complex::Complex;
use std::arch::aarch64::*;

pub(crate) fn fcma_mul_spectrum_in_place_f32(
    value1: &mut [Complex<f32>],
    other: &[Complex<f32>],
    width: usize,
    height: usize,
    scale: f32,
) {
    unsafe {
        mul_spectrum_in_place_f32_impl(value1, other, width, height, scale);
    }
}

#[target_feature(enable = "fcma")]
fn mul_spectrum_in_place_f32_impl(
    value1: &mut [Complex<f32>],
    other: &[Complex<f32>],
    width: usize,
    height: usize,
    scale: f32,
) {
    unsafe {
        let v_norm_factor = vdupq_n_f32(scale);
        let complex_size = height * width;
        let value1 = &mut value1[..complex_size];
        let other = &other[..complex_size];
        let zero = vdupq_n_f32(0.);

        for (dst, kernel) in value1
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(other.as_chunks::<8>().0.iter())
        {
            let vd0 = vld1q_f32(dst.as_ptr().cast());
            let vd1 = vld1q_f32(dst.get_unchecked(2..).as_ptr().cast());
            let vd2 = vld1q_f32(dst.get_unchecked(4..).as_ptr().cast());
            let vd3 = vld1q_f32(dst.get_unchecked(6..).as_ptr().cast());

            let vk0 = vld1q_f32(kernel.as_ptr().cast());
            let vk1 = vld1q_f32(kernel.get_unchecked(2..).as_ptr().cast());
            let vk2 = vld1q_f32(kernel.get_unchecked(4..).as_ptr().cast());
            let vk3 = vld1q_f32(kernel.get_unchecked(6..).as_ptr().cast());

            let p0 = vmulq_f32(
                vcmlaq_rot90_f32(vcmlaq_f32(zero, vd0, vk0), vd0, vk0),
                v_norm_factor,
            );
            let p1 = vmulq_f32(
                vcmlaq_rot90_f32(vcmlaq_f32(zero, vd1, vk1), vd1, vk1),
                v_norm_factor,
            );
            let p2 = vmulq_f32(
                vcmlaq_rot90_f32(vcmlaq_f32(zero, vd2, vk2), vd2, vk2),
                v_norm_factor,
            );
            let p3 = vmulq_f32(
                vcmlaq_rot90_f32(vcmlaq_f32(zero, vd3, vk3), vd3, vk3),
                v_norm_factor,
            );

            vst1q_f32(dst.as_mut_ptr().cast(), p0);
            vst1q_f32(dst.get_unchecked_mut(2..).as_mut_ptr().cast(), p1);
            vst1q_f32(dst.get_unchecked_mut(4..).as_mut_ptr().cast(), p2);
            vst1q_f32(dst.get_unchecked_mut(6..).as_mut_ptr().cast(), p3);
        }

        let dst_rem = value1.as_chunks_mut::<8>().1;
        let src_rem = other.as_chunks::<8>().1;

        for (dst, kernel) in dst_rem
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(src_rem.as_chunks::<2>().0.iter())
        {
            let v0 = vld1q_f32(dst.as_ptr().cast());
            let v1 = vld1q_f32(kernel.as_ptr().cast());
            let p0 = vcmlaq_rot90_f32(vcmlaq_f32(zero, v0, v1), v0, v1);
            let p1 = vmulq_f32(p0, v_norm_factor);
            vst1q_f32(dst.as_mut_ptr().cast(), p1);
        }

        let dst_rem = dst_rem.as_chunks_mut::<2>().1;
        let src_rem = src_rem.as_chunks::<2>().1;

        for (dst, kernel) in dst_rem.iter_mut().zip(src_rem.iter()) {
            let v0 = vld1_f32(dst as *const Complex<f32> as *const f32);
            let v1 = vld1_f32(kernel as *const Complex<f32> as *const f32);
            let p0 = vcmla_rot90_f32(vcmla_f32(vdup_n_f32(0.), v0, v1), v0, v1);
            let p1 = vmul_f32(p0, vget_low_f32(v_norm_factor));
            vst1_f32(dst as *mut Complex<f32> as *mut f32, p1);
        }
    }
}
