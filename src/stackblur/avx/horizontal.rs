/*
 * // Copyright (c) Radzivon Bartoshyk. All rights reserved.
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
use crate::sse::{
    load_u8_rows_x4, load_u8_rows_x4_wide, load_u8_s32_fast, load_u8_s32_fast_wide,
    store_u8_rows_x4, store_u8_rows_x4_wide, store_u8_s32, store_u8_s32_wide,
};
use crate::stackblur::stack_blur_pass::StackBlurWorkingPass;
use crate::unsafe_slice::UnsafeSlice;
use crate::util::ScratchBuffer;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub(crate) struct HorizontalAvxStackBlurPass<const CN: usize> {}

impl<const CN: usize> Default for HorizontalAvxStackBlurPass<CN> {
    fn default() -> Self {
        HorizontalAvxStackBlurPass::<CN> {}
    }
}

#[repr(C, align(32))]
#[derive(Copy, Clone, Default, Debug)]
pub(crate) struct AvxI32x8([i32; 8]);

#[target_feature(enable = "avx2")]
fn avx_horiz_pass_impl<const CN: usize>(
    pixels: &UnsafeSlice<u8>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    thread: usize,
    total_threads: usize,
) {
    unsafe {
        let div = ((radius * 2) + 1) as usize;
        let mut xp;
        let mut sp;
        let mut stack_start;
        let mut scratch_buffer = ScratchBuffer::<AvxI32x8, 512>::new(div * 2);
        let stacks = scratch_buffer.as_mut_slice();

        let v_mul_value = _mm256_set1_ps(1. / ((radius as f32 + 1.) * (radius as f32 + 1.)));

        let wm = width - 1;
        let div = (radius * 2) + 1;

        let min_y = thread * height as usize / total_threads;
        let max_y = (thread + 1) * height as usize / total_threads;

        let mut yy = min_y;

        // Narrow path: one pixel from each of 8 rows is packed into a single u8 vector, the
        // stack keeps those raw bytes, `sum_in`/`sum_out` are 16-bit and only `sums` is 32-bit.
        // `sums` is advanced by the sign-extended 16-bit difference `sum_in - sum_out`, which
        // fits i16 while 255 * (radius + 1) <= 32767, so this holds for radius <= 127.
        // Bit-exact with the 32-bit loops below.
        // Not used for 2-channel images, where it did not measure faster than the loops below.
        if radius <= 127 && (CN == 4 || CN == 3 || CN == 1) {
            let stacks_u8 = stacks.as_mut_ptr() as *mut u8;
            let z = _mm256_setzero_si256();

            while yy + 8 <= max_y {
                let mut sum_in_lo = z;
                let mut sum_in_hi = z;

                let mut src_ptr = [0usize; 8];
                for (k, p) in src_ptr.iter_mut().enumerate() {
                    *p = stride as usize * (yy + k);
                }

                // The last pixel of each row, read once and before anything is written.
                // Every other pixel has a neighbour after it in its row, so a 3 channel
                // pixel is read and written as 4 bytes there: the 4th one read is ignored,
                // and the 4th one written is the next pixel's first, which was already
                // read and is written next.
                let edge = CN * wm as usize;
                let edge_pixels = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(load_u8_rows_x4::<CN>((
                        pixels.get_ptr(src_ptr[0] + edge),
                        pixels.get_ptr(src_ptr[1] + edge),
                        pixels.get_ptr(src_ptr[2] + edge),
                        pixels.get_ptr(src_ptr[3] + edge),
                    ))),
                    load_u8_rows_x4::<CN>((
                        pixels.get_ptr(src_ptr[4] + edge),
                        pixels.get_ptr(src_ptr[5] + edge),
                        pixels.get_ptr(src_ptr[6] + edge),
                        pixels.get_ptr(src_ptr[7] + edge),
                    )),
                );
                let src_pixel = if wm > 0 {
                    _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(load_u8_rows_x4_wide::<CN>((
                            pixels.get_ptr(src_ptr[0]),
                            pixels.get_ptr(src_ptr[1]),
                            pixels.get_ptr(src_ptr[2]),
                            pixels.get_ptr(src_ptr[3]),
                        ))),
                        load_u8_rows_x4_wide::<CN>((
                            pixels.get_ptr(src_ptr[4]),
                            pixels.get_ptr(src_ptr[5]),
                            pixels.get_ptr(src_ptr[6]),
                            pixels.get_ptr(src_ptr[7]),
                        )),
                    )
                } else {
                    edge_pixels
                };
                let px_lo = _mm256_unpacklo_epi8(src_pixel, z);
                let px_hi = _mm256_unpackhi_epi8(src_pixel, z);

                for i in 0..=radius {
                    _mm256_storeu_si256(stacks_u8.add(i as usize * 32).cast(), src_pixel);
                }

                // sum of weights 1..=radius + 1, at most 8256 here
                let w0 = _mm256_set1_epi32(((radius + 1) * (radius + 2) / 2) as i32);
                let mut sums0 = _mm256_madd_epi16(_mm256_unpacklo_epi16(px_lo, z), w0);
                let mut sums1 = _mm256_madd_epi16(_mm256_unpackhi_epi16(px_lo, z), w0);
                let mut sums2 = _mm256_madd_epi16(_mm256_unpacklo_epi16(px_hi, z), w0);
                let mut sums3 = _mm256_madd_epi16(_mm256_unpackhi_epi16(px_hi, z), w0);

                let wr = _mm256_set1_epi16(radius as i16 + 1);
                let mut sum_out_lo = _mm256_mullo_epi16(px_lo, wr);
                let mut sum_out_hi = _mm256_mullo_epi16(px_hi, wr);

                for i in 1..=radius {
                    if i <= wm {
                        for p in src_ptr.iter_mut() {
                            *p += CN;
                        }
                    }

                    let src_pixel = if i < wm {
                        _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(load_u8_rows_x4_wide::<CN>((
                                pixels.get_ptr(src_ptr[0]),
                                pixels.get_ptr(src_ptr[1]),
                                pixels.get_ptr(src_ptr[2]),
                                pixels.get_ptr(src_ptr[3]),
                            ))),
                            load_u8_rows_x4_wide::<CN>((
                                pixels.get_ptr(src_ptr[4]),
                                pixels.get_ptr(src_ptr[5]),
                                pixels.get_ptr(src_ptr[6]),
                                pixels.get_ptr(src_ptr[7]),
                            )),
                        )
                    } else {
                        edge_pixels
                    };
                    _mm256_storeu_si256(
                        stacks_u8.add((i + radius) as usize * 32).cast(),
                        src_pixel,
                    );

                    let px_lo = _mm256_unpacklo_epi8(src_pixel, z);
                    let px_hi = _mm256_unpackhi_epi8(src_pixel, z);

                    let vj = _mm256_set1_epi32(radius as i32 + 1 - i as i32);

                    sums0 = _mm256_add_epi32(
                        sums0,
                        _mm256_madd_epi16(_mm256_unpacklo_epi16(px_lo, z), vj),
                    );
                    sums1 = _mm256_add_epi32(
                        sums1,
                        _mm256_madd_epi16(_mm256_unpackhi_epi16(px_lo, z), vj),
                    );
                    sums2 = _mm256_add_epi32(
                        sums2,
                        _mm256_madd_epi16(_mm256_unpacklo_epi16(px_hi, z), vj),
                    );
                    sums3 = _mm256_add_epi32(
                        sums3,
                        _mm256_madd_epi16(_mm256_unpackhi_epi16(px_hi, z), vj),
                    );

                    sum_in_lo = _mm256_add_epi16(sum_in_lo, px_lo);
                    sum_in_hi = _mm256_add_epi16(sum_in_hi, px_hi);
                }

                sp = radius;
                xp = radius;
                if xp > wm {
                    xp = wm;
                }

                let mut dst_ptr = [0usize; 8];
                for k in 0..8 {
                    src_ptr[k] = CN * xp as usize + (yy + k) * stride as usize;
                    dst_ptr[k] = (yy + k) * stride as usize;
                }

                // Writes the current output pixel of each row with `$store`.
                macro_rules! write_pixel {
                    ($store:ident) => {{
                        let a0 = _mm256_mul_ps(_mm256_cvtepi32_ps(sums0), v_mul_value);
                        let a1 = _mm256_mul_ps(_mm256_cvtepi32_ps(sums1), v_mul_value);
                        let a2 = _mm256_mul_ps(_mm256_cvtepi32_ps(sums2), v_mul_value);
                        let a3 = _mm256_mul_ps(_mm256_cvtepi32_ps(sums3), v_mul_value);

                        let jv0 =
                            _mm256_packus_epi32(_mm256_cvtps_epi32(a0), _mm256_cvtps_epi32(a1));
                        let jv1 =
                            _mm256_packus_epi32(_mm256_cvtps_epi32(a2), _mm256_cvtps_epi32(a3));
                        let packed = _mm256_packus_epi16(jv0, jv1);

                        $store::<CN>(
                            (
                                pixels.get_ptr(dst_ptr[0]),
                                pixels.get_ptr(dst_ptr[1]),
                                pixels.get_ptr(dst_ptr[2]),
                                pixels.get_ptr(dst_ptr[3]),
                            ),
                            _mm256_castsi256_si128(packed),
                        );
                        $store::<CN>(
                            (
                                pixels.get_ptr(dst_ptr[4]),
                                pixels.get_ptr(dst_ptr[5]),
                                pixels.get_ptr(dst_ptr[6]),
                                pixels.get_ptr(dst_ptr[7]),
                            ),
                            _mm256_extracti128_si256::<1>(packed),
                        );
                    }};
                }

                // One output pixel of each row: write it, then move the window on with
                // `$entering` as the pixels coming in.
                macro_rules! step {
                    ($entering:expr) => {{
                        write_pixel!(store_u8_rows_x4_wide);
                        for p in dst_ptr.iter_mut() {
                            *p += CN;
                        }

                        stack_start = sp + div - radius;
                        if stack_start >= div {
                            stack_start -= div;
                        }

                        let stack_ptr = stacks_u8.add(stack_start as usize * 32);
                        let stack_old = _mm256_loadu_si256(stack_ptr.cast());

                        let src_pixel = $entering;
                        _mm256_storeu_si256(stack_ptr.cast(), src_pixel);

                        sum_in_lo = _mm256_add_epi16(sum_in_lo, _mm256_unpacklo_epi8(src_pixel, z));
                        sum_in_hi = _mm256_add_epi16(sum_in_hi, _mm256_unpackhi_epi8(src_pixel, z));

                        // sums += sum_in - sum_out
                        let d_lo = _mm256_sub_epi16(sum_in_lo, sum_out_lo);
                        let d_hi = _mm256_sub_epi16(sum_in_hi, sum_out_hi);
                        let s_lo = _mm256_srai_epi16::<15>(d_lo);
                        let s_hi = _mm256_srai_epi16::<15>(d_hi);

                        sums0 = _mm256_add_epi32(sums0, _mm256_unpacklo_epi16(d_lo, s_lo));
                        sums1 = _mm256_add_epi32(sums1, _mm256_unpackhi_epi16(d_lo, s_lo));
                        sums2 = _mm256_add_epi32(sums2, _mm256_unpacklo_epi16(d_hi, s_hi));
                        sums3 = _mm256_add_epi32(sums3, _mm256_unpackhi_epi16(d_hi, s_hi));

                        sp += 1;
                        if sp >= div {
                            sp = 0;
                        }

                        let stack_next = _mm256_loadu_si256(stacks_u8.add(sp as usize * 32).cast());
                        let next_lo = _mm256_unpacklo_epi8(stack_next, z);
                        let next_hi = _mm256_unpackhi_epi8(stack_next, z);

                        // sum_out += next - old
                        sum_out_lo = _mm256_add_epi16(
                            sum_out_lo,
                            _mm256_sub_epi16(next_lo, _mm256_unpacklo_epi8(stack_old, z)),
                        );
                        sum_out_hi = _mm256_add_epi16(
                            sum_out_hi,
                            _mm256_sub_epi16(next_hi, _mm256_unpackhi_epi8(stack_old, z)),
                        );

                        sum_in_lo = _mm256_sub_epi16(sum_in_lo, next_lo);
                        sum_in_hi = _mm256_sub_epi16(sum_in_hi, next_hi);
                    }};
                }

                // while the pixel coming in is not the last one of its row
                let fresh = wm.saturating_sub(radius + 1);
                for _ in 0..fresh {
                    for p in src_ptr.iter_mut() {
                        *p += CN;
                    }
                    step!(_mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(load_u8_rows_x4_wide::<CN>((
                            pixels.get_ptr(src_ptr[0]),
                            pixels.get_ptr(src_ptr[1]),
                            pixels.get_ptr(src_ptr[2]),
                            pixels.get_ptr(src_ptr[3]),
                        ))),
                        load_u8_rows_x4_wide::<CN>((
                            pixels.get_ptr(src_ptr[4]),
                            pixels.get_ptr(src_ptr[5]),
                            pixels.get_ptr(src_ptr[6]),
                            pixels.get_ptr(src_ptr[7]),
                        )),
                    ));
                }
                // the window has reached the row's end: the last pixel keeps coming in
                for _ in fresh..wm {
                    step!(edge_pixels);
                }
                // the last pixel is written at its own width, and nothing follows it
                write_pixel!(store_u8_rows_x4);
                yy += 8;
            }
        }

        while yy + 4 <= max_y {
            let mut sums0 = _mm256_setzero_si256();
            let mut sums1 = _mm256_setzero_si256();

            let mut sum_in0 = _mm256_setzero_si256();
            let mut sum_in1 = _mm256_setzero_si256();

            let mut sum_out0 = _mm256_setzero_si256();
            let mut sum_out1 = _mm256_setzero_si256();

            let mut src_ptr0 = stride as usize * yy;
            let mut src_ptr1 = stride as usize * (yy + 1);
            let mut src_ptr2 = stride as usize * (yy + 2);
            let mut src_ptr3 = stride as usize * (yy + 3);

            // The last pixel of each row, read once and before anything is written.
            // Every other pixel has a neighbour after it in its row, so a 3 channel
            // pixel is read and written as 4 bytes there: the 4th one read is ignored,
            // and the 4th one written is the next pixel's first, which was already
            // read and is written next.
            let edge = CN * wm as usize;
            let edge_pixels = (
                load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr0 + edge)),
                load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr1 + edge)),
                load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr2 + edge)),
                load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr3 + edge)),
            );
            let (src_pixel0, src_pixel1, src_pixel2, src_pixel3) = if wm > 0 {
                (
                    load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr0)),
                    load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr1)),
                    load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr2)),
                    load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr3)),
                )
            } else {
                edge_pixels
            };

            let px0 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(src_pixel0), src_pixel1);
            let px1 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(src_pixel2), src_pixel3);

            for i in 0..=radius {
                let stack_value = stacks.get_unchecked_mut(i as usize * 2..);
                _mm256_store_si256(stack_value.as_mut_ptr().cast(), px0);
                _mm256_store_si256(stack_value.get_unchecked_mut(1..).as_mut_ptr().cast(), px1);

                let w = _mm256_set1_epi32(i as i32 + 1);
                sums0 = _mm256_add_epi32(sums0, _mm256_madd_epi16(px0, w));
                sums1 = _mm256_add_epi32(sums1, _mm256_madd_epi16(px1, w));

                sum_out0 = _mm256_add_epi32(sum_out0, px0);
                sum_out1 = _mm256_add_epi32(sum_out1, px1);
            }

            for i in 1..=radius {
                if i <= wm {
                    src_ptr0 += CN;
                    src_ptr1 += CN;
                    src_ptr2 += CN;
                    src_ptr3 += CN;
                }
                let stack_ptr = stacks.get_unchecked_mut((i + radius) as usize * 2..);

                let (src_pixel0, src_pixel1, src_pixel2, src_pixel3) = if i < wm {
                    (
                        load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr0)),
                        load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr1)),
                        load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr2)),
                        load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr3)),
                    )
                } else {
                    edge_pixels
                };

                let px0 =
                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(src_pixel0), src_pixel1);
                let px1 =
                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(src_pixel2), src_pixel3);

                _mm256_store_si256(stack_ptr.as_mut_ptr().cast(), px0);
                _mm256_store_si256(stack_ptr.get_unchecked_mut(1..).as_mut_ptr().cast(), px1);

                let w = _mm256_set1_epi32(radius as i32 + 1 - i as i32);

                sums0 = _mm256_add_epi32(sums0, _mm256_madd_epi16(px0, w));
                sums1 = _mm256_add_epi32(sums1, _mm256_madd_epi16(px1, w));

                sum_in0 = _mm256_add_epi32(sum_in0, px0);
                sum_in1 = _mm256_add_epi32(sum_in1, px1);
            }

            sp = radius;
            xp = radius;
            if xp > wm {
                xp = wm;
            }

            src_ptr0 = CN * xp as usize + yy * stride as usize;
            src_ptr1 = CN * xp as usize + (yy + 1) * stride as usize;
            src_ptr2 = CN * xp as usize + (yy + 2) * stride as usize;
            src_ptr3 = CN * xp as usize + (yy + 3) * stride as usize;

            let mut dst_ptr0 = yy * stride as usize;
            let mut dst_ptr1 = (yy + 1) * stride as usize;
            let mut dst_ptr2 = (yy + 2) * stride as usize;
            let mut dst_ptr3 = (yy + 3) * stride as usize;

            // Writes the current output pixel of each row with `$store`.
            macro_rules! write_pixel {
                ($store:ident) => {{
                    let o0 = _mm256_cvtepi32_ps(sums0);
                    let o1 = _mm256_cvtepi32_ps(sums1);

                    let r0 = _mm256_mul_ps(o0, v_mul_value);
                    let r1 = _mm256_mul_ps(o1, v_mul_value);

                    let cv0 = _mm256_cvtps_epi32(r0);
                    let cv1 = _mm256_cvtps_epi32(r1);

                    $store::<CN>(pixels.get_ptr(dst_ptr0), _mm256_castsi256_si128(cv0));
                    $store::<CN>(pixels.get_ptr(dst_ptr1), _mm256_extracti128_si256::<1>(cv0));
                    $store::<CN>(pixels.get_ptr(dst_ptr2), _mm256_castsi256_si128(cv1));
                    $store::<CN>(pixels.get_ptr(dst_ptr3), _mm256_extracti128_si256::<1>(cv1));
                }};
            }

            // One output pixel of each row: write it, then move the window on with
            // `$entering` as the pixels coming in.
            macro_rules! step {
                ($entering:expr) => {{
                    write_pixel!(store_u8_s32_wide);
                    dst_ptr0 += CN;
                    dst_ptr1 += CN;
                    dst_ptr2 += CN;
                    dst_ptr3 += CN;

                    sums0 = _mm256_sub_epi32(sums0, sum_out0);
                    sums1 = _mm256_sub_epi32(sums1, sum_out1);

                    stack_start = sp + div - radius;
                    if stack_start >= div {
                        stack_start -= div;
                    }
                    let stack = stacks.get_unchecked_mut(stack_start as usize * 2..);

                    let stack_val0 = _mm256_load_si256(stack.as_ptr().cast());
                    let stack_val1 = _mm256_load_si256(stack.get_unchecked(1..).as_ptr().cast());

                    sum_out0 = _mm256_sub_epi32(sum_out0, stack_val0);
                    sum_out1 = _mm256_sub_epi32(sum_out1, stack_val1);

                    let (src_pixel0, src_pixel1, src_pixel2, src_pixel3) = $entering;

                    let px0 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(src_pixel0),
                        src_pixel1,
                    );
                    let px1 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(src_pixel2),
                        src_pixel3,
                    );

                    _mm256_store_si256(stack.as_mut_ptr().cast(), px0);
                    _mm256_store_si256(stack.get_unchecked_mut(1..).as_mut_ptr().cast(), px1);

                    sum_in0 = _mm256_add_epi32(sum_in0, px0);
                    sum_in1 = _mm256_add_epi32(sum_in1, px1);

                    sums0 = _mm256_add_epi32(sums0, sum_in0);
                    sums1 = _mm256_add_epi32(sums1, sum_in1);

                    sp += 1;
                    if sp >= div {
                        sp = 0;
                    }
                    let stack = stacks.get_unchecked(sp as usize * 2..);
                    let stack_val0 = _mm256_load_si256(stack.as_ptr().cast());
                    let stack_val1 = _mm256_load_si256(stack.get_unchecked(1..).as_ptr().cast());

                    sum_out0 = _mm256_add_epi32(sum_out0, stack_val0);
                    sum_out1 = _mm256_add_epi32(sum_out1, stack_val1);

                    sum_in0 = _mm256_sub_epi32(sum_in0, stack_val0);
                    sum_in1 = _mm256_sub_epi32(sum_in1, stack_val1);
                }};
            }

            // while the pixel coming in is not the last one of its row
            let fresh = wm.saturating_sub(radius + 1);
            for _ in 0..fresh {
                src_ptr0 += CN;
                src_ptr1 += CN;
                src_ptr2 += CN;
                src_ptr3 += CN;
                step!((
                    load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr0)),
                    load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr1)),
                    load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr2)),
                    load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr3)),
                ));
            }
            // the window has reached the row's end: the last pixel keeps coming in
            for _ in fresh..wm {
                step!(edge_pixels);
            }
            // the last pixel is written at its own width, and nothing follows it
            write_pixel!(store_u8_s32);
            yy += 4;
        }

        while yy + 2 <= max_y {
            let mut sums0 = _mm256_setzero_si256();

            let mut sum_in0 = _mm256_setzero_si256();

            let mut sum_out0 = _mm256_setzero_si256();

            let mut src_ptr0 = stride as usize * yy;
            let mut src_ptr1 = stride as usize * (yy + 1);

            let src_pixel0 = load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr0));
            let src_pixel1 = load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr1));

            let px0 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(src_pixel0), src_pixel1);

            for i in 0..=radius {
                let stack_value = stacks.get_unchecked_mut(i as usize * 2..);
                _mm256_store_si256(stack_value.as_mut_ptr().cast(), px0);

                let w = _mm256_set1_epi32(i as i32 + 1);
                sums0 = _mm256_add_epi32(sums0, _mm256_madd_epi16(px0, w));

                sum_out0 = _mm256_add_epi32(sum_out0, px0);
            }

            for i in 1..=radius {
                if i <= wm {
                    src_ptr0 += CN;
                    src_ptr1 += CN;
                }
                let stack_ptr = stacks.get_unchecked_mut((i + radius) as usize * 2..);
                let src_pixel0 = load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr0));
                let src_pixel1 = load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr1));

                let px0 =
                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(src_pixel0), src_pixel1);

                _mm256_store_si256(stack_ptr.as_mut_ptr().cast(), px0);

                let w = _mm256_set1_epi32(radius as i32 + 1 - i as i32);

                sums0 = _mm256_add_epi32(sums0, _mm256_madd_epi16(px0, w));

                sum_in0 = _mm256_add_epi32(sum_in0, px0);
            }

            sp = radius;
            xp = radius;
            if xp > wm {
                xp = wm;
            }

            src_ptr0 = CN * xp as usize + yy * stride as usize;
            src_ptr1 = CN * xp as usize + (yy + 1) * stride as usize;

            let mut dst_ptr0 = yy * stride as usize;
            let mut dst_ptr1 = (yy + 1) * stride as usize;

            for _ in 0..width {
                let o0 = _mm256_cvtepi32_ps(sums0);

                let r0 = _mm256_mul_ps(o0, v_mul_value);

                let cv0 = _mm256_cvtps_epi32(r0);

                store_u8_s32::<CN>(pixels.get_ptr(dst_ptr0), _mm256_castsi256_si128(cv0));
                store_u8_s32::<CN>(pixels.get_ptr(dst_ptr1), _mm256_extracti128_si256::<1>(cv0));

                dst_ptr0 += CN;
                dst_ptr1 += CN;

                sums0 = _mm256_sub_epi32(sums0, sum_out0);

                stack_start = sp + div - radius;
                if stack_start >= div {
                    stack_start -= div;
                }
                let stack = stacks.get_unchecked_mut(stack_start as usize * 2..);

                let stack_val0 = _mm256_load_si256(stack.as_mut_ptr().cast());

                sum_out0 = _mm256_sub_epi32(sum_out0, stack_val0);

                if xp < wm {
                    src_ptr0 += CN;
                    src_ptr1 += CN;
                    xp += 1;
                }

                let src_pixel0 = load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr0));
                let src_pixel1 = load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr1));

                let px0 =
                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(src_pixel0), src_pixel1);

                _mm256_store_si256(stack.as_mut_ptr().cast(), px0);

                sum_in0 = _mm256_add_epi32(sum_in0, px0);

                sums0 = _mm256_add_epi32(sums0, sum_in0);

                sp += 1;
                if sp >= div {
                    sp = 0;
                }
                let stack = stacks.get_unchecked(sp as usize * 2..);
                let stack_val0 = _mm256_load_si256(stack.as_ptr().cast());

                sum_out0 = _mm256_add_epi32(sum_out0, stack_val0);

                sum_in0 = _mm256_sub_epi32(sum_in0, stack_val0);
            }

            yy += 2;
        }

        for y in yy..max_y {
            let mut sums = _mm_setzero_si128();
            let mut sum_in = _mm_setzero_si128();
            let mut sum_out = _mm_setzero_si128();

            let mut src_ptr = stride as usize * y;

            let src_pixel = load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr));

            for i in 0..=radius {
                let stack_value = stacks.get_unchecked_mut(i as usize * 2..);
                _mm_store_si128(stack_value.as_mut_ptr().cast(), src_pixel);
                sums = _mm_add_epi32(
                    sums,
                    _mm_madd_epi16(src_pixel, _mm_set1_epi32(i as i32 + 1)),
                );
                sum_out = _mm_add_epi32(sum_out, src_pixel);
            }

            for i in 1..=radius {
                if i <= wm {
                    src_ptr += CN;
                }
                let stack_ptr = stacks.get_unchecked_mut((i + radius) as usize * 2..);
                let src_pixel = load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr));
                _mm_store_si128(stack_ptr.as_mut_ptr().cast(), src_pixel);
                sums = _mm_add_epi32(
                    sums,
                    _mm_madd_epi16(src_pixel, _mm_set1_epi32(radius as i32 + 1 - i as i32)),
                );

                sum_in = _mm_add_epi32(sum_in, src_pixel);
            }

            sp = radius;
            xp = radius;
            if xp > wm {
                xp = wm;
            }

            src_ptr = CN * xp as usize + y * stride as usize;
            let mut dst_ptr = y * stride as usize;
            for _ in 0..width {
                let result = _mm_cvtps_epi32(_mm_mul_ps(
                    _mm_cvtepi32_ps(sums),
                    _mm256_castps256_ps128(v_mul_value),
                ));
                store_u8_s32::<CN>(pixels.get_ptr(dst_ptr), result);
                dst_ptr += CN;

                sums = _mm_sub_epi32(sums, sum_out);

                stack_start = sp + div - radius;
                if stack_start >= div {
                    stack_start -= div;
                }
                let stack = stacks.get_unchecked_mut(stack_start as usize * 2..);

                let stack_val = _mm_load_si128(stack.as_mut_ptr().cast());

                sum_out = _mm_sub_epi32(sum_out, stack_val);

                if xp < wm {
                    src_ptr += CN;
                    xp += 1;
                }

                let src_pixel = load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr));
                _mm_store_si128(stack.as_mut_ptr().cast(), src_pixel);

                sum_in = _mm_add_epi32(sum_in, src_pixel);
                sums = _mm_add_epi32(sums, sum_in);

                sp += 1;
                if sp >= div {
                    sp = 0;
                }
                let stack = stacks.get_unchecked(sp as usize * 2..);
                let stack_val = _mm_load_si128(stack.as_ptr().cast());

                sum_out = _mm_add_epi32(sum_out, stack_val);
                sum_in = _mm_sub_epi32(sum_in, stack_val);
            }
        }
    }
}

impl<const CN: usize> StackBlurWorkingPass<u8, CN> for HorizontalAvxStackBlurPass<CN> {
    fn pass(
        &self,
        pixels: &UnsafeSlice<u8>,
        stride: u32,
        width: u32,
        height: u32,
        radius: u32,
        thread: usize,
        total_threads: usize,
    ) {
        unsafe {
            avx_horiz_pass_impl::<CN>(pixels, stride, width, height, radius, thread, total_threads);
        }
    }
}
