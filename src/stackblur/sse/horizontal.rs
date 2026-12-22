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
use crate::sse::{load_u8_s32_fast, load_u8_s32_fast_wide, store_u8_s32, store_u8_s32_wide};
use crate::stackblur::stack_blur_pass::StackBlurWorkingPass;
use crate::unsafe_slice::UnsafeSlice;
use crate::util::ScratchBuffer;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub(crate) struct HorizontalSseStackBlurPass<const CN: usize> {}

impl<const CN: usize> Default for HorizontalSseStackBlurPass<CN> {
    fn default() -> Self {
        HorizontalSseStackBlurPass::<CN> {}
    }
}

#[inline]
#[target_feature(enable = "sse4.1")]
fn sse_horiz_pass_impl<const CN: usize>(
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
        let mut scratch_buffer = ScratchBuffer::<i32, 1024>::new(4 * div * 2);
        let stacks = scratch_buffer.as_mut_slice();

        let v_mul_value = _mm_set1_ps(1. / ((radius as f32 + 1.) * (radius as f32 + 1.)));

        let wm = width - 1;
        let div = (radius * 2) + 1;

        let min_y = thread * height as usize / total_threads;
        let max_y = (thread + 1) * height as usize / total_threads;

        let mut yy = min_y;

        while yy + 2 <= max_y {
            let mut sums0 = _mm_setzero_si128();
            let mut sums1 = _mm_setzero_si128();

            let mut sum_in0 = _mm_setzero_si128();
            let mut sum_in1 = _mm_setzero_si128();

            let mut sum_out0 = _mm_setzero_si128();
            let mut sum_out1 = _mm_setzero_si128();

            let mut src_ptr0 = stride as usize * yy;
            let mut src_ptr1 = stride as usize * (yy + 1);

            // The last pixel of each row, read once and before anything is written.
            // Every other pixel has a neighbour after it in its row, so a 3 channel
            // pixel is read and written as 4 bytes there: the 4th one read is ignored,
            // and the 4th one written is the next pixel's first, which was already
            // read and is written next.
            let edge = CN * wm as usize;
            let edge_pixels = (
                load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr0 + edge)),
                load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr1 + edge)),
            );
            let (src_pixel0, src_pixel1) = if wm > 0 {
                (
                    load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr0)),
                    load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr1)),
                )
            } else {
                edge_pixels
            };

            for i in 0..=radius {
                let stack_value = stacks.as_mut_ptr().add(i as usize * 4 * 2);
                _mm_storeu_si128(stack_value.cast(), src_pixel0);
                _mm_storeu_si128(stack_value.add(4).cast(), src_pixel1);

                let w = _mm_set1_epi32(i as i32 + 1);
                sums0 = _mm_add_epi32(sums0, _mm_madd_epi16(src_pixel0, w));
                sums1 = _mm_add_epi32(sums1, _mm_madd_epi16(src_pixel1, w));

                sum_out0 = _mm_add_epi32(sum_out0, src_pixel0);
                sum_out1 = _mm_add_epi32(sum_out1, src_pixel1);
            }

            for i in 1..=radius {
                if i <= wm {
                    src_ptr0 += CN;
                    src_ptr1 += CN;
                }
                let stack_ptr = stacks.as_mut_ptr().add((i + radius) as usize * 4 * 2);
                let (src_pixel0, src_pixel1) = if i < wm {
                    (
                        load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr0)),
                        load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr1)),
                    )
                } else {
                    edge_pixels
                };

                _mm_storeu_si128(stack_ptr as *mut __m128i, src_pixel0);
                _mm_storeu_si128(stack_ptr.add(4) as *mut __m128i, src_pixel1);

                let w = _mm_set1_epi32(radius as i32 + 1 - i as i32);

                sums0 = _mm_add_epi32(sums0, _mm_madd_epi16(src_pixel0, w));
                sums1 = _mm_add_epi32(sums1, _mm_madd_epi16(src_pixel1, w));

                sum_in0 = _mm_add_epi32(sum_in0, src_pixel0);
                sum_in1 = _mm_add_epi32(sum_in1, src_pixel1);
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

            // Writes the current output pixel of each row with `$store`.
            macro_rules! write_pixel {
                ($store:ident) => {{
                    let o0 = _mm_cvtepi32_ps(sums0);
                    let o1 = _mm_cvtepi32_ps(sums1);

                    let r0 = _mm_mul_ps(o0, v_mul_value);
                    let r1 = _mm_mul_ps(o1, v_mul_value);

                    $store::<CN>(pixels.get_ptr(dst_ptr0), _mm_cvtps_epi32(r0));
                    $store::<CN>(pixels.get_ptr(dst_ptr1), _mm_cvtps_epi32(r1));
                }};
            }

            // One output pixel of each row: write it, then move the window on with
            // `$entering` as the pixels coming in.
            macro_rules! step {
                ($entering:expr) => {{
                    write_pixel!(store_u8_s32_wide);
                    dst_ptr0 += CN;
                    dst_ptr1 += CN;

                    sums0 = _mm_sub_epi32(sums0, sum_out0);
                    sums1 = _mm_sub_epi32(sums1, sum_out1);

                    stack_start = sp + div - radius;
                    if stack_start >= div {
                        stack_start -= div;
                    }
                    let stack = stacks.as_mut_ptr().add(stack_start as usize * 4 * 2);

                    let stack_val0 = _mm_loadu_si128(stack as *const __m128i);
                    let stack_val1 = _mm_loadu_si128(stack.add(4) as *const __m128i);

                    sum_out0 = _mm_sub_epi32(sum_out0, stack_val0);
                    sum_out1 = _mm_sub_epi32(sum_out1, stack_val1);

                    let (src_pixel0, src_pixel1) = $entering;

                    _mm_storeu_si128(stack as *mut __m128i, src_pixel0);
                    _mm_storeu_si128(stack.add(4) as *mut __m128i, src_pixel1);

                    sum_in0 = _mm_add_epi32(sum_in0, src_pixel0);
                    sum_in1 = _mm_add_epi32(sum_in1, src_pixel1);

                    sums0 = _mm_add_epi32(sums0, sum_in0);
                    sums1 = _mm_add_epi32(sums1, sum_in1);

                    sp += 1;
                    if sp >= div {
                        sp = 0;
                    }
                    let stack = stacks.as_mut_ptr().add(sp as usize * 4 * 2);
                    let stack_val0 = _mm_loadu_si128(stack as *const __m128i);
                    let stack_val1 = _mm_loadu_si128(stack.add(4) as *const __m128i);

                    sum_out0 = _mm_add_epi32(sum_out0, stack_val0);
                    sum_out1 = _mm_add_epi32(sum_out1, stack_val1);

                    sum_in0 = _mm_sub_epi32(sum_in0, stack_val0);
                    sum_in1 = _mm_sub_epi32(sum_in1, stack_val1);
                }};
            }

            // while the pixel coming in is not the last one of its row
            let fresh = wm.saturating_sub(radius + 1);
            for _ in 0..fresh {
                src_ptr0 += CN;
                src_ptr1 += CN;
                step!((
                    load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr0)),
                    load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr1)),
                ));
            }
            // the window has reached the row's end: the last pixel keeps coming in
            for _ in fresh..wm {
                step!(edge_pixels);
            }
            // the last pixel is written at its own width, and nothing follows it
            write_pixel!(store_u8_s32);
            yy += 2;
        }

        for y in yy..max_y {
            let mut sums = _mm_setzero_si128();
            let mut sum_in = _mm_setzero_si128();
            let mut sum_out = _mm_setzero_si128();

            let mut src_ptr = stride as usize * y;

            let src_ld = pixels.get_ptr(src_ptr) as *const i32;
            let src_pixel = load_u8_s32_fast::<CN>(src_ld as *const u8);

            for i in 0..=radius {
                let stack_value = stacks.as_mut_ptr().add(i as usize * 4);
                _mm_storeu_si128(stack_value as *mut __m128i, src_pixel);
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
                let stack_ptr = stacks.as_mut_ptr().add((i + radius) as usize * 4);
                let src_pixel = load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr));
                _mm_storeu_si128(stack_ptr as *mut __m128i, src_pixel);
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
                let result = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(sums), v_mul_value));
                store_u8_s32::<CN>(pixels.get_ptr(dst_ptr), result);
                dst_ptr += CN;

                sums = _mm_sub_epi32(sums, sum_out);

                stack_start = sp + div - radius;
                if stack_start >= div {
                    stack_start -= div;
                }
                let stack = stacks.as_mut_ptr().add(stack_start as usize * 4);

                let stack_val = _mm_loadu_si128(stack as *const __m128i);

                sum_out = _mm_sub_epi32(sum_out, stack_val);

                if xp < wm {
                    src_ptr += CN;
                    xp += 1;
                }

                let src_pixel = load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr));
                _mm_storeu_si128(stack as *mut __m128i, src_pixel);

                sum_in = _mm_add_epi32(sum_in, src_pixel);
                sums = _mm_add_epi32(sums, sum_in);

                sp += 1;
                if sp >= div {
                    sp = 0;
                }
                let stack = stacks.as_mut_ptr().add(sp as usize * 4);
                let stack_val = _mm_loadu_si128(stack as *const __m128i);

                sum_out = _mm_add_epi32(sum_out, stack_val);
                sum_in = _mm_sub_epi32(sum_in, stack_val);
            }
        }
    }
}

impl<const CN: usize> StackBlurWorkingPass<u8, CN> for HorizontalSseStackBlurPass<CN> {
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
            sse_horiz_pass_impl::<CN>(pixels, stride, width, height, radius, thread, total_threads);
        }
    }
}
