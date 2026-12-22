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
use crate::neon::{
    load_u8_rows_x4, load_u8_rows_x4_wide, load_u8_s32_fast, load_u8_s32_fast_wide,
    store_u8_rows_x4, store_u8_rows_x4_wide, store_u8_s32, store_u8_s32_x4, store_u8_s32_x4_wide,
};
use crate::stackblur::neon::NeonVectorI32x4;
use crate::stackblur::stack_blur_pass::StackBlurWorkingPass;
use crate::unsafe_slice::UnsafeSlice;
use crate::util::ScratchBuffer;
use std::arch::aarch64::*;

pub(crate) struct HorizontalNeonStackBlurPass<const CN: usize> {}

impl<const CN: usize> Default for HorizontalNeonStackBlurPass<CN> {
    fn default() -> Self {
        HorizontalNeonStackBlurPass::<CN> {}
    }
}

impl<const CN: usize> StackBlurWorkingPass<u8, CN> for HorizontalNeonStackBlurPass<CN> {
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
            let min_y = thread * height as usize / total_threads;
            let max_y = (thread + 1) * height as usize / total_threads;

            let div = ((radius * 2) + 1) as usize;
            let mut _xp;
            let mut sp;
            let mut stack_start;
            let mut scratch_buffer = ScratchBuffer::<[NeonVectorI32x4; 4], 2048>::new(div);
            let stacks = scratch_buffer.as_mut_slice();

            let mul_value = vdupq_n_f32(1. / ((radius as f32 + 1.) * (radius as f32 + 1.)));

            let wm = width - 1;
            let div = (radius * 2) + 1;

            let mut yy = min_y;

            // Narrow path: one pixel from each of 4 rows is packed into a single u8 vector,
            // the stack keeps those raw bytes, `sum_in`/`sum_out` are u16 (at most
            // 255 * (radius + 1), so this holds for radius <= 256) and only `sums` is 32-bit.
            // Bit-exact with the 32-bit loop below.
            if radius <= 256 {
                let stacks_u8 = stacks.as_mut_ptr() as *mut u8;

                while yy + 4 <= max_y {
                    let mut sums0 = vdupq_n_u32(0);
                    let mut sums1 = vdupq_n_u32(0);
                    let mut sums2 = vdupq_n_u32(0);
                    let mut sums3 = vdupq_n_u32(0);

                    let mut sum_in_lo = vdupq_n_u16(0);
                    let mut sum_in_hi = vdupq_n_u16(0);

                    let mut src_ptr0 = stride as usize * yy;
                    let mut src_ptr1 = stride as usize * (yy + 1);
                    let mut src_ptr2 = stride as usize * (yy + 2);
                    let mut src_ptr3 = stride as usize * (yy + 3);

                    // The last pixel of each row, read once and before anything is written.
                    // Every other pixel has a neighbour after it in the same row, so a
                    // 3 channel row is read and written 4 bytes at a time there: the
                    // 4th byte read is ignored, and the 4th byte written is the next
                    // pixel's first one, which was already read and is written next.
                    let edge = CN * wm as usize;
                    let edge_pixel = load_u8_rows_x4::<CN>((
                        pixels.get_ptr(src_ptr0 + edge),
                        pixels.get_ptr(src_ptr1 + edge),
                        pixels.get_ptr(src_ptr2 + edge),
                        pixels.get_ptr(src_ptr3 + edge),
                    ));
                    let src_pixel = if wm > 0 {
                        load_u8_rows_x4_wide::<CN>((
                            pixels.get_ptr(src_ptr0),
                            pixels.get_ptr(src_ptr1),
                            pixels.get_ptr(src_ptr2),
                            pixels.get_ptr(src_ptr3),
                        ))
                    } else {
                        edge_pixel
                    };
                    let px_lo = vmovl_u8(vget_low_u8(src_pixel));
                    let px_hi = vmovl_high_u8(src_pixel);

                    for i in 0..=radius {
                        vst1q_u8(stacks_u8.add(i as usize * 16), src_pixel);
                    }

                    // sum of weights 1..=radius + 1
                    let w0 = vdupq_n_u32((radius + 1) * (radius + 2) / 2);
                    sums0 = vmlaq_u32(sums0, vmovl_u16(vget_low_u16(px_lo)), w0);
                    sums1 = vmlaq_u32(sums1, vmovl_high_u16(px_lo), w0);
                    sums2 = vmlaq_u32(sums2, vmovl_u16(vget_low_u16(px_hi)), w0);
                    sums3 = vmlaq_u32(sums3, vmovl_high_u16(px_hi), w0);

                    let mut sum_out_lo = vmulq_n_u16(px_lo, radius as u16 + 1);
                    let mut sum_out_hi = vmulq_n_u16(px_hi, radius as u16 + 1);

                    for i in 1..=radius {
                        if i <= wm {
                            src_ptr0 += CN;
                            src_ptr1 += CN;
                            src_ptr2 += CN;
                            src_ptr3 += CN;
                        }

                        let src_pixel = if i < wm {
                            load_u8_rows_x4_wide::<CN>((
                                pixels.get_ptr(src_ptr0),
                                pixels.get_ptr(src_ptr1),
                                pixels.get_ptr(src_ptr2),
                                pixels.get_ptr(src_ptr3),
                            ))
                        } else {
                            edge_pixel
                        };
                        vst1q_u8(stacks_u8.add((i + radius) as usize * 16), src_pixel);

                        let px_lo = vmovl_u8(vget_low_u8(src_pixel));
                        let px_hi = vmovl_high_u8(src_pixel);

                        let vj = vdup_n_u16((radius + 1 - i) as u16);

                        sums0 = vmlal_u16(sums0, vget_low_u16(px_lo), vj);
                        sums1 = vmlal_u16(sums1, vget_high_u16(px_lo), vj);
                        sums2 = vmlal_u16(sums2, vget_low_u16(px_hi), vj);
                        sums3 = vmlal_u16(sums3, vget_high_u16(px_hi), vj);

                        sum_in_lo = vaddq_u16(sum_in_lo, px_lo);
                        sum_in_hi = vaddq_u16(sum_in_hi, px_hi);
                    }

                    sp = radius;
                    _xp = radius;
                    if _xp > wm {
                        _xp = wm;
                    }

                    src_ptr0 = CN * _xp as usize + yy * stride as usize;
                    src_ptr1 = CN * _xp as usize + (yy + 1) * stride as usize;
                    src_ptr2 = CN * _xp as usize + (yy + 2) * stride as usize;
                    src_ptr3 = CN * _xp as usize + (yy + 3) * stride as usize;

                    let mut dst_ptr0 = yy * stride as usize;
                    let mut dst_ptr1 = (yy + 1) * stride as usize;
                    let mut dst_ptr2 = (yy + 2) * stride as usize;
                    let mut dst_ptr3 = (yy + 3) * stride as usize;

                    // Writes the current output pixel of each row with `$store`.
                    macro_rules! write_pixel {
                        ($store:ident) => {{
                            let scaled_val0 =
                                vcvtaq_s32_f32(vmulq_f32(vcvtq_f32_u32(sums0), mul_value));
                            let scaled_val1 =
                                vcvtaq_s32_f32(vmulq_f32(vcvtq_f32_u32(sums1), mul_value));
                            let scaled_val2 =
                                vcvtaq_s32_f32(vmulq_f32(vcvtq_f32_u32(sums2), mul_value));
                            let scaled_val3 =
                                vcvtaq_s32_f32(vmulq_f32(vcvtq_f32_u32(sums3), mul_value));

                            let dst = (
                                pixels.get_ptr(dst_ptr0),
                                pixels.get_ptr(dst_ptr1),
                                pixels.get_ptr(dst_ptr2),
                                pixels.get_ptr(dst_ptr3),
                            );
                            $store::<CN>(
                                dst,
                                int32x4x4_t(scaled_val0, scaled_val1, scaled_val2, scaled_val3),
                            );
                        }};
                    }

                    // One output pixel of each row: write it, then move the window on
                    // with `$entering` as the pixel coming in.
                    macro_rules! step {
                        ($entering:expr) => {{
                            write_pixel!(store_u8_rows_x4_wide);

                            dst_ptr0 += CN;
                            dst_ptr1 += CN;
                            dst_ptr2 += CN;
                            dst_ptr3 += CN;

                            sums0 = vsubw_u16(sums0, vget_low_u16(sum_out_lo));
                            sums1 = vsubw_high_u16(sums1, sum_out_lo);
                            sums2 = vsubw_u16(sums2, vget_low_u16(sum_out_hi));
                            sums3 = vsubw_high_u16(sums3, sum_out_hi);

                            stack_start = sp + div - radius;
                            if stack_start >= div {
                                stack_start -= div;
                            }

                            let stack_ptr = stacks_u8.add(stack_start as usize * 16);
                            let stack_val = vld1q_u8(stack_ptr);

                            sum_out_lo = vsubw_u8(sum_out_lo, vget_low_u8(stack_val));
                            sum_out_hi = vsubw_high_u8(sum_out_hi, stack_val);

                            let src_pixel = $entering;
                            vst1q_u8(stack_ptr, src_pixel);

                            sum_in_lo = vaddw_u8(sum_in_lo, vget_low_u8(src_pixel));
                            sum_in_hi = vaddw_high_u8(sum_in_hi, src_pixel);

                            sums0 = vaddw_u16(sums0, vget_low_u16(sum_in_lo));
                            sums1 = vaddw_high_u16(sums1, sum_in_lo);
                            sums2 = vaddw_u16(sums2, vget_low_u16(sum_in_hi));
                            sums3 = vaddw_high_u16(sums3, sum_in_hi);

                            sp += 1;
                            if sp >= div {
                                sp = 0;
                            }

                            let stack_val = vld1q_u8(stacks_u8.add(sp as usize * 16));

                            sum_out_lo = vaddw_u8(sum_out_lo, vget_low_u8(stack_val));
                            sum_out_hi = vaddw_high_u8(sum_out_hi, stack_val);

                            sum_in_lo = vsubw_u8(sum_in_lo, vget_low_u8(stack_val));
                            sum_in_hi = vsubw_high_u8(sum_in_hi, stack_val);
                        }};
                    }

                    // while the pixel coming in is not the last one of its row
                    let fresh = wm.saturating_sub(radius + 1);
                    for _ in 0..fresh {
                        src_ptr0 += CN;
                        src_ptr1 += CN;
                        src_ptr2 += CN;
                        src_ptr3 += CN;
                        step!(load_u8_rows_x4_wide::<CN>((
                            pixels.get_ptr(src_ptr0),
                            pixels.get_ptr(src_ptr1),
                            pixels.get_ptr(src_ptr2),
                            pixels.get_ptr(src_ptr3),
                        )));
                    }
                    // the window has reached the row's end: the last pixel keeps coming in
                    for _ in fresh..wm {
                        step!(edge_pixel);
                    }
                    // the last pixel is written at its own width, and nothing follows it
                    write_pixel!(store_u8_rows_x4);

                    yy += 4;
                }
            }

            while yy + 4 <= max_y {
                let mut sums0 = vdupq_n_s32(0i32);
                let mut sums1 = vdupq_n_s32(0i32);
                let mut sums2 = vdupq_n_s32(0i32);
                let mut sums3 = vdupq_n_s32(0i32);

                let mut sum_in0 = vdupq_n_s32(0i32);
                let mut sum_in1 = vdupq_n_s32(0i32);
                let mut sum_in2 = vdupq_n_s32(0i32);
                let mut sum_in3 = vdupq_n_s32(0i32);

                let mut sum_out0 = vdupq_n_s32(0i32);
                let mut sum_out1 = vdupq_n_s32(0i32);
                let mut sum_out2 = vdupq_n_s32(0i32);
                let mut sum_out3 = vdupq_n_s32(0i32);

                let mut src_ptr0 = stride as usize * yy;
                let mut src_ptr1 = stride as usize * (yy + 1);
                let mut src_ptr2 = stride as usize * (yy + 2);
                let mut src_ptr3 = stride as usize * (yy + 3);

                // The last pixel of each row, read once and before anything is written;
                // every other pixel is read and written 4 bytes at a time, see the
                // narrow path above.
                let edge = CN * wm as usize;
                let edge_pixels = (
                    load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr0 + edge)),
                    load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr1 + edge)),
                    load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr2 + edge)),
                    load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr3 + edge)),
                );
                // The pixel at `src_ptr*` of each row, which is not the last of its row.
                macro_rules! load_rows {
                    () => {
                        (
                            load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr0)),
                            load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr1)),
                            load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr2)),
                            load_u8_s32_fast_wide::<CN>(pixels.get_ptr(src_ptr3)),
                        )
                    };
                }
                let (src_pixel0, src_pixel1, src_pixel2, src_pixel3) =
                    if wm > 0 { load_rows!() } else { edge_pixels };

                for i in 0..=radius {
                    let stack_value = stacks.get_unchecked_mut(i as usize);
                    vst1q_s32(stack_value.as_mut_ptr().cast(), src_pixel0);
                    vst1q_s32(stack_value[1..].as_mut_ptr().cast(), src_pixel1);
                    vst1q_s32(stack_value[2..].as_mut_ptr().cast(), src_pixel2);
                    vst1q_s32(stack_value[3..].as_mut_ptr().cast(), src_pixel3);

                    let w = vdupq_n_s32(i as i32 + 1);

                    sums0 = vmlaq_s32(sums0, src_pixel0, w);
                    sums1 = vmlaq_s32(sums1, src_pixel1, w);
                    sums2 = vmlaq_s32(sums2, src_pixel2, w);
                    sums3 = vmlaq_s32(sums3, src_pixel3, w);

                    sum_out0 = vaddq_s32(sum_out0, src_pixel0);
                    sum_out1 = vaddq_s32(sum_out1, src_pixel1);
                    sum_out2 = vaddq_s32(sum_out2, src_pixel2);
                    sum_out3 = vaddq_s32(sum_out3, src_pixel3);
                }

                for i in 1..=radius {
                    if i <= wm {
                        src_ptr0 += CN;
                        src_ptr1 += CN;
                        src_ptr2 += CN;
                        src_ptr3 += CN;
                    }
                    let stack_ptr = stacks.get_unchecked_mut((i + radius) as usize);

                    let (src_pixel0, src_pixel1, src_pixel2, src_pixel3) =
                        if i < wm { load_rows!() } else { edge_pixels };

                    vst1q_s32(stack_ptr.as_mut_ptr().cast(), src_pixel0);
                    vst1q_s32(stack_ptr[1..].as_mut_ptr().cast(), src_pixel1);
                    vst1q_s32(stack_ptr[2..].as_mut_ptr().cast(), src_pixel2);
                    vst1q_s32(stack_ptr[3..].as_mut_ptr().cast(), src_pixel3);

                    let w = vdupq_n_s32(radius as i32 + 1 - i as i32);

                    sums0 = vmlaq_s32(sums0, src_pixel0, w);
                    sums1 = vmlaq_s32(sums1, src_pixel1, w);
                    sums2 = vmlaq_s32(sums2, src_pixel2, w);
                    sums3 = vmlaq_s32(sums3, src_pixel3, w);

                    sum_in0 = vaddq_s32(sum_in0, src_pixel0);
                    sum_in1 = vaddq_s32(sum_in1, src_pixel1);
                    sum_in2 = vaddq_s32(sum_in2, src_pixel2);
                    sum_in3 = vaddq_s32(sum_in3, src_pixel3);
                }

                sp = radius;
                _xp = radius;
                if _xp > wm {
                    _xp = wm;
                }

                src_ptr0 = CN * _xp as usize + yy * stride as usize;
                src_ptr1 = CN * _xp as usize + (yy + 1) * stride as usize;
                src_ptr2 = CN * _xp as usize + (yy + 2) * stride as usize;
                src_ptr3 = CN * _xp as usize + (yy + 3) * stride as usize;

                let mut dst_ptr0 = yy * stride as usize;
                let mut dst_ptr1 = (yy + 1) * stride as usize;
                let mut dst_ptr2 = (yy + 2) * stride as usize;
                let mut dst_ptr3 = (yy + 3) * stride as usize;

                // Writes the current output pixel of each row with `$store`.
                macro_rules! write_pixel {
                    ($store:ident) => {{
                        let casted_sum0 = vcvtq_f32_s32(sums0);
                        let casted_sum1 = vcvtq_f32_s32(sums1);
                        let casted_sum2 = vcvtq_f32_s32(sums2);
                        let casted_sum3 = vcvtq_f32_s32(sums3);

                        let j0 = vmulq_f32(casted_sum0, mul_value);
                        let j1 = vmulq_f32(casted_sum1, mul_value);
                        let j2 = vmulq_f32(casted_sum2, mul_value);
                        let j3 = vmulq_f32(casted_sum3, mul_value);

                        let scaled_val0 = vcvtaq_s32_f32(j0);
                        let scaled_val1 = vcvtaq_s32_f32(j1);
                        let scaled_val2 = vcvtaq_s32_f32(j2);
                        let scaled_val3 = vcvtaq_s32_f32(j3);

                        let dst = (
                            pixels.get_ptr(dst_ptr0),
                            pixels.get_ptr(dst_ptr1),
                            pixels.get_ptr(dst_ptr2),
                            pixels.get_ptr(dst_ptr3),
                        );
                        $store::<CN>(
                            dst,
                            int32x4x4_t(scaled_val0, scaled_val1, scaled_val2, scaled_val3),
                        );
                    }};
                }

                // One output pixel of each row: write it, then move the window on
                // with `$entering` as the pixels coming in.
                macro_rules! step {
                    ($entering:expr) => {{
                        write_pixel!(store_u8_s32_x4_wide);

                        dst_ptr0 += CN;
                        dst_ptr1 += CN;
                        dst_ptr2 += CN;
                        dst_ptr3 += CN;

                        sums0 = vsubq_s32(sums0, sum_out0);
                        sums1 = vsubq_s32(sums1, sum_out1);
                        sums2 = vsubq_s32(sums2, sum_out2);
                        sums3 = vsubq_s32(sums3, sum_out3);

                        stack_start = sp + div - radius;
                        if stack_start >= div {
                            stack_start -= div;
                        }
                        let stack = stacks.get_unchecked_mut(stack_start as usize);

                        let stack_val0 = vld1q_s32(stack.as_ptr().cast());
                        let stack_val1 = vld1q_s32(stack[1..].as_ptr().cast());
                        let stack_val2 = vld1q_s32(stack[2..].as_ptr().cast());
                        let stack_val3 = vld1q_s32(stack[3..].as_ptr().cast());

                        sum_out0 = vsubq_s32(sum_out0, stack_val0);
                        sum_out1 = vsubq_s32(sum_out1, stack_val1);
                        sum_out2 = vsubq_s32(sum_out2, stack_val2);
                        sum_out3 = vsubq_s32(sum_out3, stack_val3);

                        let (src_pixel0, src_pixel1, src_pixel2, src_pixel3) = $entering;

                        vst1q_s32(stack.as_mut_ptr().cast(), src_pixel0);
                        vst1q_s32(stack[1..].as_mut_ptr().cast(), src_pixel1);
                        vst1q_s32(stack[2..].as_mut_ptr().cast(), src_pixel2);
                        vst1q_s32(stack[3..].as_mut_ptr().cast(), src_pixel3);

                        sum_in0 = vaddq_s32(sum_in0, src_pixel0);
                        sum_in1 = vaddq_s32(sum_in1, src_pixel1);
                        sum_in2 = vaddq_s32(sum_in2, src_pixel2);
                        sum_in3 = vaddq_s32(sum_in3, src_pixel3);

                        sums0 = vaddq_s32(sums0, sum_in0);
                        sums1 = vaddq_s32(sums1, sum_in1);
                        sums2 = vaddq_s32(sums2, sum_in2);
                        sums3 = vaddq_s32(sums3, sum_in3);

                        sp += 1;
                        if sp >= div {
                            sp = 0;
                        }
                        let stack = stacks.get_unchecked(sp as usize);
                        let stack_val0 = vld1q_s32(stack.as_ptr().cast());
                        let stack_val1 = vld1q_s32(stack[1..].as_ptr().cast());
                        let stack_val2 = vld1q_s32(stack[2..].as_ptr().cast());
                        let stack_val3 = vld1q_s32(stack[3..].as_ptr().cast());

                        sum_out0 = vaddq_s32(sum_out0, stack_val0);
                        sum_out1 = vaddq_s32(sum_out1, stack_val1);
                        sum_out2 = vaddq_s32(sum_out2, stack_val2);
                        sum_out3 = vaddq_s32(sum_out3, stack_val3);

                        sum_in0 = vsubq_s32(sum_in0, stack_val0);
                        sum_in1 = vsubq_s32(sum_in1, stack_val1);
                        sum_in2 = vsubq_s32(sum_in2, stack_val2);
                        sum_in3 = vsubq_s32(sum_in3, stack_val3);
                    }};
                }

                // while the pixel coming in is not the last one of its row
                let fresh = wm.saturating_sub(radius + 1);
                for _ in 0..fresh {
                    src_ptr0 += CN;
                    src_ptr1 += CN;
                    src_ptr2 += CN;
                    src_ptr3 += CN;
                    step!(load_rows!());
                }
                // the window has reached the row's end: the last pixel keeps coming in
                for _ in fresh..wm {
                    step!(edge_pixels);
                }
                // the last pixel is written at its own width, and nothing follows it
                write_pixel!(store_u8_s32_x4);

                yy += 4;
            }

            for y in yy..max_y {
                let mut sums = vdupq_n_s32(0i32);
                let mut sum_in = vdupq_n_s32(0i32);
                let mut sum_out = vdupq_n_s32(0i32);

                let mut src_ptr = stride as usize * y; // start of line (0,y)

                let src_pixel = load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr));

                for i in 0..=radius {
                    let stack_value = stacks.get_unchecked_mut(i as usize);
                    vst1q_s32(stack_value.as_mut_ptr().cast(), src_pixel);
                    sums = vmlaq_n_s32(sums, src_pixel, i as i32 + 1);
                    sum_out = vaddq_s32(sum_out, src_pixel);
                }

                for i in 1..=radius {
                    if i <= wm {
                        src_ptr += CN;
                    }
                    let stack_ptr = stacks.get_unchecked_mut((i + radius) as usize);
                    let src_pixel = load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr));
                    vst1q_s32(stack_ptr.as_mut_ptr().cast(), src_pixel);
                    sums = vmlaq_n_s32(sums, src_pixel, radius as i32 + 1 - i as i32);

                    sum_in = vaddq_s32(sum_in, src_pixel);
                }

                sp = radius;
                _xp = radius;
                if _xp > wm {
                    _xp = wm;
                }

                src_ptr = CN * _xp as usize + y * stride as usize;

                let mut dst_ptr = y * stride as usize;
                for _ in 0..width {
                    let casted_sum = vcvtq_f32_s32(sums);
                    let scaled_val = vcvtaq_s32_f32(vmulq_f32(casted_sum, mul_value));
                    store_u8_s32::<CN>(pixels.get_ptr(dst_ptr), scaled_val);
                    dst_ptr += CN;

                    sums = vsubq_s32(sums, sum_out);

                    stack_start = sp + div - radius;
                    if stack_start >= div {
                        stack_start -= div;
                    }
                    let stack = stacks.get_unchecked_mut(stack_start as usize);

                    let stack_val = vld1q_s32(stack.as_ptr().cast());

                    sum_out = vsubq_s32(sum_out, stack_val);

                    if _xp < wm {
                        src_ptr += CN;
                        _xp += 1;
                    }

                    let src_pixel = load_u8_s32_fast::<CN>(pixels.get_ptr(src_ptr));
                    vst1q_s32(stack.as_mut_ptr().cast(), src_pixel);

                    sum_in = vaddq_s32(sum_in, src_pixel);
                    sums = vaddq_s32(sums, sum_in);

                    sp += 1;
                    if sp >= div {
                        sp = 0;
                    }
                    let stack = stacks.get_unchecked(sp as usize..);
                    let stack_val = vld1q_s32(stack.as_ptr().cast());

                    sum_out = vaddq_s32(sum_out, stack_val);
                    sum_in = vsubq_s32(sum_in, stack_val);
                }
            }
        }
    }
}
