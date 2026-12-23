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

use crate::neon::store_u16x4_wide;
use crate::neon::{load_u16_wide, store_u16_u32_x4_wide};
use std::arch::aarch64::*;

use crate::box_filter::box_blur::{BoxMean, MEAN_BY_DIVISION, RoundedMean};
use crate::neon::{load_u16, store_u16_u32_x4, store_u16x4, vdivq_s32};
use crate::reciprocal::FULL;
use crate::unsafe_slice::UnsafeSlice;
use crate::util::ScratchBuffer;

/// For odd width k, a mean is at least 1/(2k) from any half. Rounding 1/k
/// to Q31 changes the product by at most 65535*k/2³², strictly less than
/// 1/(2k) through k = 181. A single rounding multiply then gives the same
/// result as adding half the kernel and dividing.
pub(super) const MEAN_BY_Q31: u8 = 2;

#[inline]
pub(super) fn by_q31(radius: u32) -> bool {
    (1..=90).contains(&radius)
}

#[inline(always)]
pub(crate) fn mean_u32<const FORM: u8>(sum: uint32x4_t, of: RoundedMean) -> uint32x4_t {
    unsafe {
        if FORM == MEAN_BY_Q31 {
            let reciprocal = ((1u32 << 31) + of.half) / (2 * of.half + 1);
            vreinterpretq_u32_s32(vqrdmulhq_n_s32(
                vreinterpretq_s32_u32(sum),
                reciprocal as i32,
            ))
        } else {
            let whole = vaddq_u32(sum, vdupq_n_u32(of.half));
            vreinterpretq_u32_s32(vdivq_s32::<FULL>(vreinterpretq_s32_u32(whole), of.by))
        }
    }
}

#[inline(always)]
fn mul_set_v4<const FORM: u8>(
    s1: uint32x4_t,
    s2: uint32x4_t,
    s3: uint32x4_t,
    s4: uint32x4_t,
    w: RoundedMean,
) -> (uint32x4_t, uint32x4_t, uint32x4_t, uint32x4_t) {
    (
        mean_u32::<FORM>(s1, w),
        mean_u32::<FORM>(s2, w),
        mean_u32::<FORM>(s3, w),
        mean_u32::<FORM>(s4, w),
    )
}

#[inline(always)]
fn mul_set_v2<const FORM: u8>(
    s1: uint32x4_t,
    s2: uint32x4_t,
    w: RoundedMean,
) -> (uint32x4_t, uint32x4_t) {
    (mean_u32::<FORM>(s1, w), mean_u32::<FORM>(s2, w))
}

#[inline(always)]
fn mul_set<const FORM: u8>(s1: uint32x4_t, w: RoundedMean) -> uint32x4_t {
    mean_u32::<FORM>(s1, w)
}

pub(crate) fn box_blur_horizontal_pass_neon_rgba16<const CN: usize>(
    src: &[u16],
    src_stride: u32,
    dst: &UnsafeSlice<u16>,
    dst_stride: u32,
    width: u32,
    radius: u32,
    start_y: u32,
    end_y: u32,
) {
    if by_q31(radius) {
        box_blur_horizontal_pass_neon_impl16::<CN, MEAN_BY_Q31>(
            src, src_stride, dst, dst_stride, width, radius, start_y, end_y,
        );
    } else {
        box_blur_horizontal_pass_neon_impl16::<CN, MEAN_BY_DIVISION>(
            src, src_stride, dst, dst_stride, width, radius, start_y, end_y,
        );
    }
}

fn box_blur_horizontal_pass_neon_impl16<const CN: usize, const FORM: u8>(
    src: &[u16],
    src_stride: u32,
    unsafe_dst: &UnsafeSlice<u16>,
    dst_stride: u32,
    width: u32,
    radius: u32,
    start_y: u32,
    end_y: u32,
) {
    let kernel_size = radius * 2 + 1;
    let edge_count = (kernel_size / 2) + 1;
    let v_edge_count = unsafe { vdupq_n_u16(edge_count as u16) };

    let v_weight = RoundedMean::new(radius * 2 + 1);

    let half_kernel = kernel_size / 2;

    let mut yy = start_y;

    while yy + 4 <= end_y {
        let y = yy;
        let y_src_shift = y as usize * src_stride as usize;
        let y_dst_shift = y as usize * dst_stride as usize;

        let mut store_0: uint32x4_t;
        let mut store_1: uint32x4_t;
        let mut store_2: uint32x4_t;
        let mut store_3: uint32x4_t;

        // The last pixel of each row, read once. Every other pixel has a neighbour
        // after it in its row, so a 3 channel pixel is read and written as 4 values
        // there: the 4th one read is ignored, and the 4th one written is the next
        // pixel's first, which is written next.
        let last = (width as usize - 1) * CN;
        let last_0 = unsafe { load_u16::<CN>(src.as_ptr().add(y_src_shift + last)) };
        let last_1 =
            unsafe { load_u16::<CN>(src.as_ptr().add(y_src_shift + src_stride as usize + last)) };
        let last_2 = unsafe {
            load_u16::<CN>(
                src.as_ptr()
                    .add(y_src_shift + src_stride as usize * 2 + last),
            )
        };
        let last_3 = unsafe {
            load_u16::<CN>(
                src.as_ptr()
                    .add(y_src_shift + src_stride as usize * 3 + last),
            )
        };

        unsafe {
            let s_ptr_0 = src.as_ptr().add(y_src_shift);
            let edge_colors_0 = if width > 1 {
                load_u16_wide::<CN>(s_ptr_0)
            } else {
                last_0
            };

            let s_ptr_1 = src.as_ptr().add(y_src_shift + src_stride as usize);
            let edge_colors_1 = if width > 1 {
                load_u16_wide::<CN>(s_ptr_1)
            } else {
                last_1
            };

            let s_ptr_2 = src.as_ptr().add(y_src_shift + src_stride as usize * 2);
            let edge_colors_2 = if width > 1 {
                load_u16_wide::<CN>(s_ptr_2)
            } else {
                last_2
            };

            let s_ptr_3 = src.as_ptr().add(y_src_shift + src_stride as usize * 3);
            let edge_colors_3 = if width > 1 {
                load_u16_wide::<CN>(s_ptr_3)
            } else {
                last_3
            };

            store_0 = vmull_u16(edge_colors_0, vget_low_u16(v_edge_count));
            store_1 = vmull_u16(edge_colors_1, vget_low_u16(v_edge_count));
            store_2 = vmull_u16(edge_colors_2, vget_low_u16(v_edge_count));
            store_3 = vmull_u16(edge_colors_3, vget_low_u16(v_edge_count));
        }

        unsafe {
            for x in 1..=half_kernel as usize {
                let px = x.min(width as usize - 1) * CN;

                let s_ptr_0 = src.as_ptr().add(y_src_shift + px);
                let edge_colors_0 = if x < width as usize - 1 {
                    load_u16_wide::<CN>(s_ptr_0)
                } else {
                    last_0
                };

                let s_ptr_1 = src.as_ptr().add(y_src_shift + src_stride as usize + px);
                let edge_colors_1 = if x < width as usize - 1 {
                    load_u16_wide::<CN>(s_ptr_1)
                } else {
                    last_1
                };

                let s_ptr_2 = src.as_ptr().add(y_src_shift + src_stride as usize * 2 + px);
                let edge_colors_2 = if x < width as usize - 1 {
                    load_u16_wide::<CN>(s_ptr_2)
                } else {
                    last_2
                };

                let s_ptr_3 = src.as_ptr().add(y_src_shift + src_stride as usize * 3 + px);
                let edge_colors_3 = if x < width as usize - 1 {
                    load_u16_wide::<CN>(s_ptr_3)
                } else {
                    last_3
                };

                store_0 = vaddw_u16(store_0, edge_colors_0);
                store_1 = vaddw_u16(store_1, edge_colors_1);
                store_2 = vaddw_u16(store_2, edge_colors_2);
                store_3 = vaddw_u16(store_3, edge_colors_3);
            }
        }

        // Writes output pixel `$x` of each row; with `$store`.
        macro_rules! write_pixel {
            ($x:expr, $store:ident) => {{
                let px = $x as usize * CN;

                unsafe {
                    let (ss0, ss1, ss2, ss3) =
                        mul_set_v4::<FORM>(store_0, store_1, store_2, store_3, v_weight);

                    let bytes_offset_0 = y_dst_shift + px;
                    let bytes_offset_1 = y_dst_shift + dst_stride as usize + px;
                    let bytes_offset_2 = y_dst_shift + dst_stride as usize * 2 + px;
                    let bytes_offset_3 = y_dst_shift + dst_stride as usize * 3 + px;

                    $store::<CN>(
                        (
                            unsafe_dst.get_ptr(bytes_offset_0).cast(),
                            unsafe_dst.get_ptr(bytes_offset_1).cast(),
                            unsafe_dst.get_ptr(bytes_offset_2).cast(),
                            unsafe_dst.get_ptr(bytes_offset_3).cast(),
                        ),
                        uint32x4x4_t(ss0, ss1, ss2, ss3),
                    );
                }
            }};
        }

        // Moves the window on from pixel `$x`, with `$next` as the pixels coming in.
        macro_rules! slide {
            ($x:expr, $next:expr) => {{
                // subtract previous: it is never the last pixel of its row here
                unsafe {
                    let previous_x = ($x as i64 - half_kernel as i64).max(0) as usize;
                    let previous = previous_x * CN;

                    let s_ptr_0 = src.as_ptr().add(y_src_shift + previous);
                    let edge_colors_0 = load_u16_wide::<CN>(s_ptr_0);

                    let s_ptr_1 = src
                        .as_ptr()
                        .add(y_src_shift + src_stride as usize + previous);
                    let edge_colors_1 = load_u16_wide::<CN>(s_ptr_1);

                    let s_ptr_2 = src
                        .as_ptr()
                        .add(y_src_shift + src_stride as usize * 2 + previous);
                    let edge_colors_2 = load_u16_wide::<CN>(s_ptr_2);

                    let s_ptr_3 = src
                        .as_ptr()
                        .add(y_src_shift + src_stride as usize * 3 + previous);
                    let edge_colors_3 = load_u16_wide::<CN>(s_ptr_3);

                    store_0 = vsubw_u16(store_0, edge_colors_0);
                    store_1 = vsubw_u16(store_1, edge_colors_1);
                    store_2 = vsubw_u16(store_2, edge_colors_2);
                    store_3 = vsubw_u16(store_3, edge_colors_3);
                }

                // add next
                let (next_0, next_1, next_2, next_3) = $next;
                store_0 = unsafe { vaddw_u16(store_0, next_0) };
                store_1 = unsafe { vaddw_u16(store_1, next_1) };
                store_2 = unsafe { vaddw_u16(store_2, next_2) };
                store_3 = unsafe { vaddw_u16(store_3, next_3) };
            }};
        }

        // while the pixel coming in is not the last one of its row
        let inner = (width - 1).saturating_sub(half_kernel + 1);
        for x in 0..inner {
            write_pixel!(x, store_u16_u32_x4_wide);
            let next = (x + half_kernel + 1) as usize * CN;
            slide!(x, unsafe {
                (
                    load_u16_wide::<CN>(src.as_ptr().add(y_src_shift + next)),
                    load_u16_wide::<CN>(src.as_ptr().add(y_src_shift + src_stride as usize + next)),
                    load_u16_wide::<CN>(
                        src.as_ptr()
                            .add(y_src_shift + src_stride as usize * 2 + next),
                    ),
                    load_u16_wide::<CN>(
                        src.as_ptr()
                            .add(y_src_shift + src_stride as usize * 3 + next),
                    ),
                )
            });
        }
        // the window has reached the row's end: the last pixel keeps coming in
        for x in inner..width - 1 {
            write_pixel!(x, store_u16_u32_x4_wide);
            slide!(x, (last_0, last_1, last_2, last_3));
        }
        // the last pixel is written at its own width, and nothing follows it
        write_pixel!(width - 1, store_u16_u32_x4);
        yy += 4;
    }

    for y in yy..end_y {
        // Every pixel but the last one of the row has a neighbour after it in the
        // row, so a 3 channel pixel is read and written as 4 values there: the
        // 4th one read is ignored, and the 4th one written is the next pixel's
        // first, which is written next.
        let y_src_shift = y as usize * src_stride as usize;
        let y_dst_shift = y as usize * dst_stride as usize;

        let mut store: uint32x4_t;
        unsafe {
            let s_ptr = src.as_ptr().add(y_src_shift);
            let edge_colors = if width > 1 {
                load_u16_wide::<CN>(s_ptr)
            } else {
                load_u16::<CN>(s_ptr)
            };
            store = vmull_u16(edge_colors, vget_low_u16(v_edge_count));
        }

        unsafe {
            for x in 1..=half_kernel as usize {
                let px = x.min(width as usize - 1) * CN;
                let s_ptr = src.as_ptr().add(y_src_shift + px);
                let edge_colors = if x < width as usize - 1 {
                    load_u16_wide::<CN>(s_ptr)
                } else {
                    load_u16::<CN>(s_ptr)
                };
                store = vaddw_u16(store, edge_colors);
            }
        }

        for x in 0..width {
            let px = x as usize * CN;

            let scale_store = mul_set::<FORM>(store, v_weight);

            let bytes_offset = y_dst_shift + px;
            unsafe {
                let dst_ptr = unsafe_dst.get_ptr(bytes_offset);
                if (x as usize) < width as usize - 1 {
                    store_u16x4_wide::<CN>(dst_ptr, vqmovn_u32(scale_store));
                } else {
                    store_u16x4::<CN>(dst_ptr, vqmovn_u32(scale_store));
                }
            }

            // subtract previous
            unsafe {
                let previous_x = (x as isize - half_kernel as isize).max(0) as usize;
                let previous = previous_x * CN;
                let s_ptr = src.as_ptr().add(y_src_shift + previous);
                let edge_colors = if previous_x < width as usize - 1 {
                    load_u16_wide::<CN>(s_ptr)
                } else {
                    load_u16::<CN>(s_ptr)
                };
                store = vsubw_u16(store, edge_colors);
            }

            // add next
            unsafe {
                let next_x = (x + half_kernel + 1).min(width - 1) as usize;

                let next = next_x * CN;

                let s_ptr = src.as_ptr().add(y_src_shift + next);
                let edge_colors = if next_x < width as usize - 1 {
                    load_u16_wide::<CN>(s_ptr)
                } else {
                    load_u16::<CN>(s_ptr)
                };
                store = vaddw_u16(store, edge_colors);
            }
        }
    }
}

pub(crate) fn box_blur_vertical_pass_neon_rgba16(
    src: &[u16],
    src_stride: u32,
    dst: &UnsafeSlice<u16>,
    dst_stride: u32,
    w: u32,
    height: u32,
    radius: u32,
    start_x: u32,
    end_x: u32,
) {
    unsafe {
        if by_q31(radius) {
            box_blur_vertical_pass_neon_any_rgba16::<MEAN_BY_Q31>(
                src, src_stride, dst, dst_stride, w, height, radius, start_x, end_x,
            );
        } else {
            box_blur_vertical_pass_neon_any_rgba16::<MEAN_BY_DIVISION>(
                src, src_stride, dst, dst_stride, w, height, radius, start_x, end_x,
            );
        }
    }
}

#[target_feature(enable = "neon")]
fn box_blur_vertical_pass_neon_any_rgba16<const FORM: u8>(
    src: &[u16],
    src_stride: u32,
    unsafe_dst: &UnsafeSlice<u16>,
    dst_stride: u32,
    _: u32,
    height: u32,
    radius: u32,
    start_x: u32,
    end_x: u32,
) {
    unsafe {
        let kernel_size = radius * 2 + 1;
        let edge_count = (kernel_size / 2) + 1;
        let v_edge_count = vdupq_n_u16(edge_count as u16);

        let half_kernel = kernel_size / 2;

        let start_x = start_x as usize;
        let end_x = end_x as usize;

        let v_weight = RoundedMean::new(radius * 2 + 1);

        assert!(end_x >= start_x);

        let buf_size = end_x - start_x;

        let buf_cap = buf_size.div_ceil(4) * 4 + 4;

        let mut scratch_buffer = ScratchBuffer::<u32, 4096>::new(buf_cap);
        let buffer = scratch_buffer.as_mut_slice();

        let mut cx = start_x;
        let mut buf_cx = 0usize;

        while cx + 16 <= end_x {
            let px = cx;

            let mut store_0: uint32x4_t;
            let mut store_1: uint32x4_t;
            let mut store_2: uint32x4_t;
            let mut store_3: uint32x4_t;

            let s_ptr = src.as_ptr().add(px);
            let edge0 = vld1q_u16(s_ptr);
            let edge1 = vld1q_u16(s_ptr.add(8));

            store_0 = vmull_u16(vget_low_u16(edge0), vget_low_u16(v_edge_count));
            store_1 = vmull_high_u16(edge0, v_edge_count);

            store_2 = vmull_u16(vget_low_u16(edge1), vget_low_u16(v_edge_count));
            store_3 = vmull_high_u16(edge1, v_edge_count);

            for y in 1..=half_kernel {
                let y_src_shift = y.min(height - 1) as usize * src_stride as usize;
                let s_ptr = src.as_ptr().add(y_src_shift + px);

                let edge0 = vld1q_u16(s_ptr);
                let edge1 = vld1q_u16(s_ptr.add(8));

                store_0 = vaddw_u16(store_0, vget_low_u16(edge0));
                store_1 = vaddw_high_u16(store_1, edge0);
                store_2 = vaddw_u16(store_2, vget_low_u16(edge1));
                store_3 = vaddw_high_u16(store_3, edge1);
            }

            vst1q_u32(buffer.get_unchecked_mut(buf_cx..).as_mut_ptr(), store_0);
            vst1q_u32(buffer.get_unchecked_mut(buf_cx + 4..).as_mut_ptr(), store_1);
            vst1q_u32(buffer.get_unchecked_mut(buf_cx + 8..).as_mut_ptr(), store_2);
            vst1q_u32(
                buffer.get_unchecked_mut(buf_cx + 12..).as_mut_ptr(),
                store_3,
            );

            cx += 16;
            buf_cx += 16;
        }

        while cx + 8 <= end_x {
            let px = cx;

            let mut store_0: uint32x4_t;
            let mut store_1: uint32x4_t;

            let s_ptr = src.as_ptr().add(px);
            let edge0 = vld1q_u16(s_ptr);

            store_0 = vmull_u16(vget_low_u16(edge0), vget_low_u16(v_edge_count));
            store_1 = vmull_high_u16(edge0, v_edge_count);

            for y in 1..=half_kernel {
                let y_src_shift = y.min(height - 1) as usize * src_stride as usize;
                let s_ptr = src.as_ptr().add(y_src_shift + px);

                let edge0 = vld1q_u16(s_ptr);

                store_0 = vaddw_u16(store_0, vget_low_u16(edge0));
                store_1 = vaddw_high_u16(store_1, edge0);
            }

            vst1q_u32(buffer.get_unchecked_mut(buf_cx..).as_mut_ptr(), store_0);
            vst1q_u32(buffer.get_unchecked_mut(buf_cx + 4..).as_mut_ptr(), store_1);

            cx += 8;
            buf_cx += 8;
        }

        while cx + 4 <= end_x {
            let px = cx;

            let mut store_0: uint32x4_t;

            let s_ptr = src.as_ptr().add(px);
            let edge0 = vld1_u16(s_ptr);

            store_0 = vmull_u16(edge0, vget_low_u16(v_edge_count));

            for y in 1..=half_kernel {
                let y_src_shift = y.min(height - 1) as usize * src_stride as usize;
                let s_ptr = src.as_ptr().add(y_src_shift + px);

                let edge0 = vld1_u16(s_ptr);

                store_0 = vaddw_u16(store_0, edge0);
            }

            vst1q_u32(buffer.get_unchecked_mut(buf_cx..).as_mut_ptr(), store_0);

            cx += 4;
            buf_cx += 4;
        }

        while cx < end_x {
            let px = cx;

            let mut store_0: uint32x4_t;

            let s_ptr = src.as_ptr().add(px);
            let edge0 = vld1_lane_u16::<0>(s_ptr, vdup_n_u16(0));

            store_0 = vmull_u16(edge0, vget_low_u16(v_edge_count));

            for y in 1..=half_kernel {
                let y_src_shift = y.min(height - 1) as usize * src_stride as usize;
                let s_ptr = src.as_ptr().add(y_src_shift + px);

                let edge0 = vld1_lane_u16::<0>(s_ptr, vdup_n_u16(0));
                store_0 = vaddw_u16(store_0, edge0);
            }

            vst1q_lane_u32::<0>(buffer.get_unchecked_mut(buf_cx..).as_mut_ptr(), store_0);

            cx += 1;
            buf_cx += 1;
        }

        for y in 0..height {
            let mut buf_cx = 0usize;
            let mut cx = start_x;

            // preload edge pixels
            let next = (y + half_kernel + 1).min(height - 1) as usize * src_stride as usize;
            let previous =
                (y as isize - half_kernel as isize).max(0) as usize * src_stride as usize;
            let y_dst_shift = dst_stride as usize * y as usize;

            while cx + 16 <= end_x {
                let px = cx;

                let mut store_0 = vld1q_u32(buffer.get_unchecked(buf_cx..).as_ptr());
                let mut store_1 = vld1q_u32(buffer.get_unchecked(buf_cx + 4..).as_ptr());
                let mut store_2 = vld1q_u32(buffer.get_unchecked(buf_cx + 8..).as_ptr());
                let mut store_3 = vld1q_u32(buffer.get_unchecked(buf_cx + 12..).as_ptr());

                {
                    let px = cx;
                    let (scale_store_0, scale_store_1, scale_store_2, scale_store_3) =
                        mul_set_v4::<FORM>(store_0, store_1, store_2, store_3, v_weight);

                    let offset = y_dst_shift + px;
                    let px_16_lo0 = vqmovn_u32(scale_store_0);
                    let px_16_hi0 = vqmovn_u32(scale_store_1);
                    let px_16_lo1 = vqmovn_u32(scale_store_2);
                    let px_16_hi2 = vqmovn_u32(scale_store_3);
                    let px0 = vcombine_u16(px_16_lo0, px_16_hi0);
                    let px1 = vcombine_u16(px_16_lo1, px_16_hi2);

                    let ptr = unsafe_dst.get_ptr(offset);
                    vst1q_u16(ptr, px0);
                    vst1q_u16(ptr.add(8), px1);
                }

                // subtract previous
                {
                    let s_ptr = src.as_ptr().add(previous + px);
                    let edge0 = vld1q_u16(s_ptr);
                    let edge1 = vld1q_u16(s_ptr.add(8));

                    store_0 = vsubw_u16(store_0, vget_low_u16(edge0));
                    store_1 = vsubw_high_u16(store_1, edge0);
                    store_2 = vsubw_u16(store_2, vget_low_u16(edge1));
                    store_3 = vsubw_high_u16(store_3, edge1);
                }

                // add next
                {
                    let s_ptr = src.as_ptr().add(next + px);
                    let edge0 = vld1q_u16(s_ptr);
                    let edge1 = vld1q_u16(s_ptr.add(8));

                    store_0 = vaddw_u16(store_0, vget_low_u16(edge0));
                    store_1 = vaddw_high_u16(store_1, edge0);
                    store_2 = vaddw_u16(store_2, vget_low_u16(edge1));
                    store_3 = vaddw_high_u16(store_3, edge1);
                }

                vst1q_u32(buffer.get_unchecked_mut(buf_cx..).as_mut_ptr(), store_0);
                vst1q_u32(buffer.get_unchecked_mut(buf_cx + 4..).as_mut_ptr(), store_1);
                vst1q_u32(buffer.get_unchecked_mut(buf_cx + 8..).as_mut_ptr(), store_2);
                vst1q_u32(
                    buffer.get_unchecked_mut(buf_cx + 12..).as_mut_ptr(),
                    store_3,
                );

                cx += 16;
                buf_cx += 16;
            }

            while cx + 8 <= end_x {
                let px = cx;

                let mut store_0 = vld1q_u32(buffer.get_unchecked(buf_cx..).as_ptr());
                let mut store_1 = vld1q_u32(buffer.get_unchecked(buf_cx + 4..).as_ptr());

                {
                    let px = cx;
                    let (scale_store_0, scale_store_1) =
                        mul_set_v2::<FORM>(store_0, store_1, v_weight);

                    let offset = y_dst_shift + px;
                    let px_16_lo0 = vqmovn_u32(scale_store_0);
                    let px_16_hi0 = vqmovn_u32(scale_store_1);
                    let px0 = vcombine_u16(px_16_lo0, px_16_hi0);

                    let ptr = unsafe_dst.get_ptr(offset);
                    vst1q_u16(ptr, px0);
                }

                // subtract previous
                {
                    let s_ptr = src.as_ptr().add(previous + px);
                    let edge = vld1q_u16(s_ptr);

                    store_0 = vsubw_u16(store_0, vget_low_u16(edge));
                    store_1 = vsubw_high_u16(store_1, edge);
                }

                // add next
                {
                    let s_ptr = src.as_ptr().add(next + px);
                    let edge = vld1q_u16(s_ptr);

                    store_0 = vaddw_u16(store_0, vget_low_u16(edge));
                    store_1 = vaddw_high_u16(store_1, edge);
                }

                vst1q_u32(buffer.get_unchecked_mut(buf_cx..).as_mut_ptr(), store_0);
                vst1q_u32(buffer.get_unchecked_mut(buf_cx + 4..).as_mut_ptr(), store_1);

                cx += 8;
                buf_cx += 8;
            }

            while cx + 4 <= end_x {
                let px = cx;

                let mut store_0 = vld1q_u32(buffer.get_unchecked(buf_cx..).as_ptr());

                {
                    let px = cx;

                    let scale_store_0 = mul_set::<FORM>(store_0, v_weight);

                    let offset = y_dst_shift + px;
                    let px_16_lo0 = vqmovn_u32(scale_store_0);

                    let ptr = unsafe_dst.get_ptr(offset);
                    vst1_u16(ptr, px_16_lo0);
                }

                // subtract previous
                {
                    let s_ptr = src.as_ptr().add(previous + px);
                    let edge = vld1_u16(s_ptr);

                    store_0 = vsubw_u16(store_0, edge);
                }

                // add next
                {
                    let s_ptr = src.as_ptr().add(next + px);
                    let edge = vld1_u16(s_ptr);

                    store_0 = vaddw_u16(store_0, edge);
                }

                vst1q_u32(buffer.get_unchecked_mut(buf_cx..).as_mut_ptr(), store_0);

                cx += 4;
                buf_cx += 4;
            }

            while cx < end_x {
                let px = cx;

                let mut store_0 =
                    vld1q_lane_u32::<0>(buffer.get_unchecked(buf_cx..).as_ptr(), vdupq_n_u32(0));

                {
                    let px = cx;
                    let scale_store_0 = mul_set::<FORM>(store_0, v_weight);
                    let offset = y_dst_shift + px;
                    let px_16_lo0 = vqmovn_u32(scale_store_0);

                    let ptr = unsafe_dst.get_ptr(offset);
                    vst1_lane_u16::<0>(ptr, px_16_lo0);
                }

                // subtract previous
                {
                    let s_ptr = src.as_ptr().add(previous + px);
                    let edge = vld1_lane_u16::<0>(s_ptr, vdup_n_u16(0));

                    store_0 = vsubw_u16(store_0, edge);
                }

                // add next
                {
                    let s_ptr = src.as_ptr().add(next + px);
                    let edge = vld1_lane_u16::<0>(s_ptr, vdup_n_u16(0));
                    store_0 = vaddw_u16(store_0, edge);
                }

                vst1q_lane_u32::<0>(buffer.get_unchecked_mut(buf_cx..).as_mut_ptr(), store_0);

                cx += 1;
                buf_cx += 1;
            }
        }
    }
}

/// Test both sides of every rounding boundary. Between boundaries the
/// product increases monotonically, so the endpoints cover every sum.
#[test]
fn q31_means_match_integer_rounding() {
    assert!(!by_q31(91));
    for radius in 1..=90 {
        assert!(by_q31(radius));
        let kernel = 2 * radius + 1;
        let mean = RoundedMean::new(kernel);
        for value in 0..65535 {
            let last = value * kernel + radius;
            let sums = [last, last + 1, 0, 65535 * kernel];
            let mut got = [0; 4];
            unsafe {
                let result = mean_u32::<MEAN_BY_Q31>(vld1q_u32(sums.as_ptr()), mean);
                vst1q_u32(got.as_mut_ptr(), result);
            }
            assert_eq!(got, [value, value + 1, 0, 65535], "kernel {kernel}");
        }
    }
}
