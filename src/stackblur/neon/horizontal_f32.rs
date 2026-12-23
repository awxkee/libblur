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
use crate::neon::{load_f32_fast, load_f32_fast_wide, store_f32, store_f32_wide};
use crate::stackblur::stack_blur_pass::StackBlurWorkingPass;
use crate::unsafe_slice::UnsafeSlice;
use std::arch::aarch64::*;

#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
pub(crate) struct NeonVectorF32x4([f32; 4]);

pub(crate) struct HorizontalNeonStackBlurPassFloat32<const CN: usize> {}

impl<const CN: usize> Default for HorizontalNeonStackBlurPassFloat32<CN> {
    fn default() -> Self {
        HorizontalNeonStackBlurPassFloat32::<CN> {}
    }
}

impl<const CN: usize> HorizontalNeonStackBlurPassFloat32<CN> {
    #[target_feature(enable = "neon")]
    fn pass_impl(
        &self,
        pixels: &UnsafeSlice<f32>,
        stride: u32,
        width: u32,
        height: u32,
        radius: u32,
        thread: usize,
        total_threads: usize,
    ) {
        let start = thread * height as usize / total_threads;
        let end = (thread + 1) * height as usize / total_threads;
        let grouped = start + (end - start) / 4 * 4;
        let (stride, width, radius) = (stride as usize, width as usize, radius as usize);
        unsafe {
            Self::rows::<4>(pixels, stride, width, radius, start..grouped);
            Self::rows::<1>(pixels, stride, width, radius, grouped..end);
        }
    }

    /// Advance independent rows together so that the additions of one row
    /// can run while the previous additions of another are still in flight.
    ///
    /// # Safety
    /// The caller owns the rows in `range`, in whole groups of `R`.
    #[inline(always)]
    unsafe fn rows<const R: usize>(
        pixels: &UnsafeSlice<f32>,
        stride: usize,
        width: usize,
        radius: usize,
        range: std::ops::Range<usize>,
    ) {
        if range.is_empty() || width == 0 {
            return;
        }
        unsafe {
            let zero = vdupq_n_f32(0.);
            let side = radius as f32 + 1.;
            let scale = vdupq_n_f32(1. / (side * side));
            // As in the vertical pass, only the samples we overwrite need
            // saving. For a short row we never reach the end of the ring.
            let mut stack = vec![[zero; R]; (radius + 1).min(width)];
            for y in range.step_by(R) {
                let rows: [_; R] = std::array::from_fn(|k| pixels.get_ptr((y + k) * stride));
                let first = rows.map(|row| load_f32_fast::<CN>(row));
                stack.fill(first);
                let mut sums = [zero; R];
                let mut out = [zero; R];
                let mut inn = [zero; R];

                // Keep the order of the weighted sum and its fused operations.
                for i in 0..=radius {
                    for k in 0..R {
                        sums[k] = vfmaq_n_f32(sums[k], first[k], (i + 1) as f32);
                        out[k] = vaddq_f32(out[k], first[k]);
                    }
                }
                for i in 1..=radius {
                    let offset = i.min(width - 1) * CN;
                    for k in 0..R {
                        let pixel = load_f32_fast::<CN>(rows[k].add(offset));
                        sums[k] = vfmaq_n_f32(sums[k], pixel, (radius + 1 - i) as f32);
                        inn[k] = vaddq_f32(inn[k], pixel);
                    }
                }

                let last = rows.map(|row| load_f32_fast::<CN>(row.add((width - 1) * CN)));
                let mut slot = 0;
                let mut step = |x: usize, wide: bool| {
                    // The oldest pixel leaves once per step. The next center
                    // replaces it before that center is overwritten.
                    let kept = stack.get_unchecked_mut(slot);
                    for k in 0..R {
                        let dst = rows[k].add(x * CN);
                        let blurred = vmulq_f32(sums[k], scale);
                        let (center, entering) = if wide {
                            let center = load_f32_fast_wide::<CN>(dst.add(CN));
                            let entering = load_f32_fast_wide::<CN>(dst.add((radius + 1) * CN));
                            // RGB writes one extra lane into the next pixel.
                            // We already have that pixel and write it next.
                            store_f32_wide::<CN>(dst, blurred);
                            (center, entering)
                        } else {
                            let center = load_f32_fast::<CN>(dst.add(CN));
                            store_f32::<CN>(dst, blurred);
                            (center, last[k])
                        };
                        sums[k] = vsubq_f32(sums[k], out[k]);
                        out[k] = vsubq_f32(out[k], kept[k]);
                        kept[k] = center;
                        inn[k] = vaddq_f32(inn[k], entering);
                        sums[k] = vaddq_f32(sums[k], inn[k]);
                        out[k] = vaddq_f32(out[k], center);
                        inn[k] = vsubq_f32(inn[k], center);
                    }
                    slot = if slot == radius { 0 } else { slot + 1 };
                };
                // The last in-bounds entering pixel also starts the clamped
                // tail, so each wide load has another pixel after it.
                let tail = width.saturating_sub(radius + 2);
                for x in 0..tail {
                    step(x, true);
                }
                for x in tail..width - 1 {
                    step(x, false);
                }
                for k in 0..R {
                    store_f32::<CN>(rows[k].add((width - 1) * CN), vmulq_f32(sums[k], scale));
                }
            }
        }
    }
}

impl<const CN: usize> StackBlurWorkingPass<f32, CN> for HorizontalNeonStackBlurPassFloat32<CN> {
    fn pass(
        &self,
        pixels: &UnsafeSlice<f32>,
        stride: u32,
        width: u32,
        height: u32,
        radius: u32,
        thread: usize,
        total_threads: usize,
    ) {
        unsafe {
            self.pass_impl(pixels, stride, width, height, radius, thread, total_threads);
        }
    }
}
