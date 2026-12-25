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

use crate::channels_configuration::FastBlurChannels;
use crate::primitives::PrimitiveCast;
use crate::reciprocal::SumDivider;
use crate::safe_math::SafeMul;
use crate::to_storage::ToStorage;
use crate::unsafe_slice::UnsafeSlice;
use crate::util::{ScratchBuffer, WorkerError, check_slice_size, try_vec};
use crate::{BlurError, BlurImage, BlurImageMut, ThreadingPolicy};
#[cfg(feature = "nightly_f16")]
use core::f16;
use novtb::{ParallelZonedIterator, TbSliceMut};
use num_traits::AsPrimitive;
use num_traits::cast::FromPrimitive;
use std::fmt::Debug;

/// The widest kernel a box pass takes; a wider one is blurred as this one.
///
/// A window of this many 16-bit samples still sums up in 31 bits, which is
/// what the passes keep a sum in, and the work of a pass and the rows it
/// holds grow with the kernel.
const MAX_BOX_KERNEL: u32 = 32767;

/// The largest sigma of the blurs made of box passes; a larger one is blurred
/// as this one. Its boxes stay below [MAX_BOX_KERNEL].
const MAX_CLT_SIGMA: f32 = 10000.;

/// Both kernels are expected to be odd.
#[derive(Copy, Clone, Debug)]
pub struct BoxBlurParameters {
    /// X-axis kernel size, 32767 at most: a wider kernel is taken as 32767.
    pub x_axis_kernel: u32,
    /// Y-axis kernel size, 32767 at most: a wider kernel is taken as 32767.
    pub y_axis_kernel: u32,
}

/// Central limit theorem based blurs parameters.
///
/// The passes are boxes of odd widths, so a sigma is met by the nearest
/// spread such boxes add up to: within about 0.2 of it from a sigma of 0.6
/// on. A sigma under about 0.58 leaves its axis as it is.
pub struct CLTParameters {
    /// X-axis sigma, 10000 at most: a larger sigma is taken as 10000.
    pub x_sigma: f32,
    /// Y-axis sigma, 10000 at most: a larger sigma is taken as 10000.
    pub y_sigma: f32,
}

impl CLTParameters {
    pub fn new(sigma: f32) -> CLTParameters {
        CLTParameters {
            x_sigma: sigma,
            y_sigma: sigma,
        }
    }

    fn validate(&self) -> Result<(), BlurError> {
        // a NaN is neither: no kernel can be made of it, or of an infinity
        if !self.x_sigma.is_finite() || !self.y_sigma.is_finite() {
            return Err(BlurError::InvalidArguments);
        }
        if self.x_sigma <= 0. || self.y_sigma <= 0. {
            return Err(BlurError::NegativeOrZeroSigma);
        }
        Ok(())
    }
}

impl BoxBlurParameters {
    /// Kernel is expected to be odd.
    pub fn new(kernel: u32) -> BoxBlurParameters {
        BoxBlurParameters {
            x_axis_kernel: kernel,
            y_axis_kernel: kernel,
        }
    }

    /// The kernels no wider than [MAX_BOX_KERNEL].
    fn capped(self) -> BoxBlurParameters {
        BoxBlurParameters {
            x_axis_kernel: self.x_axis_kernel.min(MAX_BOX_KERNEL),
            y_axis_kernel: self.y_axis_kernel.min(MAX_BOX_KERNEL),
        }
    }

    fn x_radius(&self) -> u32 {
        (self.x_axis_kernel / 2).max(1)
    }

    fn y_radius(&self) -> u32 {
        (self.y_axis_kernel / 2).max(1)
    }

    fn validate(&self) -> Result<(), BlurError> {
        if self.x_axis_kernel.is_multiple_of(2) {
            return Err(BlurError::OddKernel(self.x_axis_kernel as usize));
        }
        if self.y_axis_kernel.is_multiple_of(2) {
            return Err(BlurError::OddKernel(self.y_axis_kernel as usize));
        }
        Ok(())
    }
}

/// How the sum of a box window moves on and becomes a sample.
pub(crate) trait BoxMean<T, J>: Copy {
    /// For a window of `kernel` samples, an odd number over 1.
    fn new(kernel: u32) -> Self;
    /// The sum with `next` taken in and `previous` let go.
    fn slide(sum: J, next: T, previous: T) -> J;
    fn mean(self, sum: J) -> T;
}

/// Bytes: a sum of them is exact as `f32`, and times one over the kernel it
/// is the mean to the nearest.
impl BoxMean<u8, u32> for f32 {
    #[inline(always)]
    fn new(kernel: u32) -> f32 {
        1f32 / kernel as f32
    }

    #[inline(always)]
    fn slide(sum: u32, next: u8, previous: u8) -> u32 {
        sum + next as u32 - previous as u32
    }

    #[inline(always)]
    fn mean(self, sum: u32) -> u8 {
        (sum as f32 * self).to_()
    }
}

/// The mean of 16-bit samples to the nearest: their sums pass what `f32`
/// holds, and its product with a reciprocal lands on either side of a half
/// well before that, so the sum is divided as an integer. The kernel is odd,
/// which leaves no mean halfway between two values.
#[derive(Copy, Clone)]
pub(crate) struct RoundedMean {
    /// by the kernel, for sums up to the largest with `half` added
    pub(crate) by: SumDivider,
    pub(crate) half: u32,
    /// the reciprocal of the kernel, for [MEAN_BY_FLOAT]
    #[allow(dead_code)]
    pub(crate) reciprocal: f32,
}

/// All odd kernels through this width give exact rounded means with an
/// `f32` reciprocal. Wider kernels need a separate check, starting at 109.
#[allow(dead_code)]
pub(crate) const WIDEST_FLOAT_KERNEL: u32 = 107;

/// The full integer division, or the shorter `f32` product on x86 where
/// [RoundedMean::by_float] allows it. NEON also has a Q31 product.
#[allow(dead_code)]
pub(crate) const MEAN_BY_DIVISION: u8 = 0;
#[allow(dead_code)]
pub(crate) const MEAN_BY_FLOAT: u8 = 1;

impl RoundedMean {
    /// Whether the product in `f32` is the mean for the kernel of `radius`.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn by_float(radius: u32) -> bool {
        let kernel = radius * 2 + 1;
        if kernel <= WIDEST_FLOAT_KERNEL {
            return true;
        }
        if kernel > 255 {
            return false;
        }
        // Every sum fits exactly in f32. For kernel k the reciprocal error
        // contributes at most 65535 * |k * reciprocal - 1| to the mean.
        // Rounding the product costs at most half an ulp (1/512). A mean
        // is at least 1/(2k) from any half, so require less error than that.
        let k = kernel as f64;
        let reciprocal = (1f32 / kernel as f32) as f64;
        (65535. * (k * reciprocal - 1.).abs() + 1. / 512.) * (2. * k) < 1.
    }
}

impl BoxMean<u16, u32> for RoundedMean {
    #[inline(always)]
    fn new(kernel: u32) -> RoundedMean {
        RoundedMean {
            by: SumDivider::for_window(kernel, u16::MAX as u32),
            half: kernel / 2,
            reciprocal: 1f32 / kernel as f32,
        }
    }

    #[inline(always)]
    fn slide(sum: u32, next: u16, previous: u16) -> u32 {
        sum + next as u32 - previous as u32
    }

    #[inline(always)]
    fn mean(self, sum: u32) -> u16 {
        self.by.full.divide((sum + self.half) as i32) as u16
    }
}

/// Floats keep the sum in `f64`, of samples widened before anything is done
/// with them. In `f32` a bright sample pushes the small ones around it out
/// of the sum, and they stay out after it has left the window: the rest of
/// the row or column comes out darker, or lighter.
impl BoxMean<f32, f64> for f64 {
    #[inline(always)]
    fn new(kernel: u32) -> f64 {
        1f64 / kernel as f64
    }

    #[inline(always)]
    fn slide(sum: f64, next: f32, previous: f32) -> f64 {
        sum + (next as f64 - previous as f64)
    }

    #[inline(always)]
    fn mean(self, sum: f64) -> f32 {
        (sum * self) as f32
    }
}

#[cfg(feature = "nightly_f16")]
impl BoxMean<f16, f64> for f64 {
    #[inline(always)]
    fn new(kernel: u32) -> f64 {
        1f64 / kernel as f64
    }

    #[inline(always)]
    fn slide(sum: f64, next: f16, previous: f16) -> f64 {
        sum + (next as f64 - previous as f64)
    }

    /// Through `f32`, as the vectors narrow it.
    #[inline(always)]
    fn mean(self, sum: f64) -> f16 {
        (sum * self) as f32 as f16
    }
}

#[allow(clippy::needless_range_loop)]
fn box_blur_horizontal_pass_impl<T, J, M, const CN: usize>(
    src: &[T],
    src_stride: u32,
    unsafe_dst: &UnsafeSlice<T>,
    dst_stride: u32,
    width: u32,
    radius: u32,
    start_y: u32,
    end_y: u32,
) where
    T: std::ops::AddAssign + std::ops::SubAssign + Copy + Default + Send + Sync + PrimitiveCast<J>,
    J: 'static + Copy + std::ops::Mul<Output = J> + std::ops::AddAssign + std::ops::SubAssign,
    M: BoxMean<T, J>,
    u32: PrimitiveCast<J>,
{
    let kernel_size = radius * 2 + 1;
    let edge_count: J = ((kernel_size / 2) + 1).cast_();
    let half_kernel = kernel_size / 2;

    let mean = M::new(kernel_size);

    for y in start_y..end_y {
        let y_src_shift = y as usize * src_stride as usize;
        let y_dst_shift = y as usize * dst_stride as usize;

        let dst_row = unsafe {
            std::slice::from_raw_parts_mut(unsafe_dst.get_ptr(y_dst_shift), width as usize * CN)
        };

        // replicate edge
        let mut weights: [J; CN] = std::array::from_fn(|x| {
            (unsafe { *src.get_unchecked(y_src_shift + x) }.cast_()) * edge_count
        });

        for x in 1..=half_kernel as usize {
            let px = x.min(width as usize - 1) * CN;
            for i in 0..CN {
                weights[i] += unsafe { *src.get_unchecked(y_src_shift + px + i) }.cast_();
            }
        }

        let current_row = &src[y_src_shift..(y_src_shift + width as usize * CN)];

        for x in 0..(half_kernel as usize).min(width as usize) {
            let next = (x + half_kernel as usize + 1).min(width as usize - 1) * CN;
            let previous = (x as i64 - half_kernel as i64).max(0) as usize * CN;
            let px = x * CN;
            // Prune previous and add next and compute mean

            unsafe {
                let write_offset = px;
                for i in 0..CN {
                    *dst_row.get_unchecked_mut(write_offset + i) = mean.mean(weights[i]);
                }
            }

            for i in 0..CN {
                weights[i] = unsafe {
                    M::slide(
                        weights[i],
                        *current_row.get_unchecked(next + i),
                        *current_row.get_unchecked(previous + i),
                    )
                };
            }
        }

        let max_x_before_clamping = (width - 1).saturating_sub(half_kernel + 1);
        let row_length = current_row.len();

        let mut last_processed_item = half_kernel;

        if ((half_kernel as usize * 2 + 1) * CN < row_length)
            && ((max_x_before_clamping as usize * CN) < row_length)
        {
            let data_section = current_row;
            let advanced_kernel_part = &data_section[(half_kernel as usize * 2 + 1) * CN..];
            let section_length = max_x_before_clamping as usize - half_kernel as usize;
            let dst = &mut dst_row
                [half_kernel as usize * CN..(half_kernel as usize * CN + section_length * CN)];

            for ((dst, src_previous), src_next) in dst
                .as_chunks_mut::<CN>()
                .0
                .iter_mut()
                .zip(data_section.as_chunks::<CN>().0.iter())
                .zip(advanced_kernel_part.as_chunks::<CN>().0.iter())
            {
                for i in 0..CN {
                    dst[i] = mean.mean(weights[i]);
                }

                for i in 0..CN {
                    weights[i] = M::slide(weights[i], src_next[i], src_previous[i]);
                }
            }

            last_processed_item = max_x_before_clamping;
        }

        for x in last_processed_item as usize..width as usize {
            let next = (x + half_kernel as usize + 1).min(width as usize - 1) * CN;
            let previous = (x as i64 - half_kernel as i64).max(0) as usize * CN;
            let px = x * CN;
            // Prune previous and add next and compute mean

            unsafe {
                let write_offset = px;
                for i in 0..CN {
                    *dst_row.get_unchecked_mut(write_offset + i) = mean.mean(weights[i]);
                }
            }

            for i in 0..CN {
                weights[i] = unsafe {
                    M::slide(
                        weights[i],
                        *current_row.get_unchecked(next + i),
                        *current_row.get_unchecked(previous + i),
                    )
                };
            }
        }
    }
}

/// Vectors the horizontal pass of float samples runs side by side, see
/// [box_horizontal_float](crate::box_filter::float_rows::box_horizontal_float).
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
const FLOAT_VECTORS_NEON: usize = 1;
#[cfg(all(target_arch = "x86_64", feature = "avx"))]
const FLOAT_VECTORS_AVX: usize = 1;
#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
const FLOAT_VECTORS_SSE: usize = 1;

trait BoxBlurHorizontalPass<T> {
    /// Rows the pass of this CPU is best given at once: above 1 when a call
    /// for one row is slower by the row than a call for that many.
    fn horizontal_rows<const CN: usize>() -> usize {
        1
    }

    #[allow(clippy::type_complexity)]
    fn get_horizontal_pass<const CN: usize>() -> fn(
        src: &[T],
        src_stride: u32,
        unsafe_dst: &UnsafeSlice<T>,
        dst_stride: u32,
        width: u32,
        radius: u32,
        start_y: u32,
        end_y: u32,
    );
}

impl BoxBlurHorizontalPass<f32> for f32 {
    fn horizontal_rows<const CN: usize>() -> usize {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::box_filter::float_rows::rows_at_once;
            rows_at_once(4, CN, FLOAT_VECTORS_NEON)
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                use crate::box_filter::float_rows::rows_at_once;
                return rows_at_once(8, CN, FLOAT_VECTORS_AVX);
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                use crate::box_filter::float_rows::rows_at_once;
                return rows_at_once(4, CN, FLOAT_VECTORS_SSE);
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            1
        }
    }

    #[allow(clippy::type_complexity)]
    fn get_horizontal_pass<const CN: usize>()
    -> fn(&[f32], u32, &UnsafeSlice<f32>, u32, u32, u32, u32, u32) {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::box_filter::float_rows::box_horizontal_float;
            box_horizontal_float::<f32, crate::neon::Neon, CN, FLOAT_VECTORS_NEON>
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                use crate::box_filter::float_rows::box_horizontal_float;
                return box_horizontal_float::<f32, crate::avx::Avx2, CN, FLOAT_VECTORS_AVX>;
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                use crate::box_filter::float_rows::box_horizontal_float;
                return box_horizontal_float::<f32, crate::sse::Sse41, CN, FLOAT_VECTORS_SSE>;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            box_blur_horizontal_pass_impl::<f32, f64, f64, CN>
        }
    }
}

#[cfg(feature = "nightly_f16")]
impl BoxBlurHorizontalPass<f16> for f16 {
    fn horizontal_rows<const CN: usize>() -> usize {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::box_filter::float_rows::rows_at_once;
            rows_at_once(4, CN, FLOAT_VECTORS_NEON)
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                use crate::box_filter::float_rows::rows_at_once;
                return rows_at_once(4, CN, FLOAT_VECTORS_SSE);
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            1
        }
    }

    #[allow(clippy::type_complexity)]
    fn get_horizontal_pass<const CN: usize>()
    -> fn(&[f16], u32, &UnsafeSlice<f16>, u32, u32, u32, u32, u32) {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::box_filter::float_rows::box_horizontal_float;
            box_horizontal_float::<f16, crate::neon::Neon, CN, FLOAT_VECTORS_NEON>
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                use crate::box_filter::float_rows::box_horizontal_float;
                return box_horizontal_float::<f16, crate::sse::Sse41F16c, CN, FLOAT_VECTORS_SSE>;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            box_blur_horizontal_pass_impl::<f16, f64, f64, CN>
        }
    }
}

impl BoxBlurHorizontalPass<u16> for u16 {
    #[allow(clippy::type_complexity)]
    fn get_horizontal_pass<const CN: usize>()
    -> fn(&[u16], u32, &UnsafeSlice<u16>, u32, u32, u32, u32, u32) {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::box_filter::neon::box_blur_horizontal_pass_neon_rgba16;
            box_blur_horizontal_pass_neon_rgba16::<CN>
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                use crate::box_filter::sse::box_blur_horizontal_pass_sse16;
                return box_blur_horizontal_pass_sse16::<CN>;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            box_blur_horizontal_pass_impl::<u16, u32, RoundedMean, CN>
        }
    }
}

impl BoxBlurHorizontalPass<u8> for u8 {
    fn horizontal_rows<const CN: usize>() -> usize {
        #[cfg(any(
            all(target_arch = "aarch64", feature = "neon"),
            all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse")
        ))]
        if CN == 1 && crate::box_filter::plane_rows::available() {
            // SVE2 takes the pass before these vectors do
            #[cfg(all(target_arch = "aarch64", feature = "sve"))]
            if std::arch::is_aarch64_feature_detected!("sve2") {
                return 1;
            }
            return crate::box_filter::plane_rows::ROWS;
        }
        1
    }

    #[allow(clippy::type_complexity)]
    fn get_horizontal_pass<const CN: usize>()
    -> fn(&[u8], u32, &UnsafeSlice<u8>, u32, u32, u32, u32, u32) {
        let mut _dispatcher_horizontal: fn(
            src: &[u8],
            src_stride: u32,
            unsafe_dst: &UnsafeSlice<u8>,
            dst_stride: u32,
            width: u32,
            radius: u32,
            start_y: u32,
            end_y: u32,
        ) = box_blur_horizontal_pass_impl::<u8, u32, f32, CN>;
        #[cfg(all(target_arch = "aarch64", feature = "sve"))]
        {
            if std::arch::is_aarch64_feature_detected!("sve2") {
                use crate::box_filter::sve::box_blur_horizontal_pass_sve;
                return box_blur_horizontal_pass_sve::<CN>;
            }
        }
        #[cfg(any(
            all(target_arch = "aarch64", feature = "neon"),
            all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse")
        ))]
        if CN == 1 && crate::box_filter::plane_rows::available() {
            return plane_rows_horizontal_pass;
        }
        if CN >= 3 {
            #[cfg(all(target_arch = "aarch64", feature = "neon"))]
            {
                use crate::box_filter::neon::box_blur_horizontal_pass_neon;
                _dispatcher_horizontal = box_blur_horizontal_pass_neon::<CN>;
                #[cfg(feature = "rdm")]
                {
                    use crate::box_filter::neon::box_blur_horizontal_pass_neon_rdm;
                    if std::arch::is_aarch64_feature_detected!("rdm") {
                        _dispatcher_horizontal = box_blur_horizontal_pass_neon_rdm::<CN>;
                    }
                }
            }
            #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
            {
                if std::arch::is_x86_feature_detected!("sse4.1") {
                    use crate::box_filter::sse::box_blur_horizontal_pass_sse;
                    _dispatcher_horizontal = box_blur_horizontal_pass_sse::<{ CN }>;
                }
            }
            #[cfg(all(target_arch = "x86_64", feature = "avx"))]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    use crate::box_filter::avx::box_blur_horizontal_pass_avx;
                    _dispatcher_horizontal = box_blur_horizontal_pass_avx::<{ CN }>;
                }
            }
        }
        _dispatcher_horizontal
    }
}

/// One channel of `u8`, eight rows at a time; the generic pass for what is left.
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse")
))]
fn plane_rows_horizontal_pass(
    src: &[u8],
    src_stride: u32,
    unsafe_dst: &UnsafeSlice<u8>,
    dst_stride: u32,
    width: u32,
    radius: u32,
    start_y: u32,
    end_y: u32,
) {
    crate::box_filter::plane_rows::box_blur_horizontal_pass_plane(
        src,
        src_stride,
        unsafe_dst,
        dst_stride,
        width,
        radius,
        start_y,
        end_y,
        box_blur_horizontal_pass_impl::<u8, u32, f32, 1>,
    );
}

#[allow(clippy::type_complexity)]
fn box_blur_horizontal_pass<
    T: FromPrimitive
        + Default
        + Send
        + Sync
        + std::ops::AddAssign
        + std::ops::SubAssign
        + Copy
        + AsPrimitive<u32>
        + AsPrimitive<u64>
        + AsPrimitive<f32>
        + AsPrimitive<f64>
        + BoxBlurHorizontalPass<T>,
    const CN: usize,
>(
    src: &[T],
    src_stride: u32,
    dst: &mut [T],
    dst_stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    pool: &novtb::ThreadPool,
) where
    f32: ToStorage<T>,
{
    let _dispatcher_horizontal = T::get_horizontal_pass::<CN>();
    let unsafe_dst = UnsafeSlice::new(dst);
    let thread_count = pool.thread_count() as u32;
    pool.parallel_for(|thread_index| {
        let segment_size = height / thread_count;
        let start_y = thread_index as u32 * segment_size;
        let mut end_y = (thread_index as u32 + 1) * segment_size;
        if thread_index as u32 == thread_count - 1 {
            end_y = height;
        }
        _dispatcher_horizontal(
            src,
            src_stride,
            &unsafe_dst,
            dst_stride,
            width,
            radius,
            start_y,
            end_y,
        );
    });
}

fn box_blur_vertical_pass_impl<T, J, M>(
    src: &[T],
    src_stride: u32,
    unsafe_dst: &UnsafeSlice<T>,
    dst_stride: u32,
    _: u32,
    height: u32,
    radius: u32,
    start_x: u32,
    end_x: u32,
) where
    T: std::ops::AddAssign + std::ops::SubAssign + Copy + Default + Send + Sync + PrimitiveCast<J>,
    J: 'static
        + Copy
        + std::ops::Mul<Output = J>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + Default,
    M: BoxMean<T, J>,
    u32: PrimitiveCast<J>,
{
    let kernel_size = radius * 2 + 1;

    let edge_count: J = ((kernel_size / 2) + 1).cast_();
    let half_kernel = kernel_size / 2;

    let mean = M::new(kernel_size);

    let buf_size = end_x - start_x;

    let buf_cap = buf_size as usize;
    let mut scratch_buffer = ScratchBuffer::<J, 4096>::new(buf_cap);
    let buffer = scratch_buffer.as_mut_slice();

    let src_lane = &src[start_x as usize..end_x as usize];

    for (x, (v, bf)) in src_lane.iter().zip(buffer.iter_mut()).enumerate() {
        let mut w = v.cast_() * edge_count;
        for y in 1..=half_kernel as usize {
            let y_src_shift = y.min(height as usize - 1) * src_stride as usize;
            unsafe {
                w += src
                    .get_unchecked(y_src_shift + x + start_x as usize)
                    .cast_();
            }
        }
        *bf = w;
    }

    for y in 0..height {
        let next = (y + half_kernel + 1).min(height - 1) as usize * src_stride as usize;
        let previous = (y as i64 - half_kernel as i64).max(0) as usize * src_stride as usize;
        let y_dst_shift = dst_stride as usize * y as usize;

        let next_row = unsafe { src.get_unchecked(next..next + end_x as usize) };

        let previous_row = unsafe { src.get_unchecked(previous..previous + end_x as usize) };

        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                unsafe_dst.get_ptr(y_dst_shift + start_x as usize),
                end_x as usize - start_x as usize,
            )
        };

        let previous_row = &previous_row[start_x as usize..];
        let next_row = &next_row[start_x as usize..];

        for (((src_next, src_previous), buffer), dst) in next_row
            .iter()
            .zip(previous_row.iter())
            .zip(buffer.iter_mut())
            .zip(dst.iter_mut())
        {
            *dst = mean.mean(*buffer);
            *buffer = M::slide(*buffer, *src_next, *src_previous);
        }
    }
}

trait BoxBlurVerticalPass<T> {
    #[allow(clippy::type_complexity)]
    fn get_box_vertical_pass() -> fn(
        src: &[T],
        src_stride: u32,
        unsafe_dst: &UnsafeSlice<T>,
        dst_stride: u32,
        width: u32,
        height: u32,
        radius: u32,
        start_x: u32,
        end_x: u32,
    );
}

#[cfg(feature = "nightly_f16")]
impl BoxBlurVerticalPass<f16> for f16 {
    #[allow(clippy::type_complexity)]
    fn get_box_vertical_pass() -> fn(&[f16], u32, &UnsafeSlice<f16>, u32, u32, u32, u32, u32, u32) {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::box_filter::float_rows::box_vertical_float;
            box_vertical_float::<f16, crate::neon::Neon>
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                use crate::box_filter::float_rows::box_vertical_float;
                return box_vertical_float::<f16, crate::sse::Sse41F16c>;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            box_blur_vertical_pass_impl::<f16, f64, f64>
        }
    }
}

impl BoxBlurVerticalPass<f32> for f32 {
    #[allow(clippy::type_complexity)]
    fn get_box_vertical_pass() -> fn(&[f32], u32, &UnsafeSlice<f32>, u32, u32, u32, u32, u32, u32) {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::box_filter::float_rows::box_vertical_float;
            box_vertical_float::<f32, crate::neon::Neon>
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                use crate::box_filter::float_rows::box_vertical_float;
                return box_vertical_float::<f32, crate::avx::Avx2>;
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                use crate::box_filter::float_rows::box_vertical_float;
                return box_vertical_float::<f32, crate::sse::Sse41>;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            box_blur_vertical_pass_impl::<f32, f64, f64>
        }
    }
}

impl BoxBlurVerticalPass<u16> for u16 {
    #[allow(clippy::type_complexity)]
    fn get_box_vertical_pass() -> fn(&[u16], u32, &UnsafeSlice<u16>, u32, u32, u32, u32, u32, u32) {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::box_filter::neon::box_blur_vertical_pass_neon_rgba16;
            box_blur_vertical_pass_neon_rgba16
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                use crate::box_filter::sse::box_blur_vertical_pass_sse16;
                return box_blur_vertical_pass_sse16;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            box_blur_vertical_pass_impl::<u16, u32, RoundedMean>
        }
    }
}

impl BoxBlurVerticalPass<u8> for u8 {
    #[allow(clippy::type_complexity)]
    fn get_box_vertical_pass() -> fn(&[u8], u32, &UnsafeSlice<u8>, u32, u32, u32, u32, u32, u32) {
        let mut _dispatcher_vertical: fn(
            src: &[u8],
            src_stride: u32,
            unsafe_dst: &UnsafeSlice<u8>,
            dst_stride: u32,
            width: u32,
            height: u32,
            radius: u32,
            start_x: u32,
            end_x: u32,
        ) = box_blur_vertical_pass_impl::<u8, u32, f32>;
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            #[cfg(feature = "sse")]
            {
                let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
                if is_sse_available {
                    use crate::box_filter::sse::box_blur_vertical_pass_sse;
                    _dispatcher_vertical = box_blur_vertical_pass_sse;
                }
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let is_avx_available = std::arch::is_x86_feature_detected!("avx2");
            if is_avx_available {
                use crate::box_filter::avx::box_blur_vertical_pass_avx2;
                _dispatcher_vertical = box_blur_vertical_pass_avx2;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::box_filter::neon::box_blur_vertical_pass_neon;
            _dispatcher_vertical = box_blur_vertical_pass_neon;
            #[cfg(feature = "rdm")]
            {
                if std::arch::is_aarch64_feature_detected!("rdm") {
                    use crate::box_filter::neon::box_blur_vertical_pass_neon_rdm;
                    _dispatcher_vertical = box_blur_vertical_pass_neon_rdm;
                }
            }
        }
        _dispatcher_vertical
    }
}

#[allow(clippy::type_complexity)]
fn box_blur_vertical_pass<
    T: FromPrimitive
        + Default
        + Sync
        + Send
        + Copy
        + std::ops::AddAssign
        + std::ops::SubAssign
        + Copy
        + AsPrimitive<u32>
        + AsPrimitive<u64>
        + AsPrimitive<f32>
        + AsPrimitive<f64>
        + BoxBlurVerticalPass<T>,
    const CN: usize,
>(
    src: &[T],
    src_stride: u32,
    dst: &mut [T],
    dst_stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    pool: &novtb::ThreadPool,
) where
    f32: ToStorage<T>,
{
    let _dispatcher_vertical = T::get_box_vertical_pass();
    let unsafe_dst = UnsafeSlice::new(dst);

    let thread_count = pool.thread_count() as u32;
    pool.parallel_for(|thread_index| {
        let total_width = width as usize * CN;
        let segment_size = total_width / thread_count as usize;
        let start_x = thread_index * segment_size;
        let mut end_x = (thread_index + 1) * segment_size;
        if thread_index == thread_count as usize - 1 {
            end_x = total_width;
        }
        end_x = end_x.min(total_width);
        _dispatcher_vertical(
            src,
            src_stride,
            &unsafe_dst,
            dst_stride,
            width,
            height,
            radius,
            start_x as u32,
            end_x as u32,
        );
    });
}

trait RingBufferHandler<T> {
    fn box_filter_ring_buffer<const CN: usize>(
        src: &[T],
        src_stride: u32,
        dst: &mut [T],
        dst_stride: u32,
        width: u32,
        height: u32,
        parameters: BoxBlurParameters,
        pool: &novtb::ThreadPool,
    ) -> Result<(), BlurError>;
    const BOX_RING_IN_SINGLE_THREAD: bool;
    /// Size in bytes of the image from which the ring is used on one thread
    /// too, and at any radius its tiles can afford: without the ring the
    /// rows blurred along x go to a second image, and one this large costs
    /// more to bring in than the ring does. `usize::MAX` for never.
    const BOX_RING_FROM_BYTES: usize = usize::MAX;
}

impl RingBufferHandler<u8> for u8 {
    fn box_filter_ring_buffer<const CN: usize>(
        src: &[u8],
        src_stride: u32,
        dst: &mut [u8],
        dst_stride: u32,
        width: u32,
        height: u32,
        parameters: BoxBlurParameters,
        pool: &novtb::ThreadPool,
    ) -> Result<(), BlurError>
    where
        (): VRowSum<u8, u32>,
    {
        ring_box_filter::<u8, u32, CN>(
            src, src_stride, dst, dst_stride, width, height, parameters, pool,
        )
    }
    const BOX_RING_IN_SINGLE_THREAD: bool = false;
    // On x86 with Linux the second image is paid for in page faults; with
    // AVX2 a 7 MB one was still 25% faster than the ring for 4 channels, a
    // 14 MB one 40% slower. Apple's ARM cores showed no such step.
    #[cfg(not(target_arch = "aarch64"))]
    const BOX_RING_FROM_BYTES: usize = 8 << 20;
}

impl RingBufferHandler<u16> for u16 {
    fn box_filter_ring_buffer<const CN: usize>(
        src: &[u16],
        src_stride: u32,
        dst: &mut [u16],
        dst_stride: u32,
        width: u32,
        height: u32,
        parameters: BoxBlurParameters,
        pool: &novtb::ThreadPool,
    ) -> Result<(), BlurError>
    where
        (): VRowSum<u16, u32>,
    {
        ring_box_filter::<u16, u32, CN>(
            src, src_stride, dst, dst_stride, width, height, parameters, pool,
        )
    }
    #[cfg(target_arch = "aarch64")]
    const BOX_RING_IN_SINGLE_THREAD: bool = false;
    #[cfg(not(target_arch = "aarch64"))]
    const BOX_RING_IN_SINGLE_THREAD: bool = true;
    #[cfg(not(target_arch = "aarch64"))]
    const BOX_RING_FROM_BYTES: usize = 8 << 20;
}

impl RingBufferHandler<f32> for f32 {
    fn box_filter_ring_buffer<const CN: usize>(
        src: &[f32],
        src_stride: u32,
        dst: &mut [f32],
        dst_stride: u32,
        width: u32,
        height: u32,
        parameters: BoxBlurParameters,
        pool: &novtb::ThreadPool,
    ) -> Result<(), BlurError>
    where
        (): VRowSum<f32, f64>,
    {
        ring_box_filter::<f32, f64, CN>(
            src, src_stride, dst, dst_stride, width, height, parameters, pool,
        )
    }
    const BOX_RING_IN_SINGLE_THREAD: bool = true;
    #[cfg(not(target_arch = "aarch64"))]
    const BOX_RING_FROM_BYTES: usize = 8 << 20;
}

#[cfg(feature = "nightly_f16")]
impl RingBufferHandler<f16> for f16 {
    fn box_filter_ring_buffer<const CN: usize>(
        src: &[f16],
        src_stride: u32,
        dst: &mut [f16],
        dst_stride: u32,
        width: u32,
        height: u32,
        parameters: BoxBlurParameters,
        pool: &novtb::ThreadPool,
    ) -> Result<(), BlurError>
    where
        (): VRowSum<f16, f64>,
    {
        ring_box_filter::<f16, f64, CN>(
            src, src_stride, dst, dst_stride, width, height, parameters, pool,
        )
    }
    const BOX_RING_IN_SINGLE_THREAD: bool = true;
}

trait VRowSum<T, J> {
    #[allow(clippy::type_complexity)]
    fn ring_vertical_row_summ()
    -> fn(src: &[&[T]; 2], dst: &mut [T], working_row: &mut [J], radius: u32);
}

impl VRowSum<u8, u32> for () {
    fn ring_vertical_row_summ() -> fn(&[&[u8]; 2], &mut [u8], &mut [u32], u32) {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            #[cfg(feature = "rdm")]
            if std::arch::is_aarch64_feature_detected!("rdm") {
                use crate::box_filter::neon::neon_ring_vertical_row_summ_rdm;
                return neon_ring_vertical_row_summ_rdm;
            }
            use crate::box_filter::neon::neon_ring_vertical_row_summ;
            neon_ring_vertical_row_summ
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                use crate::box_filter::avx::avx_ring_vertical_row_summ;
                return avx_ring_vertical_row_summ;
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                use crate::box_filter::sse::sse_ring_vertical_row_summ;
                return sse_ring_vertical_row_summ;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        ring_vertical_row_summ::<u8, u32, f32>
    }
}

impl VRowSum<u16, u32> for () {
    fn ring_vertical_row_summ() -> fn(&[&[u16]; 2], &mut [u16], &mut [u32], u32) {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::box_filter::neon::neon_ring_vertical_row_summ16;
            neon_ring_vertical_row_summ16
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                use crate::box_filter::sse::sse_ring_vertical_row_summ16;
                return sse_ring_vertical_row_summ16;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        ring_vertical_row_summ::<u16, u32, RoundedMean>
    }
}

impl VRowSum<f32, f64> for () {
    fn ring_vertical_row_summ() -> fn(&[&[f32]; 2], &mut [f32], &mut [f64], u32) {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::box_filter::float_rows::box_ring_row_float;
            box_ring_row_float::<f32, crate::neon::Neon>
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                use crate::box_filter::float_rows::box_ring_row_float;
                return box_ring_row_float::<f32, crate::avx::Avx2>;
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                use crate::box_filter::float_rows::box_ring_row_float;
                return box_ring_row_float::<f32, crate::sse::Sse41>;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        ring_vertical_row_summ::<f32, f64, f64>
    }
}

#[cfg(feature = "nightly_f16")]
impl VRowSum<f16, f64> for () {
    fn ring_vertical_row_summ() -> fn(&[&[f16]; 2], &mut [f16], &mut [f64], u32) {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::box_filter::float_rows::box_ring_row_float;
            box_ring_row_float::<f16, crate::neon::Neon>
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                use crate::box_filter::float_rows::box_ring_row_float;
                return box_ring_row_float::<f16, crate::sse::Sse41F16c>;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        ring_vertical_row_summ::<f16, f64, f64>
    }
}

#[allow(unused)]
fn ring_vertical_row_summ<T: Copy, J: Copy, M: BoxMean<T, J>>(
    src: &[&[T]; 2],
    dst: &mut [T],
    working_row: &mut [J],
    radius: u32,
) {
    let next_row = src[1];
    let previous_row = src[0];
    let mean = M::new(radius * 2 + 1);
    for (((src_next, src_previous), buffer), dst) in next_row
        .iter()
        .zip(previous_row.iter())
        .zip(working_row.iter_mut())
        .zip(dst.iter_mut())
    {
        *dst = mean.mean(*buffer);
        *buffer = M::slide(*buffer, *src_next, *src_previous);
    }
}

struct RingContext<J, T> {
    scratch: ScratchBuffer<J, 4096>,
    buffer: Vec<T>,
    rows: HorizontalRows<T>,
}

impl<J: Copy + Default, T: Copy + Default> RingContext<J, T> {
    fn new(from: &HorizontalSource<'_, T>, ring_size: usize) -> Result<Self, BlurError> {
        Ok(RingContext {
            scratch: ScratchBuffer::try_new(from.row_len)?,
            buffer: try_vec(T::default(), from.row_len.safe_mul(ring_size)?)?,
            rows: HorizontalRows::new(from)?,
        })
    }
}

/// What the horizontal pass of a ring filter reads and how it runs.
#[allow(clippy::type_complexity)]
struct HorizontalSource<'a, T> {
    handler: fn(&[T], u32, &UnsafeSlice<T>, u32, u32, u32, u32, u32),
    src: &'a [T],
    src_stride: u32,
    width: u32,
    height: usize,
    radius: u32,
    /// values in a row
    row_len: usize,
    /// see [BoxBlurHorizontalPass::horizontal_rows]
    batch: usize,
}

/// Rows of the horizontal pass for a ring, which takes them one by one. Where
/// the pass is faster on several rows at once, that many are made ahead and
/// kept here until the ring asks for them.
struct HorizontalRows<T> {
    staged: Vec<T>,
    /// the first row kept, and how many are
    first: usize,
    count: usize,
}

impl<T: Copy + Default> HorizontalRows<T> {
    fn new(from: &HorizontalSource<'_, T>) -> Result<Self, BlurError> {
        let staged = if from.batch > 1 && from.height >= from.batch {
            try_vec(T::default(), from.batch.safe_mul(from.row_len)?)?
        } else {
            Vec::new()
        };
        Ok(HorizontalRows {
            staged,
            first: 0,
            count: 0,
        })
    }

    /// Return the slot of the entering row. The last row stays in the ring
    /// until the bottom edge is done. Only the initial sum needs copies of
    /// it in the other slots when a tile starts near the bottom.
    #[inline]
    fn enter(
        &mut self,
        from: &HorizontalSource<'_, T>,
        y: usize,
        buffer: &mut [T],
        slot: usize,
        previous: usize,
        warmup: bool,
    ) -> usize {
        let n = from.row_len;
        if y < from.height {
            self.fetch(from, y, &mut buffer[slot * n..(slot + 1) * n]);
            slot
        } else {
            if warmup {
                buffer.copy_within(previous * n..(previous + 1) * n, slot * n);
            }
            previous
        }
    }

    /// Row `y` of the pass into `slot`.
    fn fetch(&mut self, from: &HorizontalSource<'_, T>, y: usize, slot: &mut [T]) {
        let stride = from.src_stride as usize;
        if self.staged.is_empty() {
            (from.handler)(
                &from.src[y * stride..y * stride + from.row_len],
                from.src_stride,
                &UnsafeSlice::new(slot),
                from.row_len as u32,
                from.width,
                from.radius,
                0,
                1,
            );
            return;
        }
        if y < self.first || y >= self.first + self.count {
            // the last rows of the image come with the ones before them
            let first = y.min(from.height - from.batch);
            (from.handler)(
                &from.src[first * stride..],
                from.src_stride,
                &UnsafeSlice::new(&mut self.staged),
                from.row_len as u32,
                from.width,
                from.radius,
                0,
                from.batch as u32,
            );
            self.first = first;
            self.count = from.batch;
        }
        let at = (y - self.first) * from.row_len;
        slot[..from.row_len].copy_from_slice(&self.staged[at..at + from.row_len]);
    }
}

fn ring_box_filter<
    T: Default
        + Sync
        + Send
        + Debug
        + Copy
        + std::ops::AddAssign
        + std::ops::SubAssign
        + Copy
        + PrimitiveCast<u32>
        + PrimitiveCast<u64>
        + PrimitiveCast<f32>
        + PrimitiveCast<f64>
        + BoxBlurHorizontalPass<T>
        + BoxBlurVerticalPass<T>
        + PrimitiveCast<J>,
    J: Default
        + Sync
        + Send
        + Copy
        + std::ops::AddAssign
        + std::ops::SubAssign
        + Copy
        + PrimitiveCast<f32>,
    const CN: usize,
>(
    src: &[T],
    src_stride: u32,
    dst: &mut [T],
    dst_stride: u32,
    width: u32,
    height: u32,
    parameters: BoxBlurParameters,
    pool: &novtb::ThreadPool,
) -> Result<(), BlurError>
where
    f32: ToStorage<T>,
    (): VRowSum<T, J>,
{
    let thread_count = pool.thread_count();
    let y_kernel_size = parameters.y_axis_kernel as usize;
    let x_radius = parameters.x_radius();
    let y_radius = parameters.y_radius();
    let working_stride = width as usize * CN;

    let horizontal = HorizontalSource {
        handler: T::get_horizontal_pass::<CN>(),
        src,
        src_stride,
        width,
        height: height as usize,
        radius: x_radius,
        row_len: working_stride,
        batch: T::horizontal_rows::<CN>(),
    };
    let ring_vsum = <() as VRowSum<T, J>>::ring_vertical_row_summ();

    if thread_count > 1 {
        // At least a row a tile, when there are more threads than rows.
        let tile_size = (height as usize / thread_count).max(1);
        let error = WorkerError::default();
        dst.tb_par_chunks_mut(dst_stride as usize * tile_size)
            .for_each_enumerated_with_context(
                pool,
                || error.capture(RingContext::<J, T>::new(&horizontal, y_kernel_size + 1)),
                |cy, ctx, dst_rows| {
                    // Without its buffers a worker has nothing to do, the error is kept.
                    let Some(ctx) = ctx else {
                        return;
                    };
                    let source_y = cy * tile_size;

                    let working_row = ctx.scratch.as_mut_slice();
                    // The context is reused when a thread takes more than one tile.
                    working_row.fill(J::default());
                    let ring_size = y_kernel_size + 1;
                    let buffer = ctx.buffer.as_mut_slice();
                    let rows = &mut ctx.rows;

                    let half_kernel = y_kernel_size / 2;

                    if source_y == 0 {
                        rows.fetch(&horizontal, source_y, &mut buffer[..working_stride]);

                        let (src_row, rest) = buffer.split_at_mut(working_stride);
                        for dst in rest.chunks_exact_mut(working_stride).take(half_kernel) {
                            for (dst, src) in dst.iter_mut().zip(src_row.iter()) {
                                *dst = *src;
                            }
                        }
                    } else {
                        // Slots 0..half_kernel hold the rows above the tile,
                        // source_y - half_kernel ..= source_y - 1; the loop below
                        // writes row source_y into slot half_kernel.
                        for src_y in 0..half_kernel {
                            let s_y = (src_y as i64 + source_y as i64 - half_kernel as i64)
                                .clamp(0, height as i64 - 1)
                                as usize;

                            rows.fetch(
                                &horizontal,
                                s_y,
                                &mut buffer[src_y * working_stride..(src_y + 1) * working_stride],
                            );
                        }
                    }

                    let mut start_ky = y_kernel_size / 2;

                    start_ky %= ring_size;

                    let mut has_warmed_up = false;
                    let mut ky1 = half_kernel;

                    // The last row of the image is not padded to the full stride.
                    let rows_count = dst_rows.len().div_ceil(dst_stride as usize);

                    for (y, dy) in (source_y..source_y + rows_count + half_kernel + 1)
                        .zip(0..rows_count + half_kernel + 1)
                    {
                        ky1 = rows.enter(&horizontal, y, buffer, start_ky, ky1, dy <= half_kernel);

                        if dy > half_kernel {
                            if !has_warmed_up {
                                for row in buffer.chunks_exact(working_stride).take(ring_size - 1) {
                                    for (dst, src) in working_row.iter_mut().zip(row.iter()) {
                                        *dst += src.cast_();
                                    }
                                }
                                has_warmed_up = true;
                            }

                            let ky0 = (start_ky + 1) % ring_size;

                            let brow0 = &buffer[ky0 * working_stride..(ky0 + 1) * working_stride];
                            let brow1 = &buffer[ky1 * working_stride..(ky1 + 1) * working_stride];

                            let capture = [brow0, brow1];

                            let dy = dy - half_kernel - 1;

                            let dst0 = &mut dst_rows[dy * dst_stride as usize
                                ..dy * dst_stride as usize + width as usize * CN];

                            ring_vsum(&capture, dst0, working_row, y_radius);
                        }

                        start_ky += 1;
                        start_ky %= ring_size;
                    }
                },
            );
        error.finish()?;
    } else {
        let ring_size = y_kernel_size + 1;
        let RingContext {
            mut scratch,
            mut buffer,
            mut rows,
        } = RingContext::<J, T>::new(&horizontal, ring_size)?;
        let working_row = scratch.as_mut_slice();

        rows.fetch(&horizontal, 0, &mut buffer[..working_stride]);

        let half_kernel = y_kernel_size / 2;

        let (src_row, rest) = buffer.split_at_mut(working_stride);
        for dst in rest.chunks_exact_mut(working_stride).take(half_kernel) {
            for (dst, src) in dst.iter_mut().zip(src_row.iter()) {
                *dst = *src;
            }
        }

        let mut start_ky = y_kernel_size / 2 + 1;

        start_ky %= ring_size;

        let mut has_warmed_up = false;
        let mut ky1 = half_kernel;

        for y in 1..height as usize + half_kernel + 1 {
            ky1 = rows.enter(&horizontal, y, &mut buffer, start_ky, ky1, y <= half_kernel);

            if y > half_kernel {
                if !has_warmed_up {
                    for row in buffer.chunks_exact(working_stride).take(ring_size - 1) {
                        for (dst, src) in working_row.iter_mut().zip(row.iter()) {
                            *dst += src.cast_();
                        }
                    }
                    has_warmed_up = true;
                }

                let ky0 = (start_ky + 1) % ring_size;

                let brow0 = &buffer[ky0 * working_stride..(ky0 + 1) * working_stride];
                let brow1 = &buffer[ky1 * working_stride..(ky1 + 1) * working_stride];

                let capture = [brow0, brow1];

                let dy = y - half_kernel - 1;

                let dst0 = &mut dst
                    [dy * dst_stride as usize..dy * dst_stride as usize + width as usize * CN];

                ring_vsum(&capture, dst0, working_row, y_radius);
            }

            start_ky += 1;
            start_ky %= ring_size;
        }
    }

    Ok(())
}

fn box_blur_impl<
    T: FromPrimitive
        + Default
        + Sync
        + Send
        + Copy
        + std::ops::AddAssign
        + std::ops::SubAssign
        + Copy
        + AsPrimitive<u32>
        + AsPrimitive<u64>
        + AsPrimitive<f32>
        + AsPrimitive<f64>
        + BoxBlurHorizontalPass<T>
        + BoxBlurVerticalPass<T>
        + RingBufferHandler<T>,
    const CN: usize,
>(
    src: &[T],
    src_stride: u32,
    dst: &mut [T],
    dst_stride: u32,
    width: u32,
    height: u32,
    parameters: BoxBlurParameters,
    pool: &novtb::ThreadPool,
) -> Result<(), BlurError>
where
    f32: ToStorage<T>,
{
    check_slice_size(
        src,
        src_stride as usize,
        width as usize,
        height as usize,
        CN,
    )?;
    check_slice_size(
        dst,
        dst_stride as usize,
        width as usize,
        height as usize,
        CN,
    )?;
    let parameters = parameters.capped();
    let working_stride = width as usize * CN;
    // A kernel of 1 leaves its axis as it is, so only the other pass runs, and
    // it runs from `src` straight to `dst`. The passes take no radius below 1.
    let (keep_x, keep_y) = (parameters.x_axis_kernel <= 1, parameters.y_axis_kernel <= 1);
    if keep_x && keep_y {
        for (to, from) in dst
            .chunks_mut(dst_stride as usize)
            .zip(src.chunks(src_stride as usize))
            .take(height as usize)
        {
            to[..working_stride].copy_from_slice(&from[..working_stride]);
        }
        return Ok(());
    }
    if keep_y {
        box_blur_horizontal_pass::<T, CN>(
            src,
            src_stride,
            dst,
            dst_stride,
            width,
            height,
            parameters.x_radius(),
            pool,
        );
        return Ok(());
    }
    if keep_x {
        box_blur_vertical_pass::<T, CN>(
            src,
            src_stride,
            dst,
            dst_stride,
            width,
            height,
            parameters.y_radius(),
            pool,
        );
        return Ok(());
    }
    let threads = pool.thread_count();
    let y_radius = parameters.y_radius() as usize;
    let large = working_stride * height as usize * size_of::<T>() >= T::BOX_RING_FROM_BYTES;
    let ring = if y_radius < 55 {
        // Ring buffer is less effective in Single Threaded mode.
        threads > 1 || T::BOX_RING_IN_SINGLE_THREAD || large
    } else {
        // Each tile first blurs the `y_radius` rows above it along x: a
        // quarter more work at the most.
        large && y_radius * threads * 4 <= height as usize
    };
    if ring {
        return T::box_filter_ring_buffer::<CN>(
            src, src_stride, dst, dst_stride, width, height, parameters, pool,
        );
    }
    let mut transient = try_vec(T::default(), working_stride.safe_mul(height as usize)?)?;
    box_blur_horizontal_pass::<T, CN>(
        src,
        src_stride,
        &mut transient,
        working_stride as u32,
        width,
        height,
        parameters.x_radius(),
        pool,
    );

    box_blur_vertical_pass::<T, CN>(
        &transient,
        working_stride as u32,
        dst,
        dst_stride,
        width,
        height,
        parameters.y_radius(),
        pool,
    );

    Ok(())
}

/// Performs box blur on the image.
///
/// Convergence of this function is very high so strong effect applies very fast
///
/// O(1) complexity: the work per pixel does not depend on the kernel. Each
/// row and column also takes one window of setup.
///
/// # Arguments
///
/// * `image` - Source immutable image, see [BlurImage] for more info.
/// * `dst_image` - Destination mutable image, see [BlurImageMut] for more info.
/// * `parameters` - see [BoxBlurParameters] for more info.
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
pub fn box_blur(
    image: &BlurImage<u8>,
    dst_image: &mut BlurImageMut<u8>,
    parameters: BoxBlurParameters,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError> {
    image.check_layout()?;
    dst_image.check_layout(Some(image))?;
    image.size_matches_mut(dst_image)?;
    parameters.validate()?;
    if parameters.x_axis_kernel == 1 && parameters.y_axis_kernel == 1 {
        return image.copy_to_mut(dst_image);
    }
    let width = image.width;
    let height = image.height;
    let pool = novtb::ThreadPool::new(threading_policy.thread_count(width, height));
    let _dispatcher = match image.channels {
        FastBlurChannels::Plane => box_blur_impl::<u8, 1>,
        FastBlurChannels::Channels3 => box_blur_impl::<u8, 3>,
        FastBlurChannels::Channels4 => box_blur_impl::<u8, 4>,
    };
    let dst_stride = dst_image.row_stride();
    let dst = dst_image.projected();
    _dispatcher(
        image.data.as_ref(),
        image.row_stride(),
        dst,
        dst_stride,
        width,
        height,
        parameters,
        &pool,
    )?;
    Ok(())
}

/// Performs box blur on the image.
///
/// Convergence of this function is very high so strong effect applies very fast
///
/// O(1) complexity: the work per pixel does not depend on the kernel. Each
/// row and column also takes one window of setup.
///
/// # Arguments
///
/// * `image` - Source immutable image, see [BlurImage] for more info.
/// * `dst_image` - Destination mutable image, see [BlurImageMut] for more info.
/// * `parameters` - see [BoxBlurParameters] for more info.
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
pub fn box_blur_u16(
    image: &BlurImage<u16>,
    dst_image: &mut BlurImageMut<u16>,
    parameters: BoxBlurParameters,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError> {
    image.check_layout()?;
    dst_image.check_layout(Some(image))?;
    image.size_matches_mut(dst_image)?;
    parameters.validate()?;
    if parameters.x_axis_kernel == 1 && parameters.y_axis_kernel == 1 {
        return image.copy_to_mut(dst_image);
    }
    let width = image.width;
    let height = image.height;
    let pool = novtb::ThreadPool::new(threading_policy.thread_count(width, height));
    let dispatcher = match image.channels {
        FastBlurChannels::Plane => box_blur_impl::<u16, 1>,
        FastBlurChannels::Channels3 => box_blur_impl::<u16, 3>,
        FastBlurChannels::Channels4 => box_blur_impl::<u16, 4>,
    };
    let dst_stride = dst_image.row_stride();
    let dst = dst_image.projected();
    dispatcher(
        image.projected(),
        image.row_stride(),
        dst,
        dst_stride,
        width,
        height,
        parameters,
        &pool,
    )?;
    Ok(())
}

/// Performs box blur on the image.
///
/// Convergence of this function is very high so strong effect applies very fast
///
/// O(1) complexity: the work per pixel does not depend on the kernel. Each
/// row and column also takes one window of setup.
///
/// # Arguments
///
/// * `image` - Source immutable image, see [BlurImage] for more info.
/// * `dst_image` - Destination mutable image, see [BlurImageMut] for more info.
/// * `parameters` - see [BoxBlurParameters] for more info.
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
pub fn box_blur_f32(
    image: &BlurImage<f32>,
    dst_image: &mut BlurImageMut<f32>,
    parameters: BoxBlurParameters,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError> {
    image.check_layout()?;
    dst_image.check_layout(Some(image))?;
    image.size_matches_mut(dst_image)?;
    parameters.validate()?;
    if parameters.x_axis_kernel == 1 && parameters.y_axis_kernel == 1 {
        return image.copy_to_mut(dst_image);
    }
    let width = image.width;
    let height = image.height;
    let pool = novtb::ThreadPool::new(threading_policy.thread_count(width, height));
    let dispatcher = match image.channels {
        FastBlurChannels::Plane => box_blur_impl::<f32, 1>,
        FastBlurChannels::Channels3 => box_blur_impl::<f32, 3>,
        FastBlurChannels::Channels4 => box_blur_impl::<f32, 4>,
    };
    let dst_stride = dst_image.row_stride();
    let dst = dst_image.projected();
    dispatcher(
        image.projected(),
        image.row_stride(),
        dst,
        dst_stride,
        width,
        height,
        parameters,
        &pool,
    )
}

/// The widths of `n` box passes that blur as a gaussian of `sigma` does,
/// each one odd.
///
/// A box `w` wide spreads by a variance of `(w² - 1) / 12` and the passes
/// add theirs up, so `n` equal boxes would want `w = sqrt(12σ² / n + 1)`.
/// Odd widths only come two apart: the odd width at or under that one is
/// taken for the first `m` passes and the next odd one for the rest, with
/// the `m` that brings the sum nearest to `σ²`; halfway between two, which
/// is where a whole sigma often lands, the wider boxes are nearer in sigma
/// and are taken. Under a sigma of about 0.58 that is no blur at all, a
/// single box of 3 being further from it.
fn create_box_gauss(sigma: f32, n: usize) -> Vec<u32> {
    let sigma = sigma.min(MAX_CLT_SIGMA) as f64;
    let passes = n as f64;
    let wanted = 12. * sigma * sigma;

    let ideal = (wanted / passes + 1.).sqrt();
    let mut lower = ideal.floor() as u32;
    if lower.is_multiple_of(2) {
        lower -= 1;
    }
    let upper = lower + 2;

    let w = lower as f64;
    let narrow = (wanted - passes * w * w - 4. * passes * w - 3. * passes) / (-4. * w - 4.);
    let narrow = (narrow - 0.5).ceil().clamp(0., passes) as usize;

    (0..n)
        .map(|i| if i < narrow { lower } else { upper })
        .collect()
}

fn tent_blur_impl<
    T: FromPrimitive
        + Default
        + Sync
        + Send
        + Copy
        + std::ops::AddAssign
        + std::ops::SubAssign
        + Copy
        + AsPrimitive<u32>
        + AsPrimitive<u64>
        + AsPrimitive<f32>
        + AsPrimitive<f64>
        + BoxBlurHorizontalPass<T>
        + BoxBlurVerticalPass<T>
        + RingBufferHandler<T>,
    const CN: usize,
>(
    src: &[T],
    src_stride: u32,
    dst: &mut [T],
    dst_stride: u32,
    width: u32,
    height: u32,
    parameters: CLTParameters,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError>
where
    f32: ToStorage<T>,
{
    parameters.validate()?;
    let pool = novtb::ThreadPool::new(threading_policy.thread_count(width, height));
    let mut transient: Vec<T> = try_vec(
        T::default(),
        (width as usize).safe_mul(height as usize)?.safe_mul(CN)?,
    )?;
    let boxes_horizontal = create_box_gauss(parameters.x_sigma, 2);
    let boxes_vertical = create_box_gauss(parameters.y_sigma, 2);
    box_blur_impl::<T, CN>(
        src,
        src_stride,
        &mut transient,
        width * CN as u32,
        width,
        height,
        BoxBlurParameters {
            x_axis_kernel: boxes_horizontal[0],
            y_axis_kernel: boxes_vertical[0],
        },
        &pool,
    )?;
    box_blur_impl::<T, CN>(
        &transient,
        width * CN as u32,
        dst,
        dst_stride,
        width,
        height,
        BoxBlurParameters {
            x_axis_kernel: boxes_horizontal[1],
            y_axis_kernel: boxes_vertical[1],
        },
        &pool,
    )
}

/// Performs tent blur on the image.
///
/// Tent blur just makes a two passes box blur on the image since two times box it is almost equal to tent filter.
/// <https://en.wikipedia.org/wiki/Central_limit_theorem>
///
/// Convergence of this function is very high so strong effect applies very fast
///
/// O(1) complexity: the work per pixel does not depend on the kernel. Each
/// row and column also takes one window of setup.
///
/// # Arguments
///
/// * `image` - Source immutable image, see [BlurImage] for more info.
/// * `dst_image` - Destination mutable image, see [BlurImageMut] for more info.
/// * `parameters` - See [CLTParameters] for more info.
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
pub fn tent_blur(
    image: &BlurImage<u8>,
    dst_image: &mut BlurImageMut<u8>,
    parameters: CLTParameters,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError> {
    image.check_layout()?;
    dst_image.check_layout(Some(image))?;
    image.size_matches_mut(dst_image)?;
    parameters.validate()?;
    let dispatcher = match image.channels {
        FastBlurChannels::Plane => tent_blur_impl::<u8, 1>,
        FastBlurChannels::Channels3 => tent_blur_impl::<u8, 3>,
        FastBlurChannels::Channels4 => tent_blur_impl::<u8, 4>,
    };
    let src = image.projected();
    let src_stride = image.row_stride();
    let dst_stride = dst_image.row_stride();
    let dst = dst_image.projected();
    let width = image.width;
    let height = image.height;
    dispatcher(
        src,
        src_stride,
        dst,
        dst_stride,
        width,
        height,
        parameters,
        threading_policy,
    )
}

/// Performs tent blur on the image.
///
/// Tent blur just makes a two passes box blur on the image since two times box it is almost equal to tent filter.
/// <https://en.wikipedia.org/wiki/Central_limit_theorem>
///
/// Convergence of this function is very high so strong effect applies very fast
///
/// O(1) complexity: the work per pixel does not depend on the kernel. Each
/// row and column also takes one window of setup.
///
/// # Arguments
///
/// * `image` - Source immutable image, see [BlurImage] for more info.
/// * `dst_image` - Destination mutable image, see [BlurImageMut] for more info.
/// * `parameters` - See [CLTParameters] for more info.
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
pub fn tent_blur_u16(
    image: &BlurImage<u16>,
    dst_image: &mut BlurImageMut<u16>,
    parameters: CLTParameters,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError> {
    image.check_layout()?;
    dst_image.check_layout(Some(image))?;
    image.size_matches_mut(dst_image)?;
    parameters.validate()?;
    let dispatcher = match image.channels {
        FastBlurChannels::Plane => tent_blur_impl::<u16, 1>,
        FastBlurChannels::Channels3 => tent_blur_impl::<u16, 3>,
        FastBlurChannels::Channels4 => tent_blur_impl::<u16, 4>,
    };
    let src = image.projected();
    let src_stride = image.row_stride();
    let dst_stride = dst_image.row_stride();
    let dst = dst_image.projected();
    let width = image.width;
    let height = image.height;
    dispatcher(
        src,
        src_stride,
        dst,
        dst_stride,
        width,
        height,
        parameters,
        threading_policy,
    )
}

/// Performs tent blur on the image.
///
/// Tent blur just makes a two passes box blur on the image since two times box it is almost equal to tent filter.
/// <https://en.wikipedia.org/wiki/Central_limit_theorem>
///
/// O(1) complexity: the work per pixel does not depend on the kernel. Each
/// row and column also takes one window of setup.
///
/// # Arguments
///
/// * `image` - Source immutable image, see [BlurImage] for more info.
/// * `dst_image` - Destination mutable image, see [BlurImageMut] for more info.
/// * `parameters` - See [CLTParameters] for more info.
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
pub fn tent_blur_f32(
    image: &BlurImage<f32>,
    dst_image: &mut BlurImageMut<f32>,
    parameters: CLTParameters,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError> {
    image.check_layout()?;
    dst_image.check_layout(Some(image))?;
    image.size_matches_mut(dst_image)?;
    parameters.validate()?;
    let dispatcher = match image.channels {
        FastBlurChannels::Plane => tent_blur_impl::<f32, 1>,
        FastBlurChannels::Channels3 => tent_blur_impl::<f32, 3>,
        FastBlurChannels::Channels4 => tent_blur_impl::<f32, 4>,
    };
    let src = image.projected();
    let src_stride = image.row_stride();
    let dst_stride = dst_image.row_stride();
    let dst = dst_image.projected();
    let width = image.width;
    let height = image.height;
    dispatcher(
        src,
        src_stride,
        dst,
        dst_stride,
        width,
        height,
        parameters,
        threading_policy,
    )
}

fn gaussian_box_blur_impl<
    T: FromPrimitive
        + Default
        + Sync
        + Send
        + Copy
        + std::ops::AddAssign
        + std::ops::SubAssign
        + Copy
        + AsPrimitive<u32>
        + AsPrimitive<u64>
        + AsPrimitive<f32>
        + AsPrimitive<f64>
        + BoxBlurHorizontalPass<T>
        + BoxBlurVerticalPass<T>
        + RingBufferHandler<T>,
    const CN: usize,
>(
    src: &[T],
    src_stride: u32,
    dst: &mut [T],
    dst_stride: u32,
    width: u32,
    height: u32,
    parameters: CLTParameters,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError>
where
    f32: ToStorage<T>,
{
    parameters.validate()?;
    let pool = novtb::ThreadPool::new(threading_policy.thread_count(width, height));
    let working_stride = width as usize * CN;
    let mut transient = try_vec(T::default(), working_stride.safe_mul(height as usize)?)?;
    let boxes_horizontal = create_box_gauss(parameters.x_sigma, 3);
    let boxes_vertical = create_box_gauss(parameters.y_sigma, 3);
    box_blur_impl::<T, CN>(
        src,
        src_stride,
        dst,
        dst_stride,
        width,
        height,
        BoxBlurParameters {
            x_axis_kernel: boxes_horizontal[0],
            y_axis_kernel: boxes_vertical[0],
        },
        &pool,
    )?;
    box_blur_impl::<T, CN>(
        dst,
        dst_stride,
        &mut transient,
        working_stride as u32,
        width,
        height,
        BoxBlurParameters {
            x_axis_kernel: boxes_horizontal[1],
            y_axis_kernel: boxes_vertical[1],
        },
        &pool,
    )?;
    box_blur_impl::<T, CN>(
        &transient,
        working_stride as u32,
        dst,
        dst_stride,
        width,
        height,
        BoxBlurParameters {
            x_axis_kernel: boxes_horizontal[2],
            y_axis_kernel: boxes_vertical[2],
        },
        &pool,
    )
}

/// Performs gaussian box blur approximation on the image.
///
/// This method launches three times box blur on the image since 2 passes box filter it is a tent filter and 3 passes of box blur it is almost gaussian filter.
/// <https://en.wikipedia.org/wiki/Central_limit_theorem>
///
/// Convergence of this function is very high so strong effect applies very fast
///
/// Even it is having low complexity it is slow filter.
/// O(1) complexity: the work per pixel does not depend on the kernel. Each
/// row and column also takes one window of setup.
///
/// # Arguments
///
/// * `image` - Source immutable image, see [BlurImage] for more info.
/// * `dst_image` - Destination mutable image, see [BlurImageMut] for more info.
/// * `parameters` - See [CLTParameters] for more info.
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
pub fn gaussian_box_blur(
    image: &BlurImage<u8>,
    dst_image: &mut BlurImageMut<u8>,
    parameters: CLTParameters,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError> {
    image.check_layout()?;
    dst_image.check_layout(Some(image))?;
    image.size_matches_mut(dst_image)?;
    parameters.validate()?;
    let dispatcher = match image.channels {
        FastBlurChannels::Plane => gaussian_box_blur_impl::<u8, 1>,
        FastBlurChannels::Channels3 => gaussian_box_blur_impl::<u8, 3>,
        FastBlurChannels::Channels4 => gaussian_box_blur_impl::<u8, 4>,
    };
    let src = image.projected();
    let src_stride = image.row_stride();
    let dst_stride = dst_image.row_stride();
    let dst = dst_image.projected();
    let width = image.width;
    let height = image.height;
    dispatcher(
        src,
        src_stride,
        dst,
        dst_stride,
        width,
        height,
        parameters,
        threading_policy,
    )
}

/// Performs gaussian box blur approximation on the image.
///
/// This method launches three times box blur on the image since 2 passes box filter it is a tent filter and 3 passes of box blur it is almost gaussian filter.
/// <https://en.wikipedia.org/wiki/Central_limit_theorem>
///
/// Convergence of this function is very high so strong effect applies very fast
///
/// Even it is having low complexity it is slow filter.
/// O(1) complexity: the work per pixel does not depend on the kernel. Each
/// row and column also takes one window of setup.
///
/// # Arguments
///
/// * `image` - Source immutable image, see [BlurImage] for more info.
/// * `dst_image` - Destination mutable image, see [BlurImageMut] for more info.
/// * `parameters` - See [CLTParameters] for more info.
/// * `threading_policy` - Threading policy, see [ThreadingPolicy] for more info.
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
pub fn gaussian_box_blur_u16(
    image: &BlurImage<u16>,
    dst_image: &mut BlurImageMut<u16>,
    parameters: CLTParameters,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError> {
    image.check_layout()?;
    dst_image.check_layout(Some(image))?;
    image.size_matches_mut(dst_image)?;
    parameters.validate()?;
    let channels = image.channels;
    let executor = match channels {
        FastBlurChannels::Plane => gaussian_box_blur_impl::<u16, 1>,
        FastBlurChannels::Channels3 => gaussian_box_blur_impl::<u16, 3>,
        FastBlurChannels::Channels4 => gaussian_box_blur_impl::<u16, 4>,
    };
    let src = image.projected();
    let src_stride = image.row_stride();
    let dst_stride = dst_image.row_stride();
    let dst = dst_image.projected();
    let width = image.width;
    let height = image.height;
    executor(
        src,
        src_stride,
        dst,
        dst_stride,
        width,
        height,
        parameters,
        threading_policy,
    )
}

/// Performs gaussian box blur approximation on the image.
///
/// This method launches three times box blur on the image since 2 passes box filter it is a tent filter and 3 passes of box blur it is almost gaussian filter.
/// <https://en.wikipedia.org/wiki/Central_limit_theorem>
///
/// Convergence of this function is very high so strong effect applies very fast
///
/// Even it is having low complexity it is slow filter.
/// O(1) complexity: the work per pixel does not depend on the kernel. Each
/// row and column also takes one window of setup.
///
/// # Arguments
///
/// * `image` - Source immutable image, see [BlurImage] for more info.
/// * `dst_image` - Destination mutable image, see [BlurImageMut] for more info.
/// * `parameters` - See [CLTParameters] for more info.
/// * `threading_policy` - Threading policy, see [ThreadingPolicy] for more info.
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
pub fn gaussian_box_blur_f32(
    image: &BlurImage<f32>,
    dst_image: &mut BlurImageMut<f32>,
    parameters: CLTParameters,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError> {
    image.check_layout()?;
    dst_image.check_layout(Some(image))?;
    image.size_matches_mut(dst_image)?;
    parameters.validate()?;
    let channels = image.channels;
    let dispatcher = match channels {
        FastBlurChannels::Plane => gaussian_box_blur_impl::<f32, 1>,
        FastBlurChannels::Channels3 => gaussian_box_blur_impl::<f32, 3>,
        FastBlurChannels::Channels4 => gaussian_box_blur_impl::<f32, 4>,
    };
    let src = image.projected();
    let src_stride = image.row_stride();
    let dst_stride = dst_image.row_stride();
    let dst = dst_image.projected();
    let width = image.width;
    let height = image.height;
    dispatcher(
        src,
        src_stride,
        dst,
        dst_stride,
        width,
        height,
        parameters,
        threading_policy,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
        all(target_arch = "x86_64", feature = "avx")
    ))]
    fn noise(len: usize, seed: u64) -> Vec<u32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 32) as u32
            })
            .collect()
    }

    #[test]
    fn boxes_of_a_sigma_are_odd_and_the_nearest_there_are() {
        for passes in [2usize, 3] {
            let mut sigma = 0.01f32;
            while sigma < 12000. {
                let widths = create_box_gauss(sigma, passes);
                assert_eq!(widths.len(), passes);
                let s = sigma.min(MAX_CLT_SIGMA) as f64;
                let spread = |widths: &[u32]| {
                    widths
                        .iter()
                        .map(|&w| (w as f64 * w as f64 - 1.) / 12.)
                        .sum::<f64>()
                };
                let got = spread(&widths);
                for &w in &widths {
                    assert!(
                        w % 2 == 1 && w <= MAX_BOX_KERNEL,
                        "sigma {sigma}: {widths:?}"
                    );
                }
                assert!(widths.windows(2).all(|w| w[1] == w[0] || w[1] == w[0] + 2));
                // no other number of the narrower boxes is nearer, and
                // neither is one box two wider or two narrower
                let (low, high) = (widths[0], widths[passes - 1]);
                let mut others = Vec::new();
                if high > low || low > 1 {
                    let base = if high > low { low } else { low - 2 };
                    for narrow in 0..=passes {
                        let mut v = vec![base; narrow];
                        v.resize(passes, base + 2);
                        others.push(v);
                    }
                }
                let mut wider = widths.clone();
                wider[passes - 1] += 2;
                others.push(wider);
                for other in others {
                    assert!(
                        (got - s * s).abs() <= (spread(&other) - s * s).abs() * (1. + 1e-9) + 1e-9,
                        "sigma {sigma}: {widths:?} is further than {other:?}"
                    );
                }
                sigma *= 1.013;
            }
        }
        assert_eq!(create_box_gauss(0.57, 3), [1, 1, 1]);
        assert_eq!(create_box_gauss(0.58, 3), [1, 1, 3]);
        assert_eq!(create_box_gauss(2., 3), [3, 5, 5]);
        assert_eq!(create_box_gauss(2., 2), [5, 5]);
        assert_eq!(
            create_box_gauss(f32::MAX, 2),
            create_box_gauss(MAX_CLT_SIGMA, 2)
        );
    }

    #[test]
    fn means_of_16_bits_are_the_nearest() {
        for kernel in (3..=1001u32).step_by(2).chain([4097, 16385, 32765, 32767]) {
            let mean = <RoundedMean as BoxMean<u16, u32>>::new(kernel);
            let k = kernel as u64;
            for value in [0u64, 1, 2, 255, 256, 32767, 32768, 65534, 65535] {
                // around the sums where the mean steps to `value`
                let step = (value * k).saturating_sub(k / 2);
                for sum in step.saturating_sub(2)..=step + 2 {
                    if sum > 65535 * k {
                        continue;
                    }
                    let want = (2 * sum + k) / (2 * k);
                    assert_eq!(mean.mean(sum as u32) as u64, want, "{sum} over {kernel}");
                }
            }
            assert_eq!(mean.mean(65535 * kernel), 65535);
        }
    }

    /// The product a vector loop takes for the short kernels against the
    /// division. It grows with the sum, so the sums on either side of each
    /// step of the mean decide every sum between them.
    #[test]
    fn float_means_of_16_bits_are_the_nearest_for_selected_kernels() {
        let by_float = |kernel: u32| {
            let mean = <RoundedMean as BoxMean<u16, u32>>::new(kernel);
            (0..u16::MAX as u32).all(|value| {
                let last = value * kernel + kernel / 2;
                [last, last + 1].into_iter().all(|sum| {
                    (sum as f32 * mean.reciprocal).round_ties_even() as u16 == mean.mean(sum)
                })
            })
        };
        for kernel in (3..=255).step_by(2) {
            let selected = RoundedMean::by_float(kernel / 2);
            if kernel <= WIDEST_FLOAT_KERNEL || kernel == 155 {
                assert!(selected, "kernel {kernel}");
            }
            if selected {
                assert!(by_float(kernel), "kernel {kernel}");
            }
        }
        assert!(!by_float(WIDEST_FLOAT_KERNEL + 2));
        assert!(!RoundedMean::by_float(WIDEST_FLOAT_KERNEL / 2 + 1));
        assert!(!RoundedMean::by_float(128));
    }

    /// Samples over many powers of two: what `f32` sums would lose.
    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
        all(target_arch = "x86_64", feature = "avx")
    ))]
    fn wide(v: u32) -> f32 {
        ((v >> 8) as f32 / 16777216. + 0.5) * 2f32.powi((v % 24) as i32 - 12)
    }

    /// The vector kernels of the float passes against the scalar ones, which
    /// they are to match bit for bit.
    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
        all(target_arch = "x86_64", feature = "avx")
    ))]
    fn check_float_kernels<T, S, const CN: usize, const G: usize>(sample: fn(u32) -> T)
    where
        T: crate::row_simd::FloatSample<S>
            + PrimitiveCast<f64>
            + std::ops::AddAssign
            + std::ops::SubAssign
            + Send
            + Sync
            + PartialEq
            + Debug,
        S: crate::row_simd::RowSimd,
        f64: BoxMean<T, f64>,
    {
        use crate::box_filter::float_rows::*;
        for width in [1usize, 2, 3, 4, 5, 8, 9, 17, 40] {
            for height in [1usize, 2, 3, 4, 5, 8, 9, 17] {
                let stride = width * CN + 3;
                let src: Vec<T> = noise(stride * height, (width * 100 + height + CN) as u64)
                    .into_iter()
                    .map(sample)
                    .collect();
                for radius in [1u32, 2, 3, 7, 20, 50] {
                    let what =
                        format!("{CN} channels, {G} vectors, {width}x{height}, radius {radius}");
                    // rows: all of them, and some in the middle
                    for (start, end) in [(0, height), (height / 3, height - height / 4)] {
                        let (mut want, mut got) = (src.clone(), src.clone());
                        box_blur_horizontal_pass_impl::<T, f64, f64, CN>(
                            &src,
                            stride as u32,
                            &UnsafeSlice::new(&mut want),
                            stride as u32,
                            width as u32,
                            radius,
                            start as u32,
                            end as u32,
                        );
                        box_horizontal_float::<T, S, CN, G>(
                            &src,
                            stride as u32,
                            &UnsafeSlice::new(&mut got),
                            stride as u32,
                            width as u32,
                            radius,
                            start as u32,
                            end as u32,
                        );
                        assert_eq!(got, want, "rows {start}..{end}, {what}");
                    }
                    // columns: all of them, and some in the middle
                    let row = width * CN;
                    for (start, end) in [(0, row), (row / 3, row - row / 4)] {
                        let (mut want, mut got) = (src.clone(), src.clone());
                        box_blur_vertical_pass_impl::<T, f64, f64>(
                            &src,
                            stride as u32,
                            &UnsafeSlice::new(&mut want),
                            stride as u32,
                            width as u32,
                            height as u32,
                            radius,
                            start as u32,
                            end as u32,
                        );
                        box_vertical_float::<T, S>(
                            &src,
                            stride as u32,
                            &UnsafeSlice::new(&mut got),
                            stride as u32,
                            width as u32,
                            height as u32,
                            radius,
                            start as u32,
                            end as u32,
                        );
                        assert_eq!(got, want, "columns {start}..{end}, {what}");
                    }
                    // a row of a ring
                    if height >= 2 {
                        let rows = [&src[..row], &src[stride..stride + row]];
                        let sums: Vec<f64> = noise(row, 9)
                            .into_iter()
                            .map(|v| wide(v) as f64 * 3.)
                            .collect();
                        let (mut want_sums, mut got_sums) = (sums.clone(), sums);
                        let (mut want, mut got) = (src[..row].to_vec(), src[..row].to_vec());
                        ring_vertical_row_summ::<T, f64, f64>(
                            &rows,
                            &mut want,
                            &mut want_sums,
                            radius,
                        );
                        box_ring_row_float::<T, S>(&rows, &mut got, &mut got_sums, radius);
                        assert_eq!(got, want, "ring row, {what}");
                        assert_eq!(got_sums, want_sums, "ring sums, {what}");
                    }
                }
            }
        }
    }

    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
        all(target_arch = "x86_64", feature = "avx")
    ))]
    macro_rules! check_floats {
        ($t:ty, $simd:ty, $sample:expr) => {{
            check_float_kernels::<$t, $simd, 1, 1>($sample);
            check_float_kernels::<$t, $simd, 2, 1>($sample);
            check_float_kernels::<$t, $simd, 3, 1>($sample);
            check_float_kernels::<$t, $simd, 4, 1>($sample);
            check_float_kernels::<$t, $simd, 1, 2>($sample);
            check_float_kernels::<$t, $simd, 3, 2>($sample);
            check_float_kernels::<$t, $simd, 4, 2>($sample);
            check_float_kernels::<$t, $simd, 1, 4>($sample);
            check_float_kernels::<$t, $simd, 4, 4>($sample);
        }};
    }

    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    #[test]
    fn neon_float_passes_are_the_scalar_ones() {
        check_floats!(f32, crate::neon::Neon, wide);
        #[cfg(feature = "nightly_f16")]
        check_floats!(f16, crate::neon::Neon, |v| wide(v) as f16);
    }

    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    #[test]
    fn sse_float_passes_are_the_scalar_ones() {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            check_floats!(f32, crate::sse::Sse41, wide);
            #[cfg(feature = "nightly_f16")]
            if std::arch::is_x86_feature_detected!("f16c") {
                check_floats!(f16, crate::sse::Sse41F16c, |v| wide(v) as f16);
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    #[test]
    fn avx_float_passes_are_the_scalar_ones() {
        if std::arch::is_x86_feature_detected!("avx2") {
            check_floats!(f32, crate::avx::Avx2, wide);
        }
    }
}
