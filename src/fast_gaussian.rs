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

#[cfg(feature = "nightly_f16")]
use core::f16;

use crate::channels_configuration::FastBlurChannels;
use crate::edge_mode::clamp_edge;
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
    all(target_arch = "x86_64", feature = "avx")
))]
use crate::fast_gaussian_rows::{FG_NARROW_RADIUS, FgFloat, FgInt, FgU8Narrow};
use crate::fast_gaussian_rows::{FgScalar, fg_vertical_rows};
#[cfg(all(target_arch = "aarch64", feature = "neon", feature = "nightly_f16"))]
use crate::neon::fg_horizontal_pass_neon_f16;
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
use crate::neon::{fg_horizontal_pass_neon_f32, fg_horizontal_pass_neon_u8};
use crate::primitives::PrimitiveCast;
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
use crate::reciprocal::SHORT_UNSHIFTED;
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
    all(target_arch = "x86_64", feature = "avx")
))]
use crate::reciprocal::{FULL, SHORT, SumDivider};
use crate::reciprocal::{Reciprocal, U16_SIGNED_RADIUS, WideReciprocal};
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
    all(target_arch = "x86_64", feature = "avx")
))]
use crate::row_simd::OverSquare;
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    feature = "sse",
    feature = "nightly_f16"
))]
use crate::sse::fg_horizontal_pass_sse_f16;
#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
use crate::sse::{fg_horizontal_pass_sse_f32, fg_horizontal_pass_sse_u8};
use crate::threading_policy::ThreadingPolicy;
use crate::to_storage::ToStorage;
use crate::unsafe_slice::UnsafeSlice;
use crate::util::{ScratchBuffer, fast_gaussian_ring};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::wasm32::{fg_horizontal_pass_wasm_u8, fg_vertical_pass_wasm_u8};
use crate::{AnisotropicRadius, BlurError, BlurImageMut, EdgeMode, EdgeMode2D};

// Only the scalar floating-point paths switch to f64 at this radius.
const SCALAR_F64_CUTOFF: u32 = 180;

/// The channels of one pixel as running values: a pass keeps one ring of
/// these, and so reads and writes a pixel of it at once.
#[derive(Clone, Copy)]
pub(crate) struct Pixel<J, const CN: usize>([J; CN]);

impl<J: Copy + Default, const CN: usize> Default for Pixel<J, CN> {
    fn default() -> Self {
        Pixel([J::default(); CN])
    }
}

impl<J: 'static + Copy, const CN: usize> Pixel<J, CN> {
    #[inline(always)]
    pub(crate) fn splat(value: J) -> Self {
        Pixel([value; CN])
    }

    /// The pixel at `at`.
    ///
    /// # Safety
    /// `at` is valid for reading `CN` samples.
    #[inline(always)]
    pub(crate) unsafe fn read<T: PrimitiveCast<J>>(at: *const T) -> Self {
        // read as one pixel, not as `CN` samples
        let pixel = unsafe { at.cast::<[T; CN]>().read() };
        Pixel(pixel.map(|sample| sample.cast_()))
    }

    /// Every channel times `factor`.
    #[inline(always)]
    pub(crate) fn scaled(self, factor: J) -> Self
    where
        J: std::ops::Mul<Output = J>,
    {
        Pixel(self.0.map(|channel| factor * channel))
    }
}

impl<J: Copy, const CN: usize> Pixel<J, CN> {
    /// Writes the channels, each made a sample by `finish`, as the pixel at
    /// `at`.
    ///
    /// # Safety
    /// `at` is valid for writing `CN` samples.
    #[inline(always)]
    pub(crate) unsafe fn finish<T, F: FgFinish<T, J>>(self, at: *mut T, finish: F) {
        for (c, &sum) in self.0.iter().enumerate() {
            unsafe { at.add(c).write(finish.apply(sum)) }
        }
    }
}

impl<J: Copy + std::ops::Add<Output = J>, const CN: usize> std::ops::Add for Pixel<J, CN> {
    type Output = Self;

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Pixel(std::array::from_fn(|c| self.0[c] + other.0[c]))
    }
}

impl<J: Copy + std::ops::Sub<Output = J>, const CN: usize> std::ops::Sub for Pixel<J, CN> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Pixel(std::array::from_fn(|c| self.0[c] - other.0[c]))
    }
}

macro_rules! impl_generic_call {
    ($store_type:ty, $channels_type:expr, $edge_mode:expr,
        $bytes:expr, $stride:expr, $width:expr, $height:expr,
        $radius:expr, $threading_policy:expr) => {
        let _dispatch = match $channels_type {
            FastBlurChannels::Plane => fast_gaussian_impl::<$store_type, 1>,
            FastBlurChannels::Channels3 => fast_gaussian_impl::<$store_type, 3>,
            FastBlurChannels::Channels4 => fast_gaussian_impl::<$store_type, 4>,
        };
        _dispatch(
            $bytes,
            $stride,
            $width,
            $height,
            $radius,
            $threading_policy,
            $edge_mode,
        );
    };
}

macro_rules! impl_margin_call {
    ($store_type:ty, $channels_type:expr, $edge_mode:expr,
        $bytes:expr, $stride:expr, $width:expr, $height:expr,
        $radius:expr, $threading_policy:expr) => {
        impl_generic_call!(
            $store_type,
            $channels_type,
            $edge_mode,
            $bytes,
            $stride,
            $width,
            $height,
            $radius,
            $threading_policy
        );
    };
}

/// How a window's sum `J` becomes a sample `T`, the window's weights adding
/// up to `weights`: `radius²` here, `radius³` in the fast gaussian next.
///
/// A float sum is multiplied by one over that. An integer sum starts from
/// half of it, see [InitialValue], and is divided exactly with the fraction
/// dropped: one rounding to the nearest, a half going up.
pub(crate) trait FgFinish<T, J>: Copy {
    /// Whether the sums start from half of `weights`.
    const ROUNDS: bool;
    fn over(weights: u64) -> Self;
    fn apply(self, sum: J) -> T;
}

macro_rules! float_fg_finish {
    ($float:ty) => {
        impl<T, J> FgFinish<T, J> for $float
        where
            T: 'static + Copy,
            J: 'static + Copy + PrimitiveCast<$float>,
            $float: ToStorage<T>,
        {
            const ROUNDS: bool = false;

            #[inline(always)]
            fn over(weights: u64) -> $float {
                (1f64 / weights as f64) as $float
            }

            #[inline(always)]
            fn apply(self, sum: J) -> T {
                let sum: $float = sum.cast_();
                (sum * self).to_()
            }
        }
    };
}

float_fg_finish!(f32);
float_fg_finish!(f64);

macro_rules! integer_fg_finish {
    ($sample:ty, $sum:ty, $scale:ty, $div:ty) => {
        impl FgFinish<$sample, $sum> for $scale {
            const ROUNDS: bool = true;

            /// For weights that add up to 2 at least.
            #[inline(always)]
            fn over(weights: u64) -> $scale {
                <$scale>::new(weights as $div)
            }

            #[inline(always)]
            fn apply(self, sum: $sum) -> $sample {
                self.divide(sum) as $sample
            }
        }
    };
}

integer_fg_finish!(u8, i32, Reciprocal, u32);
integer_fg_finish!(u16, i32, Reciprocal, u32);
integer_fg_finish!(u8, i64, WideReciprocal, u64);
integer_fg_finish!(u16, i64, WideReciprocal, u64);

pub(crate) trait InitialValue {
    fn get_initial(radius: usize) -> i64;
}

impl InitialValue for f32 {
    fn get_initial(_: usize) -> i64 {
        0i64
    }
}

#[cfg(feature = "nightly_f16")]
impl InitialValue for f16 {
    fn get_initial(_: usize) -> i64 {
        0i64
    }
}

impl InitialValue for f64 {
    fn get_initial(_: usize) -> i64 {
        0i64
    }
}

impl InitialValue for u8 {
    fn get_initial(radius: usize) -> i64 {
        ((radius * radius) >> 1) as i64
    }
}

impl InitialValue for u16 {
    fn get_initial(radius: usize) -> i64 {
        ((radius * radius) >> 1) as i64
    }
}

/// # Params
/// `T` - type of buffer
/// `J` - accumulator type
/// `M` - multiplication type, when weight will be applied this type will be used also
fn fg_horizontal_pass<T, J, M, const CN: usize>(
    bytes: &UnsafeSlice<T>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) where
    T: PrimitiveCast<J> + InitialValue,
    J: 'static
        + Copy
        + Default
        + std::ops::Mul<Output = J>
        + std::ops::Sub<Output = J>
        + std::ops::Add<Output = J>,
    M: FgFinish<T, J>,
    i32: PrimitiveCast<J>,
    i64: PrimitiveCast<J>,
{
    // Every pixel of a row waits for the one before it, so one row cannot go
    // faster than its additions follow each other; two rows side by side can.
    let end = height.min(end);
    let paired = start + end.saturating_sub(start) / 2 * 2;
    let rows = fg_horizontal_rows::<T, J, M, CN, 2>;
    rows(bytes, stride, width, radius, start, paired, edge_mode);
    let rows = fg_horizontal_rows::<T, J, M, CN, 1>;
    rows(bytes, stride, width, radius, paired, end, edge_mode);
}

/// Rows `from..to`, `ROWS` of them at a time, each with a ring and running
/// values of its own; `to - from` is a multiple of `ROWS`.
#[inline(always)]
fn fg_horizontal_rows<T, J, M, const CN: usize, const ROWS: usize>(
    bytes: &UnsafeSlice<T>,
    stride: u32,
    width: u32,
    radius: u32,
    from: u32,
    to: u32,
    edge_mode: EdgeMode,
) where
    T: PrimitiveCast<J> + InitialValue,
    J: 'static
        + Copy
        + Default
        + std::ops::Mul<Output = J>
        + std::ops::Sub<Output = J>
        + std::ops::Add<Output = J>,
    M: FgFinish<T, J>,
    i32: PrimitiveCast<J>,
    i64: PrimitiveCast<J>,
{
    if from >= to {
        return;
    }
    let (ring, mask) = fast_gaussian_ring(radius, 2);
    let mut buffers: [ScratchBuffer<Pixel<J, CN>, 1024>; ROWS] =
        std::array::from_fn(|_| ScratchBuffer::new(ring));
    let rings = buffers.each_mut().map(|buffer| buffer.as_mut_slice());
    let radius_64 = radius as i64;
    let width_wide = width as i64;
    let finish = M::over(radius as u64 * radius as u64);
    let initial: J = T::get_initial(radius as usize).cast_();
    let twos: J = 2i32.cast_();
    let mut y = from as usize;
    while y + ROWS <= to as usize {
        let mut difs = [Pixel::<J, CN>::splat(0i32.cast_()); ROWS];
        let mut sums = [Pixel::<J, CN>::splat(initial); ROWS];
        let rows: [*mut T; ROWS] =
            std::array::from_fn(|k| bytes.get_ptr((y + k) * stride as usize));

        for x in -2 * radius_64..width_wide {
            if x >= 0 {
                let leaving = ((x - radius_64) & mask) as usize;
                let center = (x & mask) as usize;
                for k in 0..ROWS {
                    unsafe {
                        sums[k].finish(rows[k].add(x as usize * CN), finish);
                        let (leaving, center) = (
                            *rings[k].get_unchecked(leaving),
                            *rings[k].get_unchecked(center),
                        );
                        difs[k] = difs[k] + (leaving - center.scaled(twos));
                    }
                }
            } else if x + radius_64 >= 0 {
                let center = (x & mask) as usize;
                for k in 0..ROWS {
                    let center = unsafe { *rings[k].get_unchecked(center) };
                    difs[k] = difs[k] - center.scaled(twos);
                }
            }

            // by the edge rule, as the row is when the pixel is taken in: at
            // its end that may be a pixel this pass has already written
            let next = clamp_edge!(edge_mode, x + radius_64, 0, width_wide) * CN;
            let entering = ((x + radius_64) & mask) as usize;
            for k in 0..ROWS {
                unsafe {
                    let pixel = Pixel::read(rows[k].add(next).cast_const());
                    difs[k] = difs[k] + pixel;
                    sums[k] = sums[k] + difs[k];
                    *rings[k].get_unchecked_mut(entering) = pixel;
                }
            }
        }
        y += ROWS;
    }
}

/// The pass of an integer sample at radius 1: the window is the sample alone,
/// which comes back as it was.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fg_keep<T>(
    _: &UnsafeSlice<T>,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: EdgeMode,
) {
}

type HorizontalKernel<T> = fn(&UnsafeSlice<T>, u32, u32, u32, u32, u32, u32, EdgeMode);

/// A horizontal kernel and how it handles reads past the right edge.
/// Kernels that preserve their own input can process all rows in one call.
pub(crate) struct HorizontalPass<T> {
    pub(crate) kernel: HorizontalKernel<T>,
    repair: bool,
}

impl<T: Copy + Default> HorizontalPass<T> {
    pub(crate) fn direct(kernel: HorizontalKernel<T>) -> Self {
        Self {
            kernel,
            repair: false,
        }
    }

    pub(crate) fn repair_tail(kernel: HorizontalKernel<T>) -> Self {
        Self {
            kernel,
            repair: true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run<const CN: usize>(
        &self,
        reach: Reach,
        bytes: &UnsafeSlice<T>,
        stride: u32,
        width: u32,
        height: u32,
        radius: u32,
        start: u32,
        end: u32,
        edge_mode: EdgeMode,
    ) {
        if self.repair && reads_far_side(edge_mode) {
            fg_horizontal_far_side::<T, CN>(
                self.kernel,
                reach,
                bytes,
                stride,
                width,
                height,
                radius,
                start,
                end,
                edge_mode,
            );
        } else {
            (self.kernel)(bytes, stride, width, height, radius, start, end, edge_mode);
        }
    }
}

trait FastGaussianDispatchProvider<T> {
    /// The vertical pass for a radius. `far_side` is set for an edge rule
    /// that reads rows from the far side of the image, which only the
    /// passes of `fast_gaussian_rows` keep as they were.
    fn get_vertical<const CN: usize>(
        radius: u32,
        far_side: bool,
    ) -> fn(
        bytes: &UnsafeSlice<T>,
        stride: u32,
        width: u32,
        height: u32,
        radius: u32,
        start: u32,
        end: u32,
        EdgeMode,
    );
    fn get_horizontal<const CN: usize>(radius: u32) -> HorizontalPass<T>;
}

// The AVX2 horizontal kernels pack two four-lane pixels into each vector.
// With one channel per pixel, SSE4.1 avoids packing and extracting mostly
// unused lanes. The vertical pass can still use every AVX2 lane.
#[cfg(all(target_arch = "x86_64", feature = "avx"))]
fn use_avx_horizontal<const CN: usize>() -> bool {
    (CN != 1 || !cfg!(feature = "sse")) && std::arch::is_x86_feature_detected!("avx2")
}

impl FastGaussianDispatchProvider<u16> for u16 {
    fn get_vertical<const CN: usize>(
        radius: u32,
        _far_side: bool,
    ) -> fn(&UnsafeSlice<u16>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        if radius == 1 {
            return fg_keep::<u16>;
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::neon::Neon;
            use crate::reciprocal::UNSIGNED;
            if radius > U16_SIGNED_RADIUS {
                fg_vertical_rows::<u16, FgInt<u16, Neon, OverSquare<65535, UNSIGNED>>, CN>
            } else if SumDivider::for_window(radius * radius, 65535).has_high {
                fg_vertical_rows::<u16, FgInt<u16, Neon, OverSquare<65535, SHORT>>, CN>
            } else {
                fg_vertical_rows::<u16, FgInt<u16, Neon, OverSquare<65535, FULL>>, CN>
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");
            if has_avx {
                use crate::avx::Avx2;
                return fg_vertical_rows::<u16, FgInt<u16, Avx2, OverSquare<65535, FULL>>, CN>;
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
            if is_sse_available {
                use crate::sse::Sse41;
                return fg_vertical_rows::<u16, FgInt<u16, Sse41, OverSquare<65535, FULL>>, CN>;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        if radius <= U16_SIGNED_RADIUS {
            fg_vertical_rows::<u16, FgScalar<u16, i32, Reciprocal>, CN>
        } else {
            fg_vertical_rows::<u16, FgScalar<u16, i64, WideReciprocal>, CN>
        }
    }

    fn get_horizontal<const CN: usize>(radius: u32) -> HorizontalPass<u16> {
        if radius == 1 {
            return HorizontalPass::direct(fg_keep::<u16>);
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::neon::fg_horizontal_pass_neon_u16;
            HorizontalPass::repair_tail(fg_horizontal_pass_neon_u16::<CN>)
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if use_avx_horizontal::<CN>() {
                use crate::avx::fg_horizontal_pass_avx_u16;
                return HorizontalPass::repair_tail(fg_horizontal_pass_avx_u16::<CN>);
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
            if is_sse_available {
                use crate::sse::fg_horizontal_pass_sse_u16;
                return HorizontalPass::repair_tail(fg_horizontal_pass_sse_u16::<CN>);
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        HorizontalPass::repair_tail(if radius <= U16_SIGNED_RADIUS {
            fg_horizontal_pass::<u16, i32, Reciprocal, CN>
        } else {
            fg_horizontal_pass::<u16, i64, WideReciprocal, CN>
        })
    }
}

// The largest biased sum is 255 * 319² + floor(319² / 2) = 25,999,935.
// Both accumulators fit i32, and 2 * 319 samples fit the 1024-slot rings.
impl FastGaussianDispatchProvider<u8> for u8 {
    fn get_vertical<const CN: usize>(
        radius: u32,
        _far_side: bool,
    ) -> fn(&UnsafeSlice<u8>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        if radius == 1 {
            return fg_keep::<u8>;
        }
        let mut _dispatcher_vertical: fn(&UnsafeSlice<u8>, u32, u32, u32, u32, u32, u32, EdgeMode) =
            fg_vertical_rows::<u8, FgScalar<u8, i32, Reciprocal>, CN>;
        #[cfg(all(target_arch = "aarch64", feature = "sve"))]
        {
            if !_far_side && std::arch::is_aarch64_feature_detected!("sve2") {
                use crate::sve::fg_vertical_pass_neon_u8_sve;
                return fg_vertical_pass_neon_u8_sve::<CN>;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::neon::Neon;
            // bytes always have the short multiply, the small radii
            // without its shift
            let unshifted = SumDivider::for_window(radius * radius, 255).high_shift == 0;
            _dispatcher_vertical = if radius > FG_NARROW_RADIUS {
                fg_vertical_rows::<u8, FgInt<u8, Neon, OverSquare<255, SHORT>>, CN>
            } else if unshifted {
                fg_vertical_rows::<u8, FgU8Narrow<Neon, OverSquare<255, SHORT_UNSHIFTED>>, CN>
            } else {
                fg_vertical_rows::<u8, FgU8Narrow<Neon, OverSquare<255, SHORT>>, CN>
            };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if !_far_side {
                _dispatcher_vertical = fg_vertical_pass_wasm_u8::<CN>;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");
            if has_avx {
                use crate::avx::Avx2;
                // the float multiply while it is exact, which covers the
                // narrow kernel's radii
                let float = SumDivider::for_window(radius * radius, 255).has_float;
                return if radius <= FG_NARROW_RADIUS && float {
                    fg_vertical_rows::<u8, FgU8Narrow<Avx2, OverSquare<255, SHORT>>, CN>
                } else if float {
                    fg_vertical_rows::<u8, FgInt<u8, Avx2, OverSquare<255, SHORT>>, CN>
                } else {
                    fg_vertical_rows::<u8, FgInt<u8, Avx2, OverSquare<255, FULL>>, CN>
                };
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
            if is_sse_available {
                use crate::sse::Sse41;
                // the float multiply while it is exact, which covers the
                // narrow kernel's radii
                let float = SumDivider::for_window(radius * radius, 255).has_float;
                _dispatcher_vertical = if radius <= FG_NARROW_RADIUS && float {
                    fg_vertical_rows::<u8, FgU8Narrow<Sse41, OverSquare<255, SHORT>>, CN>
                } else if float {
                    fg_vertical_rows::<u8, FgInt<u8, Sse41, OverSquare<255, SHORT>>, CN>
                } else {
                    fg_vertical_rows::<u8, FgInt<u8, Sse41, OverSquare<255, FULL>>, CN>
                };
            }
        }
        _dispatcher_vertical
    }

    fn get_horizontal<const CN: usize>(radius: u32) -> HorizontalPass<u8> {
        if radius == 1 {
            return HorizontalPass::direct(fg_keep::<u8>);
        }
        let mut _dispatcher_horizontal =
            HorizontalPass::repair_tail(fg_horizontal_pass::<u8, i32, Reciprocal, CN>);
        #[cfg(all(target_arch = "aarch64", feature = "sve"))]
        {
            if std::arch::is_aarch64_feature_detected!("sve2") {
                use crate::sve::fg_horizontal_pass_neon_u8_sve;
                return HorizontalPass::repair_tail(fg_horizontal_pass_neon_u8_sve::<CN>);
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            _dispatcher_horizontal = HorizontalPass::direct(fg_horizontal_pass_neon_u8::<CN>);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            _dispatcher_horizontal = HorizontalPass::repair_tail(fg_horizontal_pass_wasm_u8::<CN>);
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if use_avx_horizontal::<CN>() {
                use crate::avx::fg_horizontal_pass_sse_u8;
                return HorizontalPass::direct(fg_horizontal_pass_sse_u8::<CN>);
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
            if is_sse_available {
                _dispatcher_horizontal = HorizontalPass::direct(fg_horizontal_pass_sse_u8::<CN>);
            }
        }
        _dispatcher_horizontal
    }
}

impl FastGaussianDispatchProvider<f32> for f32 {
    fn get_vertical<const CN: usize>(
        radius: u32,
        _far_side: bool,
    ) -> fn(&UnsafeSlice<f32>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        let mut _dispatcher_vertical: fn(
            &UnsafeSlice<f32>,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            EdgeMode,
        ) = if SCALAR_F64_CUTOFF > radius {
            fg_vertical_rows::<f32, FgScalar<f32, f32, f32>, CN>
        } else {
            fg_vertical_rows::<f32, FgScalar<f32, f64, f64>, CN>
        };
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");
            if has_avx {
                use crate::avx::{Avx2, Avx2Fma};
                return if std::arch::is_x86_feature_detected!("fma") {
                    fg_vertical_rows::<f32, FgFloat<f32, Avx2Fma, true>, CN>
                } else {
                    fg_vertical_rows::<f32, FgFloat<f32, Avx2, false>, CN>
                };
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
            if is_sse_available {
                use crate::sse::{Sse41, Sse41Fma};
                _dispatcher_vertical = if std::arch::is_x86_feature_detected!("fma") {
                    fg_vertical_rows::<f32, FgFloat<f32, Sse41Fma, true>, CN>
                } else {
                    fg_vertical_rows::<f32, FgFloat<f32, Sse41, false>, CN>
                };
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::neon::Neon;
            _dispatcher_vertical = fg_vertical_rows::<f32, FgFloat<f32, Neon, true>, CN>;
        }
        _dispatcher_vertical
    }

    fn get_horizontal<const CN: usize>(radius: u32) -> HorizontalPass<f32> {
        let mut _dispatcher_horizontal: HorizontalKernel<f32> = if SCALAR_F64_CUTOFF > radius {
            fg_horizontal_pass::<f32, f32, f32, CN>
        } else {
            fg_horizontal_pass::<f32, f64, f64, CN>
        };
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");
            if has_avx {
                use crate::avx::fg_horizontal_pass_avx_f32;
                return HorizontalPass::repair_tail(fg_horizontal_pass_avx_f32::<CN>);
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
            if is_sse_available {
                _dispatcher_horizontal = fg_horizontal_pass_sse_f32::<CN>;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            _dispatcher_horizontal = fg_horizontal_pass_neon_f32::<CN>;
        }
        HorizontalPass::repair_tail(_dispatcher_horizontal)
    }
}

#[cfg(feature = "nightly_f16")]
impl FastGaussianDispatchProvider<f16> for f16 {
    fn get_vertical<const CN: usize>(
        radius: u32,
        _far_side: bool,
    ) -> fn(&UnsafeSlice<f16>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        let mut _dispatcher_vertical: fn(
            &UnsafeSlice<f16>,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            EdgeMode,
        ) = if SCALAR_F64_CUTOFF > radius {
            fg_vertical_rows::<f16, FgScalar<f16, f32, f32>, CN>
        } else {
            fg_vertical_rows::<f16, FgScalar<f16, f64, f64>, CN>
        };
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::neon::Neon;
            _dispatcher_vertical = fg_vertical_rows::<f16, FgFloat<f16, Neon, false>, CN>;
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                use crate::sse::Sse41F16c;
                _dispatcher_vertical = fg_vertical_rows::<f16, FgFloat<f16, Sse41F16c, false>, CN>;
            }
        }
        _dispatcher_vertical
    }

    fn get_horizontal<const CN: usize>(radius: u32) -> HorizontalPass<f16> {
        let mut _dispatcher_horizontal: HorizontalKernel<f16> = if SCALAR_F64_CUTOFF > radius {
            fg_horizontal_pass::<f16, f32, f32, CN>
        } else {
            fg_horizontal_pass::<f16, f64, f64, CN>
        };
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            _dispatcher_horizontal = fg_horizontal_pass_neon_f16::<CN>;
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                _dispatcher_horizontal = fg_horizontal_pass_sse_f16::<CN>;
            }
        }
        HorizontalPass::repair_tail(_dispatcher_horizontal)
    }
}

/// Whether an edge rule takes what lies past an edge from the far side of the
/// image or from further in, and not from the edge itself.
///
/// A pass works in place and takes in the sample `radius` ahead of the one it
/// writes. Past the end of a line the clamping rule makes that the last
/// sample, which is written last. The other rules make it a sample the pass
/// has already written, and it must be read as it was.
pub(crate) fn reads_far_side(edge_mode: EdgeMode) -> bool {
    !matches!(edge_mode, EdgeMode::Clamp | EdgeMode::Constant)
}

/// Rows that the horizontal passes for the far side rules take at a time:
/// whole groups of the 4, 5 or 6 rows that the kernels blur together.
const FAR_SIDE_ROWS: usize = 60;

/// Bytes of padded rows that [fg_horizontal_padded] may hold.
const PADDED_ROWS_BUDGET: usize = 1 << 23;

/// How far the windows of a horizontal pass go, in pixels.
#[derive(Clone, Copy)]
pub(crate) struct Reach {
    /// What a window takes in past the end of a row, at most, and before its
    /// start. No more than this many pixels at the end of a row have a
    /// window that goes past it.
    pub(crate) past: usize,
    /// The pixels at the end of a row that hold those and all that their
    /// windows take in before them.
    pub(crate) inside: usize,
}

impl Reach {
    /// Of the fast gaussian: a window is the `radius - 1` pixels on each side.
    fn of_fast_gaussian(radius: u32) -> Reach {
        Reach {
            past: radius as usize,
            inside: 2 * radius as usize,
        }
    }
}

/// The horizontal pass `pass` over rows `start..end` for an edge rule that
/// [reads the far side](reads_far_side).
///
/// A pass in place is right for every pixel but the last `reach.past` of a
/// row, at most: only those have a window that reaches past the end, where
/// the rule leads to what the pass has written. So the end of each row is
/// kept before the pass, `reach.inside` pixels and the `reach.past` that the
/// rule puts after them; those are blurred apart with the clamping rule,
/// whose reach stays off the pixels taken from them, and the last
/// `reach.past` pixels of the row are taken from there. On integers that is
/// the kernel exactly. On floats the end of a row is summed afresh, without
/// what the running sums of the row have gathered.
///
/// A row shorter than `reach.inside` is blurred on a padded copy of all of it.
#[allow(clippy::too_many_arguments)]
fn fg_horizontal_far_side<T: Copy + Default, const CN: usize>(
    pass: HorizontalKernel<T>,
    reach: Reach,
    bytes: &UnsafeSlice<T>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    let (w, Reach { past, inside }) = (width as usize, reach);
    let end = end.min(height);
    if w == 0 || start >= end {
        return;
    }
    if w < inside {
        return fg_horizontal_padded::<T, CN>(
            pass, past, bytes, stride, width, height, radius, start, end, edge_mode,
        );
    }
    let row_len = (inside + past) * CN;
    let rows = FAR_SIDE_ROWS.min((end - start) as usize);
    // the pixel that each one after the end of a row stands for
    let sources: Vec<usize> = (width as i64..(width as usize + past) as i64)
        .map(|x| clamp_edge!(edge_mode, x, 0i64, width as i64) * CN)
        .collect();
    let mut ends = vec![T::default(); rows * row_len];
    let (mut y, end) = (start as usize, end as usize);
    while y < end {
        let n = rows.min(end - y);
        for (k, kept) in ends.chunks_exact_mut(row_len).take(n).enumerate() {
            // SAFETY: a row of the image, and rows `start..end` are this
            // call's alone.
            let row = unsafe {
                std::slice::from_raw_parts(
                    bytes.get_ptr((y + k) * stride as usize).cast_const(),
                    w * CN,
                )
            };
            let (within, after) = kept.split_at_mut(inside * CN);
            within.copy_from_slice(&row[(w - inside) * CN..]);
            for (pixel, &source) in after.as_chunks_mut::<CN>().0.iter_mut().zip(&sources) {
                pixel.copy_from_slice(&row[source..source + CN]);
            }
        }
        pass(
            bytes,
            stride,
            width,
            height,
            radius,
            y as u32,
            (y + n) as u32,
            edge_mode,
        );
        pass(
            &UnsafeSlice::new(&mut ends[..n * row_len]),
            row_len as u32,
            (inside + past) as u32,
            n as u32,
            radius,
            0,
            n as u32,
            EdgeMode::Clamp,
        );
        for (k, kept) in ends.chunks_exact(row_len).take(n).enumerate() {
            // SAFETY: the last `past` pixels of a row that is this call's
            // alone, and nothing else reads them meanwhile.
            let last = unsafe {
                std::slice::from_raw_parts_mut(
                    bytes.get_ptr((y + k) * stride as usize + (w - past) * CN),
                    past * CN,
                )
            };
            last.copy_from_slice(&kept[(inside - past) * CN..inside * CN]);
        }
        y += n;
    }
}

/// The horizontal pass `pass` over rows `start..end` for an edge rule that
/// [reads the far side](reads_far_side), for rows too short for
/// [fg_horizontal_far_side].
///
/// Rows are copied out a few at a time, with `pad` pixels on each side
/// that the rule gives, blurred there with the clamping rule, whose reach
/// stays inside the padding, and the middle is copied back. The window of
/// every pixel then holds what the rule says, as it was before the pass.
#[allow(clippy::too_many_arguments)]
fn fg_horizontal_padded<T: Copy + Default, const CN: usize>(
    pass: HorizontalKernel<T>,
    pad: usize,
    bytes: &UnsafeSlice<T>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    let w = width as usize;
    let end = end.min(height);
    if w == 0 || start >= end {
        return;
    }
    let padded = w + 2 * pad;
    let Ok(row_len) = u32::try_from(padded as u64 * CN as u64) else {
        // a row that no pass can address: as the pass has it
        return pass(bytes, stride, width, height, radius, start, end, edge_mode);
    };
    let row_len = row_len as usize;
    let rows = (PADDED_ROWS_BUDGET / (row_len * size_of::<T>()))
        .clamp(1, FAR_SIDE_ROWS)
        .min((end - start) as usize);
    // the pixel that each one of the padding stands for, left side then right
    let (near, far) = (-(pad as i64)..0, width as i64..width as i64 + pad as i64);
    let sources: Vec<usize> = near
        .chain(far)
        .map(|x| clamp_edge!(edge_mode, x, 0i64, width as i64) * CN)
        .collect();
    let mut work = vec![T::default(); rows * row_len];
    let (mut y, end) = (start as usize, end as usize);
    while y < end {
        let n = rows.min(end - y);
        for (k, padded_row) in work.chunks_exact_mut(row_len).take(n).enumerate() {
            // SAFETY: a row of the image, and rows `start..end` are this
            // call's alone.
            let row = unsafe {
                std::slice::from_raw_parts(
                    bytes.get_ptr((y + k) * stride as usize).cast_const(),
                    w * CN,
                )
            };
            let (left, rest) = padded_row.split_at_mut(pad * CN);
            let (middle, right) = rest.split_at_mut(w * CN);
            middle.copy_from_slice(row);
            let (left, right) = (left.as_chunks_mut::<CN>().0, right.as_chunks_mut::<CN>().0);
            for (pixel, &source) in left.iter_mut().chain(right).zip(&sources) {
                pixel.copy_from_slice(&row[source..source + CN]);
            }
        }
        pass(
            &UnsafeSlice::new(&mut work[..n * row_len]),
            row_len as u32,
            padded as u32,
            n as u32,
            radius,
            0,
            n as u32,
            EdgeMode::Clamp,
        );
        for (k, padded_row) in work.chunks_exact(row_len).take(n).enumerate() {
            // SAFETY: as above, and nothing else reads the row meanwhile.
            let row = unsafe {
                std::slice::from_raw_parts_mut(bytes.get_ptr((y + k) * stride as usize), w * CN)
            };
            row.copy_from_slice(&padded_row[pad * CN..][..w * CN]);
        }
        y += n;
    }
}

fn fast_gaussian_impl<
    T: Default
        + Send
        + Sync
        + std::ops::AddAssign
        + std::ops::SubAssign
        + Copy
        + PrimitiveCast<i32>
        + PrimitiveCast<i64>
        + PrimitiveCast<f32>
        + PrimitiveCast<f64>
        + InitialValue
        + FastGaussianDispatchProvider<T>,
    const CN: usize,
>(
    bytes: &mut [T],
    stride: u32,
    width: u32,
    height: u32,
    radius: AnisotropicRadius,
    threading_policy: ThreadingPolicy,
    edge_modes: EdgeMode2D,
) where
    f32: PrimitiveCast<T> + ToStorage<T>,
    f64: PrimitiveCast<T> + ToStorage<T>,
{
    // A radius of one has exactly one tap. Running that recurrence in
    // floating point can introduce rounding error on an identity axis.
    if radius.x_axis == 1 && radius.y_axis == 1 {
        return;
    }
    let unsafe_image = UnsafeSlice::new(bytes);
    let thread_count = threading_policy.thread_count(width, height) as u32;
    let pool = novtb::ThreadPool::new(thread_count as usize);
    if radius.y_axis > 1 {
        let vertical = T::get_vertical::<CN>(radius.y_axis, reads_far_side(edge_modes.vertical));
        pool.parallel_for(|thread_index| {
            let segment_size = width as usize / thread_count as usize;

            let start_x = thread_index * segment_size;
            let mut end_x = (thread_index + 1) * segment_size;
            if thread_index == thread_count as usize - 1 {
                end_x = width as usize;
            }
            vertical(
                &unsafe_image,
                stride,
                width,
                height,
                radius.y_axis,
                start_x as u32,
                end_x as u32,
                edge_modes.vertical,
            );
        });
    }
    if radius.x_axis > 1 {
        let horizontal = T::get_horizontal::<CN>(radius.x_axis);
        pool.parallel_for(|thread_index| {
            let segment_size = height / thread_count;

            let start_y = thread_index as u32 * segment_size;
            let mut end_y = (thread_index as u32 + 1) * segment_size;
            if thread_index as u32 == thread_count - 1 {
                end_y = height;
            }
            horizontal.run::<CN>(
                Reach::of_fast_gaussian(radius.x_axis),
                &unsafe_image,
                stride,
                width,
                height,
                radius.x_axis,
                start_y,
                end_y,
                edge_modes.horizontal,
            );
        });
    }
}

/// Approximates a Gaussian blur in place on a `u8` image.
///
/// The vertical and horizontal passes each use a triangular kernel and round
/// to the nearest integer, with ties rounded up.
/// Each radius is clamped to 1 through 319. A radius of one leaves that axis unchanged.
///
/// After setup, the running sums take constant time per output sample.
/// [EdgeMode::Constant] uses the same edge pixels as [EdgeMode::Clamp].
///
/// # Errors
///
/// Returns a [BlurError] if the image layout is invalid.
pub fn fast_gaussian(
    image: &mut BlurImageMut<u8>,
    radius: AnisotropicRadius,
    threading_policy: ThreadingPolicy,
    edge_modes: EdgeMode2D,
) -> Result<(), BlurError> {
    image.check_layout(None)?;
    let radius = radius.clamp(1, 319);
    let stride = image.row_stride();
    let width = image.width;
    let height = image.height;
    let data = image.data.borrow_mut();
    impl_margin_call!(
        u8,
        image.channels,
        edge_modes,
        data,
        stride,
        width,
        height,
        radius,
        threading_policy
    );
    Ok(())
}

/// Approximates a Gaussian blur in place on a `u16` image.
///
/// The vertical and horizontal passes each use a triangular kernel and round
/// to the nearest integer, with ties rounded up.
/// Each radius is clamped to 1 through 255. A radius of one leaves that axis unchanged.
///
/// After setup, the running sums take constant time per output sample.
/// [EdgeMode::Constant] uses the same edge pixels as [EdgeMode::Clamp].
///
/// # Errors
///
/// Returns a [BlurError] if the image layout is invalid.
pub fn fast_gaussian_u16(
    image: &mut BlurImageMut<u16>,
    radius: AnisotropicRadius,
    threading_policy: ThreadingPolicy,
    edge_modes: EdgeMode2D,
) -> Result<(), BlurError> {
    image.check_layout(None)?;
    let stride = image.row_stride();
    let width = image.width;
    let height = image.height;
    let channels = image.channels;
    let data = image.data.borrow_mut();
    let radius = radius.clamp(1, 255);
    impl_margin_call!(
        u16,
        channels,
        edge_modes,
        data,
        stride,
        width,
        height,
        radius,
        threading_policy
    );
    Ok(())
}

/// Approximates a Gaussian blur in place on a `f32` image.
///
/// The vertical pass runs first. Each radius is clamped to 1 through 65535.
/// A radius of one skips that axis, preserving the original bits when both
/// radii are one.
///
/// After setup, the running sums take constant time per output sample.
/// [EdgeMode::Constant] uses the same edge pixels as [EdgeMode::Clamp].
///
/// # Errors
///
/// Returns a [BlurError] if the image layout is invalid.
pub fn fast_gaussian_f32(
    image: &mut BlurImageMut<f32>,
    radius: AnisotropicRadius,
    threading_policy: ThreadingPolicy,
    edge_modes: EdgeMode2D,
) -> Result<(), BlurError> {
    image.check_layout(None)?;
    let stride = image.row_stride();
    let width = image.width;
    let height = image.height;
    let channels = image.channels;
    let data = image.data.borrow_mut();
    // The ring and the rows a pass keeps grow with the radius.
    let radius = radius.clamp(1, 65535);
    impl_margin_call!(
        f32,
        channels,
        edge_modes,
        data,
        stride,
        width,
        height,
        radius,
        threading_policy
    );
    Ok(())
}

/// Approximates a Gaussian blur in place on a `f16` image.
///
/// The vertical pass runs first. Each radius is clamped to 1 through 65535.
/// A radius of one skips that axis, preserving the original bits when both
/// radii are one.
///
/// After setup, the running sums take constant time per output sample.
/// [EdgeMode::Constant] uses the same edge pixels as [EdgeMode::Clamp].
///
/// # Errors
///
/// Returns a [BlurError] if the image layout is invalid.
#[cfg(feature = "nightly_f16")]
#[cfg_attr(docsrs, doc(cfg(feature = "nightly_f16")))]
pub fn fast_gaussian_f16(
    image: &mut BlurImageMut<f16>,
    radius: AnisotropicRadius,
    threading_policy: ThreadingPolicy,
    edge_modes: EdgeMode2D,
) -> Result<(), BlurError> {
    image.check_layout(None)?;
    let stride = image.row_stride();
    let width = image.width;
    let height = image.height;
    let channels = image.channels;
    let data = image.data.borrow_mut();
    // The ring and the rows a pass keeps grow with the radius.
    let radius = radius.clamp(1, 65535);
    impl_margin_call!(
        f16,
        channels,
        edge_modes,
        data,
        stride,
        width,
        height,
        radius,
        threading_policy
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fast_gaussian_rows::testing::check_row_equals_column;

    /// The ring of a pass has to hold the last `2 * radius` samples: past
    /// radius 512 that is more than the 1024 it once always had.
    ///
    /// Only for the rules that read nothing from the far side: for the others
    /// a row is blurred on a padded copy, which sums in another order.
    #[test]
    fn row_blurs_as_column_at_any_radius() {
        let unit = |bits: u32| (bits >> 8) as f32 / (1u32 << 24) as f32;
        let radii = [1, 9, 179, 180, 512, 513, 700];
        let modes = [EdgeMode::Clamp, EdgeMode::Constant];
        check_row_equals_column!(
            f32,
            FastGaussianDispatchProvider,
            &radii,
            unit,
            modes,
            false
        );
        #[cfg(feature = "nightly_f16")]
        check_row_equals_column!(
            f16,
            FastGaussianDispatchProvider,
            &radii,
            |v| unit(v) as f16,
            modes,
            false
        );
    }

    fn lcg_rand(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    fn rand_dimension(state: &mut u64, min: usize, max: usize) -> usize {
        min + (lcg_rand(state) as usize % (max - min + 1))
    }

    #[test]
    fn test_fast_gaussian_u8_q_k5() {
        let mut rng = 0xdeadbeef_u64
            ^ std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos() as u64;

        let width = rand_dimension(&mut rng, 16, 512);
        let height = rand_dimension(&mut rng, 16, 512);

        let mut dst = vec![126; width * height * 3];
        let mut dst_image = BlurImageMut::borrow(
            &mut dst,
            width as u32,
            height as u32,
            FastBlurChannels::Channels3,
        );
        fast_gaussian(
            &mut dst_image,
            AnisotropicRadius::new(5),
            ThreadingPolicy::Single,
            EdgeMode2D::new(EdgeMode::Clamp),
        )
        .unwrap();
        for (i, &cn) in dst.iter().enumerate() {
            let diff = (cn as i32 - 126).abs();
            assert!(
                diff <= 3,
                "Diff expected to be less than 3, but it was {diff} at {i}"
            );
        }
    }

    #[test]
    fn test_fast_gaussian_u16_fp_k25() {
        let mut rng = 0xdeadbeef_u64
            ^ std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos() as u64;

        let width = rand_dimension(&mut rng, 16, 512);
        let height = rand_dimension(&mut rng, 16, 512);

        let mut dst = vec![17234u16; width * height * 3];
        let mut dst_image = BlurImageMut::borrow(
            &mut dst,
            width as u32,
            height as u32,
            FastBlurChannels::Channels3,
        );
        fast_gaussian_u16(
            &mut dst_image,
            AnisotropicRadius::new(5),
            ThreadingPolicy::Single,
            EdgeMode2D::new(EdgeMode::Clamp),
        )
        .unwrap();
        for &cn in dst.iter() {
            let diff = (cn as i32 - 17234i32).abs();
            assert!(
                diff <= 14,
                "Diff expected to be less than 14, but it was {diff}"
            );
        }
    }

    #[test]
    fn test_fast_gaussian_f32_k25() {
        let mut rng = 0xdeadbeef_u64
            ^ std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos() as u64;

        let width = rand_dimension(&mut rng, 16, 512);
        let height = rand_dimension(&mut rng, 16, 512);

        let mut dst = vec![0.432; width * height * 3];
        let mut dst_image = BlurImageMut::borrow(
            &mut dst,
            width as u32,
            height as u32,
            FastBlurChannels::Channels3,
        );
        fast_gaussian_f32(
            &mut dst_image,
            AnisotropicRadius::new(25),
            ThreadingPolicy::Single,
            EdgeMode2D::new(EdgeMode::Clamp),
        )
        .unwrap();
        for &cn in dst.iter() {
            let diff = (cn - 0.432).abs();
            assert!(
                diff <= 1e-4,
                "Diff expected to be less than 1e-4, but it was {diff}"
            );
        }
    }
}
