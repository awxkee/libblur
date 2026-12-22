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
use num_traits::Float;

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
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
    all(target_arch = "x86_64", feature = "avx")
))]
use crate::row_simd::Scaled;
#[cfg(any(
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
    all(target_arch = "x86_64", feature = "avx")
))]
use crate::row_simd::Square;
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
use crate::row_simd::SquareWide;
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

const BASE_RADIUS_I64_CUTOFF: u32 = 180;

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

    /// Writes the channels, each times `weight`, as the pixel at `at`.
    ///
    /// # Safety
    /// `at` is valid for writing `CN` samples.
    #[inline(always)]
    pub(crate) unsafe fn write<T, M>(self, at: *mut T, weight: M)
    where
        T: 'static + Copy,
        J: PrimitiveCast<M>,
        M: Copy + std::ops::Mul<Output = M> + ToStorage<T>,
    {
        for (c, &sum) in self.0.iter().enumerate() {
            let sum: M = sum.cast_();
            unsafe { at.add(c).write((sum * weight).to_()) }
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
    J: Default
        + std::ops::Mul<Output = J>
        + std::ops::Sub<Output = J>
        + std::ops::Add<Output = J>
        + PrimitiveCast<M>,
    M: Copy + std::ops::Mul<Output = M> + Float + ToStorage<T>,
    i32: PrimitiveCast<J>,
    f64: PrimitiveCast<M>,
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
    J: Default
        + std::ops::Mul<Output = J>
        + std::ops::Sub<Output = J>
        + std::ops::Add<Output = J>
        + PrimitiveCast<M>,
    M: Copy + std::ops::Mul<Output = M> + Float + ToStorage<T>,
    i32: PrimitiveCast<J>,
    f64: PrimitiveCast<M>,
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
    let weight: M = (1f64 / (radius as f64 * radius as f64)).cast_();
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
                        sums[k].write(rows[k].add(x as usize * CN), weight);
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

trait FastGaussianDispatchProvider<T> {
    fn get_vertical<const CN: usize>(
        radius: u32,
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
    fn get_horizontal<const CN: usize>(
        radius: u32,
    ) -> fn(&UnsafeSlice<T>, u32, u32, u32, u32, u32, u32, EdgeMode);
}

impl FastGaussianDispatchProvider<u16> for u16 {
    fn get_vertical<const CN: usize>(
        radius: u32,
    ) -> fn(&UnsafeSlice<u16>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::neon::Neon;
            if BASE_RADIUS_I64_CUTOFF > radius {
                return fg_vertical_rows::<u16, FgInt<u16, Neon, Scaled<SquareWide>>, CN>;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");
            if has_avx && BASE_RADIUS_I64_CUTOFF > radius {
                use crate::avx::Avx2;
                return fg_vertical_rows::<u16, FgInt<u16, Avx2, Scaled<Square>>, CN>;
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
            if is_sse_available && BASE_RADIUS_I64_CUTOFF > radius {
                use crate::sse::Sse41;
                return fg_vertical_rows::<u16, FgInt<u16, Sse41, Scaled<Square>>, CN>;
            }
        }
        if BASE_RADIUS_I64_CUTOFF > radius {
            fg_vertical_rows::<u16, FgScalar<u16, i32, f32>, CN>
        } else {
            fg_vertical_rows::<u16, FgScalar<u16, i64, f64>, CN>
        }
    }

    fn get_horizontal<const CN: usize>(
        radius: u32,
    ) -> fn(&UnsafeSlice<u16>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            if BASE_RADIUS_I64_CUTOFF > radius {
                use crate::neon::fg_horizontal_pass_neon_u16;
                return fg_horizontal_pass_neon_u16::<CN>;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");
            if has_avx && BASE_RADIUS_I64_CUTOFF > radius {
                use crate::avx::fg_horizontal_pass_avx_u16;
                return fg_horizontal_pass_avx_u16::<CN>;
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
            if is_sse_available && BASE_RADIUS_I64_CUTOFF > radius {
                use crate::sse::fg_horizontal_pass_sse_u16;
                return fg_horizontal_pass_sse_u16::<CN>;
            }
        }
        if BASE_RADIUS_I64_CUTOFF > radius {
            fg_horizontal_pass::<u16, i32, f32, CN>
        } else {
            fg_horizontal_pass::<u16, i64, f64, CN>
        }
    }
}

impl FastGaussianDispatchProvider<u8> for u8 {
    fn get_vertical<const CN: usize>(
        radius: u32,
    ) -> fn(&UnsafeSlice<u8>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        let mut _dispatcher_vertical: fn(&UnsafeSlice<u8>, u32, u32, u32, u32, u32, u32, EdgeMode) =
            if BASE_RADIUS_I64_CUTOFF > radius {
                fg_vertical_rows::<u8, FgScalar<u8, i32, f32>, CN>
            } else {
                fg_vertical_rows::<u8, FgScalar<u8, i64, f64>, CN>
            };
        #[cfg(all(target_arch = "aarch64", feature = "sve"))]
        {
            if std::arch::is_aarch64_feature_detected!("sve2") {
                use crate::sve::fg_vertical_pass_neon_u8_sve;
                return fg_vertical_pass_neon_u8_sve::<CN>;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::neon::Neon;
            if BASE_RADIUS_I64_CUTOFF > radius {
                _dispatcher_vertical = if radius <= FG_NARROW_RADIUS {
                    fg_vertical_rows::<u8, FgU8Narrow<Neon, Scaled<SquareWide>>, CN>
                } else {
                    fg_vertical_rows::<u8, FgInt<u8, Neon, Scaled<SquareWide>>, CN>
                };
                #[cfg(feature = "rdm")]
                {
                    if std::arch::is_aarch64_feature_detected!("rdm") {
                        use crate::neon::Q31;
                        _dispatcher_vertical = if radius <= FG_NARROW_RADIUS {
                            fg_vertical_rows::<u8, FgU8Narrow<Neon, Q31<2>>, CN>
                        } else {
                            fg_vertical_rows::<u8, FgInt<u8, Neon, Q31<2>>, CN>
                        };
                    }
                }
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if BASE_RADIUS_I64_CUTOFF > radius {
                _dispatcher_vertical = fg_vertical_pass_wasm_u8::<CN>;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");
            if has_avx && BASE_RADIUS_I64_CUTOFF > radius {
                use crate::avx::Avx2;
                return if radius <= FG_NARROW_RADIUS {
                    fg_vertical_rows::<u8, FgU8Narrow<Avx2, Scaled<Square>>, CN>
                } else {
                    fg_vertical_rows::<u8, FgInt<u8, Avx2, Scaled<Square>>, CN>
                };
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
            if is_sse_available && BASE_RADIUS_I64_CUTOFF > radius {
                use crate::sse::Sse41;
                _dispatcher_vertical = if radius <= FG_NARROW_RADIUS {
                    fg_vertical_rows::<u8, FgU8Narrow<Sse41, Scaled<Square>>, CN>
                } else {
                    fg_vertical_rows::<u8, FgInt<u8, Sse41, Scaled<Square>>, CN>
                };
            }
        }
        _dispatcher_vertical
    }

    fn get_horizontal<const CN: usize>(
        radius: u32,
    ) -> fn(&UnsafeSlice<u8>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        let mut _dispatcher_horizontal: fn(
            &UnsafeSlice<u8>,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            EdgeMode,
        ) = if BASE_RADIUS_I64_CUTOFF > radius {
            fg_horizontal_pass::<u8, i32, f32, CN>
        } else {
            fg_horizontal_pass::<u8, i64, f64, CN>
        };
        #[cfg(all(target_arch = "aarch64", feature = "sve"))]
        {
            if std::arch::is_aarch64_feature_detected!("sve2") {
                use crate::sve::fg_horizontal_pass_neon_u8_sve;
                return fg_horizontal_pass_neon_u8_sve::<CN>;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            if BASE_RADIUS_I64_CUTOFF > radius {
                _dispatcher_horizontal = fg_horizontal_pass_neon_u8::<CN>;
                #[cfg(feature = "rdm")]
                {
                    if std::arch::is_aarch64_feature_detected!("rdm") {
                        use crate::neon::fg_horizontal_pass_neon_u8_rdm;
                        _dispatcher_horizontal = fg_horizontal_pass_neon_u8_rdm::<CN>;
                    }
                }
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if BASE_RADIUS_I64_CUTOFF > radius {
                _dispatcher_horizontal = fg_horizontal_pass_wasm_u8::<CN>;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");
            if has_avx && BASE_RADIUS_I64_CUTOFF > radius {
                use crate::avx::fg_horizontal_pass_sse_u8;
                return fg_horizontal_pass_sse_u8::<CN>;
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
            if is_sse_available && BASE_RADIUS_I64_CUTOFF > radius {
                _dispatcher_horizontal = fg_horizontal_pass_sse_u8::<CN>;
            }
        }
        _dispatcher_horizontal
    }
}

impl FastGaussianDispatchProvider<f32> for f32 {
    fn get_vertical<const CN: usize>(
        radius: u32,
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
        ) = if BASE_RADIUS_I64_CUTOFF > radius {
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

    fn get_horizontal<const CN: usize>(
        radius: u32,
    ) -> fn(&UnsafeSlice<f32>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        let mut _dispatcher_horizontal: fn(
            &UnsafeSlice<f32>,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            EdgeMode,
        ) = if BASE_RADIUS_I64_CUTOFF > radius {
            fg_horizontal_pass::<f32, f32, f32, CN>
        } else {
            fg_horizontal_pass::<f32, f64, f64, CN>
        };
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");
            if has_avx {
                use crate::avx::fg_horizontal_pass_avx_f32;
                return fg_horizontal_pass_avx_f32::<CN>;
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
        _dispatcher_horizontal
    }
}

#[cfg(feature = "nightly_f16")]
impl FastGaussianDispatchProvider<f16> for f16 {
    fn get_vertical<const CN: usize>(
        radius: u32,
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
        ) = if BASE_RADIUS_I64_CUTOFF > radius {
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

    fn get_horizontal<const CN: usize>(
        radius: u32,
    ) -> fn(&UnsafeSlice<f16>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        let mut _dispatcher_horizontal: fn(
            &UnsafeSlice<f16>,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            EdgeMode,
        ) = if BASE_RADIUS_I64_CUTOFF > radius {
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
        _dispatcher_horizontal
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
    let unsafe_image = UnsafeSlice::new(bytes);
    let thread_count = threading_policy.thread_count(width, height) as u32;
    let mut _dispatcher_vertical: fn(
        bytes: &UnsafeSlice<T>,
        stride: u32,
        width: u32,
        height: u32,
        radius: u32,
        start: u32,
        end: u32,
        EdgeMode,
    ) = T::get_vertical::<CN>(radius.y_axis);
    let mut _dispatcher_horizontal: fn(&UnsafeSlice<T>, u32, u32, u32, u32, u32, u32, EdgeMode) =
        T::get_horizontal::<CN>(radius.x_axis);
    let pool = novtb::ThreadPool::new(thread_count as usize);
    pool.parallel_for(|thread_index| {
        let segment_size = width as usize / thread_count as usize;

        let start_x = thread_index * segment_size;
        let mut end_x = (thread_index + 1) * segment_size;
        if thread_index == thread_count as usize - 1 {
            end_x = width as usize;
        }
        _dispatcher_vertical(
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
    pool.parallel_for(|thread_index| {
        let segment_size = height / thread_count;

        let start_y = thread_index as u32 * segment_size;
        let mut end_y = (thread_index as u32 + 1) * segment_size;
        if thread_index as u32 == thread_count - 1 {
            end_y = height;
        }
        _dispatcher_horizontal(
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

/// Performs gaussian approximation on the image.
///
/// Fast gaussian approximation for u8 image, limited to 319 radius, sometimes on the very bright images may start ringing on a very large radius.
/// Approximation based on binomial filter. Algorithm is close to stack blur with better results and a little slower speed
/// Results better than in stack blur however this a little slower.
/// This is a very fast approximation using i32 accumulator size with radius less that *BASE_RADIUS_I64_CUTOFF*,
/// after it to avoid overflowing fallback to i64 accumulator will be used with some computational slowdown with factor ~2.
/// O(1) complexity.
///
/// # Arguments
///
/// * `image` - Image to work in place, see [BlurImageMut] for more info.
/// * `radius` - Radius more than 319 is not supported. To use larger radius convert image to f32 and use function for f32.
/// * `threading_policy` - Threads usage policy.
/// * `edge_mode` - Edge handling mode, *Kernel clip* is not supported!
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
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

/// Performs gaussian approximation on the image.
///
/// Fast gaussian approximation for u16 image, limited to 319 radius, sometimes on the very bright images may start ringing on a very large radius.
/// Approximation based on binomial filter. Algorithm is close to stack blur with better results and a little slower speed.
/// O(1) complexity.
///
/// # Arguments
///
/// * `image` - Image to work in place, see [BlurImageMut] for more info.
/// * `radius` - Radius more than 255 is not supported. To use larger radius convert image to f32 and use function for f32.
/// * `edge_mode` - Edge handling mode, *Kernel clip* is not supported!
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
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

/// Performs gaussian approximation on the image.
///
/// Fast gaussian approximation for f32 image. No limitations are expected.
/// Approximation based on binomial filter. Algorithm is close to stack blur with better results and a little slower speed
/// O(1) complexity.
///
/// # Arguments
///
/// * `image` - Image to work in place, see [BlurImageMut] for more info.
/// * `radius` - a radius up to 65535 is supported.
/// * `transfer_function` - Transfer function in linear colorspace.
/// * `edge_mode` - Edge handling mode, *Kernel clip* is not supported!
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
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

/// Performs gaussian approximation on the image.
///
/// Fast gaussian approximation for f32 image. No limitations are expected.
/// Approximation based on binomial filter. Algorithm is close to stack blur with better results and a little slower speed.
/// O(1) complexity.
///
/// # Arguments
///
/// * `image` - Image to work in place, see [BlurImageMut] for more info.
/// * `radius` - a radius up to 65535 is supported.
/// * `threading_policy` - Threads usage policy.
/// * `edge_mode` - Edge handling mode, *Kernel clip* is not supported!
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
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
    #[test]
    fn row_blurs_as_column_at_any_radius() {
        let unit = |bits: u32| (bits >> 8) as f32 / (1u32 << 24) as f32;
        let radii = [1, 9, 179, 180, 512, 513, 700];
        check_row_equals_column!(f32, FastGaussianDispatchProvider, &radii, unit);
        #[cfg(feature = "nightly_f16")]
        check_row_equals_column!(f16, FastGaussianDispatchProvider, &radii, |v| unit(v)
            as f16);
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
