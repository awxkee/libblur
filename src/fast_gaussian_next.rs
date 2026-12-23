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

use crate::edge_mode::clamp_edge;
use crate::fast_gaussian::{FgFinish, HorizontalPass, Pixel, Reach, fg_keep, reads_far_side};
use crate::fast_gaussian_next_rows::fgn_seed;
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
use crate::neon::fgn_horizontal_pass_neon_u8;
use crate::primitives::PrimitiveCast;
use crate::reciprocal::{Reciprocal, WideReciprocal};
#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
use crate::sse::fgn_horizontal_pass_sse_u8;
use crate::to_storage::ToStorage;
use crate::unsafe_slice::UnsafeSlice;
use crate::util::{ScratchBuffer, fast_gaussian_ring};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::wasm32::{
    fast_gaussian_next_horizontal_pass_wasm_u8, fast_gaussian_next_vertical_pass_wasm_u8,
};
use crate::{AnisotropicRadius, BlurError, EdgeMode2D};
use crate::{BlurImageMut, EdgeMode, FastBlurChannels, ThreadingPolicy};
#[cfg(feature = "nightly_f16")]
use core::f16;

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
use crate::fast_gaussian_next_rows::FgnLarge;
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
    all(target_arch = "x86_64", feature = "avx")
))]
use crate::fast_gaussian_next_rows::{FgnFloat, FgnInt, fgn_horizontal_float};
use crate::fast_gaussian_next_rows::{FgnScalar, fgn_vertical_rows};
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
use crate::neon::Neon;
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
    all(target_arch = "x86_64", feature = "avx")
))]
use crate::reciprocal::{FULL, SHORT};
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
use crate::reciprocal::{SHORT_UNSHIFTED, UNSIGNED};
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
    all(target_arch = "x86_64", feature = "avx")
))]
use crate::row_simd::{OverCube, RowSimd};

// The largest biased sum is MAX * radius³ + floor(radius³/2).
// SIMD with an unsigned multiply can use all 32 bits.
pub(crate) const U8_SIGNED_RADIUS: u32 = 203;
pub(crate) const U16_SIGNED_RADIUS: u32 = 32;
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
    all(target_arch = "x86_64", feature = "avx")
))]
pub(crate) const U8_UNSIGNED_RADIUS: u32 = 256;
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
    all(target_arch = "x86_64", feature = "avx")
))]
pub(crate) const U16_UNSIGNED_RADIUS: u32 = 40;

macro_rules! impl_generic_call {
    ($store_type:ty, $channels_type:expr, $edge_mode:expr, $bytes:expr, $stride:expr, $width:expr, $height:expr, $radius:expr, $threading_policy:expr) => {
        let _dispatcher = match $channels_type {
            FastBlurChannels::Plane => fast_gaussian_next_impl::<$store_type, 1>,
            FastBlurChannels::Channels3 => fast_gaussian_next_impl::<$store_type, 3>,
            FastBlurChannels::Channels4 => fast_gaussian_next_impl::<$store_type, 4>,
        };
        _dispatcher(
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

/// # Params
/// `T` - type of buffer
/// `J` - accumulator type
/// `M` - how a sum becomes a sample, see [FgFinish]
fn fgn_horizontal_pass<T, J, M, const CN: usize>(
    bytes: &UnsafeSlice<T>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) where
    T: PrimitiveCast<J>,
    J: 'static
        + Copy
        + Default
        + std::ops::Mul<Output = J>
        + std::ops::Sub<Output = J>
        + std::ops::Add<Output = J>,
    M: FgFinish<T, J>,
    i32: PrimitiveCast<J>,
{
    // Every pixel of a row waits for the one before it, so one row cannot go
    // faster than its additions follow each other; two rows side by side can.
    let end = height.min(end);
    let paired = start + end.saturating_sub(start) / 2 * 2;
    let rows = fgn_horizontal_rows::<T, J, M, CN, 2>;
    rows(bytes, stride, width, radius, start, paired, edge_mode);
    let rows = fgn_horizontal_rows::<T, J, M, CN, 1>;
    rows(bytes, stride, width, radius, paired, end, edge_mode);
}

/// Rows `from..to`, `ROWS` of them at a time, each with a ring and running
/// values of its own; `to - from` is a multiple of `ROWS`.
#[inline(always)]
fn fgn_horizontal_rows<T, J, M, const CN: usize, const ROWS: usize>(
    bytes: &UnsafeSlice<T>,
    stride: u32,
    width: u32,
    radius: u32,
    from: u32,
    to: u32,
    edge_mode: EdgeMode,
) where
    T: PrimitiveCast<J>,
    J: 'static
        + Copy
        + Default
        + std::ops::Mul<Output = J>
        + std::ops::Sub<Output = J>
        + std::ops::Add<Output = J>,
    M: FgFinish<T, J>,
    i32: PrimitiveCast<J>,
{
    if from >= to {
        return;
    }
    let (ring, mask) = fast_gaussian_ring(radius, 3);
    let mut buffers: [ScratchBuffer<Pixel<J, CN>, 1024>; ROWS] =
        std::array::from_fn(|_| ScratchBuffer::new(ring));
    let rings = buffers.each_mut().map(|buffer| buffer.as_mut_slice());
    let radius_64 = radius as i64;
    let width_wide = width as i64;
    let weight = M::over(radius as u64 * radius as u64 * radius as u64);
    let seed = Pixel::<J, CN>::splat(fgn_seed::<T, J, M>(radius));
    let threes: J = 3i32.cast_();
    let mut y = from as usize;
    while y + ROWS <= to as usize {
        let mut difs = [Pixel::<J, CN>::splat(0i32.cast_()); ROWS];
        let mut ders = difs;
        let mut sums = [seed; ROWS];
        let rows: [*mut T; ROWS] =
            std::array::from_fn(|k| bytes.get_ptr((y + k) * stride as usize));

        for x in -3 * radius_64..width_wide {
            let center = (x & mask) as usize;
            let ahead = ((x + radius_64) & mask) as usize;
            let behind = ((x - radius_64) & mask) as usize;
            if x >= 0 {
                for k in 0..ROWS {
                    unsafe { sums[k].finish(rows[k].add(x as usize * CN), weight) };
                }
            }
            // by the edge rule, as the row is when the pixel is taken in: at
            // its end that may be a pixel this pass has already written
            let next = clamp_edge!(edge_mode, x + 3 * radius_64 / 2, 0, width_wide) * CN;
            let entering = ((x + 2 * radius_64) & mask) as usize;
            for k in 0..ROWS {
                unsafe {
                    let pixel = Pixel::read(rows[k].add(next).cast_const());
                    // Everything a step brings, added up in the order the
                    // vector kernels have, before it joins the running
                    // difference: for floats the order is part of the result.
                    let change = if x + radius_64 >= 0 {
                        let (center, ahead) = (
                            *rings[k].get_unchecked(center),
                            *rings[k].get_unchecked(ahead),
                        );
                        let change = pixel + (center - ahead).scaled(threes);
                        if x >= 0 {
                            change - *rings[k].get_unchecked(behind)
                        } else {
                            change
                        }
                    } else if x + 2 * radius_64 >= 0 {
                        pixel - (*rings[k].get_unchecked(ahead)).scaled(threes)
                    } else {
                        pixel
                    };
                    difs[k] = difs[k] + change;
                    ders[k] = ders[k] + difs[k];
                    sums[k] = sums[k] + ders[k];
                    *rings[k].get_unchecked_mut(entering) = pixel;
                }
            }
        }
        y += ROWS;
    }
}

trait FastGaussianNextPassProvider<T> {
    fn get_horizontal<const CN: usize>(radius: u32) -> HorizontalPass<T>;

    /// The vertical pass for a radius. `far_side` is set for an edge rule
    /// that reads rows from the far side of the image, which only the
    /// passes of `fast_gaussian_next_rows` keep as they were.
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
}

/// The vertical pass over the integer samples `$t`, up to `$max`, with the
/// vectors of `$simd`, compiled for the first of the forms `$form` of the
/// division that the radius has there, or else for the full one.
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
    all(target_arch = "x86_64", feature = "avx")
))]
macro_rules! fgn_int_rows {
    ($t:ty, $simd:ty, $max:literal, $radius:expr, [$($form:ident),+]) => {{
        let by = OverCube::<$max, FULL>::divider($radius);
        $(if <$simd as RowSimd>::divides_by(&by, $form) {
            fgn_vertical_rows::<$t, FgnInt<$t, $simd, OverCube<$max, $form>>, CN>
        } else)+ {
            fgn_vertical_rows::<$t, FgnInt<$t, $simd, OverCube<$max, FULL>>, CN>
        }
    }};
}

impl FastGaussianNextPassProvider<u16> for u16 {
    fn get_horizontal<const CN: usize>(radius: u32) -> HorizontalPass<u16> {
        if radius == 1 {
            return HorizontalPass::direct(fg_keep::<u16>);
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            if radius <= 152 {
                use crate::neon::fgn_horizontal_pass_neon_u16;
                return HorizontalPass::repair_tail(fgn_horizontal_pass_neon_u16::<CN>);
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");

            if radius <= U16_UNSIGNED_RADIUS && has_avx {
                use crate::avx::fgn_horizontal_pass_avx_u16;
                return HorizontalPass::repair_tail(fgn_horizontal_pass_avx_u16::<CN>);
            } else if radius <= 152 && has_avx {
                use crate::avx::fgn_horizontal_pass_avx_u16_large;
                return HorizontalPass::repair_tail(fgn_horizontal_pass_avx_u16_large::<CN>);
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");

            if radius <= U16_UNSIGNED_RADIUS && is_sse_available {
                use crate::sse::fgn_horizontal_pass_sse_u16;
                return HorizontalPass::repair_tail(fgn_horizontal_pass_sse_u16::<CN>);
            }
        }
        HorizontalPass::repair_tail(if radius <= U16_SIGNED_RADIUS {
            fgn_horizontal_pass::<u16, i32, Reciprocal, CN>
        } else {
            fgn_horizontal_pass::<u16, i64, WideReciprocal, CN>
        })
    }

    fn get_vertical<const CN: usize>(
        radius: u32,
        _far_side: bool,
    ) -> fn(&UnsafeSlice<u16>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        if radius == 1 {
            return fg_keep::<u16>;
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            if radius <= U16_SIGNED_RADIUS {
                return fgn_int_rows!(u16, Neon, 65535, radius, [SHORT_UNSHIFTED, SHORT]);
            } else if radius <= U16_UNSIGNED_RADIUS {
                return fgn_vertical_rows::<u16, FgnInt<u16, Neon, OverCube<65535, UNSIGNED>>, CN>;
            } else if radius <= 152 {
                return fgn_vertical_rows::<u16, FgnLarge<Neon>, CN>;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");

            if radius <= U16_UNSIGNED_RADIUS && has_avx {
                use crate::avx::Avx2;
                return fgn_int_rows!(u16, Avx2, 65535, radius, [SHORT]);
            } else if radius <= 152 && has_avx {
                use crate::avx::{Avx2, Avx2Fma};
                return if std::arch::is_x86_feature_detected!("fma") {
                    fgn_vertical_rows::<u16, FgnLarge<Avx2Fma>, CN>
                } else {
                    fgn_vertical_rows::<u16, FgnLarge<Avx2>, CN>
                };
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");

            if radius <= U16_UNSIGNED_RADIUS && is_sse_available {
                use crate::sse::Sse41;
                return fgn_int_rows!(u16, Sse41, 65535, radius, [SHORT]);
            }
        }
        if radius <= U16_SIGNED_RADIUS {
            fgn_vertical_rows::<u16, FgnScalar<u16, i32, Reciprocal>, CN>
        } else {
            fgn_vertical_rows::<u16, FgnScalar<u16, i64, WideReciprocal>, CN>
        }
    }
}

impl FastGaussianNextPassProvider<u8> for u8 {
    fn get_horizontal<const CN: usize>(radius: u32) -> HorizontalPass<u8> {
        if radius == 1 {
            return HorizontalPass::direct(fg_keep::<u8>);
        }
        let mut _dispatcher_horizontal =
            HorizontalPass::repair_tail(if radius <= U8_SIGNED_RADIUS {
                fgn_horizontal_pass::<u8, i32, Reciprocal, CN>
            } else {
                fgn_horizontal_pass::<u8, i64, WideReciprocal, CN>
            });

        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let is_avx_available = std::arch::is_x86_feature_detected!("avx2");

            if radius <= U8_UNSIGNED_RADIUS && is_avx_available {
                use crate::avx::fgn_horizontal_pass_avx2_u8;
                return HorizontalPass::direct(fgn_horizontal_pass_avx2_u8::<CN>);
            }
        }

        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");

            if radius <= U8_UNSIGNED_RADIUS && is_sse_available {
                _dispatcher_horizontal = HorizontalPass::direct(fgn_horizontal_pass_sse_u8::<CN>);
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "sve"))]
        {
            if radius <= U8_SIGNED_RADIUS && std::arch::is_aarch64_feature_detected!("sve2") {
                use crate::sve::fgn_horizontal_pass_neon_u8_sve;
                return HorizontalPass::repair_tail(fgn_horizontal_pass_neon_u8_sve::<CN>);
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            _dispatcher_horizontal = if radius <= U8_UNSIGNED_RADIUS {
                HorizontalPass::direct(fgn_horizontal_pass_neon_u8::<CN>)
            } else {
                HorizontalPass::repair_tail(crate::neon::fgn_horizontal_pass_neon_u8_large_r::<CN>)
            };
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if radius <= U8_SIGNED_RADIUS {
                _dispatcher_horizontal =
                    HorizontalPass::repair_tail(fast_gaussian_next_horizontal_pass_wasm_u8::<CN>);
            }
        }

        _dispatcher_horizontal
    }

    fn get_vertical<const CN: usize>(
        radius: u32,
        _far_side: bool,
    ) -> fn(&UnsafeSlice<u8>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        if radius == 1 {
            return fg_keep::<u8>;
        }
        let mut _dispatcher_vertical: fn(
            bytes: &UnsafeSlice<u8>,
            stride: u32,
            width: u32,
            height: u32,
            radius: u32,
            start: u32,
            end: u32,
            EdgeMode,
        ) = if radius <= U8_SIGNED_RADIUS {
            fgn_vertical_rows::<u8, FgnScalar<u8, i32, Reciprocal>, CN>
        } else {
            fgn_vertical_rows::<u8, FgnScalar<u8, i64, WideReciprocal>, CN>
        };

        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let is_avx_available = std::arch::is_x86_feature_detected!("avx2");

            if radius <= U8_UNSIGNED_RADIUS && is_avx_available {
                use crate::avx::Avx2;
                return fgn_int_rows!(u8, Avx2, 255, radius, [SHORT]);
            } else if is_avx_available {
                use crate::avx::{Avx2, Avx2Fma};
                return if std::arch::is_x86_feature_detected!("fma") {
                    fgn_vertical_rows::<u8, FgnLarge<Avx2Fma, u8>, CN>
                } else {
                    fgn_vertical_rows::<u8, FgnLarge<Avx2, u8>, CN>
                };
            }
        }

        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");

            if radius <= U8_UNSIGNED_RADIUS && is_sse_available {
                use crate::sse::Sse41;
                _dispatcher_vertical = fgn_int_rows!(u8, Sse41, 255, radius, [SHORT]);
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "sve"))]
        {
            // its own loop down the columns, which reads the rows as they are
            if !_far_side
                && radius <= U8_SIGNED_RADIUS
                && std::arch::is_aarch64_feature_detected!("sve2")
            {
                use crate::sve::fgn_vertical_pass_neon_u8_sve;
                return fgn_vertical_pass_neon_u8_sve::<CN>;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            if radius <= U8_SIGNED_RADIUS {
                _dispatcher_vertical =
                    fgn_int_rows!(u8, Neon, 255, radius, [SHORT_UNSHIFTED, SHORT]);
            } else if radius <= U8_UNSIGNED_RADIUS {
                _dispatcher_vertical =
                    fgn_vertical_rows::<u8, FgnInt<u8, Neon, OverCube<255, UNSIGNED>>, CN>;
            } else {
                _dispatcher_vertical = fgn_vertical_rows::<u8, FgnLarge<Neon, u8>, CN>;
            }
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            // as the SVE pass
            if !_far_side && radius <= U8_SIGNED_RADIUS {
                _dispatcher_vertical = fast_gaussian_next_vertical_pass_wasm_u8::<CN>;
            }
        }
        _dispatcher_vertical
    }
}

impl FastGaussianNextPassProvider<f32> for f32 {
    fn get_horizontal<const CN: usize>(radius: u32) -> HorizontalPass<f32> {
        // the window is the sample alone
        if radius == 1 {
            return HorizontalPass::direct(fg_keep::<f32>);
        }
        // one or two vectors side by side, as measured fastest on each
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                use crate::avx::Avx2;
                return HorizontalPass::repair_tail(if CN == 3 {
                    fgn_horizontal_float::<f32, Avx2, CN, 2>
                } else {
                    fgn_horizontal_float::<f32, Avx2, CN, 1>
                });
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                use crate::sse::Sse41;
                return HorizontalPass::repair_tail(fgn_horizontal_float::<f32, Sse41, CN, 2>);
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            HorizontalPass::repair_tail(fgn_horizontal_float::<f32, Neon, CN, 2>)
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            HorizontalPass::repair_tail(fgn_horizontal_pass::<f32, f64, f64, CN>)
        }
    }

    fn get_vertical<const CN: usize>(
        radius: u32,
        _far_side: bool,
    ) -> fn(&UnsafeSlice<f32>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        if radius == 1 {
            return fg_keep::<f32>;
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                use crate::avx::Avx2;
                return fgn_vertical_rows::<f32, FgnFloat<f32, Avx2>, CN>;
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                use crate::sse::Sse41;
                return fgn_vertical_rows::<f32, FgnFloat<f32, Sse41>, CN>;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            fgn_vertical_rows::<f32, FgnFloat<f32, Neon>, CN>
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            fgn_vertical_rows::<f32, FgnScalar<f32, f64, f64>, CN>
        }
    }
}

#[cfg(feature = "nightly_f16")]
impl FastGaussianNextPassProvider<f16> for f16 {
    fn get_horizontal<const CN: usize>(radius: u32) -> HorizontalPass<f16> {
        if radius == 1 {
            return HorizontalPass::direct(fg_keep::<f16>);
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                use crate::sse::Sse41F16c;
                return HorizontalPass::repair_tail(fgn_horizontal_float::<f16, Sse41F16c, CN, 2>);
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            HorizontalPass::repair_tail(fgn_horizontal_float::<f16, Neon, CN, 2>)
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            HorizontalPass::repair_tail(fgn_horizontal_pass::<f16, f64, f64, CN>)
        }
    }

    fn get_vertical<const CN: usize>(
        radius: u32,
        _far_side: bool,
    ) -> fn(&UnsafeSlice<f16>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        if radius == 1 {
            return fg_keep::<f16>;
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                use crate::sse::Sse41F16c;
                return fgn_vertical_rows::<f16, FgnFloat<f16, Sse41F16c>, CN>;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            fgn_vertical_rows::<f16, FgnFloat<f16, Neon>, CN>
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            fgn_vertical_rows::<f16, FgnScalar<f16, f64, f64>, CN>
        }
    }
}

fn fast_gaussian_next_impl<
    T: Default
        + Send
        + Sync
        + std::ops::AddAssign
        + std::ops::SubAssign
        + Copy
        + PrimitiveCast<f32>
        + PrimitiveCast<f64>
        + PrimitiveCast<i64>
        + PrimitiveCast<i32>
        + FastGaussianNextPassProvider<T>,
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
    i64: PrimitiveCast<T>,
    f32: PrimitiveCast<T> + ToStorage<T>,
    f64: PrimitiveCast<T> + ToStorage<T>,
{
    if radius.x_axis == 1 && radius.y_axis == 1 {
        return;
    }
    let thread_count = threading_policy.thread_count(width, height) as u32;

    let unsafe_image = UnsafeSlice::new(bytes);
    let pool = novtb::ThreadPool::new(thread_count as usize);
    if radius.y_axis != 1 {
        let vertical = T::get_vertical::<CN>(radius.y_axis, reads_far_side(edge_modes.vertical));
        pool.parallel_for(|thread_index| {
            let segment_size = width / thread_count;
            let start_x = thread_index as u32 * segment_size;
            let mut end_x = (thread_index as u32 + 1) * segment_size;
            if thread_index as u32 == thread_count - 1 {
                end_x = width;
            }
            vertical(
                &unsafe_image,
                stride,
                width,
                height,
                radius.y_axis,
                start_x,
                end_x,
                edge_modes.vertical,
            );
        });
    }
    if radius.x_axis != 1 {
        let horizontal = T::get_horizontal::<CN>(radius.x_axis);
        pool.parallel_for(|thread_index| {
            let segment_size = height / thread_count;
            let start_y = thread_index as u32 * segment_size;
            let mut end_y = (thread_index as u32 + 1) * segment_size;
            if thread_index as u32 == thread_count - 1 {
                end_y = height;
            }
            // Three boxes of the radius reach one pixel short of half of
            // three radii ahead.
            horizontal.run::<CN>(
                Reach {
                    past: 3 * radius.x_axis as usize / 2,
                    inside: 3 * radius.x_axis as usize,
                },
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

/// Performs gaussian approximation on the image.
///
/// Fast gaussian approximation for u8 image.
/// This is also a VERY fast approximation, however producing more pleasant results than stack blu.
/// Radius is limited to 280.
/// Approximation based on binomial filter.
/// O(1) complexity.
///
/// The kernel is three box filters of `radius` samples. For an even radius
/// the window of a sample is centered half a sample after it, which moves
/// the image half a pixel left and up; an odd radius keeps it in place.
/// [EdgeMode::Constant] is not supported here and works as [EdgeMode::Clamp].
///
/// * `image` - Image to blur in-place, see [BlurImageMut] for more info
/// * `radius` - Radius is limited to 280
/// * `threading_policy` - Threads usage policy
/// * `edge_mode` - Edge handling mode, *Kernel clip* is not supported!
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
pub fn fast_gaussian_next(
    image: &mut BlurImageMut<u8>,
    radius: AnisotropicRadius,
    threading_policy: ThreadingPolicy,
    edge_modes: EdgeMode2D,
) -> Result<(), BlurError> {
    image.check_layout(None)?;
    let radius = radius.clamp(1, 280);
    let stride = image.row_stride();
    let width = image.width;
    let height = image.height;
    let channels = image.channels;
    impl_margin_call!(
        u8,
        channels,
        edge_modes,
        image.data.borrow_mut(),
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
/// Fast gaussian approximation for u16 image.
/// This is also a VERY fast approximation, however producing more pleasant results than stack blur.
/// Radius is limited to 152.
/// Approximation based on binomial filter.
/// O(1) complexity.
///
/// The kernel is three box filters of `radius` samples. For an even radius
/// the window of a sample is centered half a sample after it, which moves
/// the image half a pixel left and up; an odd radius keeps it in place.
/// [EdgeMode::Constant] is not supported here and works as [EdgeMode::Clamp].
///
/// * `image` - Image to blur in-place, see [BlurImageMut] for more info.
/// * `radius` - Radius is limited to 152.
/// * `threading_policy` - Threads usage policy.
/// * `edge_mode` - Edge handling mode, *Kernel clip* is not supported!
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
pub fn fast_gaussian_next_u16(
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
    let acq_radius = radius.clamp(1, 152);
    impl_margin_call!(
        u16,
        channels,
        edge_modes,
        image.data.borrow_mut(),
        stride,
        width,
        height,
        acq_radius,
        threading_policy
    );
    Ok(())
}

/// Performs gaussian approximation on the image.
///
/// Fast gaussian approximation for u16 image.
/// This is also a VERY fast approximation, however producing more pleasant results than stack blur.
/// Approximation based on binomial filter.
/// O(1) complexity.
///
/// The kernel is three box filters of `radius` samples. For an even radius
/// the window of a sample is centered half a sample after it, which moves
/// the image half a pixel left and up; an odd radius keeps it in place.
/// [EdgeMode::Constant] is not supported here and works as [EdgeMode::Clamp].
///
/// * `image` - Image to blur in-place, see [BlurImageMut] for more info.
/// * `radius` - Almost any radius is supported, in real world radius > 300 is too big for this implementation.
/// * `threading_policy` - Threads usage policy.
/// * `edge_mode` - Edge handling mode, *Kernel clip* is not supported!
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
pub fn fast_gaussian_next_f32(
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
    // The ring and the rows a pass keeps grow with the radius.
    let radius = radius.clamp(1, 65535);
    impl_margin_call!(
        f32,
        channels,
        edge_modes,
        image.data.borrow_mut(),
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
/// Fast gaussian approximation for f16 image.
/// This is also a VERY fast approximation, however producing more pleasant results than stack blur.
/// Approximation based on binomial filter.
/// O(1) complexity.
///
/// The kernel is three box filters of `radius` samples. For an even radius
/// the window of a sample is centered half a sample after it, which moves
/// the image half a pixel left and up; an odd radius keeps it in place.
/// [EdgeMode::Constant] is not supported here and works as [EdgeMode::Clamp].
///
/// * `image` - Image to blur in-place, see [BlurImageMut] for more info.
/// * `radius` - Almost any radius is supported, in real world radius > 300 is too big for this implementation.
/// * `threading_policy` - Threads usage policy.
/// * `edge_mode` - Edge handling mode, *Kernel clip* is not supported!.
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
#[cfg(feature = "nightly_f16")]
#[cfg_attr(docsrs, doc(cfg(feature = "nightly_f16")))]
pub fn fast_gaussian_next_f16(
    in_place: &mut BlurImageMut<f16>,
    radius: AnisotropicRadius,
    threading_policy: ThreadingPolicy,
    edge_modes: EdgeMode2D,
) -> Result<(), BlurError> {
    in_place.check_layout(None)?;
    let channels = in_place.channels;
    let stride = in_place.row_stride();
    let width = in_place.width;
    let height = in_place.height;
    // The ring and the rows a pass keeps grow with the radius.
    let radius = radius.clamp(1, 65535);
    impl_margin_call!(
        f16,
        channels,
        edge_modes,
        unsafe { std::mem::transmute::<&mut [f16], &mut [f16]>(in_place.data.borrow_mut()) },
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

    /// The ring of a pass has to hold the last `3 * radius` samples: past
    /// radius 341 that is more than the 1024 it once always had. And a line
    /// is blurred by the same arithmetic as a row and as a column, in every
    /// regime of the sums.
    ///
    /// Only for the rules that read nothing from the far side: for the others
    /// the end of a row is blurred again from a copy.
    #[test]
    fn row_blurs_as_column_at_any_radius() {
        let unit = |bits: u32| (bits >> 8) as f32 / (1u32 << 24) as f32;
        let radii = [1, 2, 9, 149, 150, 341, 342, 500];
        let modes = [EdgeMode::Clamp, EdgeMode::Constant];
        check_row_equals_column!(
            f32,
            FastGaussianNextPassProvider,
            &radii,
            unit,
            modes,
            false
        );
        #[cfg(feature = "nightly_f16")]
        check_row_equals_column!(
            f16,
            FastGaussianNextPassProvider,
            &radii,
            |v| unit(v) as f16,
            modes,
            false
        );
        check_row_equals_column!(
            u8,
            FastGaussianNextPassProvider,
            &[1, 2, 3, 9, 27, 28, 64, 149, 150, 203, 204, 256, 257, 280],
            |v| (v >> 24) as u8,
            modes,
            false
        );
        check_row_equals_column!(
            u16,
            FastGaussianNextPassProvider,
            &[1, 2, 3, 4, 5, 17, 31, 32, 33, 40, 41, 77, 152],
            |v| (v >> 16) as u16,
            modes,
            false
        );
    }

    #[test]
    fn test_fast_gaussian_next_u8_q_k5() {
        let width: usize = 148;
        let height: usize = 148;
        let mut dst = vec![126; width * height * 3];
        let mut dst_image = BlurImageMut::borrow(
            &mut dst,
            width as u32,
            height as u32,
            FastBlurChannels::Channels3,
        );
        fast_gaussian_next(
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
    fn test_fast_gaussian_next_u16_fp_k25() {
        let width: usize = 148;
        let height: usize = 148;
        let mut dst = vec![17234u16; width * height * 3];
        let mut dst_image = BlurImageMut::borrow(
            &mut dst,
            width as u32,
            height as u32,
            FastBlurChannels::Channels3,
        );
        fast_gaussian_next_u16(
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
    fn test_fast_gaussian_next_f32_k25() {
        let width: usize = 148;
        let height: usize = 148;
        let mut dst = vec![0.432; width * height * 3];
        let mut dst_image = BlurImageMut::borrow(
            &mut dst,
            width as u32,
            height as u32,
            FastBlurChannels::Channels3,
        );
        fast_gaussian_next_f32(
            &mut dst_image,
            AnisotropicRadius::new(5),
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
