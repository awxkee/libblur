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
use crate::fast_gaussian::Pixel;
#[cfg(all(target_arch = "aarch64", feature = "neon", feature = "nightly_f16"))]
use crate::neon::fgn_horizontal_pass_neon_f16;
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
use crate::neon::{fgn_horizontal_pass_neon_f32, fgn_horizontal_pass_neon_u8};
use crate::primitives::PrimitiveCast;
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    feature = "sse",
    feature = "nightly_f16"
))]
use crate::sse::fast_gaussian_next_horizontal_pass_sse_f16;
#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
use crate::sse::{fgn_horizontal_pass_sse_f32, fgn_horizontal_pass_sse_u8};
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
use num_traits::Float;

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
use crate::fast_gaussian_next_rows::{FgnFloat, FgnInt};
use crate::fast_gaussian_next_rows::{FgnScalar, fgn_vertical_rows};
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
use crate::neon::Neon;
#[cfg(all(target_arch = "aarch64", feature = "neon", feature = "rdm"))]
use crate::neon::Q31;
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
    all(target_arch = "x86_64", feature = "avx")
))]
use crate::row_simd::{Cube, Scaled};

const BASE_RADIUS_I64_CUTOFF: u32 = 150;
const BASE_RADIUS_I64_CUTOFF_U16: u32 = 32;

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
/// `M` - multiplication type, when weight will be applied this type will be used also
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
    J: Default
        + std::ops::Mul<Output = J>
        + std::ops::Sub<Output = J>
        + std::ops::Add<Output = J>
        + PrimitiveCast<M>,
    M: Copy + std::ops::Mul<Output = M> + Float + ToStorage<T>,
    i32: PrimitiveCast<J>,
    f64: PrimitiveCast<M>,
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
    J: Default
        + std::ops::Mul<Output = J>
        + std::ops::Sub<Output = J>
        + std::ops::Add<Output = J>
        + PrimitiveCast<M>,
    M: Copy + std::ops::Mul<Output = M> + Float + ToStorage<T>,
    i32: PrimitiveCast<J>,
    f64: PrimitiveCast<M>,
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
    let weight: M = (1.0f64 / ((radius as f64) * (radius as f64) * (radius as f64))).cast_();
    let threes: J = 3i32.cast_();
    let mut y = from as usize;
    while y + ROWS <= to as usize {
        let mut difs = [Pixel::<J, CN>::splat(0i32.cast_()); ROWS];
        let mut ders = difs;
        let mut sums = difs;
        let rows: [*mut T; ROWS] =
            std::array::from_fn(|k| bytes.get_ptr((y + k) * stride as usize));

        for x in -3 * radius_64..width_wide {
            let center = (x & mask) as usize;
            let ahead = ((x + radius_64) & mask) as usize;
            if x >= 0 {
                let behind = ((x - radius_64) & mask) as usize;
                for k in 0..ROWS {
                    unsafe {
                        sums[k].write(rows[k].add(x as usize * CN), weight);
                        let (center, ahead, behind) = (
                            *rings[k].get_unchecked(center),
                            *rings[k].get_unchecked(ahead),
                            *rings[k].get_unchecked(behind),
                        );
                        difs[k] = difs[k] + ((center - ahead).scaled(threes) - behind);
                    }
                }
            } else if x + radius_64 >= 0 {
                for k in 0..ROWS {
                    let (center, ahead) = unsafe {
                        (
                            *rings[k].get_unchecked(center),
                            *rings[k].get_unchecked(ahead),
                        )
                    };
                    difs[k] = difs[k] + (center - ahead).scaled(threes);
                }
            } else if x + 2 * radius_64 >= 0 {
                for k in 0..ROWS {
                    let ahead = unsafe { *rings[k].get_unchecked(ahead) };
                    difs[k] = difs[k] - ahead.scaled(threes);
                }
            }

            // by the edge rule, as the row is when the pixel is taken in: at
            // its end that may be a pixel this pass has already written
            let next = clamp_edge!(edge_mode, x + 3 * radius_64 / 2, 0, width_wide) * CN;
            let entering = ((x + 2 * radius_64) & mask) as usize;
            for k in 0..ROWS {
                unsafe {
                    let pixel = Pixel::read(rows[k].add(next).cast_const());
                    difs[k] = difs[k] + pixel;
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
    fn get_horizontal<const CN: usize>(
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
}

impl FastGaussianNextPassProvider<u16> for u16 {
    fn get_horizontal<const CN: usize>(
        radius: u32,
    ) -> fn(&UnsafeSlice<u16>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            if radius < BASE_RADIUS_I64_CUTOFF_U16 {
                #[cfg(feature = "rdm")]
                {
                    if std::arch::is_aarch64_feature_detected!("rdm") {
                        use crate::neon::fgn_horizontal_pass_neon_u16_q0_31;
                        return fgn_horizontal_pass_neon_u16_q0_31::<CN>;
                    }
                }
                use crate::neon::fgn_horizontal_pass_neon_u16;
                return fgn_horizontal_pass_neon_u16::<CN>;
            } else if radius < 3000 {
                use crate::neon::fgn_horizontal_pass_neon_u16_large_r;
                return fgn_horizontal_pass_neon_u16_large_r::<CN>;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");

            if BASE_RADIUS_I64_CUTOFF_U16 > radius && has_avx {
                use crate::avx::fgn_horizontal_pass_avx_u16;
                return fgn_horizontal_pass_avx_u16::<CN>;
            } else if radius < 3000 && has_avx {
                use crate::avx::fgn_horizontal_pass_avx_u16_large;
                return fgn_horizontal_pass_avx_u16_large::<CN>;
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");

            if BASE_RADIUS_I64_CUTOFF_U16 > radius && is_sse_available {
                use crate::sse::fgn_horizontal_pass_sse_u16;
                return fgn_horizontal_pass_sse_u16::<CN>;
            }
        }
        if BASE_RADIUS_I64_CUTOFF_U16 > radius {
            fgn_horizontal_pass::<u16, i32, f32, CN>
        } else {
            fgn_horizontal_pass::<u16, i64, f64, CN>
        }
    }

    fn get_vertical<const CN: usize>(
        radius: u32,
    ) -> fn(&UnsafeSlice<u16>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            if BASE_RADIUS_I64_CUTOFF_U16 > radius {
                #[cfg(feature = "rdm")]
                {
                    if std::arch::is_aarch64_feature_detected!("rdm") {
                        return fgn_vertical_rows::<u16, FgnInt<u16, Neon, Q31<3>>, CN>;
                    }
                }
                return fgn_vertical_rows::<u16, FgnInt<u16, Neon, Scaled<Cube>>, CN>;
            } else if radius < 3000 {
                return fgn_vertical_rows::<u16, FgnLarge<Neon>, CN>;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");

            if BASE_RADIUS_I64_CUTOFF_U16 > radius && has_avx {
                use crate::avx::Avx2;
                return fgn_vertical_rows::<u16, FgnInt<u16, Avx2, Scaled<Cube>>, CN>;
            } else if radius < 3000 && has_avx {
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

            if BASE_RADIUS_I64_CUTOFF_U16 > radius && is_sse_available {
                use crate::sse::Sse41;
                return fgn_vertical_rows::<u16, FgnInt<u16, Sse41, Scaled<Cube>>, CN>;
            }
        }
        if BASE_RADIUS_I64_CUTOFF_U16 > radius {
            fgn_vertical_rows::<u16, FgnScalar<u16, i32, f32>, CN>
        } else {
            fgn_vertical_rows::<u16, FgnScalar<u16, i64, f64>, CN>
        }
    }
}

impl FastGaussianNextPassProvider<u8> for u8 {
    fn get_horizontal<const CN: usize>(
        radius: u32,
    ) -> fn(&UnsafeSlice<u8>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        let mut _dispatcher_horizontal: fn(
            bytes: &UnsafeSlice<u8>,
            stride: u32,
            width: u32,
            height: u32,
            radius: u32,
            start: u32,
            end: u32,
            EdgeMode,
        ) = if BASE_RADIUS_I64_CUTOFF > radius {
            fgn_horizontal_pass::<u8, i32, f32, CN>
        } else {
            fgn_horizontal_pass::<u8, i64, f64, CN>
        };

        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let is_avx_available = std::arch::is_x86_feature_detected!("avx2");

            if BASE_RADIUS_I64_CUTOFF > radius && is_avx_available {
                use crate::avx::fgn_horizontal_pass_avx2_u8;
                return fgn_horizontal_pass_avx2_u8::<CN>;
            }
        }

        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");

            if BASE_RADIUS_I64_CUTOFF > radius && is_sse_available {
                _dispatcher_horizontal = fgn_horizontal_pass_sse_u8::<CN>;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "sve"))]
        {
            if BASE_RADIUS_I64_CUTOFF > radius && std::arch::is_aarch64_feature_detected!("sve2") {
                use crate::sve::fgn_horizontal_pass_neon_u8_sve;
                return fgn_horizontal_pass_neon_u8_sve::<CN>;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            if BASE_RADIUS_I64_CUTOFF > radius {
                _dispatcher_horizontal = fgn_horizontal_pass_neon_u8::<CN>;
                #[cfg(feature = "rdm")]
                {
                    if std::arch::is_aarch64_feature_detected!("rdm") {
                        use crate::neon::fgn_horizontal_pass_neon_u8_rdm;
                        _dispatcher_horizontal = fgn_horizontal_pass_neon_u8_rdm::<CN>;
                    }
                }
            }
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if BASE_RADIUS_I64_CUTOFF > radius {
                _dispatcher_horizontal = fast_gaussian_next_horizontal_pass_wasm_u8::<CN>;
            }
        }

        _dispatcher_horizontal
    }

    fn get_vertical<const CN: usize>(
        radius: u32,
    ) -> fn(&UnsafeSlice<u8>, u32, u32, u32, u32, u32, u32, EdgeMode) {
        let mut _dispatcher_vertical: fn(
            bytes: &UnsafeSlice<u8>,
            stride: u32,
            width: u32,
            height: u32,
            radius: u32,
            start: u32,
            end: u32,
            EdgeMode,
        ) = if BASE_RADIUS_I64_CUTOFF > radius {
            fgn_vertical_rows::<u8, FgnScalar<u8, i32, f32>, CN>
        } else {
            fgn_vertical_rows::<u8, FgnScalar<u8, i64, f64>, CN>
        };

        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let is_avx_available = std::arch::is_x86_feature_detected!("avx2");

            if BASE_RADIUS_I64_CUTOFF > radius && is_avx_available {
                use crate::avx::Avx2;
                return fgn_vertical_rows::<u8, FgnInt<u8, Avx2, Scaled<Cube>>, CN>;
            }
        }

        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");

            if BASE_RADIUS_I64_CUTOFF > radius && is_sse_available {
                use crate::sse::Sse41;
                _dispatcher_vertical = fgn_vertical_rows::<u8, FgnInt<u8, Sse41, Scaled<Cube>>, CN>;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "sve"))]
        {
            if BASE_RADIUS_I64_CUTOFF > radius && std::arch::is_aarch64_feature_detected!("sve2") {
                use crate::sve::fgn_vertical_pass_neon_u8_sve;
                return fgn_vertical_pass_neon_u8_sve::<CN>;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            if BASE_RADIUS_I64_CUTOFF > radius {
                _dispatcher_vertical = fgn_vertical_rows::<u8, FgnInt<u8, Neon, Scaled<Cube>>, CN>;
                #[cfg(feature = "rdm")]
                {
                    if std::arch::is_aarch64_feature_detected!("rdm") {
                        _dispatcher_vertical =
                            fgn_vertical_rows::<u8, FgnInt<u8, Neon, Q31<3>>, CN>;
                    }
                }
            }
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if BASE_RADIUS_I64_CUTOFF > radius {
                _dispatcher_vertical = fast_gaussian_next_vertical_pass_wasm_u8::<CN>;
            }
        }
        _dispatcher_vertical
    }
}

impl FastGaussianNextPassProvider<f32> for f32 {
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
            fgn_horizontal_pass::<f32, f32, f32, CN>
        } else {
            fgn_horizontal_pass::<f32, f64, f64, CN>
        };
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");

            if has_avx {
                use crate::avx::fgn_horizontal_pass_avx_f32;
                return fgn_horizontal_pass_avx_f32::<CN>;
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
            if is_sse_available {
                _dispatcher_horizontal = fgn_horizontal_pass_sse_f32::<CN>;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            if BASE_RADIUS_I64_CUTOFF > radius {
                _dispatcher_horizontal = fgn_horizontal_pass_neon_f32::<CN>;
            }
        }
        _dispatcher_horizontal
    }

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
            fgn_vertical_rows::<f32, FgnScalar<f32, f32, f32>, CN>
        } else {
            fgn_vertical_rows::<f32, FgnScalar<f32, f64, f64>, CN>
        };
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");

            if has_avx {
                use crate::avx::{Avx2, Avx2Fma};
                return if std::arch::is_x86_feature_detected!("fma") {
                    fgn_vertical_rows::<f32, FgnFloat<f32, Avx2Fma, true>, CN>
                } else {
                    fgn_vertical_rows::<f32, FgnFloat<f32, Avx2, false>, CN>
                };
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
            if is_sse_available {
                use crate::sse::{Sse41, Sse41Fma};
                _dispatcher_vertical = if std::arch::is_x86_feature_detected!("fma") {
                    fgn_vertical_rows::<f32, FgnFloat<f32, Sse41Fma, true>, CN>
                } else {
                    fgn_vertical_rows::<f32, FgnFloat<f32, Sse41, false>, CN>
                };
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            if BASE_RADIUS_I64_CUTOFF > radius {
                _dispatcher_vertical = fgn_vertical_rows::<f32, FgnFloat<f32, Neon, true>, CN>;
            }
        }
        _dispatcher_vertical
    }
}

#[cfg(feature = "nightly_f16")]
impl FastGaussianNextPassProvider<f16> for f16 {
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
            fgn_horizontal_pass::<f16, f32, f32, CN>
        } else {
            fgn_horizontal_pass::<f16, f64, f64, CN>
        };
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
            let is_f16c_available = std::arch::is_x86_feature_detected!("f16c");
            if is_f16c_available && is_sse_available {
                _dispatcher_horizontal = fast_gaussian_next_horizontal_pass_sse_f16::<CN>;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            _dispatcher_horizontal = fgn_horizontal_pass_neon_f16::<CN>;
        }
        _dispatcher_horizontal
    }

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
            fgn_vertical_rows::<f16, FgnScalar<f16, f32, f32>, CN>
        } else {
            fgn_vertical_rows::<f16, FgnScalar<f16, f64, f64>, CN>
        };
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            let _is_sse_available = std::arch::is_x86_feature_detected!("sse4.1");
            let _is_f16c_available = std::arch::is_x86_feature_detected!("f16c");
            if _is_f16c_available && _is_sse_available {
                use crate::sse::Sse41F16c;
                _dispatcher_vertical =
                    fgn_vertical_rows::<f16, FgnFloat<f16, Sse41F16c, false>, CN>;
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            _dispatcher_vertical = fgn_vertical_rows::<f16, FgnFloat<f16, Neon, false>, CN>;
        }
        _dispatcher_vertical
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
    let mut _dispatcher_horizontal: fn(
        bytes: &UnsafeSlice<T>,
        stride: u32,
        width: u32,
        height: u32,
        radius: u32,
        start: u32,
        end: u32,
        EdgeMode,
    ) = T::get_horizontal::<CN>(radius.x_axis);
    let thread_count = threading_policy.thread_count(width, height) as u32;

    let unsafe_image = UnsafeSlice::new(bytes);
    let pool = novtb::ThreadPool::new(thread_count as usize);
    pool.parallel_for(|thread_index| {
        let segment_size = width / thread_count;
        let start_x = thread_index as u32 * segment_size;
        let mut end_x = (thread_index as u32 + 1) * segment_size;
        if thread_index as u32 == thread_count - 1 {
            end_x = width;
        }
        _dispatcher_vertical(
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
/// Fast gaussian approximation for u8 image.
/// This is also a VERY fast approximation, however producing more pleasant results than stack blu.
/// Radius is limited to 280.
/// Approximation based on binomial filter.
/// O(1) complexity.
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
    /// radius 341 that is more than the 1024 it once always had.
    #[test]
    fn row_blurs_as_column_at_any_radius() {
        let unit = |bits: u32| (bits >> 8) as f32 / (1u32 << 24) as f32;
        let radii = [1, 9, 149, 150, 341, 342, 500];
        check_row_equals_column!(f32, FastGaussianNextPassProvider, &radii, unit);
        #[cfg(feature = "nightly_f16")]
        check_row_equals_column!(f16, FastGaussianNextPassProvider, &radii, |v| unit(v)
            as f16);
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
