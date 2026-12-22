/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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
use crate::row_simd::{RowSimd, RowSimdLarge};
#[cfg(feature = "nightly_f16")]
use core::f16;
use std::arch::x86_64::*;

/// Adding it to a 64-bit integer under `2^51` in size gives the bits of that
/// integer as an `f64` plus this, and the other way round to the nearest
/// integer: the conversions AVX2 has no instruction for.
const MAGIC: u64 = 0x0018000000000000;

/// `1.5 * 2^52`. Adding its bits to a 64-bit integer under `2^51` in size
/// gives the bits of that integer plus this as an `f64`, and a sum that is
/// rounded onto it is rounded to a whole number. Unlike [MAGIC] it keeps the
/// values out of the subnormal range, which a CPU works through many times
/// slower and reads as zero when denormals-are-zero is set.
const MAGIC_FMA: f64 = 6755399441055744.0;

/// One half of a vector of `i16` as `i32`.
///
/// Not closures in the methods that use them: these have to end up inside the
/// function that enables AVX2, and only a function can be told to.
#[inline(always)]
fn widen_i16(v: __m256i, high: bool) -> __m256i {
    unsafe {
        _mm256_cvtepi16_epi32(if high {
            _mm256_extracti128_si256::<1>(v)
        } else {
            _mm256_castsi256_si128(v)
        })
    }
}

/// The low half of each `i64` times `scale`, to the nearest integer.
#[inline(always)]
fn scaled_low(v: __m256i, scale: __m256d, magic: __m256d) -> __m128i {
    unsafe {
        let wide = _mm256_sub_pd(
            _mm256_castsi256_pd(_mm256_add_epi64(v, _mm256_castpd_si256(magic))),
            magic,
        );
        let scaled = _mm256_add_pd(_mm256_mul_pd(wide, scale), magic);
        let whole = _mm256_sub_epi64(_mm256_castpd_si256(scaled), _mm256_castpd_si256(magic));
        _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0x08>(
            _mm256_shuffle_epi32::<0x88>(whole),
        ))
    }
}

/// [scaled_low] with a fused multiply-add: the same whole number, the product
/// rounded once, without the subnormal values.
#[inline(always)]
fn scaled_low_fma(v: __m256i, scale: __m256d) -> __m128i {
    unsafe {
        let magic = _mm256_set1_pd(MAGIC_FMA);
        let wide = _mm256_sub_pd(
            _mm256_castsi256_pd(_mm256_add_epi64(v, _mm256_castpd_si256(magic))),
            magic,
        );
        let scaled = _mm256_fmadd_pd(wide, scale, magic);
        let whole = _mm256_sub_epi64(_mm256_castpd_si256(scaled), _mm256_castpd_si256(magic));
        _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0x08>(
            _mm256_shuffle_epi32::<0x88>(whole),
        ))
    }
}

/// [RowSimd] on AVX2, with and without fused multiply-add. Only for a CPU that
/// has them. Widened values keep the order of the samples.
macro_rules! avx_row_simd {
    ($(#[$doc:meta])* $name:ident, $features:literal, fma: $fma:literal) => {
        $(#[$doc])*
        #[derive(Clone, Copy)]
        pub(crate) struct $name;

        impl RowSimd for $name {
            const LANES: usize = 8;
            const FMA: bool = $fma;
            const F16: bool = false;
            type U8 = __m256i;
            type U16 = __m256i;
            type I16 = __m256i;
            type I32 = __m256i;
            type F32 = __m256;

            #[inline(always)]
            unsafe fn run<R>(f: impl FnOnce() -> R) -> R {
                #[target_feature(enable = $features)]
                unsafe fn with<R>(f: impl FnOnce() -> R) -> R {
                    f()
                }
                unsafe { with(f) }
            }

            #[inline(always)]
            unsafe fn load_u8(p: *const u8) -> __m256i {
                unsafe { _mm256_loadu_si256(p.cast()) }
            }

            #[inline(always)]
            unsafe fn store_u8(p: *mut u8, v: __m256i) {
                unsafe { _mm256_storeu_si256(p.cast(), v) }
            }

            #[inline(always)]
            unsafe fn narrow_u8(v: [__m256i; 4]) -> __m256i {
                unsafe {
                    // the packs work in each half apart, which leaves the
                    // 4-byte groups as 0 2 4 6 | 1 3 5 7
                    let packed = _mm256_packus_epi16(
                        _mm256_packus_epi32(v[0], v[1]),
                        _mm256_packus_epi32(v[2], v[3]),
                    );
                    _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
                }
            }

            #[inline(always)]
            unsafe fn load_i16(p: *const i16) -> __m256i {
                unsafe { _mm256_loadu_si256(p.cast()) }
            }

            #[inline(always)]
            unsafe fn store_i16(p: *mut i16, v: __m256i) {
                unsafe { _mm256_storeu_si256(p.cast(), v) }
            }

            #[inline(always)]
            unsafe fn add_i16(a: __m256i, b: __m256i) -> __m256i {
                unsafe { _mm256_add_epi16(a, b) }
            }

            #[inline(always)]
            unsafe fn widen_u8_i16(v: __m256i) -> [__m256i; 2] {
                unsafe {
                    [
                        _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)),
                        _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(v)),
                    ]
                }
            }

            #[inline(always)]
            unsafe fn diff_u8(a: __m256i, b: __m256i) -> [__m256i; 2] {
                unsafe {
                    let (a, b) = (Self::widen_u8_i16(a), Self::widen_u8_i16(b));
                    [_mm256_sub_epi16(a[0], b[0]), _mm256_sub_epi16(a[1], b[1])]
                }
            }

            #[inline(always)]
            unsafe fn sub_u8_i16(acc: [__m256i; 2], v: __m256i) -> [__m256i; 2] {
                unsafe {
                    let v = Self::widen_u8_i16(v);
                    [_mm256_sub_epi16(acc[0], v[0]), _mm256_sub_epi16(acc[1], v[1])]
                }
            }

            #[inline(always)]
            unsafe fn add_u8_i16(acc: [__m256i; 2], v: __m256i) -> [__m256i; 2] {
                unsafe {
                    [
                        _mm256_add_epi16(acc[0], _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v))),
                        _mm256_add_epi16(
                            acc[1],
                            _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(v)),
                        ),
                    ]
                }
            }

            #[inline(always)]
            unsafe fn sub_2u8_i16(acc: [__m256i; 2], v: __m256i) -> [__m256i; 2] {
                unsafe {
                    let lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v));
                    let hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(v));
                    [
                        _mm256_sub_epi16(acc[0], _mm256_slli_epi16::<1>(lo)),
                        _mm256_sub_epi16(acc[1], _mm256_slli_epi16::<1>(hi)),
                    ]
                }
            }

            #[inline(always)]
            unsafe fn add_i16_i32(acc: [__m256i; 4], v: [__m256i; 2]) -> [__m256i; 4] {
                unsafe {
                    [
                        _mm256_add_epi32(acc[0], widen_i16(v[0], false)),
                        _mm256_add_epi32(acc[1], widen_i16(v[0], true)),
                        _mm256_add_epi32(acc[2], widen_i16(v[1], false)),
                        _mm256_add_epi32(acc[3], widen_i16(v[1], true)),
                    ]
                }
            }

            #[inline(always)]
            unsafe fn load_u16(p: *const u16) -> __m256i {
                unsafe { _mm256_loadu_si256(p.cast()) }
            }

            #[inline(always)]
            unsafe fn store_u16(p: *mut u16, v: __m256i) {
                unsafe { _mm256_storeu_si256(p.cast(), v) }
            }

            #[inline(always)]
            unsafe fn widen_u16(v: __m256i) -> [__m256i; 2] {
                unsafe {
                    [
                        _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v)),
                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(v)),
                    ]
                }
            }

            #[inline(always)]
            unsafe fn diff_u16(a: __m256i, b: __m256i) -> [__m256i; 2] {
                unsafe {
                    let (a, b) = (Self::widen_u16(a), Self::widen_u16(b));
                    [_mm256_sub_epi32(a[0], b[0]), _mm256_sub_epi32(a[1], b[1])]
                }
            }

            #[inline(always)]
            unsafe fn add_u16_i32(acc: [__m256i; 2], v: __m256i) -> [__m256i; 2] {
                unsafe {
                    let v = Self::widen_u16(v);
                    [_mm256_add_epi32(acc[0], v[0]), _mm256_add_epi32(acc[1], v[1])]
                }
            }

            #[inline(always)]
            unsafe fn sub_u16_i32(acc: [__m256i; 2], v: __m256i) -> [__m256i; 2] {
                unsafe {
                    let v = Self::widen_u16(v);
                    [_mm256_sub_epi32(acc[0], v[0]), _mm256_sub_epi32(acc[1], v[1])]
                }
            }

            #[inline(always)]
            unsafe fn narrow_u16(v: [__m256i; 2]) -> __m256i {
                unsafe {
                    // the pack works in each half apart: 0 2 | 1 3
                    _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi32(v[0], v[1]))
                }
            }

            #[inline(always)]
            unsafe fn load_i32(p: *const i32) -> __m256i {
                unsafe { _mm256_loadu_si256(p.cast()) }
            }

            #[inline(always)]
            unsafe fn store_i32(p: *mut i32, v: __m256i) {
                unsafe { _mm256_storeu_si256(p.cast(), v) }
            }

            #[inline(always)]
            unsafe fn add_i32(a: __m256i, b: __m256i) -> __m256i {
                unsafe { _mm256_add_epi32(a, b) }
            }

            #[inline(always)]
            unsafe fn scale_i32(v: __m256i, scale: f32) -> __m256i {
                unsafe {
                    _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(scale)))
                }
            }

            #[inline(always)]
            unsafe fn trunc_scale_i32(v: __m256i, scale: f32) -> __m256i {
                unsafe {
                    _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(scale)))
                }
            }

            #[inline(always)]
            unsafe fn mul_i32_n(v: __m256i, n: i32) -> __m256i {
                unsafe { _mm256_mullo_epi32(v, _mm256_set1_epi32(n)) }
            }

            #[inline(always)]
            unsafe fn load_f32(p: *const f32) -> __m256 {
                unsafe { _mm256_loadu_ps(p) }
            }

            #[inline(always)]
            unsafe fn store_f32(p: *mut f32, v: __m256) {
                unsafe { _mm256_storeu_ps(p, v) }
            }

            #[inline(always)]
            unsafe fn splat_f32(v: f32) -> __m256 {
                unsafe { _mm256_set1_ps(v) }
            }

            #[inline(always)]
            unsafe fn add_f32(a: __m256, b: __m256) -> __m256 {
                unsafe { _mm256_add_ps(a, b) }
            }

            #[inline(always)]
            unsafe fn sub_f32(a: __m256, b: __m256) -> __m256 {
                unsafe { _mm256_sub_ps(a, b) }
            }

            #[inline(always)]
            unsafe fn mul_f32(a: __m256, b: __m256) -> __m256 {
                unsafe { _mm256_mul_ps(a, b) }
            }

            #[inline(always)]
            unsafe fn neg_f32(a: __m256) -> __m256 {
                unsafe { _mm256_xor_ps(a, _mm256_set1_ps(-0.0)) }
            }

            #[inline(always)]
            unsafe fn fma_f32(a: __m256, b: __m256, c: __m256) -> __m256 {
                // the kernels check `FMA` when they are made
                if $fma {
                    unsafe { _mm256_fmadd_ps(a, b, c) }
                } else {
                    unreachable!()
                }
            }

            #[cfg(feature = "nightly_f16")]
            #[inline(always)]
            unsafe fn load_f16(_: *const f16) -> __m256 {
                // `F16` is false: the kernels check it when they are made
                unreachable!()
            }

            #[cfg(feature = "nightly_f16")]
            #[inline(always)]
            unsafe fn store_f16(_: *mut f16, _: __m256) {
            }
        }

        impl RowSimdLarge for $name {
            type I64 = __m256i;

            #[inline(always)]
            unsafe fn load_i64(p: *const i64) -> [__m256i; 2] {
                unsafe { [_mm256_loadu_si256(p.cast()), _mm256_loadu_si256(p.add(4).cast())] }
            }

            #[inline(always)]
            unsafe fn store_i64(p: *mut i64, v: [__m256i; 2]) {
                unsafe {
                    _mm256_storeu_si256(p.cast(), v[0]);
                    _mm256_storeu_si256(p.add(4).cast(), v[1]);
                }
            }

            #[inline(always)]
            unsafe fn add_i64(a: [__m256i; 2], b: [__m256i; 2]) -> [__m256i; 2] {
                unsafe { [_mm256_add_epi64(a[0], b[0]), _mm256_add_epi64(a[1], b[1])] }
            }

            #[inline(always)]
            unsafe fn add_i32_i64(acc: [__m256i; 2], v: __m256i) -> [__m256i; 2] {
                unsafe {
                    [
                        _mm256_add_epi64(acc[0], _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v))),
                        _mm256_add_epi64(
                            acc[1],
                            _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(v)),
                        ),
                    ]
                }
            }

            #[inline(always)]
            unsafe fn scale_i64(v: [__m256i; 2], scale: f64) -> __m256i {
                unsafe {
                    let scale = _mm256_set1_pd(scale);
                    if $fma {
                        return _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(scaled_low_fma(v[0], scale)),
                            scaled_low_fma(v[1], scale),
                        );
                    }
                    let magic = _mm256_set1_pd(f64::from_bits(MAGIC));
                    _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(scaled_low(v[0], scale, magic)),
                        scaled_low(v[1], scale, magic),
                    )
                }
            }
        }
    };
}

avx_row_simd!(
    /// AVX2 alone.
    Avx2, "avx2", fma: false
);
avx_row_simd!(
    /// AVX2 with fused multiply-add.
    Avx2Fma, "avx2,fma", fma: true
);
