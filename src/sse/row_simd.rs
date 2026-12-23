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
use crate::row_simd::RowSimd;
#[cfg(feature = "nightly_f16")]
use core::f16;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// [RowSimd] on SSE4.1, once for each set of extras the loops are compiled
/// with. Only for a CPU that has all of them.
macro_rules! sse_row_simd {
    ($(#[$doc:meta])* $name:ident, $features:literal, fma: $fma:literal, f16: $f16:literal) => {
        $(#[$doc])*
        #[derive(Clone, Copy)]
        pub(crate) struct $name;

        impl RowSimd for $name {
            const LANES: usize = 4;
            const FMA: bool = $fma;
            const F16: bool = $f16;
            type U8 = __m128i;
            type U16 = __m128i;
            type I16 = __m128i;
            type I32 = __m128i;
            type F32 = __m128;
            type F64 = __m128d;

            #[inline(always)]
            unsafe fn run<R>(f: impl FnOnce() -> R) -> R {
                #[target_feature(enable = $features)]
                unsafe fn with<R>(f: impl FnOnce() -> R) -> R {
                    f()
                }
                unsafe { with(f) }
            }

            #[inline(always)]
            unsafe fn load_u8(p: *const u8) -> __m128i {
                unsafe { _mm_loadu_si128(p.cast()) }
            }

            #[inline(always)]
            unsafe fn store_u8(p: *mut u8, v: __m128i) {
                unsafe { _mm_storeu_si128(p.cast(), v) }
            }

            #[inline(always)]
            unsafe fn narrow_u8(v: [__m128i; 4]) -> __m128i {
                unsafe { _mm_packus_epi16(_mm_packus_epi32(v[0], v[1]), _mm_packus_epi32(v[2], v[3])) }
            }

            #[inline(always)]
            unsafe fn load_i16(p: *const i16) -> __m128i {
                unsafe { _mm_loadu_si128(p.cast()) }
            }

            #[inline(always)]
            unsafe fn store_i16(p: *mut i16, v: __m128i) {
                unsafe { _mm_storeu_si128(p.cast(), v) }
            }

            #[inline(always)]
            unsafe fn add_i16(a: __m128i, b: __m128i) -> __m128i {
                unsafe { _mm_add_epi16(a, b) }
            }

            #[inline(always)]
            unsafe fn widen_u8_i16(v: __m128i) -> [__m128i; 2] {
                unsafe { [_mm_cvtepu8_epi16(v), _mm_cvtepu8_epi16(_mm_srli_si128::<8>(v))] }
            }

            #[inline(always)]
            unsafe fn diff_u8(a: __m128i, b: __m128i) -> [__m128i; 2] {
                unsafe {
                    let (a, b) = (Self::widen_u8_i16(a), Self::widen_u8_i16(b));
                    [_mm_sub_epi16(a[0], b[0]), _mm_sub_epi16(a[1], b[1])]
                }
            }

            #[inline(always)]
            unsafe fn sub_u8_i16(acc: [__m128i; 2], v: __m128i) -> [__m128i; 2] {
                unsafe {
                    let v = Self::widen_u8_i16(v);
                    [_mm_sub_epi16(acc[0], v[0]), _mm_sub_epi16(acc[1], v[1])]
                }
            }

            #[inline(always)]
            unsafe fn add_u8_i16(acc: [__m128i; 2], v: __m128i) -> [__m128i; 2] {
                unsafe {
                    [
                        _mm_add_epi16(acc[0], _mm_cvtepu8_epi16(v)),
                        _mm_add_epi16(acc[1], _mm_cvtepu8_epi16(_mm_srli_si128::<8>(v))),
                    ]
                }
            }

            #[inline(always)]
            unsafe fn sub_2u8_i16(acc: [__m128i; 2], v: __m128i) -> [__m128i; 2] {
                unsafe {
                    [
                        _mm_sub_epi16(acc[0], _mm_slli_epi16::<1>(_mm_cvtepu8_epi16(v))),
                        _mm_sub_epi16(
                            acc[1],
                            _mm_slli_epi16::<1>(_mm_cvtepu8_epi16(_mm_srli_si128::<8>(v))),
                        ),
                    ]
                }
            }

            #[inline(always)]
            unsafe fn add_i16_i32(acc: [__m128i; 4], v: [__m128i; 2]) -> [__m128i; 4] {
                unsafe {
                    [
                        _mm_add_epi32(acc[0], _mm_cvtepi16_epi32(v[0])),
                        _mm_add_epi32(acc[1], _mm_cvtepi16_epi32(_mm_srli_si128::<8>(v[0]))),
                        _mm_add_epi32(acc[2], _mm_cvtepi16_epi32(v[1])),
                        _mm_add_epi32(acc[3], _mm_cvtepi16_epi32(_mm_srli_si128::<8>(v[1]))),
                    ]
                }
            }

            #[inline(always)]
            unsafe fn load_u16(p: *const u16) -> __m128i {
                unsafe { _mm_loadu_si128(p.cast()) }
            }

            #[inline(always)]
            unsafe fn store_u16(p: *mut u16, v: __m128i) {
                unsafe { _mm_storeu_si128(p.cast(), v) }
            }

            #[inline(always)]
            unsafe fn widen_u16(v: __m128i) -> [__m128i; 2] {
                unsafe { [_mm_cvtepu16_epi32(v), _mm_cvtepu16_epi32(_mm_srli_si128::<8>(v))] }
            }

            #[inline(always)]
            unsafe fn diff_u16(a: __m128i, b: __m128i) -> [__m128i; 2] {
                unsafe {
                    let (a, b) = (Self::widen_u16(a), Self::widen_u16(b));
                    [_mm_sub_epi32(a[0], b[0]), _mm_sub_epi32(a[1], b[1])]
                }
            }

            #[inline(always)]
            unsafe fn add_u16_i32(acc: [__m128i; 2], v: __m128i) -> [__m128i; 2] {
                unsafe {
                    let v = Self::widen_u16(v);
                    [_mm_add_epi32(acc[0], v[0]), _mm_add_epi32(acc[1], v[1])]
                }
            }

            #[inline(always)]
            unsafe fn sub_u16_i32(acc: [__m128i; 2], v: __m128i) -> [__m128i; 2] {
                unsafe {
                    let v = Self::widen_u16(v);
                    [_mm_sub_epi32(acc[0], v[0]), _mm_sub_epi32(acc[1], v[1])]
                }
            }

            #[inline(always)]
            unsafe fn narrow_u16(v: [__m128i; 2]) -> __m128i {
                unsafe { _mm_packus_epi32(v[0], v[1]) }
            }

            #[inline(always)]
            unsafe fn load_i32(p: *const i32) -> __m128i {
                unsafe { _mm_loadu_si128(p.cast()) }
            }

            #[inline(always)]
            unsafe fn store_i32(p: *mut i32, v: __m128i) {
                unsafe { _mm_storeu_si128(p.cast(), v) }
            }

            #[inline(always)]
            unsafe fn add_i32(a: __m128i, b: __m128i) -> __m128i {
                unsafe { _mm_add_epi32(a, b) }
            }

            #[inline(always)]
            unsafe fn div_i32<const FORM: u8>(
                v: __m128i,
                by: crate::reciprocal::SumDivider,
            ) -> __m128i {
                unsafe { crate::sse::_mm_div_epi32::<FORM>(v, by) }
            }

            #[inline(always)]
            fn divides_by(by: &crate::reciprocal::SumDivider, form: u8) -> bool {
                form == crate::reciprocal::FULL || by.has_float
            }

            #[inline(always)]
            unsafe fn load_f32(p: *const f32) -> __m128 {
                unsafe { _mm_loadu_ps(p) }
            }

            #[inline(always)]
            unsafe fn store_f32(p: *mut f32, v: __m128) {
                unsafe { _mm_storeu_ps(p, v) }
            }

            #[inline(always)]
            unsafe fn splat_f32(v: f32) -> __m128 {
                unsafe { _mm_set1_ps(v) }
            }

            #[inline(always)]
            unsafe fn add_f32(a: __m128, b: __m128) -> __m128 {
                unsafe { _mm_add_ps(a, b) }
            }

            #[inline(always)]
            unsafe fn sub_f32(a: __m128, b: __m128) -> __m128 {
                unsafe { _mm_sub_ps(a, b) }
            }

            #[inline(always)]
            unsafe fn mul_f32(a: __m128, b: __m128) -> __m128 {
                unsafe { _mm_mul_ps(a, b) }
            }

            #[inline(always)]
            unsafe fn fma_f32(a: __m128, b: __m128, c: __m128) -> __m128 {
                // the kernels check `FMA` when they are made
                if $fma {
                    unsafe { _mm_fmadd_ps(a, b, c) }
                } else {
                    unreachable!()
                }
            }

            #[inline(always)]
            unsafe fn widen_f32(v: __m128) -> [__m128d; 2] {
                unsafe { [_mm_cvtps_pd(v), _mm_cvtps_pd(_mm_movehl_ps(v, v))] }
            }

            #[inline(always)]
            unsafe fn narrow_f64(v: [__m128d; 2]) -> __m128 {
                unsafe { _mm_movelh_ps(_mm_cvtpd_ps(v[0]), _mm_cvtpd_ps(v[1])) }
            }

            #[inline(always)]
            unsafe fn load_f64(p: *const f64) -> __m128d {
                unsafe { _mm_loadu_pd(p) }
            }

            #[inline(always)]
            unsafe fn store_f64(p: *mut f64, v: __m128d) {
                unsafe { _mm_storeu_pd(p, v) }
            }

            #[inline(always)]
            unsafe fn splat_f64(v: f64) -> __m128d {
                unsafe { _mm_set1_pd(v) }
            }

            #[inline(always)]
            unsafe fn add_f64(a: __m128d, b: __m128d) -> __m128d {
                unsafe { _mm_add_pd(a, b) }
            }

            #[inline(always)]
            unsafe fn sub_f64(a: __m128d, b: __m128d) -> __m128d {
                unsafe { _mm_sub_pd(a, b) }
            }

            #[inline(always)]
            unsafe fn mul_f64(a: __m128d, b: __m128d) -> __m128d {
                unsafe { _mm_mul_pd(a, b) }
            }

            #[cfg(feature = "nightly_f16")]
            #[inline(always)]
            unsafe fn load_f16(p: *const f16) -> __m128 {
                // the kernels check `F16` when they are made
                if $f16 {
                    unsafe { _mm_cvtph_ps(_mm_loadu_si64(p.cast())) }
                } else {
                    unreachable!()
                }
            }

            #[cfg(feature = "nightly_f16")]
            #[inline(always)]
            unsafe fn store_f16(p: *mut f16, v: __m128) {
                if $f16 {
                    unsafe {
                        _mm_storeu_si64(p.cast(), _mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v))
                    }
                }
            }
        }
    };
}

sse_row_simd!(
    /// SSE4.1 alone.
    Sse41, "sse4.1", fma: false, f16: false
);
sse_row_simd!(
    /// SSE4.1 with fused multiply-add.
    Sse41Fma, "sse4.1,fma", fma: true, f16: false
);
#[cfg(feature = "nightly_f16")]
sse_row_simd!(
    /// SSE4.1 with the f16 conversions.
    Sse41F16c, "sse4.1,f16c", fma: false, f16: true
);
