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
use std::arch::aarch64::*;

/// [RowSimd] on NEON, which every aarch64 CPU has.
#[derive(Clone, Copy)]
pub(crate) struct Neon;

impl RowSimd for Neon {
    const LANES: usize = 4;
    const FMA: bool = true;
    const F16: bool = true;
    type U8 = uint8x16_t;
    type U16 = uint16x8_t;
    type I16 = int16x8_t;
    type I32 = int32x4_t;
    type F32 = float32x4_t;
    type F64 = float64x2_t;

    #[inline(always)]
    unsafe fn run<R>(f: impl FnOnce() -> R) -> R {
        f()
    }

    #[inline(always)]
    unsafe fn load_u8(p: *const u8) -> uint8x16_t {
        unsafe { vld1q_u8(p) }
    }

    #[inline(always)]
    unsafe fn store_u8(p: *mut u8, v: uint8x16_t) {
        unsafe { vst1q_u8(p, v) }
    }

    #[inline(always)]
    unsafe fn narrow_u8(v: [int32x4_t; 4]) -> uint8x16_t {
        unsafe {
            let lo = vcombine_u16(vqmovun_s32(v[0]), vqmovun_s32(v[1]));
            let hi = vcombine_u16(vqmovun_s32(v[2]), vqmovun_s32(v[3]));
            vcombine_u8(vqmovn_u16(lo), vqmovn_u16(hi))
        }
    }

    #[inline(always)]
    unsafe fn load_i16(p: *const i16) -> int16x8_t {
        unsafe { vld1q_s16(p) }
    }

    #[inline(always)]
    unsafe fn store_i16(p: *mut i16, v: int16x8_t) {
        unsafe { vst1q_s16(p, v) }
    }

    #[inline(always)]
    unsafe fn add_i16(a: int16x8_t, b: int16x8_t) -> int16x8_t {
        unsafe { vaddq_s16(a, b) }
    }

    #[inline(always)]
    unsafe fn widen_u8_i16(v: uint8x16_t) -> [int16x8_t; 2] {
        unsafe {
            [
                vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v))),
                vreinterpretq_s16_u16(vmovl_high_u8(v)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn diff_u8(a: uint8x16_t, b: uint8x16_t) -> [int16x8_t; 2] {
        unsafe {
            [
                vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(a), vget_low_u8(b))),
                vreinterpretq_s16_u16(vsubl_high_u8(a, b)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn sub_u8_i16(acc: [int16x8_t; 2], v: uint8x16_t) -> [int16x8_t; 2] {
        unsafe {
            [
                vreinterpretq_s16_u16(vsubw_u8(vreinterpretq_u16_s16(acc[0]), vget_low_u8(v))),
                vreinterpretq_s16_u16(vsubw_high_u8(vreinterpretq_u16_s16(acc[1]), v)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn add_u8_i16(acc: [int16x8_t; 2], v: uint8x16_t) -> [int16x8_t; 2] {
        unsafe {
            [
                vreinterpretq_s16_u16(vaddw_u8(vreinterpretq_u16_s16(acc[0]), vget_low_u8(v))),
                vreinterpretq_s16_u16(vaddw_high_u8(vreinterpretq_u16_s16(acc[1]), v)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn sub_2u8_i16(acc: [int16x8_t; 2], v: uint8x16_t) -> [int16x8_t; 2] {
        unsafe {
            [
                vsubq_s16(
                    acc[0],
                    vreinterpretq_s16_u16(vshll_n_u8::<1>(vget_low_u8(v))),
                ),
                vsubq_s16(acc[1], vreinterpretq_s16_u16(vshll_high_n_u8::<1>(v))),
            ]
        }
    }

    #[inline(always)]
    unsafe fn add_i16_i32(acc: [int32x4_t; 4], v: [int16x8_t; 2]) -> [int32x4_t; 4] {
        unsafe {
            [
                vaddw_s16(acc[0], vget_low_s16(v[0])),
                vaddw_high_s16(acc[1], v[0]),
                vaddw_s16(acc[2], vget_low_s16(v[1])),
                vaddw_high_s16(acc[3], v[1]),
            ]
        }
    }

    #[inline(always)]
    unsafe fn load_u16(p: *const u16) -> uint16x8_t {
        unsafe { vld1q_u16(p) }
    }

    #[inline(always)]
    unsafe fn store_u16(p: *mut u16, v: uint16x8_t) {
        unsafe { vst1q_u16(p, v) }
    }

    #[inline(always)]
    unsafe fn widen_u16(v: uint16x8_t) -> [int32x4_t; 2] {
        unsafe {
            [
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v))),
                vreinterpretq_s32_u32(vmovl_high_u16(v)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn diff_u16(a: uint16x8_t, b: uint16x8_t) -> [int32x4_t; 2] {
        unsafe {
            [
                vreinterpretq_s32_u32(vsubl_u16(vget_low_u16(a), vget_low_u16(b))),
                vreinterpretq_s32_u32(vsubl_high_u16(a, b)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn add_u16_i32(acc: [int32x4_t; 2], v: uint16x8_t) -> [int32x4_t; 2] {
        unsafe {
            [
                vreinterpretq_s32_u32(vaddw_u16(vreinterpretq_u32_s32(acc[0]), vget_low_u16(v))),
                vreinterpretq_s32_u32(vaddw_high_u16(vreinterpretq_u32_s32(acc[1]), v)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn sub_u16_i32(acc: [int32x4_t; 2], v: uint16x8_t) -> [int32x4_t; 2] {
        unsafe {
            [
                vreinterpretq_s32_u32(vsubw_u16(vreinterpretq_u32_s32(acc[0]), vget_low_u16(v))),
                vreinterpretq_s32_u32(vsubw_high_u16(vreinterpretq_u32_s32(acc[1]), v)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn narrow_u16(v: [int32x4_t; 2]) -> uint16x8_t {
        unsafe { vcombine_u16(vqmovun_s32(v[0]), vqmovun_s32(v[1])) }
    }

    #[inline(always)]
    unsafe fn load_i32(p: *const i32) -> int32x4_t {
        unsafe { vld1q_s32(p) }
    }

    #[inline(always)]
    unsafe fn store_i32(p: *mut i32, v: int32x4_t) {
        unsafe { vst1q_s32(p, v) }
    }

    #[inline(always)]
    unsafe fn add_i32(a: int32x4_t, b: int32x4_t) -> int32x4_t {
        unsafe { vaddq_s32(a, b) }
    }

    #[inline(always)]
    unsafe fn div_i32<const FORM: u8>(
        v: int32x4_t,
        by: crate::reciprocal::SumDivider,
    ) -> int32x4_t {
        unsafe { crate::neon::vdivq_s32::<FORM>(v, by) }
    }

    #[inline(always)]
    fn divides_by(by: &crate::reciprocal::SumDivider, form: u8) -> bool {
        use crate::reciprocal::{FULL, SHORT, UNSIGNED};
        matches!(form, FULL | UNSIGNED) || (by.has_high && (form == SHORT || by.high_shift == 0))
    }

    #[inline(always)]
    unsafe fn load_f32(p: *const f32) -> float32x4_t {
        unsafe { vld1q_f32(p) }
    }

    #[inline(always)]
    unsafe fn store_f32(p: *mut f32, v: float32x4_t) {
        unsafe { vst1q_f32(p, v) }
    }

    #[inline(always)]
    unsafe fn splat_f32(v: f32) -> float32x4_t {
        unsafe { vdupq_n_f32(v) }
    }

    #[inline(always)]
    unsafe fn add_f32(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        unsafe { vaddq_f32(a, b) }
    }

    #[inline(always)]
    unsafe fn sub_f32(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        unsafe { vsubq_f32(a, b) }
    }

    #[inline(always)]
    unsafe fn mul_f32(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        unsafe { vmulq_f32(a, b) }
    }

    #[inline(always)]
    unsafe fn fma_f32(a: float32x4_t, b: float32x4_t, c: float32x4_t) -> float32x4_t {
        unsafe { vfmaq_f32(c, a, b) }
    }

    #[inline(always)]
    unsafe fn widen_f32(v: float32x4_t) -> [float64x2_t; 2] {
        unsafe { [vcvt_f64_f32(vget_low_f32(v)), vcvt_high_f64_f32(v)] }
    }

    #[inline(always)]
    unsafe fn narrow_f64(v: [float64x2_t; 2]) -> float32x4_t {
        unsafe { vcvt_high_f32_f64(vcvt_f32_f64(v[0]), v[1]) }
    }

    #[inline(always)]
    unsafe fn load_f64(p: *const f64) -> float64x2_t {
        unsafe { vld1q_f64(p) }
    }

    #[inline(always)]
    unsafe fn store_f64(p: *mut f64, v: float64x2_t) {
        unsafe { vst1q_f64(p, v) }
    }

    #[inline(always)]
    unsafe fn splat_f64(v: f64) -> float64x2_t {
        unsafe { vdupq_n_f64(v) }
    }

    #[inline(always)]
    unsafe fn add_f64(a: float64x2_t, b: float64x2_t) -> float64x2_t {
        unsafe { vaddq_f64(a, b) }
    }

    #[inline(always)]
    unsafe fn sub_f64(a: float64x2_t, b: float64x2_t) -> float64x2_t {
        unsafe { vsubq_f64(a, b) }
    }

    #[inline(always)]
    unsafe fn mul_f64(a: float64x2_t, b: float64x2_t) -> float64x2_t {
        unsafe { vmulq_f64(a, b) }
    }

    #[cfg(feature = "nightly_f16")]
    #[inline(always)]
    unsafe fn load_f16(p: *const f16) -> float32x4_t {
        unsafe { crate::neon::load_f32_f16::<4>(p) }
    }

    #[cfg(feature = "nightly_f16")]
    #[inline(always)]
    unsafe fn store_f16(p: *mut f16, v: float32x4_t) {
        unsafe { crate::neon::store_f32_f16::<4>(p, v) }
    }
}

impl RowSimdLarge for Neon {
    type I64 = int64x2_t;

    #[inline(always)]
    unsafe fn load_i64(p: *const i64) -> [int64x2_t; 2] {
        unsafe { [vld1q_s64(p), vld1q_s64(p.add(2))] }
    }

    #[inline(always)]
    unsafe fn store_i64(p: *mut i64, v: [int64x2_t; 2]) {
        unsafe {
            vst1q_s64(p, v[0]);
            vst1q_s64(p.add(2), v[1]);
        }
    }

    #[inline(always)]
    unsafe fn add_i32_i64(acc: [int64x2_t; 2], v: int32x4_t) -> [int64x2_t; 2] {
        unsafe {
            [
                vaddq_s64(acc[0], vmovl_s32(vget_low_s32(v))),
                vaddq_s64(acc[1], vmovl_high_s32(v)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn div_i64(v: [int64x2_t; 2], quarter: f64) -> int32x4_t {
        unsafe {
            // 4 * v + 1: the shift leaves the one of the first operand
            let one = vdupq_n_s64(1);
            let (lo, hi) = (vsliq_n_s64::<2>(one, v[0]), vsliq_n_s64::<2>(one, v[1]));
            let lo = vcvtaq_s64_f64(vmulq_n_f64(vcvtq_f64_s64(lo), quarter));
            let hi = vcvtaq_s64_f64(vmulq_n_f64(vcvtq_f64_s64(hi), quarter));
            vreinterpretq_s32_u32(vcombine_u32(vqmovun_s64(lo), vqmovun_s64(hi)))
        }
    }
}
