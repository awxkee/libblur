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
#[cfg(feature = "rdm")]
use crate::row_simd::Finish;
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
    unsafe fn scale_i32(v: int32x4_t, scale: f32) -> int32x4_t {
        unsafe { vcvtaq_s32_f32(vmulq_n_f32(vcvtq_f32_s32(v), scale)) }
    }

    #[inline(always)]
    unsafe fn trunc_scale_i32(v: int32x4_t, scale: f32) -> int32x4_t {
        unsafe { vcvtq_s32_f32(vmulq_n_f32(vcvtq_f32_s32(v), scale)) }
    }

    #[inline(always)]
    unsafe fn mul_i32_n(v: int32x4_t, n: i32) -> int32x4_t {
        unsafe { vmulq_n_s32(v, n) }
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
    unsafe fn neg_f32(a: float32x4_t) -> float32x4_t {
        unsafe { vnegq_f32(a) }
    }

    #[inline(always)]
    unsafe fn fma_f32(a: float32x4_t, b: float32x4_t, c: float32x4_t) -> float32x4_t {
        unsafe { vfmaq_f32(c, a, b) }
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
    unsafe fn add_i64(a: [int64x2_t; 2], b: [int64x2_t; 2]) -> [int64x2_t; 2] {
        unsafe { [vaddq_s64(a[0], b[0]), vaddq_s64(a[1], b[1])] }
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
    unsafe fn scale_i64(v: [int64x2_t; 2], scale: f64) -> int32x4_t {
        unsafe {
            let lo = vcvtaq_s64_f64(vmulq_n_f64(vcvtq_f64_s64(v[0]), scale));
            let hi = vcvtaq_s64_f64(vmulq_n_f64(vcvtq_f64_s64(v[1]), scale));
            vreinterpretq_s32_u32(vcombine_u32(vqmovun_s64(lo), vqmovun_s64(hi)))
        }
    }
}

/// A rounding Q0.31 multiply by `1 / radius^POWER`.
#[cfg(feature = "rdm")]
#[derive(Clone, Copy)]
pub(crate) struct Q31<const POWER: u32> {
    scale: i32,
}

#[cfg(feature = "rdm")]
impl<const POWER: u32> Finish<Neon> for Q31<POWER> {
    fn new(radius: u32) -> Self {
        const Q: f64 = ((1i64 << 31i64) - 1) as f64;
        let radius = radius as f64;
        let weight = if POWER == 2 {
            radius * radius
        } else {
            radius * radius * radius
        };
        Q31 {
            scale: (Q / weight) as i32,
        }
    }

    #[inline(always)]
    unsafe fn apply(self, sum: int32x4_t) -> int32x4_t {
        unsafe { vqrdmulhq_s32(sum, vdupq_n_s32(self.scale)) }
    }
}
