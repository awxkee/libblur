// Copyright (c) Radzivon Bartoshyk 04/2026. All rights reserved.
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

use crate::EdgeMode;
use crate::edge_mode::clamp_edge;
use crate::fast_gaussian_next::{U16_SIGNED_RADIUS, U16_UNSIGNED_RADIUS};
use crate::fast_gaussian_next_rows::ClampedStart;
use crate::neon::{load_u8_s32_fast, load_u16_s32_fast, store_u8x8_m4, store_u16x4};
use crate::reciprocal::{FULL, SHORT, SHORT_UNSHIFTED, SumDivider, UNSIGNED};
use crate::unsafe_slice::UnsafeSlice;
use std::arch::aarch64::*;

trait Sample: Copy {
    unsafe fn load<const CN: usize>(p: *const Self) -> int32x4_t;
    unsafe fn store<const CN: usize>(p: *mut Self, value: uint16x4_t);
}

impl Sample for u16 {
    #[inline(always)]
    unsafe fn load<const CN: usize>(p: *const Self) -> int32x4_t {
        unsafe { load_u16_s32_fast::<CN>(p) }
    }

    #[inline(always)]
    unsafe fn store<const CN: usize>(p: *mut Self, value: uint16x4_t) {
        unsafe { store_u16x4::<CN>(p, value) }
    }
}

impl Sample for u8 {
    #[inline(always)]
    unsafe fn load<const CN: usize>(p: *const Self) -> int32x4_t {
        unsafe { load_u8_s32_fast::<CN>(p) }
    }

    #[inline(always)]
    unsafe fn store<const CN: usize>(p: *mut Self, value: uint16x4_t) {
        unsafe { store_u8x8_m4::<CN>(p, vmovn_u16(vcombine_u16(value, value))) }
    }
}

trait Sum: Copy {
    type Scale: Copy;
    fn setup(radius: u32) -> (Self::Scale, i32);
    unsafe fn seed(initial: i32, p: int32x4_t, weight: i32) -> Self;
    unsafe fn add(&mut self, der: int32x4_t);
    unsafe fn output(self, scale: Self::Scale) -> uint16x4_t;
}

#[derive(Clone, Copy)]
struct Narrow<const FORM: u8>(int32x4_t);

impl<const FORM: u8> Sum for Narrow<FORM> {
    type Scale = SumDivider;
    fn setup(radius: u32) -> (Self::Scale, i32) {
        SumDivider::for_cube(radius, 65535)
    }

    #[inline(always)]
    unsafe fn seed(initial: i32, p: int32x4_t, weight: i32) -> Self {
        unsafe { Self(vmlaq_n_s32(vdupq_n_s32(initial), p, weight)) }
    }

    #[inline(always)]
    unsafe fn add(&mut self, der: int32x4_t) {
        unsafe { self.0 = vaddq_s32(self.0, der) }
    }

    #[inline(always)]
    unsafe fn output(self, scale: Self::Scale) -> uint16x4_t {
        unsafe { vqmovun_s32(crate::neon::vdivq_s32::<FORM>(self.0, scale)) }
    }
}

#[derive(Clone, Copy)]
struct Wide {
    lo: int64x2_t,
    hi: int64x2_t,
}

impl Sum for Wide {
    type Scale = f64;
    fn setup(radius: u32) -> (Self::Scale, i32) {
        (1. / (radius * radius * radius) as f64, 0)
    }

    #[inline(always)]
    unsafe fn seed(_: i32, p: int32x4_t, weight: i32) -> Self {
        unsafe {
            Self {
                lo: vmull_n_s32(vget_low_s32(p), weight),
                hi: vmull_high_n_s32(p, weight),
            }
        }
    }

    #[inline(always)]
    unsafe fn add(&mut self, der: int32x4_t) {
        unsafe {
            self.lo = vaddw_s32(self.lo, vget_low_s32(der));
            self.hi = vaddw_high_s32(self.hi, der);
        }
    }

    #[inline(always)]
    unsafe fn output(self, scale: f64) -> uint16x4_t {
        unsafe {
            // A quarter unit in the numerator puts exact halves above
            // the rounding boundary, and all other values stay on their
            // original side by at least 0.25/r³, well beyond f64 error.
            let bias = vdupq_n_f64(0.25 * scale);
            let lo = vcvtaq_u64_f64(vfmaq_n_f64(bias, vcvtq_f64_s64(self.lo), scale));
            let hi = vcvtaq_u64_f64(vfmaq_n_f64(bias, vcvtq_f64_s64(self.hi), scale));
            vmovn_u32(vuzp1q_u32(
                vreinterpretq_u32_u64(lo),
                vreinterpretq_u32_u64(hi),
            ))
        }
    }
}

// The derivative is a difference of two double-box sums. Its magnitude
// is bounded by max_sample * r², below 2^31 for both u16 at 152 and u8
// at 280. Only the final sum needs wider lanes at large radii.
#[derive(Clone, Copy)]
struct State<S: Sum> {
    dif: int32x4_t,
    der: int32x4_t,
    sum: S,
}

impl<S: Sum> State<S> {
    #[inline(always)]
    unsafe fn advance(&mut self, change: int32x4_t) {
        unsafe {
            self.dif = vaddq_s32(self.dif, change);
            self.der = vaddq_s32(self.der, self.dif);
            self.sum.add(self.der);
        }
    }
}

pub(crate) fn fgn_horizontal_pass_neon_u16<const CN: usize>(
    bytes: &UnsafeSlice<u16>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    debug_assert!((2..=152).contains(&radius));
    let run = if radius > U16_UNSIGNED_RADIUS {
        horizontal::<u16, Wide, CN>
    } else if radius > U16_SIGNED_RADIUS {
        horizontal::<u16, Narrow<UNSIGNED>, CN>
    } else {
        let by = SumDivider::for_cube(radius, 65535).0;
        if by.has_high && by.high_shift == 0 {
            horizontal::<u16, Narrow<SHORT_UNSHIFTED>, CN>
        } else if by.has_high {
            horizontal::<u16, Narrow<SHORT>, CN>
        } else {
            horizontal::<u16, Narrow<FULL>, CN>
        }
    };
    run(
        bytes,
        stride,
        width,
        radius,
        start,
        height.min(end),
        edge_mode,
    );
}

pub(crate) fn fgn_horizontal_pass_neon_u8_large_r<const CN: usize>(
    bytes: &UnsafeSlice<u8>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    debug_assert!((2..=280).contains(&radius));
    horizontal::<u8, Wide, CN>(
        bytes,
        stride,
        width,
        radius,
        start,
        height.min(end),
        edge_mode,
    );
}

fn horizontal<T: Sample, S: Sum, const CN: usize>(
    bytes: &UnsafeSlice<T>,
    stride: u32,
    width: u32,
    radius: u32,
    start: u32,
    end: u32,
    mode: EdgeMode,
) {
    if start >= end || width == 0 {
        return;
    }
    const GROUP: usize = 4;
    let from = start as usize;
    let to = end as usize;
    let mid = from + (to - from) / GROUP * GROUP;
    // SAFETY: the group and remainder each own their complete rows.
    unsafe {
        groups::<T, S, CN, GROUP>(bytes, stride, width, radius, from, mid, mode);
        groups::<T, S, CN, 1>(bytes, stride, width, radius, mid, to, mode);
    }
}

/// The ring starts at the first entering sample, 3r steps before output
/// zero. Its three taps are r, 2r and 3r steps behind the entering sample.
#[target_feature(enable = "neon")]
unsafe fn groups<T: Sample, S: Sum, const CN: usize, const ROWS: usize>(
    bytes: &UnsafeSlice<T>,
    stride: u32,
    width: u32,
    radius: u32,
    from: usize,
    to: usize,
    mode: EdgeMode,
) {
    if from == to {
        return;
    }
    let (r, w) = (radius as usize, width as usize);
    let ahead = 3 * r / 2;
    let slots = (3 * r).next_power_of_two();
    let mask = slots - 1;
    let (scale, initial) = S::setup(radius);
    let clamped = ClampedStart::new(r as i64, mode);
    let zero = vdupq_n_s32(0);
    // Small rings fit on the worker stack. Keep them private even if
    // adjacent heap allocations would share a cache line across workers.
    let mut local = [[zero; ROWS]; 128];
    let mut allocated;
    let ring = if slots <= local.len() {
        &mut local[..slots]
    } else {
        allocated = vec![[zero; ROWS]; slots];
        &mut allocated[..]
    };
    unsafe {
        for y in (from..to).step_by(ROWS) {
            let rows: [*mut T; ROWS] =
                std::array::from_fn(|k| bytes.get_ptr((y + k) * stride as usize));
            let mut state = [State {
                dif: zero,
                der: zero,
                sum: S::seed(initial, zero, 0),
            }; ROWS];
            let mut begin = 0;
            if let Some(seed) = clamped {
                let first: [int32x4_t; ROWS] = rows.map(|p| T::load::<CN>(p));
                ring[..seed.steps].fill(first);
                begin = seed.steps;
                for k in 0..ROWS {
                    let p = first[k];
                    state[k] = State {
                        dif: vmulq_n_s32(p, seed.dif),
                        der: vmulq_n_s32(p, seed.der),
                        sum: S::seed(initial, p, seed.sum),
                    };
                }
            }
            for i in begin..3 * r {
                let index = clamp_edge!(mode, (i + ahead) as i64 - 3 * r as i64, 0, w as i64);
                for k in 0..ROWS {
                    let p = T::load::<CN>(rows[k].add(index * CN));
                    let mut change = p;
                    if i >= r {
                        let a = ring.get_unchecked(i - r)[k];
                        let c = if i >= 2 * r {
                            ring.get_unchecked(i - 2 * r)[k]
                        } else {
                            zero
                        };
                        change = vmlaq_n_s32(p, vsubq_s32(c, a), 3);
                    }
                    state[k].advance(change);
                    ring.get_unchecked_mut(i)[k] = p;
                }
            }
            macro_rules! step {
                ($x:expr, $index:expr, $wide:expr) => {{
                    let x = $x;
                    let index = $index;
                    for k in 0..ROWS {
                        let dst = rows[k].add(x * CN);
                        let src = rows[k].add(index * CN);
                        let output = state[k].sum.output(scale);
                        let p = if $wide && CN == 3 {
                            T::store::<4>(dst, output);
                            T::load::<4>(src)
                        } else {
                            T::store::<CN>(dst, output);
                            T::load::<CN>(src)
                        };
                        let behind = ring.get_unchecked(x & mask)[k];
                        let center = ring.get_unchecked((x + r) & mask)[k];
                        let front = ring.get_unchecked((x + 2 * r) & mask)[k];
                        let change = vmlaq_n_s32(vsubq_s32(p, behind), vsubq_s32(center, front), 3);
                        state[k].advance(change);
                        ring.get_unchecked_mut((x + 3 * r) & mask)[k] = p;
                    }
                }};
            }

            // A wide RGB store also touches the next pixel's first sample.
            // It has already entered the ring, and the new input lies ahead.
            let inner = w.saturating_sub(ahead + 1);
            for x in 0..inner {
                step!(x, x + ahead, true);
            }
            for x in inner..w {
                step!(x, clamp_edge!(mode, (x + ahead) as i64, 0, w as i64), false);
            }
        }
    }
}
