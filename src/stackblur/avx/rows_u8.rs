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
use crate::stackblur::rows::{Lines, RowsKernel};
use std::arch::x86_64::*;

/// Row-by-row vertical pass for u8, thirty-two columns at a time.
///
/// The stack keeps the raw pixels and `sums` is 32-bit. `sum_in` and `sum_out`
/// only ever reach `sums` as their difference, so that difference is the state:
/// with `diff = sum_in - sum_out` a step is
///
/// ```text
/// sums += diff + entering
/// diff += entering + leaving - 2 * center
/// ```
///
/// `sum_in` holds `radius` rows before a row enters and `sum_out` holds
/// `radius + 1`, so `diff + entering` is within `255 * (radius + 1)` either
/// way: 16-bit up to a radius of 127 and 32-bit past it. Integer sums are exact, so this gives the sums of
/// the column loops, and a sum becomes a pixel as it does there: a float
/// multiply, rounded to nearest even.
///
/// The wider values of a block are kept in the order the per-lane unpacks
/// give, which the per-lane packs undo. The state starts on a cache line and
/// is read and written with aligned moves.
pub(crate) struct AvxRowsU8 {
    radius: u32,
    scale: f32,
    sums: Lines<i32>,
    /// i16 when narrow, i32 when not.
    diff: Lines<i32>,
    stack: Lines<u8>,
}

/// Largest radius whose `diff + entering` fits 16 bits.
const NARROW_RADIUS: u32 = 127;

#[inline(always)]
unsafe fn load4(p: *const i32) -> [__m256i; 4] {
    unsafe {
        [
            _mm256_load_si256(p.cast()),
            _mm256_load_si256(p.add(8).cast()),
            _mm256_load_si256(p.add(16).cast()),
            _mm256_load_si256(p.add(24).cast()),
        ]
    }
}

#[inline(always)]
unsafe fn store4(p: *mut i32, v: [__m256i; 4]) {
    unsafe {
        _mm256_store_si256(p.cast(), v[0]);
        _mm256_store_si256(p.add(8).cast(), v[1]);
        _mm256_store_si256(p.add(16).cast(), v[2]);
        _mm256_store_si256(p.add(24).cast(), v[3]);
    }
}

/// Bytes to 16 bits, low and high half of each lane.
#[inline(always)]
unsafe fn widen16(px: __m256i) -> [__m256i; 2] {
    unsafe {
        let z = _mm256_setzero_si256();
        [_mm256_unpacklo_epi8(px, z), _mm256_unpackhi_epi8(px, z)]
    }
}

/// Two vectors of unsigned 16 bits to four of 32.
#[inline(always)]
unsafe fn widen32(v: [__m256i; 2]) -> [__m256i; 4] {
    unsafe {
        let z = _mm256_setzero_si256();
        [
            _mm256_unpacklo_epi16(v[0], z),
            _mm256_unpackhi_epi16(v[0], z),
            _mm256_unpacklo_epi16(v[1], z),
            _mm256_unpackhi_epi16(v[1], z),
        ]
    }
}

/// Two vectors of signed 16 bits to four of 32.
#[inline(always)]
unsafe fn extend32(v: [__m256i; 2]) -> [__m256i; 4] {
    unsafe {
        let s0 = _mm256_srai_epi16::<15>(v[0]);
        let s1 = _mm256_srai_epi16::<15>(v[1]);
        [
            _mm256_unpacklo_epi16(v[0], s0),
            _mm256_unpackhi_epi16(v[0], s0),
            _mm256_unpacklo_epi16(v[1], s1),
            _mm256_unpackhi_epi16(v[1], s1),
        ]
    }
}

/// `acc + entering + leaving - 2 * center` in wrapping 16-bit, per half.
#[inline(always)]
unsafe fn slide(
    acc: [__m256i; 2],
    entering: [__m256i; 2],
    leaving: [__m256i; 2],
    center: [__m256i; 2],
) -> [__m256i; 2] {
    unsafe {
        [
            _mm256_sub_epi16(
                _mm256_add_epi16(_mm256_add_epi16(acc[0], entering[0]), leaving[0]),
                _mm256_slli_epi16::<1>(center[0]),
            ),
            _mm256_sub_epi16(
                _mm256_add_epi16(_mm256_add_epi16(acc[1], entering[1]), leaving[1]),
                _mm256_slli_epi16::<1>(center[1]),
            ),
        ]
    }
}

#[inline(always)]
fn to_pixels(s: [__m256i; 4], scale: __m256) -> __m256i {
    unsafe {
        let v0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(s[0]), scale));
        let v1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(s[1]), scale));
        let v2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(s[2]), scale));
        let v3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(s[3]), scale));
        _mm256_packus_epi16(_mm256_packus_epi32(v0, v1), _mm256_packus_epi32(v2, v3))
    }
}

#[target_feature(enable = "avx2")]
unsafe fn first(k: &mut AvxRowsU8, row: *const u8, n: usize) {
    unsafe {
        let radius = k.radius;
        let narrow = radius <= NARROW_RADIUS;
        let sums = k.sums.as_mut_ptr();
        let diff = k.diff.as_mut_ptr();
        let stack = k.stack.as_mut_ptr();
        // sum of the weights 1..=radius + 1
        let w0 = _mm256_set1_epi32(((radius + 1) * (radius + 2) / 2) as i32);
        // sum_out starts as radius + 1 times the row, sum_in as nothing
        let out = -(radius as i32 + 1);
        let mut c = 0usize;
        while c < n {
            let px = _mm256_loadu_si256(row.add(c).cast());
            for i in 0..=radius as usize {
                _mm256_store_si256(stack.add(i * n + c).cast(), px);
            }
            let px16 = widen16(px);
            let px32 = widen32(px16);
            store4(
                sums.add(c),
                [
                    _mm256_mullo_epi32(px32[0], w0),
                    _mm256_mullo_epi32(px32[1], w0),
                    _mm256_mullo_epi32(px32[2], w0),
                    _mm256_mullo_epi32(px32[3], w0),
                ],
            );
            if narrow {
                let diff = diff as *mut i16;
                let w = _mm256_set1_epi16(out as i16);
                _mm256_store_si256(diff.add(c).cast(), _mm256_mullo_epi16(px16[0], w));
                _mm256_store_si256(diff.add(c + 16).cast(), _mm256_mullo_epi16(px16[1], w));
            } else {
                let w = _mm256_set1_epi32(out);
                store4(
                    diff.add(c),
                    [
                        _mm256_mullo_epi32(px32[0], w),
                        _mm256_mullo_epi32(px32[1], w),
                        _mm256_mullo_epi32(px32[2], w),
                        _mm256_mullo_epi32(px32[3], w),
                    ],
                );
            }
            c += 32;
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn lead(k: &mut AvxRowsU8, i: u32, row: *const u8, n: usize) {
    unsafe {
        let narrow = k.radius <= NARROW_RADIUS;
        let sums = k.sums.as_mut_ptr();
        let diff = k.diff.as_mut_ptr();
        let weight = _mm256_set1_epi32((k.radius + 1 - i) as i32);
        let mut c = 0usize;
        while c < n {
            let px16 = widen16(_mm256_loadu_si256(row.add(c).cast()));
            let px32 = widen32(px16);
            let s = load4(sums.add(c));
            store4(
                sums.add(c),
                [
                    _mm256_add_epi32(s[0], _mm256_mullo_epi32(px32[0], weight)),
                    _mm256_add_epi32(s[1], _mm256_mullo_epi32(px32[1], weight)),
                    _mm256_add_epi32(s[2], _mm256_mullo_epi32(px32[2], weight)),
                    _mm256_add_epi32(s[3], _mm256_mullo_epi32(px32[3], weight)),
                ],
            );
            if narrow {
                let diff = diff as *mut i16;
                let lo = _mm256_load_si256(diff.add(c).cast());
                let hi = _mm256_load_si256(diff.add(c + 16).cast());
                _mm256_store_si256(diff.add(c).cast(), _mm256_add_epi16(lo, px16[0]));
                _mm256_store_si256(diff.add(c + 16).cast(), _mm256_add_epi16(hi, px16[1]));
            } else {
                let d = load4(diff.add(c));
                store4(
                    diff.add(c),
                    [
                        _mm256_add_epi32(d[0], px32[0]),
                        _mm256_add_epi32(d[1], px32[1]),
                        _mm256_add_epi32(d[2], px32[2]),
                        _mm256_add_epi32(d[3], px32[3]),
                    ],
                );
            }
            c += 32;
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn step(
    k: &mut AvxRowsU8,
    dst: *mut u8,
    next: *const u8,
    src: *const u8,
    slot: usize,
    n: usize,
) {
    unsafe {
        let scale = _mm256_set1_ps(k.scale);
        let sums = k.sums.as_mut_ptr();
        let slot = k.stack.as_mut_ptr().add(slot * n);
        if k.radius <= NARROW_RADIUS {
            let diff = k.diff.as_mut_ptr() as *mut i16;
            let mut c = 0usize;
            while c < n {
                let mut s = load4(sums.add(c));
                _mm256_storeu_si256(dst.add(c).cast(), to_pixels(s, scale));

                let entering = widen16(_mm256_loadu_si256(src.add(c).cast()));
                let leaving = widen16(_mm256_load_si256(slot.add(c).cast()));
                let center = _mm256_loadu_si256(next.add(c).cast());
                _mm256_store_si256(slot.add(c).cast(), center);
                let center = widen16(center);

                let d = [
                    _mm256_load_si256(diff.add(c).cast()),
                    _mm256_load_si256(diff.add(c + 16).cast()),
                ];
                // diff + entering
                let t = extend32([
                    _mm256_add_epi16(d[0], entering[0]),
                    _mm256_add_epi16(d[1], entering[1]),
                ]);
                s[0] = _mm256_add_epi32(s[0], t[0]);
                s[1] = _mm256_add_epi32(s[1], t[1]);
                s[2] = _mm256_add_epi32(s[2], t[2]);
                s[3] = _mm256_add_epi32(s[3], t[3]);
                let d = slide(d, entering, leaving, center);

                store4(sums.add(c), s);
                _mm256_store_si256(diff.add(c).cast(), d[0]);
                _mm256_store_si256(diff.add(c + 16).cast(), d[1]);
                c += 32;
            }
        } else {
            let diff = k.diff.as_mut_ptr();
            let z = _mm256_setzero_si256();
            let mut c = 0usize;
            while c < n {
                let mut s = load4(sums.add(c));
                _mm256_storeu_si256(dst.add(c).cast(), to_pixels(s, scale));

                let entering = widen16(_mm256_loadu_si256(src.add(c).cast()));
                let leaving = widen16(_mm256_load_si256(slot.add(c).cast()));
                let center = _mm256_loadu_si256(next.add(c).cast());
                _mm256_store_si256(slot.add(c).cast(), center);
                let center = widen16(center);

                let mut d = load4(diff.add(c));
                let px32 = widen32(entering);
                // entering + leaving - 2 * center, within 510 either way
                let change = extend32(slide([z; 2], entering, leaving, center));
                for j in 0..4 {
                    s[j] = _mm256_add_epi32(_mm256_add_epi32(s[j], d[j]), px32[j]);
                    d[j] = _mm256_add_epi32(d[j], change[j]);
                }

                store4(sums.add(c), s);
                store4(diff.add(c), d);
                c += 32;
            }
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn last(k: &mut AvxRowsU8, dst: *mut u8, n: usize) {
    unsafe {
        let scale = _mm256_set1_ps(k.scale);
        let sums = k.sums.as_ptr();
        let mut c = 0usize;
        while c < n {
            _mm256_storeu_si256(dst.add(c).cast(), to_pixels(load4(sums.add(c)), scale));
            c += 32;
        }
    }
}

/// Only for a CPU with AVX2.
impl RowsKernel<u8> for AvxRowsU8 {
    const BLOCK: usize = 32;

    fn state_per_element(radius: u32) -> usize {
        let diff = if radius <= NARROW_RADIUS { 2 } else { 4 };
        4 + diff + radius as usize + 1
    }

    fn new(radius: u32, n: usize) -> Self {
        AvxRowsU8 {
            radius,
            scale: 1. / ((radius as f32 + 1.) * (radius as f32 + 1.)),
            sums: Lines::zeroed(n),
            // i16 pairs share the i32 storage when narrow
            diff: Lines::zeroed(if radius <= NARROW_RADIUS { n / 2 } else { n }),
            stack: Lines::zeroed(crate::util::state_len(n, radius as usize + 1)),
        }
    }

    unsafe fn first(&mut self, row: *const u8, n: usize) {
        unsafe { first(self, row, n) }
    }

    unsafe fn lead(&mut self, i: u32, row: *const u8, n: usize) {
        unsafe { lead(self, i, row, n) }
    }

    unsafe fn step(
        &mut self,
        dst: *mut u8,
        next: *const u8,
        src: *const u8,
        slot: usize,
        n: usize,
    ) {
        unsafe { step(self, dst, next, src, slot, n) }
    }

    unsafe fn last(&mut self, dst: *mut u8, n: usize) {
        unsafe { last(self, dst, n) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stackblur::rows::testing::check_integer;

    #[test]
    fn nearest_even_rounding_of_the_exact_sums() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        check_integer::<u8, AvxRowsU8>(
            |v| v as u8,
            |sum, radius| {
                let scale = 1. / ((radius as f32 + 1.) * (radius as f32 + 1.));
                (sum as f32 * scale).round_ties_even().clamp(0., 255.) as u8
            },
        );
    }
}
