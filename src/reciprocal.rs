/*
 * // Copyright (c) Radzivon Bartoshyk. All rights reserved.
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
/// A multiplier and a shift. For [Reciprocal::new], `(n * multiplier) >> shift`
/// on a 64-bit product gives `n / div` rounded down for every `n` from zero
/// to `i32::MAX`. [SumDivider::for_square] and [SumDivider::for_cube] also use this representation
/// with a different multiplier and a matching initial sum.
///
/// With `bits` the bits a value under `div` takes, the shift is `31 + bits`
/// and the multiplier is `2^shift / div` rounded up, which lies from 2³¹ to
/// 2³². It overshoots by `multiplier * div - 2^shift`, less than `div` and so
/// at most `2^bits`; times an `n` under 2³¹ that stays under `2^shift`, which
/// is what keeps the quotient from reaching the next whole number.
///
/// The integer blurs divide their window sums with it. A float reciprocal
/// lands just under or over the quotient where a sum is a multiple of the
/// divisor, and the rounding after it then moves a whole step.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Reciprocal {
    pub(crate) multiplier: u32,
    pub(crate) shift: u32,
}

impl Reciprocal {
    /// For a `div` from 2 to 2³⁰.
    #[inline]
    pub(crate) fn new(div: u32) -> Reciprocal {
        debug_assert!((2..=1 << 30).contains(&div));
        let bits = 32 - (div - 1).leading_zeros();
        let shift = 31 + bits;
        Reciprocal {
            multiplier: (1u64 << shift).div_ceil(div as u64) as u32,
            shift,
        }
    }

    /// `n / div` rounded down, for an `n` that is not negative.
    #[inline(always)]
    pub(crate) fn divide(self, n: i32) -> i32 {
        ((n as u32 as u64 * self.multiplier as u64) >> self.shift) as i32
    }
}

/// One over a divisor for sums past 32 bits, up to 2⁴⁸.
///
/// A sum that size is exact as `f64`, and so is the half added to it. The
/// reciprocal and the product are each off by 2⁻⁵³ of the value at most: under
/// 10⁻¹⁰ for a quotient that fits 16 bits, while `(sum + 0.5) / div` is never
/// closer than `0.5 / div` to a whole number. Dropping the fraction therefore
/// gives `sum / div` rounded down.
#[derive(Copy, Clone, Debug)]
pub(crate) struct WideReciprocal(f64);

impl WideReciprocal {
    #[inline]
    pub(crate) fn new(div: u64) -> WideReciprocal {
        WideReciprocal(1. / div as f64)
    }

    /// `n / div` rounded down, for an `n` that is not negative.
    #[inline(always)]
    pub(crate) fn divide(self, n: i64) -> i64 {
        ((n as f64 + 0.5) * self.0) as i64
    }
}

/// One over a divisor for sums from 0 to a known top, in every form an
/// instruction set may find cheapest. Each gives `n / div` rounded down for
/// every `n` up to the top, so which one is taken changes no result.
///
/// - `full` covers the whole range. For unsigned sums it requires the
///   initial sum returned by [SumDivider::for_square] or [SumDivider::for_cube].
/// - `high`, where `has_high`: `((n * high) >> 31) >> high_shift`, the first
///   shift being what a doubling multiply that keeps the high half does. The
///   multiplier is `2^(31 + high_shift) / div` rounded up and under 2³¹; it
///   overshoots by `e = high * div - 2^(31 + high_shift)`, and `top * e` under
///   `2^(31 + high_shift)` keeps the quotient from the next whole number. The
///   least shift that allows is taken, none at all for the small divisors.
/// - `float`, where `has_float`: `n as f32 * float` with the fraction
///   dropped. With `m = float` the reciprocal rounded up, a multiple of
///   `div` never lands below its quotient. For each whole quotient `q` the
///   sum just before it has product `(q * div - 1) * m`, below `q` by
///   `m - q * (div * m - 1)` before rounding. This gap can only shrink
///   as `q` grows, and the spacing of floats below `q` can only grow.
///   Checking the last such product therefore covers all the earlier ones.
///   Every sum is exact and each integer `q` through 2²³ rounds ties to itself.
///
/// A loop is compiled for one form, named by a `FORM` parameter: a choice
/// made at every division costs more than the division.
///
/// Only the vector code takes it: a build without any has no use for it.
#[allow(dead_code)]
#[derive(Copy, Clone, Debug)]
pub(crate) struct SumDivider {
    pub(crate) full: Reciprocal,
    pub(crate) high: i32,
    pub(crate) high_shift: u32,
    pub(crate) has_high: bool,
    pub(crate) float: f32,
    pub(crate) has_float: bool,
}

/// The `full` form of a [SumDivider].
#[allow(dead_code)]
pub(crate) const FULL: u8 = 0;
/// The cheap form of the instruction set: `float` on x86, `high` on NEON.
#[allow(dead_code)]
pub(crate) const SHORT: u8 = 1;
/// On NEON, `high` where `high_shift` is zero; elsewhere as [SHORT].
#[allow(dead_code)]
pub(crate) const SHORT_UNSHIFTED: u8 = 2;
/// NEON needs an unsigned product when the sums use all 32 bits.
/// On x86 the full product is already unsigned.
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
pub(crate) const UNSIGNED: u8 = 3;

/// The last radius with `65535 * radius² + floor(radius² / 2) <= i32::MAX`.
pub(crate) const U16_SIGNED_RADIUS: u32 = 181;

#[allow(dead_code)]
impl SumDivider {
    fn full_only(full: Reciprocal) -> Self {
        Self {
            full,
            high: 0,
            high_shift: 0,
            has_high: false,
            float: 0.,
            has_float: false,
        }
    }

    /// For a `div` from 2 to 2³⁰ and sums up to `top`, `i32::MAX` at most.
    pub(crate) fn new(div: u32, top: u32) -> SumDivider {
        debug_assert!(top <= i32::MAX as u32);
        let mut divider = Self::full_only(Reciprocal::new(div));
        for shift in 0..31u32 {
            let one = 1u64 << (31 + shift);
            let multiplier = one.div_ceil(div as u64);
            if multiplier >= 1 << 31 {
                break;
            }
            if top as u64 * (multiplier * div as u64 - one) < one {
                (divider.high, divider.high_shift, divider.has_high) =
                    (multiplier as i32, shift, true);
                break;
            }
        }
        // Include the whole last interval even if only part of it is
        // needed. The next multiple is at most top + div, which fits u32.
        let next = divider.full.divide(top as i32) as u32 + 1;
        let last = next * div - 1;
        if last < 1 << 24 {
            let nearest = (1. / div as f64) as f32;
            // The product fits exactly in f64.
            let short = (nearest as f64) * (div as f64) < 1.;
            divider.float = if short {
                f32::from_bits(nearest.to_bits() + 1)
            } else {
                nearest
            };
            divider.has_float = (last as f32 * divider.float) < next as f32;
        }
        divider
    }

    /// For the sums of a window whose weights add up to `div`, over samples
    /// up to `sample`, started from half of `div`.
    pub(crate) fn for_window(div: u32, sample: u32) -> SumDivider {
        let top = sample as u64 * div as u64 + div as u64 / 2;
        SumDivider::new(div, top.min(i32::MAX as u64) as u32)
    }

    /// A fast Gaussian divider and the initial sum it needs.
    ///
    /// At radii 182..=255 the largest biased u16 sum is 4,261,445,887, so it
    /// fits in an unsigned SIMD lane. For `d = radius²`, choose `m` nearest to
    /// `2^47 / d`. It fits u32 and `|m*d - 2^47| < 2^15`. For any such sum
    /// `n`, even `n+1` is below 2^32, so the quotient error is below `1/d`.
    /// An overestimate still floors to the right quotient. For an underestimate
    /// use `n+1` instead, so the product lies strictly between `n/d` and
    /// `(n+1)/d`. Add that one to the initial sum once, outside the pixel loop.
    pub(crate) fn for_square(radius: u32, sample: u32) -> (Self, i32) {
        let div = radius * radius;
        let initial = (div / 2) as i32;
        if sample != 65535 || radius <= U16_SIGNED_RADIUS {
            return (Self::for_window(div, sample), initial);
        }
        debug_assert!(radius <= 255);
        Self::unsigned(div, 47)
    }

    /// Integer normalization for the three-box kernel. Above the signed
    /// limit we need the full unsigned product, as in `for_square`. The
    /// largest divisors are 2^24 and 64000. With 55 and 47 fractional
    /// bits respectively, rounding the multiplier introduces an error of
    /// less than one divisor unit over the full u32 input range. When the
    /// multiplier rounds down we compensate with a single extra seed unit.
    pub(crate) fn for_cube(radius: u32, sample: u32) -> (Self, i32) {
        let div = radius * radius * radius;
        let half = (div / 2) as i32;
        if u64::from(sample) * u64::from(div) + half as u64 <= i32::MAX as u64 {
            return (Self::for_window(div, sample), half);
        }
        debug_assert!(u64::from(div) * u64::from(sample) + half as u64 + 1 <= u32::MAX as u64);
        Self::unsigned(div, if sample == 255 { 55 } else { 47 })
    }

    fn unsigned(div: u32, shift: u32) -> (Self, i32) {
        let half = (div / 2) as i32;
        let one = 1u64 << shift;
        let div = u64::from(div);
        let multiplier = (one + div / 2) / div;
        debug_assert!(multiplier <= u32::MAX as u64);
        let by = Self::full_only(Reciprocal {
            multiplier: multiplier as u32,
            shift,
        });
        (by, half + i32::from(multiplier * div < one))
    }

    /// The `high` form as an instruction set computes it.
    #[cfg(test)]
    fn divide_high(self, n: i32) -> i32 {
        (((n as i64 * self.high as i64) >> 31) >> self.high_shift) as i32
    }

    /// The `float` form as an instruction set computes it.
    #[cfg(test)]
    fn divide_float(self, n: i32) -> i32 {
        (n as f32 * self.float) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sums around the multiples of `div`, where a quotient changes, up to
    /// `top * div + div - 1`.
    fn sums(div: i64, top: i64) -> impl Iterator<Item = i64> {
        let values = (0..=300i64)
            .chain((1..=64).map(|i| i * 1024 - 1))
            .chain(65000..=65535)
            .chain([top - 1, top])
            .filter(move |v| *v <= top);
        values.flat_map(move |value| {
            let flat = value * div;
            [flat - 1, flat, flat + 1, flat + div / 2, flat + div - 1]
                .into_iter()
                .filter(|sum| *sum >= 0)
        })
    }

    #[test]
    fn every_sum_of_32_bits_is_divided_exactly() {
        let divisors = (2..=2100u32)
            .map(|side| side * side)
            .chain(2..=4100)
            .chain([1 << 15, (1 << 15) + 1, 1 << 20, (1 << 30) - 1, 1 << 30]);
        for div in divisors {
            let scale = Reciprocal::new(div);
            assert!(scale.multiplier >= 1 << 31 && (32..=62).contains(&scale.shift));
            let top = i32::MAX as i64 / div as i64;
            let edge = [i32::MAX as i64 - 1, i32::MAX as i64];
            for sum in sums(div as i64, top.min(65535))
                .chain(sums(div as i64, top))
                .chain(edge)
            {
                if sum <= i32::MAX as i64 {
                    assert_eq!(
                        scale.divide(sum as i32) as i64,
                        sum / div as i64,
                        "sum {sum} over {div}"
                    );
                }
            }
        }
    }

    #[test]
    fn sums_of_64_bits_are_divided_exactly() {
        for side in (2..=2001i64).filter(|s| *s < 330 || s % 7 == 0 || *s > 1990) {
            let div = side * side;
            let scale = WideReciprocal::new(div as u64);
            for sum in sums(div, 65535) {
                assert_eq!(scale.divide(sum), sum / div, "sum {sum} over {div}");
            }
        }
    }

    /// Every form of a divider is a step that never goes down as the sum
    /// goes up, so it is right for all sums once it is right on both sides
    /// of every step.
    fn check_divider(div: u32, top: u32, divide: &dyn Fn(i32) -> i32, form: &str) {
        let mut multiple = 0u64;
        while multiple <= top as u64 {
            for sum in [multiple.saturating_sub(1), multiple, top as u64] {
                assert_eq!(
                    divide(sum as i32) as u64,
                    sum / div as u64,
                    "{form}: sum {sum} over {div}, sums up to {top}"
                );
            }
            multiple += div as u64;
        }
    }

    #[test]
    fn dividers_are_exact_up_to_their_top() {
        // the windows of the fast gaussian and of the stack blur
        let squares = (2..=320u32).map(|side| side * side);
        let cubes = (2..=149u32).map(|side| side.pow(3));
        let mut with_high = [0usize; 2];
        for div in squares.chain(cubes).chain(2..=64) {
            for (kind, sample) in [255u32, 65535].into_iter().enumerate() {
                let top = sample as u64 * div as u64 + div as u64 / 2;
                if top > i32::MAX as u64 || (sample > 255 && div > 256 * 256) {
                    continue;
                }
                let divider = SumDivider::for_window(div, sample);
                check_divider(div, top as u32, &|n| divider.full.divide(n), "full");
                if divider.has_high {
                    with_high[kind] += 1;
                    check_divider(div, top as u32, &|n| divider.divide_high(n), "high");
                }
                if divider.has_float {
                    check_divider(div, top as u32, &|n| divider.divide_float(n), "float");
                }
                // bytes always have the short multiply, and the float one
                // through radius 179 for the square and 31 for the cube
                if sample == 255 {
                    assert!(divider.has_high, "{div}");
                    assert!(divider.high_shift == 0 || div > 53 * 53, "{div}");
                    if div <= 179 * 179 {
                        assert!(divider.has_float, "{div}");
                    }
                }
            }
        }
        assert!(with_high[0] > 300 && with_high[1] > 100);
        assert!(!SumDivider::for_window(35u32.pow(3), 255).has_float);
    }

    #[test]
    fn cube_dividers_are_exact_at_every_quotient_boundary() {
        for (sample, max) in [(255, 256), (65535, 40)] {
            for r in 2u32..=max {
                let d = u64::from(r * r * r);
                let (by, initial) = SumDivider::for_cube(r, sample);
                let bias = initial as u64 - d / 2;
                let top = u64::from(sample) * d + d / 2;
                assert!(top + bias <= u32::MAX as u64);
                for q in 0..=u64::from(sample) {
                    for n in [(q * d).saturating_sub(1), q * d, top] {
                        let actual = ((n + bias) * u64::from(by.full.multiplier)) >> by.full.shift;
                        assert_eq!(actual, n / d, "r={r}, n={n}, sample={sample}");
                    }
                }
            }
        }
    }

    #[test]
    fn u16_square_divides_on_both_sides_of_every_quotient() {
        for r in U16_SIGNED_RADIUS..=255 {
            let d = u64::from(r * r);
            let (by, initial) = SumDivider::for_square(r, 65535);
            let bias = initial as u64 - d / 2;
            let top = 65535 * d + d / 2;
            assert!(top + bias <= u32::MAX as u64);
            for q in 0..=65535 {
                let multiple = q * d;
                for n in [multiple.saturating_sub(1), multiple, top] {
                    let actual = ((n + bias) * by.full.multiplier as u64) >> by.full.shift;
                    assert_eq!(actual, n / d, "radius {r}, sum {n}");
                }
            }
        }
    }

    #[test]
    fn float_divider_checks_the_last_interval_including_ties() {
        // The largest allowed input and quotient, with an exact reciprocal.
        let top = (1 << 24) - 1;
        let by = SumDivider::new(2, top);
        assert!(by.has_float);
        assert_eq!(by.divide_float(top as i32), (top / 2) as i32);
        assert!(!SumDivider::new(2, top + 1).has_float);

        // The product for 7*div - 1 ties halfway between 7 and its
        // predecessor. It rounds up to 7, so reject this interval.
        let div = 1_797_559;
        let last = 7 * div - 1;
        let by = SumDivider::new(div, last);
        assert_eq!(last as f64 * by.float as f64, 7. - 2f64.powi(-22));
        assert!(!by.has_float);
        assert!(!SumDivider::new(div, 6 * div).has_float);
        assert!(SumDivider::new(div, 6 * div - 1).has_float);
    }

    /// The vectors divide as the scalar forms do.
    #[test]
    fn vectors_divide_as_the_dividers_do() {
        for side in (2..=319u32).filter(|s| *s < 20 || s % 5 < 2 || *s > 170) {
            let div = side * side;
            for sample in [255u32, 65535] {
                if sample == 65535 && side > 255 {
                    continue;
                }
                let (divider, initial) = SumDivider::for_square(side, sample);
                let correction = initial as u32 - div / 2;
                // nothing below takes it in a build without vector code
                let _ = divider;
                let top = sample * div + div / 2;
                let step = (sample / 97).max(1);
                for k in (0..=sample).step_by(step as usize).chain([sample]) {
                    let multiple = k * div;
                    let sums = [
                        multiple.saturating_sub(1),
                        multiple,
                        multiple + div / 2,
                        top,
                    ];
                    let expected = sums.map(|n| (n / div) as i32);
                    let sums = sums.map(|n| (n + correction) as i32);
                    #[allow(unused_mut, unused_assignments)]
                    let mut got: Vec<(&str, [i32; 4])> = Vec::new();
                    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
                    unsafe {
                        use std::arch::aarch64::*;
                        let mut out = [0i32; 4];
                        let v = vld1q_s32(sums.as_ptr());
                        let q = if top > i32::MAX as u32 {
                            crate::neon::vdivq_s32::<UNSIGNED>(v, divider)
                        } else {
                            crate::neon::vdivq_s32::<FULL>(v, divider)
                        };
                        vst1q_s32(out.as_mut_ptr(), q);
                        got.push(("neon", out));
                        if divider.has_high {
                            vst1q_s32(
                                out.as_mut_ptr(),
                                crate::neon::vdivq_s32::<SHORT>(v, divider),
                            );
                            got.push(("neon, short", out));
                        }
                        if divider.has_high && divider.high_shift == 0 {
                            let q = crate::neon::vdivq_s32::<SHORT_UNSHIFTED>(v, divider);
                            vst1q_s32(out.as_mut_ptr(), q);
                            got.push(("neon, short without a shift", out));
                        }
                    }
                    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
                    if std::arch::is_x86_feature_detected!("sse4.1") {
                        #[cfg(target_arch = "x86")]
                        use std::arch::x86::*;
                        #[cfg(target_arch = "x86_64")]
                        use std::arch::x86_64::*;
                        #[target_feature(enable = "sse4.1")]
                        unsafe fn divide<const FORM: u8>(
                            sums: [i32; 4],
                            divider: SumDivider,
                        ) -> [i32; 4] {
                            unsafe {
                                let mut out = [0i32; 4];
                                let v = _mm_loadu_si128(sums.as_ptr().cast());
                                let q = crate::sse::_mm_div_epi32::<FORM>(v, divider);
                                _mm_storeu_si128(out.as_mut_ptr().cast(), q);
                                out
                            }
                        }
                        got.push(("sse", unsafe { divide::<FULL>(sums, divider) }));
                        if divider.has_float {
                            got.push(("sse, short", unsafe { divide::<SHORT>(sums, divider) }));
                        }
                    }
                    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
                    if std::arch::is_x86_feature_detected!("avx2") {
                        use std::arch::x86_64::*;
                        #[target_feature(enable = "avx2")]
                        unsafe fn divide<const FORM: u8>(
                            sums: [i32; 4],
                            divider: SumDivider,
                        ) -> [i32; 4] {
                            unsafe {
                                let mut out = [0i32; 8];
                                let v = _mm256_setr_m128i(
                                    _mm_loadu_si128(sums.as_ptr().cast()),
                                    _mm_loadu_si128(sums.as_ptr().cast()),
                                );
                                let q = crate::avx::_mm256_div_epi32::<FORM>(v, divider);
                                _mm256_storeu_si256(out.as_mut_ptr().cast(), q);
                                assert_eq!(out[..4], out[4..]);
                                [out[0], out[1], out[2], out[3]]
                            }
                        }
                        got.push(("avx", unsafe { divide::<FULL>(sums, divider) }));
                        if divider.has_float {
                            got.push(("avx, short", unsafe { divide::<SHORT>(sums, divider) }));
                        }
                    }
                    for (name, out) in got {
                        assert_eq!(out, expected, "{name}: {sums:?} over {div}");
                    }
                }
            }
        }
    }
}
