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
//! The horizontal box pass for one channel of `u8`, eight rows at a time.
//!
//! A running sum along a row needs the pixel before it, so one row gives a
//! vector nothing to do at once. Eight rows do: a block of eight by eight
//! pixels is turned so that a vector holds one column of it, a pixel of each
//! row, and the window then moves along all eight rows with each addition.
//! The results are turned back and stored as rows.
//!
//! Every value is made as the scalar pass makes it, `sum as f32 * weight`
//! rounded half away from zero, so the output is the same to the bit.
use crate::unsafe_slice::UnsafeSlice;

/// Rows a group takes.
pub(crate) const ROWS: usize = 8;

/// Eight rows side by side in vectors.
///
/// # Safety
/// Every function needs the CPU to have the instruction set of its vectors.
trait RowLanes {
    /// Eight values, one of each row.
    type Col: Copy;
    /// A 32-bit sum for each row.
    type Sum: Copy;

    /// Reads 8 values.
    unsafe fn load(p: *const u8) -> Self::Col;
    /// Writes 8 values.
    unsafe fn store(p: *mut u8, col: Self::Col);
    /// Rows to columns, and columns to rows.
    unsafe fn transpose(rows: [Self::Col; 8]) -> [Self::Col; 8];
    /// `col * times`
    unsafe fn weighted(col: Self::Col, times: u32) -> Self::Sum;
    /// `sum + col`
    unsafe fn add(sum: Self::Sum, col: Self::Col) -> Self::Sum;
    /// `sum + incoming - leaving`
    unsafe fn slide(sum: Self::Sum, incoming: Self::Col, leaving: Self::Col) -> Self::Sum;
    /// `sum as f32 * weight`, rounded half away from zero. Never above 255.
    unsafe fn mean(sum: Self::Sum, weight: f32) -> Self::Col;
}

/// One group of eight rows of `width` pixels, from `src` to `dst`.
///
/// # Safety
/// As [RowLanes]; `width` is at least 8 and every pointer is good for `width`
/// values.
#[inline(always)]
fn blur_group<S: RowLanes>(
    src: [*const u8; ROWS],
    dst: [*mut u8; ROWS],
    width: usize,
    radius: usize,
) {
    let weight = 1f32 / (radius * 2 + 1) as f32;
    let last = width as isize - 1;
    // Columns `at .. at + 8`. A column before the first one is the first one
    // and a column after the last one is the last one, as the edge repeats.
    let columns = |at: isize| -> [S::Col; 8] {
        unsafe {
            let from = at.clamp(0, last - 7);
            let cols = S::transpose(std::array::from_fn(|i| S::load(src[i].offset(from))));
            if from == at {
                cols
            } else {
                std::array::from_fn(|j| cols[((at + j as isize).clamp(0, last) - from) as usize])
            }
        }
    };
    unsafe {
        let first = columns(0);
        // the first pixel stands for the ones before it too
        let mut sum = S::weighted(first[0], radius as u32 + 1);
        let mut at = 1usize;
        while at <= radius {
            let cols = columns(at as isize);
            for col in cols.iter().take(radius + 1 - at) {
                sum = S::add(sum, *col);
            }
            at += 8;
        }

        let mut x = 0usize;
        while x < width {
            let incoming = columns((x + radius + 1) as isize);
            let leaving = columns(x as isize - radius as isize);
            let mut means = first;
            for j in 0..8 {
                means[j] = S::mean(sum, weight);
                sum = S::slide(sum, incoming[j], leaving[j]);
            }
            let rows = S::transpose(means);
            if x + 8 <= width {
                for (row, to) in rows.iter().zip(dst) {
                    S::store(to.add(x), *row);
                }
            } else {
                // what is left of the rows is shorter than a vector
                for (row, to) in rows.iter().zip(dst) {
                    let mut whole = [0u8; 8];
                    S::store(whole.as_mut_ptr(), *row);
                    std::ptr::copy_nonoverlapping(whole.as_ptr(), to.add(x), width - x);
                }
            }
            x += 8;
        }
    }
}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
mod neon {
    use super::{ROWS, RowLanes, blur_group};
    use std::arch::aarch64::*;

    pub(super) struct Neon;

    impl RowLanes for Neon {
        type Col = uint8x8_t;
        type Sum = (uint32x4_t, uint32x4_t);

        #[inline(always)]
        unsafe fn load(p: *const u8) -> uint8x8_t {
            unsafe { vld1_u8(p) }
        }

        #[inline(always)]
        unsafe fn store(p: *mut u8, col: uint8x8_t) {
            unsafe { vst1_u8(p, col) }
        }

        #[inline(always)]
        unsafe fn transpose(r: [uint8x8_t; 8]) -> [uint8x8_t; 8] {
            unsafe {
                // only the low halves are zipped
                let wide = |v: uint8x8_t| vcombine_u8(v, v);
                let a0 = vreinterpretq_u16_u8(vzip1q_u8(wide(r[0]), wide(r[1])));
                let a1 = vreinterpretq_u16_u8(vzip1q_u8(wide(r[2]), wide(r[3])));
                let a2 = vreinterpretq_u16_u8(vzip1q_u8(wide(r[4]), wide(r[5])));
                let a3 = vreinterpretq_u16_u8(vzip1q_u8(wide(r[6]), wide(r[7])));
                let b0 = vreinterpretq_u32_u16(vzip1q_u16(a0, a1));
                let b1 = vreinterpretq_u32_u16(vzip2q_u16(a0, a1));
                let b2 = vreinterpretq_u32_u16(vzip1q_u16(a2, a3));
                let b3 = vreinterpretq_u32_u16(vzip2q_u16(a2, a3));
                let c0 = vreinterpretq_u8_u32(vzip1q_u32(b0, b2));
                let c1 = vreinterpretq_u8_u32(vzip2q_u32(b0, b2));
                let c2 = vreinterpretq_u8_u32(vzip1q_u32(b1, b3));
                let c3 = vreinterpretq_u8_u32(vzip2q_u32(b1, b3));
                [
                    vget_low_u8(c0),
                    vget_high_u8(c0),
                    vget_low_u8(c1),
                    vget_high_u8(c1),
                    vget_low_u8(c2),
                    vget_high_u8(c2),
                    vget_low_u8(c3),
                    vget_high_u8(c3),
                ]
            }
        }

        #[inline(always)]
        unsafe fn weighted(col: uint8x8_t, times: u32) -> Self::Sum {
            unsafe {
                let col = vmovl_u8(col);
                (
                    vmulq_n_u32(vmovl_u16(vget_low_u16(col)), times),
                    vmulq_n_u32(vmovl_high_u16(col), times),
                )
            }
        }

        #[inline(always)]
        unsafe fn add(sum: Self::Sum, col: uint8x8_t) -> Self::Sum {
            unsafe {
                let col = vmovl_u8(col);
                (
                    vaddw_u16(sum.0, vget_low_u16(col)),
                    vaddw_high_u16(sum.1, col),
                )
            }
        }

        #[inline(always)]
        unsafe fn slide(sum: Self::Sum, incoming: uint8x8_t, leaving: uint8x8_t) -> Self::Sum {
            unsafe {
                // the difference wraps to 16 bits, which reads right as a signed value
                let change = vreinterpretq_s16_u16(vsubl_u8(incoming, leaving));
                (
                    vreinterpretq_u32_s32(vaddw_s16(
                        vreinterpretq_s32_u32(sum.0),
                        vget_low_s16(change),
                    )),
                    vreinterpretq_u32_s32(vaddw_high_s16(vreinterpretq_s32_u32(sum.1), change)),
                )
            }
        }

        #[inline(always)]
        unsafe fn mean(sum: Self::Sum, weight: f32) -> uint8x8_t {
            unsafe {
                let low = vcvtaq_u32_f32(vmulq_n_f32(vcvtq_f32_u32(sum.0), weight));
                let high = vcvtaq_u32_f32(vmulq_n_f32(vcvtq_f32_u32(sum.1), weight));
                vqmovn_u16(vuzp1q_u16(
                    vreinterpretq_u16_u32(low),
                    vreinterpretq_u16_u32(high),
                ))
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn group(
        src: [*const u8; ROWS],
        dst: [*mut u8; ROWS],
        width: usize,
        radius: usize,
    ) {
        blur_group::<Neon>(src, dst, width, radius)
    }
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
mod sse {
    use super::{ROWS, RowLanes, blur_group};
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    pub(super) struct Sse41;

    /// The largest `f32` below one half: adding it and dropping the fraction
    /// rounds half away from zero, where adding one half would round
    /// 0.49999997 up.
    const BELOW_HALF: f32 = 0.5 - f32::EPSILON / 4.;

    impl RowLanes for Sse41 {
        /// The low half.
        type Col = __m128i;
        type Sum = (__m128i, __m128i);

        #[inline(always)]
        unsafe fn load(p: *const u8) -> __m128i {
            unsafe { _mm_loadl_epi64(p.cast()) }
        }

        #[inline(always)]
        unsafe fn store(p: *mut u8, col: __m128i) {
            unsafe { _mm_storel_epi64(p.cast(), col) }
        }

        #[inline(always)]
        unsafe fn transpose(r: [__m128i; 8]) -> [__m128i; 8] {
            unsafe {
                let a0 = _mm_unpacklo_epi8(r[0], r[1]);
                let a1 = _mm_unpacklo_epi8(r[2], r[3]);
                let a2 = _mm_unpacklo_epi8(r[4], r[5]);
                let a3 = _mm_unpacklo_epi8(r[6], r[7]);
                let b0 = _mm_unpacklo_epi16(a0, a1);
                let b1 = _mm_unpackhi_epi16(a0, a1);
                let b2 = _mm_unpacklo_epi16(a2, a3);
                let b3 = _mm_unpackhi_epi16(a2, a3);
                let c0 = _mm_unpacklo_epi32(b0, b2);
                let c1 = _mm_unpackhi_epi32(b0, b2);
                let c2 = _mm_unpacklo_epi32(b1, b3);
                let c3 = _mm_unpackhi_epi32(b1, b3);
                [
                    c0,
                    _mm_unpackhi_epi64(c0, c0),
                    c1,
                    _mm_unpackhi_epi64(c1, c1),
                    c2,
                    _mm_unpackhi_epi64(c2, c2),
                    c3,
                    _mm_unpackhi_epi64(c3, c3),
                ]
            }
        }

        #[inline(always)]
        unsafe fn weighted(col: __m128i, times: u32) -> Self::Sum {
            unsafe {
                let times = _mm_set1_epi32(times as i32);
                (
                    _mm_mullo_epi32(_mm_cvtepu8_epi32(col), times),
                    _mm_mullo_epi32(_mm_cvtepu8_epi32(_mm_srli_epi64::<32>(col)), times),
                )
            }
        }

        #[inline(always)]
        unsafe fn add(sum: Self::Sum, col: __m128i) -> Self::Sum {
            unsafe {
                (
                    _mm_add_epi32(sum.0, _mm_cvtepu8_epi32(col)),
                    _mm_add_epi32(sum.1, _mm_cvtepu8_epi32(_mm_srli_epi64::<32>(col))),
                )
            }
        }

        #[inline(always)]
        unsafe fn slide(sum: Self::Sum, incoming: __m128i, leaving: __m128i) -> Self::Sum {
            unsafe {
                let change = _mm_sub_epi16(_mm_cvtepu8_epi16(incoming), _mm_cvtepu8_epi16(leaving));
                (
                    _mm_add_epi32(sum.0, _mm_cvtepi16_epi32(change)),
                    _mm_add_epi32(
                        sum.1,
                        _mm_cvtepi16_epi32(_mm_unpackhi_epi64(change, change)),
                    ),
                )
            }
        }

        #[inline(always)]
        unsafe fn mean(sum: Self::Sum, weight: f32) -> __m128i {
            unsafe {
                let (weight, half) = (_mm_set1_ps(weight), _mm_set1_ps(BELOW_HALF));
                let low =
                    _mm_cvttps_epi32(_mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(sum.0), weight), half));
                let high =
                    _mm_cvttps_epi32(_mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(sum.1), weight), half));
                let both = _mm_packus_epi32(low, high);
                _mm_packus_epi16(both, both)
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn group(
        src: [*const u8; ROWS],
        dst: [*mut u8; ROWS],
        width: usize,
        radius: usize,
    ) {
        blur_group::<Sse41>(src, dst, width, radius)
    }

    /// The same vectors with the three-operand encoding.
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn group_avx(
        src: [*const u8; ROWS],
        dst: [*mut u8; ROWS],
        width: usize,
        radius: usize,
    ) {
        blur_group::<Sse41>(src, dst, width, radius)
    }
}

type Group = unsafe fn([*const u8; ROWS], [*mut u8; ROWS], usize, usize);

/// A horizontal pass: source and its stride, destination and its stride, width,
/// radius, first row, and the row after the last.
pub(crate) type HorizontalPass = fn(&[u8], u32, &UnsafeSlice<u8>, u32, u32, u32, u32, u32);

/// The kernel this CPU has, if any.
fn group() -> Option<Group> {
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        return Some(sse::group_avx);
    }
    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    if std::arch::is_x86_feature_detected!("sse4.1") {
        return Some(sse::group);
    }
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    {
        Some(neon::group)
    }
    #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
    None
}

/// Whether [box_blur_horizontal_pass_plane] has vectors to run on.
pub(crate) fn available() -> bool {
    group().is_some()
}

/// The horizontal pass over rows `start_y..end_y` of a one channel image:
/// groups of [ROWS] rows with the vectors, and `scalar` for a range, or an
/// image, too small for one. When the rows do not divide into groups, the last
/// group starts early and makes some rows a second time.
pub(crate) fn box_blur_horizontal_pass_plane(
    src: &[u8],
    src_stride: u32,
    dst: &UnsafeSlice<u8>,
    dst_stride: u32,
    width: u32,
    radius: u32,
    start_y: u32,
    end_y: u32,
    scalar: HorizontalPass,
) {
    let (start, end) = (start_y as usize, end_y as usize);
    let kernel = match group() {
        Some(kernel) if end >= start + ROWS && width as usize >= 8 => kernel,
        _ => {
            return scalar(
                src, src_stride, dst, dst_stride, width, radius, start_y, end_y,
            );
        }
    };
    let (src_stride, dst_stride, width) =
        (src_stride as usize, dst_stride as usize, width as usize);
    assert!((end - 1) * src_stride + width <= src.len());
    assert!((end - 1) * dst_stride + width <= dst.len());
    let mut y = start;
    while y < end {
        let first = y.min(end - ROWS);
        let from: [*const u8; ROWS] =
            std::array::from_fn(|i| src[(first + i) * src_stride..].as_ptr());
        let to: [*mut u8; ROWS] = std::array::from_fn(|i| dst.get_ptr((first + i) * dst_stride));
        unsafe { kernel(from, to, width, radius as usize) };
        y = first + ROWS;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::to_storage::ToStorage;

    /// The pass, a pixel at a time, as the generic one defines it.
    fn reference(
        src: &[u8],
        src_stride: u32,
        dst: &UnsafeSlice<u8>,
        dst_stride: u32,
        width: u32,
        radius: u32,
        start_y: u32,
        end_y: u32,
    ) {
        let (width, radius) = (width as usize, radius as usize);
        let weight = 1f32 / (radius * 2 + 1) as f32;
        for y in start_y as usize..end_y as usize {
            let row = &src[y * src_stride as usize..][..width];
            let mut sum = row[0] as u32 * (radius as u32 + 1);
            for x in 1..=radius {
                sum += row[x.min(width - 1)] as u32;
            }
            for x in 0..width {
                let mean: u8 = (sum as f32 * weight).to_();
                unsafe { dst.get_ptr(y * dst_stride as usize + x).write(mean) };
                sum += row[(x + radius + 1).min(width - 1)] as u32;
                sum -= row[x.saturating_sub(radius)] as u32;
            }
        }
    }

    /// Rows that divide into groups and rows that do not, widths around a
    /// vector, a window wider than the row, and rows that are not the first.
    #[test]
    fn rows_match_the_scalar_pass() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut noise = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };
        for width in [8u32, 9, 15, 16, 17, 37, 131, 300] {
            for (start, end) in [(0u32, 8u32), (0, 9), (0, 15), (0, 16), (3, 26), (0, 5)] {
                for radius in [0u32, 1, 2, 3, 7, 8, 9, 38, 127, 128, 129, 300, 1000] {
                    for pad in [0u32, 5] {
                        let (src_stride, dst_stride) = (width + pad, width + pad * 2);
                        let src: Vec<u8> = (0..src_stride * end).map(|_| noise()).collect();
                        // rows that are not asked for stay as they were
                        let before: Vec<u8> = (0..dst_stride * end).map(|_| noise()).collect();
                        let (mut got, mut want) = (before.clone(), before.clone());
                        box_blur_horizontal_pass_plane(
                            &src,
                            src_stride,
                            &UnsafeSlice::new(&mut got),
                            dst_stride,
                            width,
                            radius,
                            start,
                            end,
                            reference,
                        );
                        reference(
                            &src,
                            src_stride,
                            &UnsafeSlice::new(&mut want),
                            dst_stride,
                            width,
                            radius,
                            start,
                            end,
                        );
                        assert!(
                            got == want,
                            "width {width}, rows {start}..{end}, radius {radius}, pad {pad}"
                        );
                    }
                }
            }
        }
    }

    /// The edges of the fast path in one small image: a last block shorter than
    /// a vector, a last group that steps back, and a window wider than the row.
    #[test]
    fn short_last_block_and_last_group() {
        let (width, rows) = (13u32, 11u32);
        let src: Vec<u8> = (0..width * rows).map(|i| (i * 37 % 251) as u8).collect();
        for radius in [2u32, 20] {
            let (mut got, mut want) = (vec![0u8; src.len()], vec![0u8; src.len()]);
            box_blur_horizontal_pass_plane(
                &src,
                width,
                &UnsafeSlice::new(&mut got),
                width,
                width,
                radius,
                0,
                rows,
                reference,
            );
            reference(
                &src,
                width,
                &UnsafeSlice::new(&mut want),
                width,
                width,
                radius,
                0,
                rows,
            );
            assert!(got == want, "radius {radius}");
        }
    }

    /// All white stays white: the largest sums, and a mean that never passes 255.
    #[test]
    fn white_stays_white() {
        for radius in [1u32, 38, 128, 5000] {
            let src = vec![255u8; 40 * 8];
            let mut dst = vec![0u8; 40 * 8];
            box_blur_horizontal_pass_plane(
                &src,
                40,
                &UnsafeSlice::new(&mut dst),
                40,
                40,
                radius,
                0,
                8,
                reference,
            );
            assert!(dst.iter().all(|&v| v == 255), "radius {radius}");
        }
    }
}
