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
//! The stack blur for `u16` with vectors, for the radii whose sums fit 32
//! bits. Both passes divide exactly with the fraction dropped.
use crate::fast_gaussian_rows::{FgInt, fg_vertical_rows};
use crate::reciprocal::SumDivider;
use crate::row_simd::{Finish, RowSimd};
use crate::stackblur::rows_u16::stack_divider;
use crate::stackblur::stack_blur_pass::worker_bounds;
use crate::unsafe_slice::UnsafeSlice;

/// The running sums of one pixel, a 32-bit lane for each channel, for one row
/// or for two rows side by side.
///
/// # Safety
/// Every function needs the CPU to have the instruction set of the vector.
/// A plain load or store touches `CN` values at each pointer, a wide one 4
/// when `CN` is 3.
trait PixelSums: Copy {
    /// Rows in a vector. Pointers come in pairs, one for the first and one
    /// for the last of them.
    const ROWS: usize;

    unsafe fn zero() -> Self;
    unsafe fn load<const CN: usize>(p: [*mut u16; 2]) -> Self;
    unsafe fn load_wide<const CN: usize>(p: [*mut u16; 2]) -> Self;
    /// Saturates to `0..=65535`.
    unsafe fn store<const CN: usize>(p: [*mut u16; 2], v: Self);
    unsafe fn store_wide<const CN: usize>(p: [*mut u16; 2], v: Self);
    unsafe fn add(a: Self, b: Self) -> Self;
    unsafe fn sub(a: Self, b: Self) -> Self;
    unsafe fn mul_n(a: Self, n: i32) -> Self;
    /// `a / div` rounded down, for the `div` of `scale`.
    unsafe fn div<const FORM: u8>(a: Self, scale: SumDivider) -> Self;
    /// `4 * ROWS` values.
    unsafe fn read(p: *const i32) -> Self;
    unsafe fn write(p: *mut i32, v: Self);
}

/// Rows `from..to` as far as whole groups of `VECS` vectors go; returns the
/// first row left. `stack` holds `2 * radius + 1` pixels of every row of a
/// group.
///
/// Every pixel but the last of its row has a neighbor after it in that row,
/// so a 3 channel pixel is read and written as 4 values there: the 4th one
/// read is not used, and the 4th one written is the next pixel's first, which
/// was read before and is written next. The last pixel of a row is read once,
/// before anything is written.
///
/// # Safety
/// As [PixelSums]; `radius` is at least 1, `width` at least 1, and nothing
/// else touches the rows meanwhile.
#[inline(always)]
unsafe fn blur_row_groups<V: PixelSums, const CN: usize, const VECS: usize, const FORM: u8>(
    pixels: &UnsafeSlice<u16>,
    stride: usize,
    width: u32,
    radius: u32,
    from: usize,
    to: usize,
    stack: &mut [i32],
) -> usize {
    let lanes = 4 * V::ROWS;
    let slot = lanes * VECS;
    let (scale, initial) = crate::stackblur::rows_u16::stack_divider(radius);
    let radius = radius as usize;
    let div = 2 * radius + 1;
    assert!(radius >= 1 && width >= 1 && stack.len() >= div * slot);
    let stack = stack.as_mut_ptr();
    let wm = width as usize - 1;
    let mut y = from;
    unsafe {
        let bias = V::read([initial; 8].as_ptr());
        while y + V::ROWS * VECS <= to {
            let rows: [[*mut u16; 2]; VECS] = std::array::from_fn(|v| {
                let first = y + v * V::ROWS;
                [
                    pixels.get_ptr(first * stride),
                    pixels.get_ptr((first + V::ROWS - 1) * stride),
                ]
            });
            macro_rules! at {
                ($v:expr, $x:expr) => {
                    [rows[$v][0].add($x * CN), rows[$v][1].add($x * CN)]
                };
            }

            let mut edge = [V::zero(); VECS];
            let mut sums = [V::zero(); VECS];
            let mut sum_in = [V::zero(); VECS];
            let mut sum_out = [V::zero(); VECS];
            for v in 0..VECS {
                edge[v] = V::load::<CN>(at!(v, wm));
                // the first pixel stands for the ones before it too
                let px = if wm > 0 {
                    V::load_wide::<CN>(at!(v, 0))
                } else {
                    edge[v]
                };
                for i in 0..=radius {
                    V::write(stack.add(i * slot + v * lanes), px);
                }
                sums[v] = V::add(bias, V::mul_n(px, ((radius + 1) * (radius + 2) / 2) as i32));
                sum_out[v] = V::mul_n(px, radius as i32 + 1);
            }
            for i in 1..=radius {
                for v in 0..VECS {
                    let px = if i < wm {
                        V::load_wide::<CN>(at!(v, i))
                    } else {
                        edge[v]
                    };
                    V::write(stack.add((i + radius) * slot + v * lanes), px);
                    sums[v] = V::add(sums[v], V::mul_n(px, (radius + 1 - i) as i32));
                    sum_in[v] = V::add(sum_in[v], px);
                }
            }

            let mut sp = radius;
            let mut x_in = radius.min(wm);
            let mut x_out = 0usize;

            macro_rules! write_pixel {
                ($store:ident) => {
                    for v in 0..VECS {
                        V::$store::<CN>(at!(v, x_out), V::div::<FORM>(sums[v], scale));
                    }
                };
            }
            // One output pixel of every row, then the window moves on with
            // `$entering` as the pixels that come in.
            macro_rules! step {
                ($entering:expr) => {{
                    let entering: [V; VECS] = $entering;
                    write_pixel!(store_wide);
                    x_out += 1;
                    let mut start = sp + div - radius;
                    if start >= div {
                        start -= div;
                    }
                    sp += 1;
                    if sp >= div {
                        sp = 0;
                    }
                    for v in 0..VECS {
                        sums[v] = V::sub(sums[v], sum_out[v]);
                        let leaving = stack.add(start * slot + v * lanes);
                        sum_out[v] = V::sub(sum_out[v], V::read(leaving));
                        V::write(leaving, entering[v]);
                        sum_in[v] = V::add(sum_in[v], entering[v]);
                        sums[v] = V::add(sums[v], sum_in[v]);
                        let center = V::read(stack.add(sp * slot + v * lanes));
                        sum_out[v] = V::add(sum_out[v], center);
                        sum_in[v] = V::sub(sum_in[v], center);
                    }
                }};
            }

            // while the pixel coming in is not the last one of its row
            let fresh = wm.saturating_sub(radius + 1);
            for _ in 0..fresh {
                x_in += 1;
                let mut entering = [V::zero(); VECS];
                for v in 0..VECS {
                    entering[v] = V::load_wide::<CN>(at!(v, x_in));
                }
                step!(entering);
            }
            // the window has reached the end of the row: its last pixel keeps coming in
            for _ in fresh..wm {
                step!(edge);
            }
            // the last pixel is written at its own width, and nothing follows it
            write_pixel!(store);
            y += V::ROWS * VECS;
        }
    }
    y
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    any(feature = "sse", feature = "avx")
))]
mod x86 {
    use super::{PixelSums, blur_row_groups};
    use crate::reciprocal::{FULL, SumDivider};
    use crate::sse::{
        load_u16_s32_fast, load_u16_s32_fast_wide, store_u16_u32, store_u16_u32_wide,
    };
    use crate::unsafe_slice::UnsafeSlice;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    impl PixelSums for __m128i {
        const ROWS: usize = 1;

        #[inline(always)]
        unsafe fn zero() -> Self {
            unsafe { _mm_setzero_si128() }
        }

        #[inline(always)]
        unsafe fn load<const CN: usize>(p: [*mut u16; 2]) -> Self {
            unsafe { load_u16_s32_fast::<CN>(p[0]) }
        }

        #[inline(always)]
        unsafe fn load_wide<const CN: usize>(p: [*mut u16; 2]) -> Self {
            unsafe { load_u16_s32_fast_wide::<CN>(p[0]) }
        }

        #[inline(always)]
        unsafe fn store<const CN: usize>(p: [*mut u16; 2], v: Self) {
            unsafe { store_u16_u32::<CN>(p[0], v) }
        }

        #[inline(always)]
        unsafe fn store_wide<const CN: usize>(p: [*mut u16; 2], v: Self) {
            unsafe { store_u16_u32_wide::<CN>(p[0], v) }
        }

        #[inline(always)]
        unsafe fn add(a: Self, b: Self) -> Self {
            unsafe { _mm_add_epi32(a, b) }
        }

        #[inline(always)]
        unsafe fn sub(a: Self, b: Self) -> Self {
            unsafe { _mm_sub_epi32(a, b) }
        }

        #[inline(always)]
        unsafe fn mul_n(a: Self, n: i32) -> Self {
            unsafe { _mm_mullo_epi32(a, _mm_set1_epi32(n)) }
        }

        #[inline(always)]
        unsafe fn div<const FORM: u8>(a: Self, scale: SumDivider) -> Self {
            unsafe { crate::sse::_mm_div_epi32::<FORM>(a, scale) }
        }

        #[inline(always)]
        unsafe fn read(p: *const i32) -> Self {
            unsafe { _mm_loadu_si128(p.cast()) }
        }

        #[inline(always)]
        unsafe fn write(p: *mut i32, v: Self) {
            unsafe { _mm_storeu_si128(p.cast(), v) }
        }
    }

    /// Two rows, one in each half.
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    impl PixelSums for __m256i {
        const ROWS: usize = 2;

        #[inline(always)]
        unsafe fn zero() -> Self {
            unsafe { _mm256_setzero_si256() }
        }

        #[inline(always)]
        unsafe fn load<const CN: usize>(p: [*mut u16; 2]) -> Self {
            unsafe {
                _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(load_u16_s32_fast::<CN>(p[0])),
                    load_u16_s32_fast::<CN>(p[1]),
                )
            }
        }

        #[inline(always)]
        unsafe fn load_wide<const CN: usize>(p: [*mut u16; 2]) -> Self {
            unsafe {
                _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(load_u16_s32_fast_wide::<CN>(p[0])),
                    load_u16_s32_fast_wide::<CN>(p[1]),
                )
            }
        }

        #[inline(always)]
        unsafe fn store<const CN: usize>(p: [*mut u16; 2], v: Self) {
            unsafe {
                store_u16_u32::<CN>(p[0], _mm256_castsi256_si128(v));
                store_u16_u32::<CN>(p[1], _mm256_extracti128_si256::<1>(v));
            }
        }

        #[inline(always)]
        unsafe fn store_wide<const CN: usize>(p: [*mut u16; 2], v: Self) {
            unsafe {
                store_u16_u32_wide::<CN>(p[0], _mm256_castsi256_si128(v));
                store_u16_u32_wide::<CN>(p[1], _mm256_extracti128_si256::<1>(v));
            }
        }

        #[inline(always)]
        unsafe fn add(a: Self, b: Self) -> Self {
            unsafe { _mm256_add_epi32(a, b) }
        }

        #[inline(always)]
        unsafe fn sub(a: Self, b: Self) -> Self {
            unsafe { _mm256_sub_epi32(a, b) }
        }

        #[inline(always)]
        unsafe fn mul_n(a: Self, n: i32) -> Self {
            unsafe { _mm256_mullo_epi32(a, _mm256_set1_epi32(n)) }
        }

        #[inline(always)]
        unsafe fn div<const FORM: u8>(a: Self, scale: SumDivider) -> Self {
            unsafe { crate::avx::_mm256_div_epi32::<FORM>(a, scale) }
        }

        #[inline(always)]
        unsafe fn read(p: *const i32) -> Self {
            unsafe { _mm256_loadu_si256(p.cast()) }
        }

        #[inline(always)]
        unsafe fn write(p: *mut i32, v: Self) {
            unsafe { _mm256_storeu_si256(p.cast(), v) }
        }
    }

    #[cfg(feature = "sse")]
    #[target_feature(enable = "sse4.1")]
    pub(super) fn horizontal_sse<const CN: usize>(
        pixels: &UnsafeSlice<u16>,
        stride: usize,
        width: u32,
        radius: u32,
        from: usize,
        to: usize,
    ) {
        let mut stack = vec![0i32; (2 * radius as usize + 1) * 8];
        unsafe {
            let rows = blur_row_groups::<__m128i, CN, 2, FULL>;
            let from = rows(pixels, stride, width, radius, from, to, &mut stack);
            let rows = blur_row_groups::<__m128i, CN, 1, FULL>;
            rows(pixels, stride, width, radius, from, to, &mut stack);
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn horizontal_avx<const CN: usize>(
        pixels: &UnsafeSlice<u16>,
        stride: usize,
        width: u32,
        radius: u32,
        from: usize,
        to: usize,
    ) {
        let mut stack = vec![0i32; (2 * radius as usize + 1) * 16];
        unsafe {
            let rows = blur_row_groups::<__m256i, CN, 2, FULL>;
            let from = rows(pixels, stride, width, radius, from, to, &mut stack);
            let rows = blur_row_groups::<__m256i, CN, 1, FULL>;
            let from = rows(pixels, stride, width, radius, from, to, &mut stack);
            let rows = blur_row_groups::<__m128i, CN, 1, FULL>;
            rows(pixels, stride, width, radius, from, to, &mut stack);
        }
    }
}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
mod neon {
    use super::{PixelSums, blur_row_groups};
    use crate::neon::{load_u16_s32_fast, load_u16_s32_fast_wide, store_u16x4, store_u16x4_wide};
    use crate::reciprocal::SumDivider;
    use crate::unsafe_slice::UnsafeSlice;
    use std::arch::aarch64::*;

    impl PixelSums for int32x4_t {
        const ROWS: usize = 1;

        #[inline(always)]
        unsafe fn zero() -> Self {
            unsafe { vdupq_n_s32(0) }
        }

        #[inline(always)]
        unsafe fn load<const CN: usize>(p: [*mut u16; 2]) -> Self {
            unsafe { load_u16_s32_fast::<CN>(p[0]) }
        }

        #[inline(always)]
        unsafe fn load_wide<const CN: usize>(p: [*mut u16; 2]) -> Self {
            unsafe { load_u16_s32_fast_wide::<CN>(p[0]) }
        }

        #[inline(always)]
        unsafe fn store<const CN: usize>(p: [*mut u16; 2], v: Self) {
            unsafe { store_u16x4::<CN>(p[0], vqmovun_s32(v)) }
        }

        #[inline(always)]
        unsafe fn store_wide<const CN: usize>(p: [*mut u16; 2], v: Self) {
            unsafe { store_u16x4_wide::<CN>(p[0], vqmovun_s32(v)) }
        }

        #[inline(always)]
        unsafe fn add(a: Self, b: Self) -> Self {
            unsafe { vaddq_s32(a, b) }
        }

        #[inline(always)]
        unsafe fn sub(a: Self, b: Self) -> Self {
            unsafe { vsubq_s32(a, b) }
        }

        #[inline(always)]
        unsafe fn mul_n(a: Self, n: i32) -> Self {
            unsafe { vmulq_n_s32(a, n) }
        }

        #[inline(always)]
        unsafe fn div<const FORM: u8>(a: Self, scale: SumDivider) -> Self {
            unsafe { crate::neon::vdivq_s32::<FORM>(a, scale) }
        }

        #[inline(always)]
        unsafe fn read(p: *const i32) -> Self {
            unsafe { vld1q_s32(p) }
        }

        #[inline(always)]
        unsafe fn write(p: *mut i32, v: Self) {
            unsafe { vst1q_s32(p, v) }
        }
    }

    pub(super) fn horizontal_neon<const CN: usize, const FORM: u8>(
        pixels: &UnsafeSlice<u16>,
        stride: usize,
        width: u32,
        radius: u32,
        from: usize,
        to: usize,
    ) {
        let mut stack = vec![0i32; (2 * radius as usize + 1) * 16];
        unsafe {
            let rows = blur_row_groups::<int32x4_t, CN, 4, FORM>;
            let from = rows(pixels, stride, width, radius, from, to, &mut stack);
            let rows = blur_row_groups::<int32x4_t, CN, 1, FORM>;
            rows(pixels, stride, width, radius, from, to, &mut stack);
        }
    }
}

/// The horizontal pass over the rows of `thread`, if the CPU has vectors for
/// it; `false` when the caller has to run the scalar pass. `radius` is one
/// whose sums fit 32 bits.
pub(crate) fn horizontal_u16<const CN: usize>(
    pixels: &UnsafeSlice<u16>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    thread: usize,
    total_threads: usize,
) -> bool {
    // a pixel is read before the one before it is written only from radius 1 on
    if radius == 0 || width == 0 || !(1..=4).contains(&CN) {
        return false;
    }
    let (from, to) = worker_bounds(height, thread, total_threads);
    let stride = stride as usize;
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { x86::horizontal_avx::<CN>(pixels, stride, width, radius, from, to) };
        return true;
    }
    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    if std::arch::is_x86_feature_detected!("sse4.1") {
        unsafe { x86::horizontal_sse::<CN>(pixels, stride, width, radius, from, to) };
        return true;
    }
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    {
        use crate::reciprocal::{FULL, SHORT, U16_SIGNED_RADIUS, UNSIGNED};
        let run = if radius < U16_SIGNED_RADIUS && stack_divider(radius).0.has_high {
            neon::horizontal_neon::<CN, SHORT>
        } else if radius < U16_SIGNED_RADIUS {
            neon::horizontal_neon::<CN, FULL>
        } else {
            neon::horizontal_neon::<CN, UNSIGNED>
        };
        run(pixels, stride, width, radius, from, to);
        true
    }
    #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
    false
}

#[derive(Clone, Copy)]
struct StackScale<const FORM: u8>(SumDivider);

impl<S: RowSimd, const FORM: u8> Finish<S> for StackScale<FORM> {
    fn with_initial(side: u32) -> (Self, i32) {
        let (divider, bias) = stack_divider(side - 1);
        (Self(divider), bias)
    }

    #[inline(always)]
    unsafe fn apply(self, v: S::I32) -> S::I32 {
        unsafe { S::div_i32::<FORM>(v, self.0) }
    }
}

/// The vertical pass over the columns of `thread`; as [horizontal_u16].
pub(crate) fn vertical_u16<const CN: usize>(
    pixels: &UnsafeSlice<u16>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    thread: usize,
    total_threads: usize,
) -> bool {
    let (from, to) = worker_bounds(width, thread, total_threads);
    use crate::reciprocal::FULL;
    macro_rules! pass {
        ($simd:ty, $form:ident) => {{
            fg_vertical_rows::<u16, FgInt<u16, $simd, StackScale<$form>>, CN>(
                pixels,
                stride,
                width,
                height,
                radius + 1,
                from as u32,
                to as u32,
                crate::EdgeMode::Clamp,
            );
            return true;
        }};
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        pass!(crate::avx::Avx2, FULL);
    }
    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    if std::arch::is_x86_feature_detected!("sse4.1") {
        pass!(crate::sse::Sse41, FULL);
    }
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    {
        use crate::reciprocal::{SHORT, U16_SIGNED_RADIUS, UNSIGNED};
        if radius < U16_SIGNED_RADIUS && stack_divider(radius).0.has_high {
            pass!(crate::neon::Neon, SHORT);
        }
        if radius < U16_SIGNED_RADIUS {
            pass!(crate::neon::Neon, FULL);
        }
        pass!(crate::neon::Neon, UNSIGNED);
    }
    #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stackblur::stack_blur_pass::StackBlurWorkingPass;
    use crate::stackblur::{HorizontalStackBlurPass, VerticalStackBlurPass};

    /// Both passes against the scalar ones, over the shapes that change the
    /// path taken: one pixel, rows shorter than the radius, row groups with
    /// rows left over, columns left after the blocks, and rows longer than
    /// what they hold.
    #[test]
    fn matches_the_scalar_passes() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut noise = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 48) as u16
        };
        let mut ran = false;
        for cn in [1usize, 2, 3, 4] {
            for (width, height) in [
                (1u32, 1u32),
                (1, 7),
                (2, 3),
                (5, 9),
                (37, 6),
                (131, 11),
                (300, 5),
            ] {
                for radius in [1u32, 2, 7, 38, 134, 135, 180, 181, 220, 254, 255] {
                    for pad in [0usize, 3] {
                        let stride = width as usize * cn + pad;
                        let before: Vec<u16> =
                            (0..stride * height as usize).map(|_| noise()).collect();
                        let run = |simd: bool, vertical: bool| -> Option<Vec<u16>> {
                            let mut image = before.clone();
                            let slice = UnsafeSlice::new(&mut image);
                            let (s, w, h) = (stride as u32, width, height);
                            macro_rules! go {
                                ($cn:literal) => {
                                    match (simd, vertical) {
                                        (true, false) => {
                                            horizontal_u16::<$cn>(&slice, s, w, h, radius, 0, 1)
                                        }
                                        (true, true) => {
                                            vertical_u16::<$cn>(&slice, s, w, h, radius, 0, 1)
                                        }
                                        (false, false) => {
                                            HorizontalStackBlurPass::<u16, i64, f64, $cn>::default(
                                            )
                                            .pass(&slice, s, w, h, radius, 0, 1);
                                            true
                                        }
                                        (false, true) => {
                                            VerticalStackBlurPass::<u16, i64, f64, $cn>::default()
                                                .pass(&slice, s, w, h, radius, 0, 1);
                                            true
                                        }
                                    }
                                };
                            }
                            let done = match cn {
                                1 => go!(1),
                                2 => go!(2),
                                3 => go!(3),
                                _ => go!(4),
                            };
                            done.then_some(image)
                        };
                        for vertical in [false, true] {
                            let Some(simd) = run(true, vertical) else {
                                continue;
                            };
                            ran = true;
                            assert_eq!(
                                simd,
                                run(false, vertical).unwrap(),
                                "{cn} channels, {width}x{height}, radius {radius}, pad {pad}, vertical {vertical}"
                            );
                        }
                    }
                }
            }
        }
        // without vectors there is nothing to compare
        let _ = ran;
    }
}
