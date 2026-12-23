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
//! The vertical pass, taken row by row.
//!
//! Walking one column down the whole image touches a new cache line on every
//! step, and its neighbors in that line are not used until the walk is over,
//! by which time the line has left the cache. On a large image every line is
//! then fetched once per column group instead of once, and a row stride that
//! is a multiple of the page size adds a set conflict and a page change to
//! each step.
//!
//! Here the running sums and the stack of a whole strip of columns live in
//! small arrays, and each image row is read and written once, left to right.
//! Columns do not interact, so the arithmetic of every column is what the
//! column walk does and the output is the same.
use crate::unsafe_slice::UnsafeSlice;

/// State a strip may hold before it is narrowed.
const STATE_BUDGET: usize = 4 << 20;
/// A strip is not narrowed below this many bytes of a row: every strip jumps
/// from the end of its part of a row to the start of the next, and short runs
/// between the jumps cost more than the state they save.
pub(crate) const SHORTEST_STRIP: usize = 4096;
/// State past which a strip is narrowed all the same; only a radius in the
/// thousands gets here.
const STATE_LIMIT: usize = 16 << 20;

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
pub(crate) use crate::row_simd::Lines;

/// The arithmetic of one vertical pass over a strip of `n` elements.
///
/// A row is still in the image until its output is written, so the stack only
/// keeps the rows that have been overwritten and are still inside the window:
/// `radius + 1` slots of `n` elements.
pub(crate) trait RowsKernel<T> {
    /// Strips are a whole number of blocks of this many elements.
    const BLOCK: usize;

    /// Bytes of state held for each element of a strip.
    fn state_per_element(radius: u32) -> usize;

    /// State for strips of up to `n` elements.
    fn new(radius: u32, n: usize) -> Self;

    /// Starts a strip from the first image row, which also stands for the
    /// rows above it: fills every slot with it.
    ///
    /// # Safety
    /// `row` is valid for `n` elements, `n` a multiple of `BLOCK`.
    unsafe fn first(&mut self, row: *const T, n: usize);

    /// Takes in the row `i` below the first, `1..=radius`.
    ///
    /// # Safety
    /// As [RowsKernel::first].
    unsafe fn lead(&mut self, i: u32, row: *const T, n: usize);

    /// Writes one output row to `dst` and moves the window down by one row:
    /// `src` enters it, `next` becomes its center and takes `slot` from the
    /// row that leaves.
    ///
    /// # Safety
    /// As [RowsKernel::first]; `dst` overlaps neither `next` nor `src`.
    unsafe fn step(&mut self, dst: *mut T, next: *const T, src: *const T, slot: usize, n: usize);

    /// Writes the last output row.
    ///
    /// # Safety
    /// As [RowsKernel::first].
    unsafe fn last(&mut self, dst: *mut T, n: usize);
}

/// Elements per strip for `total` elements of a row.
fn strip_len<T>(total: usize, state_per_element: usize, block: usize) -> usize {
    strip_len_within::<T>(total, state_per_element, block, STATE_BUDGET)
}

/// Elements per strip for `total` elements of a row, the state of a strip
/// kept to `budget` bytes where the strip stays long enough.
pub(crate) fn strip_len_within<T>(
    total: usize,
    state_per_element: usize,
    block: usize,
    budget: usize,
) -> usize {
    let state = state_per_element.max(1);
    let shortest = (SHORTEST_STRIP / size_of::<T>().max(1)).min(STATE_LIMIT / state);
    let widest = (budget / state).max(shortest).max(block);
    // equal strips, the remainder spread over them instead of left as a sliver
    let strips = (total / widest).max(1);
    total.div_ceil(strips).next_multiple_of(block).min(total)
}

/// Blurs the columns of elements `start..end` of every row, as far as whole
/// blocks of `K` go, and returns the first element left for the caller.
///
/// # Safety
/// `pixels` holds `height` rows of at least `end` elements, `stride` elements
/// apart, and nothing else writes to those columns meanwhile.
pub(crate) fn blur_rows<T, K: RowsKernel<T>>(
    pixels: &UnsafeSlice<T>,
    stride: usize,
    height: u32,
    radius: u32,
    start: usize,
    end: usize,
) -> usize {
    let total = (end - start) / K::BLOCK * K::BLOCK;
    if total == 0 || height == 0 {
        return start;
    }
    if radius == 0 {
        // nothing to blur
        return start + total;
    }
    let strip = strip_len::<T>(total, K::state_per_element(radius), K::BLOCK);
    let mut kernel = K::new(radius, strip);

    let hm = height - 1;
    let end = start + total;
    let mut x = start;
    while x < end {
        let n = strip.min(end - x);
        let row = |y: u32| pixels.get_ptr(x + y as usize * stride);
        unsafe {
            kernel.first(row(0), n);
            for i in 1..=radius {
                kernel.lead(i, row(i.min(hm)), n);
            }
            // Before row `y` is written the slots hold rows `y - radius..=y`,
            // the oldest in `slot`.
            let mut slot = 0usize;
            for y in 0..hm {
                let src = row(y.saturating_add(radius).saturating_add(1).min(hm));
                kernel.step(row(y), row(y + 1), src, slot, n);
                slot += 1;
                if slot > radius as usize {
                    slot = 0;
                }
            }
            kernel.last(row(hm), n);
        }
        x += n;
    }
    end
}

/// What the kernels are checked against in their unit tests.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    /// `(radius, height)` pairs: both sides of the 16-bit state limits, images
    /// shorter than the radius, and single rows.
    const CASES: [(u32, u32); 18] = [
        (1, 1),
        (1, 2),
        (1, 9),
        (2, 3),
        (3, 37),
        (7, 5),
        (7, 16),
        (31, 70),
        (126, 9),
        (127, 2),
        (127, 130),
        (128, 2),
        (128, 9),
        (255, 3),
        (256, 20),
        (257, 20),
        (300, 2),
        (700, 4),
    ];

    fn noise(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }

    /// Blurs random images with `K` and hands each one to `check` as
    /// `(radius, before, after, columns, stride, height)`; `columns` is the
    /// range of elements of a row that had to be blurred.
    fn run<T: Copy + PartialEq + std::fmt::Debug, K: RowsKernel<T>>(
        sample: impl Fn(u32) -> T,
        mut check: impl FnMut(u32, &[T], &[T], std::ops::Range<usize>, usize, usize),
    ) {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for (radius, height) in CASES {
            // enough for two strips, and a few blocks
            let two_strips = (2 * STATE_BUDGET / K::state_per_element(radius)).max(4096 * 2);
            for (blocks, pattern) in [
                (1, 0),
                (3, 0),
                (3, 1),
                (3, 2),
                (two_strips.div_ceil(K::BLOCK) + 1, 0),
            ] {
                // The checks take every row for each row of each element:
                // two strips only where that stays small, which leaves both
                // sides of the 16-bit state limits.
                if blocks > 3 && two_strips * (height * height) as usize > 1_000_000 {
                    continue;
                }
                // an offset, a part of a block left over, and padding after the row
                let (start, left, pad) = (3usize, K::BLOCK / 2, 5usize);
                let end = start + blocks * K::BLOCK + left;
                let stride = end + pad;
                let height = height as usize;
                // noise, or the largest step there is, up or down, which takes
                // the running sums to their limits
                let (low, high) = (sample(0), sample(u32::MAX));
                let before: Vec<T> = (0..stride * height)
                    .map(|i| match (pattern, i / stride < height / 2) {
                        (0, _) => sample(noise(&mut seed)),
                        (1, true) | (2, false) => low,
                        _ => high,
                    })
                    .collect();
                let mut after = before.clone();
                let slice = UnsafeSlice::new(&mut after);
                let next = blur_rows::<T, K>(&slice, stride, height as u32, radius, start, end);
                let case =
                    format!("radius {radius}, {height} rows, {blocks} blocks, pattern {pattern}");
                assert_eq!(next, end - left, "{case}: first element left");
                for y in 0..height {
                    let row = y * stride;
                    assert_eq!(
                        &after[row..row + start],
                        &before[row..row + start],
                        "{case}: row {y}, before the columns"
                    );
                    assert_eq!(
                        &after[row + next..row + stride],
                        &before[row + next..row + stride],
                        "{case}: row {y}, after the columns"
                    );
                }
                check(radius, &before, &after, start..next, stride, height);
            }
        }
    }

    /// Integer kernels: every output is `pixel(sum, radius)` of the exact
    /// weighted sum, the weights `1, 2, ..., radius + 1, ..., 2, 1` over rows
    /// that repeat the first and the last one past the edges.
    pub(crate) fn check_integer<T, K>(sample: impl Fn(u32) -> T, pixel: impl Fn(i64, u32) -> T)
    where
        T: Copy + PartialEq + std::fmt::Debug + Into<i64>,
        K: RowsKernel<T>,
    {
        run::<T, K>(sample, |radius, before, after, columns, stride, height| {
            let r = radius as i64;
            for y in 0..height {
                let mut weights = vec![0i64; height];
                for k in -r..=r {
                    weights[(y as i64 + k).clamp(0, height as i64 - 1) as usize] += r + 1 - k.abs();
                }
                for x in columns.clone() {
                    let sum: i64 = (0..height)
                        .map(|j| weights[j] * before[j * stride + x].into())
                        .sum();
                    assert_eq!(
                        after[y * stride + x],
                        pixel(sum, radius),
                        "radius {radius}, {height} rows: row {y}, element {x}, sum {sum}"
                    );
                }
            }
        });
    }

    /// Float kernels: a float sum depends on the order of its terms, so every
    /// output is that of the column loop, run here one sample at a time.
    /// `fused` says whether the first rows go in with fused multiply-adds.
    pub(crate) fn check_float<T, K>(
        fused: bool,
        sample: impl Fn(u32) -> T,
        to_f32: impl Fn(T) -> f32,
        from_f32: impl Fn(f32) -> T,
    ) where
        T: Copy + PartialEq + std::fmt::Debug,
        K: RowsKernel<T>,
    {
        let weigh = |sum: f32, px: f32, weight: f32| {
            if fused {
                px.mul_add(weight, sum)
            } else {
                sum + px * weight
            }
        };
        run::<T, K>(sample, |radius, before, after, columns, stride, height| {
            let scale = 1. / ((radius as f32 + 1.) * (radius as f32 + 1.));
            let (r, hm) = (radius as usize, height - 1);
            for x in columns {
                let px = |row: usize| to_f32(before[row.min(hm) * stride + x]);
                let (mut sum, mut sum_in, mut sum_out) = (0f32, 0f32, 0f32);
                for i in 0..=r {
                    sum = weigh(sum, px(0), (i + 1) as f32);
                    sum_out += px(0);
                }
                for i in 1..=r {
                    sum = weigh(sum, px(i), (r + 1 - i) as f32);
                    sum_in += px(i);
                }
                for y in 0..height {
                    assert_eq!(
                        after[y * stride + x],
                        from_f32(sum * scale),
                        "radius {radius}, {height} rows: row {y}, element {x}"
                    );
                    sum -= sum_out;
                    sum_out -= px(y.saturating_sub(r));
                    sum_in += px(y + r + 1);
                    sum += sum_in;
                    sum_out += px(y + 1);
                    sum_in -= px(y + 1);
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_are_whole_blocks_within_the_state_limits() {
        for block in [1usize, 4, 12, 16, 32] {
            for blocks in [1usize, 2, 3, 100, 1000, 100_000] {
                let total = blocks * block;
                for state in [3usize, 29, 521, 2911, 11_608, 400_012] {
                    let strip = strip_len::<u8>(total, state, block);
                    let case = format!("{total} elements, {state} bytes each, blocks of {block}");
                    assert!(strip >= block && strip <= total, "{case}: {strip}");
                    assert_eq!(strip % block, 0, "{case}: {strip}");
                    // a strip of twice the widest would have been split
                    let state_held = (strip - block) * state;
                    if strip > 2 * SHORTEST_STRIP {
                        assert!(state_held <= 2 * STATE_BUDGET, "{case}: {strip}");
                    }
                    if strip > 2 * block {
                        assert!(state_held <= 2 * STATE_LIMIT, "{case}: {strip}");
                    }
                    if strip < total {
                        let narrow = strip < SHORTEST_STRIP;
                        assert!(
                            !narrow || strip * state * 2 > STATE_LIMIT / 2,
                            "{case}: {strip}"
                        );
                    }
                }
            }
        }
    }
}
