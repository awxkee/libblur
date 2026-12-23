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
//! The box passes of float samples, written once over [RowSimd].
//!
//! The window sums are `f64`, see [BoxMean] for why, and every kernel here
//! adds in the order the scalar passes do, so that a row or a column comes
//! out the same whichever of them blurs it.
use crate::box_filter::box_blur::BoxMean;
use crate::primitives::PrimitiveCast;
use crate::row_simd::{FloatSample, RowSimd};
use crate::unsafe_slice::UnsafeSlice;

/// The most rows [box_horizontal_float] blurs at once: a plane, eight rows to
/// a vector, four vectors.
const MOST_ROWS: usize = 32;

/// Rows [box_horizontal_float] blurs at once with vectors of `lanes` 32-bit
/// values, `side_by_side` of them: given fewer, it blurs the last one more
/// than once.
pub(crate) const fn rows_at_once(lanes: usize, channels: usize, side_by_side: usize) -> usize {
    let taken = if channels == 3 { 4 } else { channels };
    lanes / taken * side_by_side
}

/// The horizontal pass over rows `start_y..end_y` of `src`.
///
/// A vector holds a pixel of each of a few rows, or one sample of each of
/// `S::LANES` rows of a plane, and `G` vectors go side by side: a pixel
/// waits for the one before it in its row, and rows do not wait for each
/// other. Only for a CPU with the instructions of `S`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn box_horizontal_float<T, S, const CN: usize, const G: usize>(
    src: &[T],
    src_stride: u32,
    dst: &UnsafeSlice<T>,
    dst_stride: u32,
    width: u32,
    radius: u32,
    start_y: u32,
    end_y: u32,
) where
    T: FloatSample<S>,
    S: RowSimd,
{
    const { assert!(S::F16 || !T::HALF) };
    const { assert!(CN >= 1 && CN <= 4 && S::LANES <= 8 && G >= 1 && G <= 4) };
    const { assert!(rows_at_once(S::LANES, CN, G) <= MOST_ROWS) };
    if start_y >= end_y || width == 0 {
        return;
    }
    let row_len = width as usize * CN;
    // the rows read, the last one without the padding of its stride
    assert!(src.len() >= (end_y as usize - 1) * src_stride as usize + row_len);
    assert!(dst.len() >= (end_y as usize - 1) * dst_stride as usize + row_len);
    // SAFETY: the rows are in `src`, the same ones of `dst` are this call's
    // alone, and the caller has checked the CPU
    unsafe {
        S::run(
            #[inline(always)]
            || {
                horizontal_rows::<T, S, CN, G>(
                    src, src_stride, dst, dst_stride, width, radius, start_y, end_y,
                )
            },
        )
    }
}

/// # Safety
/// Rows `start..end` of `width` pixels are in `src`, and the same rows of
/// `dst` are nobody else's meanwhile; as [RowSimd].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn horizontal_rows<T, S, const CN: usize, const G: usize>(
    src: &[T],
    src_stride: u32,
    dst: &UnsafeSlice<T>,
    dst_stride: u32,
    width: u32,
    radius: u32,
    start: u32,
    end: u32,
) where
    T: FloatSample<S>,
    S: RowSimd,
{
    // three channels take four lanes
    let lanes = if CN == 3 { 4 } else { CN };
    let rows_in_vector = S::LANES / lanes;
    let (w, half) = (width as i64, radius as i64);
    let row_len = width as usize * CN;
    unsafe {
        let scale = S::splat_f64(1f64 / (radius as f64 * 2. + 1.));
        let edge = S::splat_f64(radius as f64 + 1.);
        let zero = S::splat_f64(0.);
        let mut y = start as usize;
        while y < end as usize {
            // Past the last row the last one again: it is blurred in more
            // than one lane, to the same values.
            let from: [*const T; MOST_ROWS] = std::array::from_fn(|k| {
                src.as_ptr()
                    .add((y + k).min(end as usize - 1) * src_stride as usize)
            });
            let to: [*mut T; MOST_ROWS] = std::array::from_fn(|k| {
                dst.get_ptr((y + k).min(end as usize - 1) * dst_stride as usize)
            });
            // The pixel at sample `$at` of each row of the group `$g`, as
            // `f64`. The fourth lane of three channels is the sample after
            // the pixel, where the row has one, which `$wide` says: read
            // with the pixel as one vector, summed with it, and written
            // only where the pixel after it is written next.
            macro_rules! pixel {
                ($g:expr, $at:expr, $wide:expr) => {{
                    let at: usize = $at;
                    let mut samples = [T::default(); 8];
                    for j in 0..rows_in_vector {
                        let p = from[$g * rows_in_vector + j].add(at);
                        let to = samples.as_mut_ptr().add(j * lanes);
                        // either way a copy of a length the compiler knows
                        if $wide {
                            std::ptr::copy_nonoverlapping(p, to, lanes);
                        } else {
                            std::ptr::copy_nonoverlapping(p, to, CN);
                        }
                    }
                    // widened before anything is done with them
                    S::widen_f32(T::load(samples.as_ptr()))
                }};
                ($g:expr, $at:expr) => {
                    pixel!($g, $at, $at + lanes <= row_len)
                };
            }
            // the first pixel as often as the window hangs over the edge,
            // then the pixels after it
            let mut sums = [[zero; 2]; G];
            for (g, sum) in sums.iter_mut().enumerate() {
                let first = pixel!(g, 0);
                *sum = [S::mul_f64(first[0], edge), S::mul_f64(first[1], edge)];
            }
            for x in 1..=half {
                let at = x.min(w - 1) as usize * CN;
                for (g, sum) in sums.iter_mut().enumerate() {
                    let px = pixel!(g, at);
                    *sum = [S::add_f64(sum[0], px[0]), S::add_f64(sum[1], px[1])];
                }
            }
            // Writes pixel `$x` and moves the window on: pixel `$next`
            // comes in, pixel `$previous` goes. With `$whole` no pixel of
            // the three is the last of its row, and all are read and
            // written as whole vectors.
            macro_rules! step {
                ($x:expr, $next:expr, $previous:expr, $whole:tt) => {{
                    let at = $x as usize * CN;
                    let (next, previous) = ($next as usize * CN, $previous as usize * CN);
                    for g in 0..G {
                        let mut samples = [T::default(); 8];
                        let mean = [S::mul_f64(sums[g][0], scale), S::mul_f64(sums[g][1], scale)];
                        T::store(samples.as_mut_ptr(), S::narrow_f64(mean));
                        for j in 0..rows_in_vector {
                            let (from, to) = (
                                samples.as_ptr().add(j * lanes),
                                to[g * rows_in_vector + j].add(at),
                            );
                            if $whole {
                                std::ptr::copy_nonoverlapping(from, to, lanes);
                            } else {
                                std::ptr::copy_nonoverlapping(from, to, CN);
                            }
                        }
                        let (coming, going) = if $whole {
                            (pixel!(g, next, true), pixel!(g, previous, true))
                        } else {
                            (pixel!(g, next), pixel!(g, previous))
                        };
                        for k in 0..2 {
                            sums[g][k] = S::add_f64(sums[g][k], S::sub_f64(coming[k], going[k]));
                        }
                    }
                }};
            }
            // Only the first and the last pixels have a window over an
            // edge; in one loop with the others, every step would ask. The
            // pixel that comes in at a plain step is never the last one.
            let head = half.min(w);
            let plain = (w - half - 2).max(head);
            for x in 0..head {
                step!(x, (x + half + 1).min(w - 1), 0, false);
            }
            for x in head..plain {
                step!(x, x + half + 1, x - half, true);
            }
            for x in plain..w {
                step!(x, (x + half + 1).min(w - 1), (x - half).max(0), false);
            }
            y += rows_in_vector * G;
        }
    }
}

/// One row of a vertical pass: `dst` is the mean of the sums, which then
/// take `next` in and let `previous` go.
///
/// # Safety
/// The four are valid for `n` values and the sums overlap none of the
/// others; as [RowSimd].
#[inline(always)]
unsafe fn sum_row<T, S, const UNROLL: bool>(
    previous: *const T,
    next: *const T,
    dst: *mut T,
    sums: *mut f64,
    n: usize,
    scale: f64,
) where
    T: FloatSample<S> + PrimitiveCast<f64>,
    S: RowSimd,
    f64: BoxMean<T, f64>,
{
    let half = S::LANES / 2;
    unsafe {
        let v_scale = S::splat_f64(scale);
        macro_rules! step {
            ($i:expr) => {{
                let i: usize = $i;
                let sum = [S::load_f64(sums.add(i)), S::load_f64(sums.add(i + half))];
                let mean = [S::mul_f64(sum[0], v_scale), S::mul_f64(sum[1], v_scale)];
                T::store(dst.add(i), S::narrow_f64(mean));
                let coming = S::widen_f32(T::load(next.add(i)));
                let going = S::widen_f32(T::load(previous.add(i)));
                S::store_f64(
                    sums.add(i),
                    S::add_f64(sum[0], S::sub_f64(coming[0], going[0])),
                );
                S::store_f64(
                    sums.add(i + half),
                    S::add_f64(sum[1], S::sub_f64(coming[1], going[1])),
                );
            }};
        }
        // Four independent vectors per iteration help the 128-bit
        // vertical pass. The wider vectors and the ring pass, which
        // reads recently written rows, ran best with the smaller loop.
        let mut i = 0;
        if UNROLL && S::LANES == 4 {
            while i + 4 * S::LANES <= n {
                for _ in 0..4 {
                    step!(i);
                    i += S::LANES;
                }
            }
        }
        while i + S::LANES <= n {
            step!(i);
            i += S::LANES;
        }
        while i < n {
            let sum = *sums.add(i);
            *dst.add(i) = <f64 as BoxMean<T, f64>>::mean(scale, sum);
            *sums.add(i) = <f64 as BoxMean<T, f64>>::slide(sum, *next.add(i), *previous.add(i));
            i += 1;
        }
    }
}

/// The row of a ring filter: `src` is the row that leaves the window and the
/// one that enters it. Only for a CPU with the instructions of `S`.
pub(crate) fn box_ring_row_float<T, S>(
    src: &[&[T]; 2],
    dst: &mut [T],
    working_row: &mut [f64],
    radius: u32,
) where
    T: FloatSample<S> + PrimitiveCast<f64>,
    S: RowSimd,
    f64: BoxMean<T, f64>,
{
    const { assert!(S::F16 || !T::HALF) };
    let n = dst
        .len()
        .min(working_row.len())
        .min(src[0].len())
        .min(src[1].len());
    let scale = <f64 as BoxMean<T, f64>>::new(radius * 2 + 1);
    // SAFETY: `n` is in all four, and the caller has checked the CPU
    unsafe {
        S::run(
            #[inline(always)]
            || {
                sum_row::<T, S, false>(
                    src[0].as_ptr(),
                    src[1].as_ptr(),
                    dst.as_mut_ptr(),
                    working_row.as_mut_ptr(),
                    n,
                    scale,
                )
            },
        )
    }
}

/// The vertical pass over the columns `start_x..end_x`, counted in samples.
/// Only for a CPU with the instructions of `S`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn box_vertical_float<T, S>(
    src: &[T],
    src_stride: u32,
    dst: &UnsafeSlice<T>,
    dst_stride: u32,
    _: u32,
    height: u32,
    radius: u32,
    start_x: u32,
    end_x: u32,
) where
    T: FloatSample<S> + PrimitiveCast<f64>,
    S: RowSimd,
    f64: BoxMean<T, f64>,
{
    const { assert!(S::F16 || !T::HALF) };
    if start_x >= end_x || height == 0 {
        return;
    }
    let (from, n) = (start_x as usize, (end_x - start_x) as usize);
    let (stride, rows, half) = (src_stride as usize, height as usize, radius as usize);
    assert!(src.len() >= (rows - 1) * stride + end_x as usize);
    assert!(dst.len() >= (rows - 1) * dst_stride as usize + end_x as usize);
    let scale = <f64 as BoxMean<T, f64>>::new(radius * 2 + 1);
    // the first row as often as the window hangs over the edge, then the
    // rows after it
    let edge = radius as f64 + 1.;
    let mut sums: Vec<f64> = src[from..from + n]
        .iter()
        .map(|v| v.cast_() * edge)
        .collect();
    for y in 1..=half {
        let row = y.min(rows - 1) * stride + from;
        for (sum, v) in sums.iter_mut().zip(&src[row..row + n]) {
            *sum += v.cast_();
        }
    }
    // SAFETY: the rows are in `src`, the columns of `dst` are this call's
    // alone, and the caller has checked the CPU
    unsafe {
        S::run(
            #[inline(always)]
            || {
                for y in 0..rows {
                    let next = (y + half + 1).min(rows - 1) * stride + from;
                    let previous = y.saturating_sub(half) * stride + from;
                    sum_row::<T, S, true>(
                        src.as_ptr().add(previous),
                        src.as_ptr().add(next),
                        dst.get_ptr(y * dst_stride as usize + from),
                        sums.as_mut_ptr(),
                        n,
                        scale,
                    );
                }
            },
        )
    }
}
