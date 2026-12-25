/*
 * // Copyright (c) Radzivon Bartoshyk 4/2026. All rights reserved.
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
use crate::BlurError;
use crate::edge_mode::{reflect_index, reflect_index_101};
use crate::filter2d::fft_utils::fft_next_good_size_real;
use crate::to_storage::ToStorage;
use crate::unsafe_slice::UnsafeSlice;
use crate::util::{WorkerError, try_vec};
use crate::{BlurImageMut, EdgeMode, EdgeMode2D, FftNumber};
use novtb::{ThreadPool, parallel_range_with_context};
use num_complex::Complex;
use num_traits::{AsPrimitive, Zero};
use std::fmt::Debug;

pub(crate) struct FftConvolve<'a, T> {
    pub(crate) border_constant: T,
    pub(crate) edge_mode: EdgeMode2D,
    pub(crate) pool: &'a ThreadPool,
    pub(crate) block_rows: usize,
    pub(crate) block_cols: usize,
}

struct TileContext<T> {
    tile: Vec<T>,
    complex_tile: Vec<Complex<T>>,
    scratch: Vec<Complex<T>>,
}

impl<T: Copy + 'static + Zero + FftNumber> FftConvolve<'_, T>
where
    f64: AsPrimitive<T>,
{
    fn fill_tile(
        &self,
        tile: &mut [T],
        tile_cols: usize,
        signal: &[T],
        sig_rows: usize,
        sig_cols: usize,
        src_row_start: isize,
        src_col_start: isize,
    ) {
        tile.chunks_exact_mut(tile_cols)
            .enumerate()
            .for_each(|(tr, row)| {
                let sr = src_row_start + tr as isize;

                // Row completely out of signal bounds — fill entire row via sample
                if sr < 0 || sr >= sig_rows as isize {
                    row.iter_mut().enumerate().for_each(|(tc, pixel)| {
                        let sc = src_col_start + tc as isize;
                        *pixel = self.sample(signal, sig_rows, sig_cols, sr, sc);
                    });
                    return;
                }

                // Row is valid — find the column overlap range
                // [col_start_in_tile, col_end_in_tile) maps to valid signal columns
                let col_start_in_tile = ((-src_col_start).max(0) as usize).min(tile_cols);
                let col_end_in_tile =
                    ((sig_cols as isize - src_col_start).max(0) as usize).min(tile_cols);

                // Left border columns — out of bounds horizontally
                row[..col_start_in_tile]
                    .iter_mut()
                    .enumerate()
                    .for_each(|(tc, pixel)| {
                        let sc = src_col_start + tc as isize;
                        *pixel = self.sample(signal, sig_rows, sig_cols, sr, sc);
                    });

                // Center — bulk memcpy directly from signal row, no bounds check needed
                if col_start_in_tile < col_end_in_tile {
                    let sig_col_start = (src_col_start + col_start_in_tile as isize) as usize;
                    let sig_row_offset = sr as usize * sig_cols + sig_col_start;
                    let copy_len = col_end_in_tile - col_start_in_tile;
                    row[col_start_in_tile..col_end_in_tile]
                        .copy_from_slice(&signal[sig_row_offset..sig_row_offset + copy_len]);
                }

                // Right border columns — out of bounds horizontally
                row[col_end_in_tile..]
                    .iter_mut()
                    .enumerate()
                    .for_each(|(tc, pixel)| {
                        let sc = src_col_start + (col_end_in_tile + tc) as isize;
                        *pixel = self.sample(signal, sig_rows, sig_cols, sr, sc);
                    });
            });
    }

    #[inline]
    fn sample(&self, signal: &[T], sig_rows: usize, sig_cols: usize, r: isize, c: isize) -> T {
        let h = sig_rows as isize;
        let w = sig_cols as isize;

        if r >= 0 && r < h && c >= 0 && c < w {
            return *unsafe { signal.get_unchecked(r as usize * sig_cols + c as usize) };
        }

        // Each axis follows its own edge mode, and only when it is out of range itself.
        let er = if r >= 0 && r < h {
            r
        } else {
            match self.edge_mode.vertical {
                EdgeMode::Constant => return self.border_constant,
                EdgeMode::Clamp => r.clamp(0, h - 1),
                EdgeMode::Reflect => reflect_index(r, h) as isize,
                EdgeMode::Reflect101 => reflect_index_101(r, h) as isize,
                EdgeMode::Wrap => r.rem_euclid(h),
            }
        };

        let ec = if c >= 0 && c < w {
            c
        } else {
            match self.edge_mode.horizontal {
                EdgeMode::Constant => return self.border_constant,
                EdgeMode::Clamp => c.clamp(0, w - 1),
                EdgeMode::Reflect => reflect_index(c, w) as isize,
                EdgeMode::Reflect101 => reflect_index_101(c, w) as isize,
                EdgeMode::Wrap => c.rem_euclid(w),
            }
        };

        signal[er as usize * sig_cols + ec as usize]
    }

    pub(crate) fn overlap_save_2d<K: Clone + Debug + Default + Copy + 'static + Send + Sync>(
        &self,
        dst: &mut BlurImageMut<K>,
        signal: &[T],
        sig_rows: usize,
        sig_cols: usize,
        kernel: &[T],
        ker_rows: usize,
        ker_cols: usize,
    ) -> Result<(), BlurError>
    where
        T: ToStorage<K>,
    {
        assert_eq!(signal.len(), sig_rows * sig_cols);
        assert_eq!(kernel.len(), ker_rows * ker_cols);

        let fft_rows = fft_next_good_size_real(self.block_rows + ker_rows - 1);
        let fft_cols = fft_next_good_size_real(self.block_cols + ker_cols - 1);
        let step_rows = fft_rows - (ker_rows - 1);
        let step_cols = fft_cols - (ker_cols - 1);

        let tile_len = fft_rows * fft_cols;
        let complex_tile_len = fft_rows * ((fft_cols / 2) + 1);

        let mut ker_spec = try_vec(Complex::new(T::zero(), T::zero()), complex_tile_len)?;
        // Mirrored kernel: the linear convolution with it is the correlation `filter_2d` computes.
        let mut ker_arena = try_vec(T::zero(), tile_len)?;
        ker_arena
            .chunks_exact_mut(fft_cols)
            .zip(kernel.chunks_exact(ker_cols).rev())
            .for_each(|(arena_row, ker_row)| {
                for (dst, &src) in arena_row[..ker_cols].iter_mut().zip(ker_row.iter().rev()) {
                    *dst = src;
                }
            });

        let r2c = T::make_r2c_executor(fft_cols, fft_rows, 1)?;
        let c2r = T::make_c2r_executor(fft_cols, fft_rows, 1)?;

        let half_r = ker_rows / 2; // row offset into full conv output
        let half_c = ker_cols / 2; // col offset into full conv output

        let total_scratch = r2c.scratch_length().max(c2r.scratch_length());

        r2c.execute(&ker_arena, &mut ker_spec)
            .map_err(|x| BlurError::FftError(x.to_string()))?;

        // Only the centerd `sig_rows x sig_cols` part of the full linear convolution is kept:
        // destination pixel (y, x) is full-output pixel (y + half_r, x + half_c).
        let num_row_frames = sig_rows.div_ceil(step_rows);
        let num_col_frames = sig_cols.div_ceil(step_cols);
        let total_frames = num_row_frames * num_col_frames;

        let dst_stride = dst.row_stride() as usize;
        let unsafe_dst = UnsafeSlice::new(dst.data.borrow_mut());

        let error = WorkerError::default();
        parallel_range_with_context(
            self.pool,
            total_frames,
            || {
                let zero = Complex::new(T::zero(), T::zero());
                Some(TileContext {
                    tile: error.capture(try_vec(T::zero(), tile_len))?,
                    complex_tile: error.capture(try_vec(zero, complex_tile_len))?,
                    scratch: error.capture(try_vec(zero, total_scratch))?,
                })
            },
            |frame_idx, ctx| {
                // Without its buffers a worker has nothing to do, the error is kept.
                let Some(ctx) = ctx else {
                    return;
                };
                let fr = frame_idx / num_col_frames;
                let fc = frame_idx % num_col_frames;

                // Destination block this frame produces.
                let dst_row = fr * step_rows;
                let dst_col = fc * step_cols;
                let src_row = (dst_row + half_r) as isize - (ker_rows as isize - 1);
                let src_col = (dst_col + half_c) as isize - (ker_cols as isize - 1);

                self.fill_tile(
                    &mut ctx.tile,
                    fft_cols,
                    signal,
                    sig_rows,
                    sig_cols,
                    src_row,
                    src_col,
                );

                _ = r2c.execute_with_scratch(&ctx.tile, &mut ctx.complex_tile, &mut ctx.scratch);
                T::mul_spectrum(
                    &mut ctx.complex_tile,
                    &ker_spec,
                    (fft_cols / 2) + 1,
                    fft_rows,
                    (1. / (fft_rows * fft_cols) as f64).as_(),
                );
                _ = c2r.execute_with_scratch(
                    &mut ctx.complex_tile,
                    &mut ctx.tile,
                    &mut ctx.scratch,
                );

                let valid_rows = step_rows.min(sig_rows - dst_row);
                let valid_cols = step_cols.min(sig_cols - dst_col);

                // Frames own disjoint destination blocks, so no two write the same pixel.
                for vr in 0..valid_rows {
                    let tile_offset = (ker_rows - 1 + vr) * fft_cols + (ker_cols - 1);
                    let dst_offset = (dst_row + vr) * dst_stride + dst_col;
                    let dst_slice = unsafe {
                        std::slice::from_raw_parts_mut(unsafe_dst.get_ptr(dst_offset), valid_cols)
                    };
                    dst_slice
                        .iter_mut()
                        .zip(ctx.tile[tile_offset..tile_offset + valid_cols].iter())
                        .for_each(|(d, s)| *d = s.to_());
                }
            },
        );
        error.finish()
    }
}
