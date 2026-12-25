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
use crate::edge_mode::clamp_edge;
use crate::filter1d::arena::{Arena, make_arena_columns, make_arena_row, write_arena_row};
use crate::filter1d::filter_1d_column_handler::{
    Filter1DColumnHandler, Filter1DColumnHandlerMultipleRows,
};
use crate::filter1d::filter_1d_row_handler::Filter1DRowHandler;
use crate::filter1d::filter_element::KernelShape;
use crate::filter1d::filter_scan::{is_symmetric_1d, scan_se_1d_flat};
use crate::primitives::PrimitiveCast;
use crate::safe_math::{SafeAdd, SafeMul};
use crate::to_storage::ToStorage;
use crate::util::{WorkerError, try_vec};
use crate::{
    BlurError, BlurImage, BlurImageMut, EdgeMode, EdgeMode2D, ImageSize, Scalar, ThreadingPolicy,
};
use novtb::{ParallelZonedIterator, TbSliceMut};
use num_traits::MulAdd;
use std::fmt::Debug;
use std::ops::Mul;

/// Performs 2D separable convolution on the image.
///
/// This method does exact convolution on the image without any approximations using required
/// intermediate type based on kernel data type.
///
/// # Arguments
///
/// * `image`: Source image
/// * `destination`: Destination image
/// * `row_kernel`: Row kernel, *size must be odd*!
/// * `column_kernel`: Column kernel, *size must be odd*!
/// * `edge_modes`: See [EdgeMode] and [EdgeMode2D] for more info.
/// * `border_constant`: If [EdgeMode::Constant] border will be replaced with this provided [Scalar] value
/// * `threading_policy`: See [ThreadingPolicy] for more info
///
/// returns: Result<(), String>
///
/// # Examples
///
/// See [crate::gaussian_blur] for example
///
pub fn filter_1d_exact<T, F, const N: usize>(
    image: &BlurImage<T>,
    destination: &mut BlurImageMut<T>,
    row_kernel: &[F],
    column_kernel: &[F],
    edge_modes: EdgeMode2D,
    border_constant: Scalar,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError>
where
    T: Copy
        + PrimitiveCast<F>
        + Default
        + Send
        + Sync
        + Filter1DRowHandler<T, F>
        + Filter1DColumnHandler<T, F>
        + Debug
        + Filter1DColumnHandlerMultipleRows<T, F>,
    F: ToStorage<T> + Mul<F> + MulAdd<F, Output = F> + Send + Sync + PartialEq + Default,
    i32: PrimitiveCast<F>,
    f64: PrimitiveCast<T>,
{
    const SMALL_KERNEL_CUTOFF: usize = 61;
    if column_kernel.len() <= SMALL_KERNEL_CUTOFF {
        return filter_1d_exact_sliding_buffer::<T, F, N>(
            image,
            destination,
            row_kernel,
            column_kernel,
            edge_modes,
            border_constant,
            threading_policy,
        );
    }
    image.check_layout_channels(N)?;
    destination.check_layout_channels(N, Some(image))?;
    image.only_size_matches_mut(destination)?;
    if row_kernel.len() & 1 == 0 {
        return Err(BlurError::OddKernel(row_kernel.len()));
    }
    if column_kernel.len() & 1 == 0 {
        return Err(BlurError::OddKernel(column_kernel.len()));
    }

    _ = column_kernel.len().safe_mul(image.height as usize)?;

    let pad_w = (row_kernel.len() / 2).max(1);
    _ = (image.width as usize)
        .safe_mul(N)?
        .safe_add(pad_w.safe_mul(2 * N)?);

    _ = (image.width as usize)
        .safe_mul(image.height as usize)?
        .safe_mul(N)?;

    _ = (destination.stride as usize).safe_mul(3)?;

    let scanned_row_kernel = scan_se_1d_flat(row_kernel);
    let scanned_column_kernel = scan_se_1d_flat(column_kernel);
    let is_column_kernel_symmetrical = is_symmetric_1d(column_kernel);
    let is_row_kernel_symmetrical = is_symmetric_1d(row_kernel);

    let image_size = image.size();

    let thread_count =
        threading_policy.thread_count(image_size.width as u32, image_size.height as u32) as u32;
    let pool = novtb::ThreadPool::new(thread_count as usize);

    let src_stride = spread_row_stride::<T>(image_size.width * N);
    let mut transient_image = try_vec(T::default(), src_stride.safe_mul(image_size.height)?)?;

    let row_handler = T::get_row_handler::<N>(is_row_kernel_symmetrical);

    let error = WorkerError::default();
    transient_image
        .tb_par_chunks_exact_mut(src_stride)
        .for_each_enumerated(&pool, |y, dst_row| {
            let dst_row = &mut dst_row[..image_size.width * N];
            let pad_w = scanned_row_kernel.len() / 2;
            let Some((row, arena_width)) = error.capture(make_arena_row::<T, N>(
                image,
                y,
                KernelShape::new(row_kernel.len(), 0),
                edge_modes.horizontal,
                border_constant,
            )) else {
                return;
            };

            row_handler(
                Arena::new(arena_width, 1, pad_w, 0, N),
                &row,
                dst_row,
                image_size,
                scanned_row_kernel.as_slice(),
            );
        });
    error.finish()?;

    let column_kernel_shape = KernelShape::new(0, scanned_column_kernel.len());

    let border_pixel = vertical_border_pixel::<T, T, N>(
        edge_modes.vertical,
        row_kernel.len(),
        border_constant,
        |arena, src, dst, size| row_handler(arena, src, dst, size, &scanned_row_kernel),
    );

    let column_arena_k = make_arena_columns::<T, N>(
        transient_image.as_slice(),
        image_size,
        src_stride,
        column_kernel_shape,
        edge_modes.vertical,
        border_pixel,
    )?;

    let top_pad = column_arena_k.top_pad.as_slice();
    let bottom_pad = column_arena_k.bottom_pad.as_slice();

    let pad_h = column_kernel_shape.height / 2;

    let transient_image_slice = transient_image.as_slice();

    let column_handler = T::get_column_handler(is_column_kernel_symmetrical);
    let _column_multiple_rows = T::get_column_handler_multiple_rows(is_column_kernel_symmetrical);

    let dst_stride = destination.row_stride() as usize;

    let mut _dest_slice = destination.projected_channels(N);

    let mut _processed_y = 0usize;

    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    if let Some(column_multiple_rows) = _column_multiple_rows {
        _dest_slice
            .tb_par_chunks_exact_mut(dst_stride * 3)
            .for_each_enumerated(&pool, |y, row| {
                use crate::filter1d::filter_1d_column_handler::FilterBrows;
                let y = y * 3;
                let brows0 = create_brows(
                    image_size,
                    column_kernel_shape,
                    top_pad,
                    bottom_pad,
                    pad_h,
                    transient_image_slice,
                    src_stride,
                    y,
                );

                let brows1 = create_brows(
                    image_size,
                    column_kernel_shape,
                    top_pad,
                    bottom_pad,
                    pad_h,
                    transient_image_slice,
                    src_stride,
                    y + 1,
                );

                let brows2 = create_brows(
                    image_size,
                    column_kernel_shape,
                    top_pad,
                    bottom_pad,
                    pad_h,
                    transient_image_slice,
                    src_stride,
                    y + 2,
                );

                let brows_slice0 = brows0.as_slice();
                let brows_slice1 = brows1.as_slice();
                let brows_slice2 = brows2.as_slice();

                let brows_vec = [brows_slice0, brows_slice1, brows_slice2];

                let brows = FilterBrows { brows: brows_vec };

                column_multiple_rows(
                    Arena::new(image_size.width, pad_h, 0, pad_h, N),
                    brows,
                    row,
                    image_size,
                    dst_stride,
                    &scanned_column_kernel,
                );
            });
        _processed_y = _dest_slice.chunks_exact_mut(dst_stride * 3).len() * 3;
        _dest_slice = _dest_slice
            .chunks_exact_mut(dst_stride * 3)
            .into_remainder();
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    if let Some(column_multiple_rows) = _column_multiple_rows {
        _dest_slice
            .tb_par_chunks_exact_mut(dst_stride * 2)
            .for_each_enumerated(&pool, |y, row| {
                let y = y * 2;
                use crate::filter1d::filter_1d_column_handler::FilterBrows;
                let brows0 = create_brows(
                    image_size,
                    column_kernel_shape,
                    top_pad,
                    bottom_pad,
                    pad_h,
                    transient_image_slice,
                    src_stride,
                    y,
                );

                let brows1 = create_brows(
                    image_size,
                    column_kernel_shape,
                    top_pad,
                    bottom_pad,
                    pad_h,
                    transient_image_slice,
                    src_stride,
                    y + 1,
                );

                let brows_slice0 = brows0.as_slice();
                let brows_slice1 = brows1.as_slice();

                let brows_vec = [brows_slice0, brows_slice1, brows_slice1];

                let brows = FilterBrows { brows: brows_vec };

                column_multiple_rows(
                    Arena::new(image_size.width, pad_h, 0, pad_h, N),
                    brows,
                    row,
                    image_size,
                    dst_stride,
                    &scanned_column_kernel,
                );
            });
        _processed_y = _dest_slice.chunks_exact_mut(dst_stride * 2).len() * 2;
        _dest_slice = _dest_slice
            .chunks_exact_mut(dst_stride * 2)
            .into_remainder();
    }

    _dest_slice
        .tb_par_chunks_mut(dst_stride)
        .for_each_enumerated(&pool, |y, row| {
            let brows = create_brows(
                image_size,
                column_kernel_shape,
                top_pad,
                bottom_pad,
                pad_h,
                transient_image_slice,
                src_stride,
                _processed_y + y,
            );

            let brows_slice = brows.as_slice();
            let row = &mut row[..image_size.width * N];

            column_handler(
                Arena::new(image_size.width, pad_h, 0, pad_h, N),
                brows_slice,
                row,
                image_size,
                &scanned_column_kernel,
            );
        });

    Ok(())
}

/// Horizontally filters a row made only of the border constant and returns
/// one pixel of the result.
///
/// Under a vertical [EdgeMode::Constant] the rows outside the image hold the
/// border constant, and the row kernel applies to them like to any other row.
/// A kernel whose taps do not sum to one (Sobel, complex kernels) therefore
/// does not leave the constant unchanged, so the pad rows must hold this pixel
/// and not the raw constant.
pub(crate) fn vertical_border_pixel<T, P, const N: usize>(
    vertical_mode: EdgeMode,
    row_kernel_len: usize,
    border_constant: Scalar,
    filter_row: impl FnOnce(Arena, &[T], &mut [P], ImageSize),
) -> [P; N]
where
    T: Copy + 'static,
    P: Copy + Default,
    f64: PrimitiveCast<T>,
{
    let mut filtered = [P::default(); N];
    if vertical_mode != EdgeMode::Constant {
        return filtered;
    }
    let pad_w = row_kernel_len / 2;
    let pixel: [T; N] = std::array::from_fn(|i| border_constant[i].cast_());
    let arena_row = vec![pixel; 1 + pad_w * 2];
    filter_row(
        Arena::new(1, 1, pad_w, 0, N),
        arena_row.as_flattened(),
        &mut filtered,
        ImageSize::new(1, 1),
    );
    filtered
}

/// Fills the ring buffer of a sliding-window vertical pass with horizontally
/// filtered rows, honoring the vertical edge mode.
pub(crate) struct EdgeRowWriter<P, const N: usize> {
    vertical_mode: EdgeMode,
    height: i64,
    /// See [vertical_border_pixel].
    border_pixel: [P; N],
    /// Source row and ring slot of the most recently filtered row.
    last_filtered: Option<(usize, usize)>,
}

impl<P: Copy, const N: usize> EdgeRowWriter<P, N> {
    pub(crate) fn new(vertical_mode: EdgeMode, height: usize, border_pixel: [P; N]) -> Self {
        Self {
            vertical_mode,
            height: height as i64,
            border_pixel,
            last_filtered: None,
        }
    }

    /// Writes into ring `slot` the row that a vertical tap reads at `read_y`.
    /// Slots are `row_stride` apart and hold `row_len` elements each.
    ///
    /// `filter_row` runs the horizontal pass for an image row. It is skipped
    /// when the row resolves to the one filtered just before, which is every
    /// row outside the image for [EdgeMode::Clamp]: that row is copied.
    pub(crate) fn write(
        &mut self,
        buffer: &mut [P],
        row_stride: usize,
        row_len: usize,
        slot: usize,
        read_y: i64,
        mut filter_row: impl FnMut(usize, &mut [P]) -> Result<(), BlurError>,
    ) -> Result<(), BlurError> {
        let dst_start = slot * row_stride;
        let in_bounds = read_y >= 0 && read_y < self.height;
        if !in_bounds && self.vertical_mode == EdgeMode::Constant {
            let dst = &mut buffer[dst_start..dst_start + row_len];
            for pixel in dst.as_chunks_mut::<N>().0.iter_mut() {
                *pixel = self.border_pixel;
            }
            if self.last_filtered.is_some_and(|(_, s)| s == slot) {
                self.last_filtered = None;
            }
            return Ok(());
        }
        let source_y = if in_bounds {
            read_y as usize
        } else {
            clamp_edge!(self.vertical_mode, read_y, 0i64, self.height)
        };
        match self.last_filtered {
            Some((y, last_slot)) if y == source_y => {
                if last_slot != slot {
                    let src_start = last_slot * row_stride;
                    buffer.copy_within(src_start..src_start + row_len, dst_start);
                }
            }
            _ => filter_row(source_y, &mut buffer[dst_start..dst_start + row_len])?,
        }
        self.last_filtered = Some((source_y, slot));
        Ok(())
    }
}

/// Applies the horizontal kernel to `image` row `source_y` into `dst`.
#[allow(clippy::too_many_arguments)]
fn write_horizontal_pass_row<T, F, const N: usize>(
    dst: &mut [T],
    row_buffer: &mut [T],
    image: &BlurImage<T>,
    source_y: usize,
    row_kernel_len: usize,
    horizontal_mode: EdgeMode,
    border_constant: Scalar,
    row_handler: fn(Arena, &[T], &mut [T], ImageSize, &[F]),
    scanned_row_kernel: &[F],
) -> Result<(), BlurError>
where
    T: Copy + Default + Debug + Send + Sync + 'static,
    f64: PrimitiveCast<T>,
{
    write_arena_row::<T, N>(
        row_buffer,
        image,
        source_y,
        KernelShape::new(row_kernel_len, 0),
        horizontal_mode,
        border_constant,
    )?;
    let image_size = image.size();
    row_handler(
        Arena::new(image_size.width, 1, row_kernel_len / 2, 0, N),
        row_buffer,
        dst,
        image_size,
        scanned_row_kernel,
    );
    Ok(())
}

fn filter_1d_exact_sliding_buffer<T, F, const N: usize>(
    image: &BlurImage<T>,
    destination: &mut BlurImageMut<T>,
    row_kernel: &[F],
    column_kernel: &[F],
    edge_modes: EdgeMode2D,
    border_constant: Scalar,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError>
where
    T: Copy
        + PrimitiveCast<F>
        + Default
        + Send
        + Sync
        + Filter1DRowHandler<T, F>
        + Filter1DColumnHandler<T, F>
        + Debug
        + Filter1DColumnHandlerMultipleRows<T, F>,
    F: ToStorage<T> + Mul<F> + MulAdd<F, Output = F> + Send + Sync + PartialEq + Default,
    i32: PrimitiveCast<F>,
    f64: PrimitiveCast<T>,
{
    image.check_layout_channels(N)?;
    destination.check_layout_channels(N, Some(image))?;
    image.only_size_matches_mut(destination)?;
    if row_kernel.len() & 1 == 0 {
        return Err(BlurError::OddKernel(row_kernel.len()));
    }
    if column_kernel.len() & 1 == 0 {
        return Err(BlurError::OddKernel(column_kernel.len()));
    }

    _ = column_kernel.len().safe_mul(image.height as usize)?;

    let pad_w = (row_kernel.len() / 2).max(1);
    _ = (image.width as usize)
        .safe_mul(N)?
        .safe_add(pad_w.safe_mul(2 * N)?);

    let scanned_row_kernel = scan_se_1d_flat(row_kernel);
    let scanned_column_kernel = scan_se_1d_flat(column_kernel);
    let is_column_kernel_symmetrical = is_symmetric_1d(column_kernel);
    let is_row_kernel_symmetrical = is_symmetric_1d(row_kernel);

    let image_size = image.size();

    let thread_count =
        threading_policy.thread_count(image_size.width as u32, image_size.height as u32) as u32;

    let pool = novtb::ThreadPool::new(thread_count as usize);

    let tile_size = (image_size.height as u32 / thread_count).clamp(1, image_size.height as u32);

    let row_handler = T::get_row_handler::<N>(is_row_kernel_symmetrical);
    let column_handler = T::get_column_handler(is_column_kernel_symmetrical);

    let row_stride = image_size.width * N;
    let slot_stride = spread_row_stride::<T>(row_stride);

    let dest_stride = destination.row_stride() as usize;

    let border_pixel = vertical_border_pixel::<T, T, N>(
        edge_modes.vertical,
        row_kernel.len(),
        border_constant,
        |arena, src, dst, size| row_handler(arena, src, dst, size, &scanned_row_kernel),
    );

    let column_kernel_len = scanned_column_kernel.len();
    let half_kernel = column_kernel_len / 2;

    // Filters `rows_count` output rows starting at image row `source_y`.
    let filter_tile =
        |source_y: usize, rows_count: usize, dst_rows: &mut [T]| -> Result<(), BlurError> {
            let mut buffer = try_vec(T::default(), slot_stride.safe_mul(column_kernel_len)?)?;

            let pad_w = scanned_row_kernel.len() / 2;
            let mut row_buffer = try_vec(T::default(), image_size.width * N + pad_w * 2 * N)?;

            let mut rows =
                EdgeRowWriter::<T, N>::new(edge_modes.vertical, image_size.height, border_pixel);
            let mut filter_row = |y: usize, dst: &mut [T]| {
                write_horizontal_pass_row::<T, F, N>(
                    dst,
                    &mut row_buffer,
                    image,
                    y,
                    row_kernel.len(),
                    edge_modes.horizontal,
                    border_constant,
                    row_handler,
                    &scanned_row_kernel,
                )
            };

            // preload the rows above the first output row; slot 0 is taken by
            // the row that completes the first window
            for slot in 1..=half_kernel {
                let read_y = source_y as i64 + slot as i64 - half_kernel as i64 - 1;
                rows.write(
                    &mut buffer,
                    slot_stride,
                    row_stride,
                    slot,
                    read_y,
                    &mut filter_row,
                )?;
            }

            let mut start_ky = (half_kernel + 1) % column_kernel_len;

            for dy in 0..rows_count + half_kernel {
                let read_y = (source_y + dy) as i64;
                rows.write(
                    &mut buffer,
                    slot_stride,
                    row_stride,
                    start_ky,
                    read_y,
                    &mut filter_row,
                )?;

                if dy >= half_kernel {
                    let mut brows = vec![image.data.as_ref(); column_kernel_len];

                    for (i, brow) in brows.iter_mut().enumerate() {
                        let ky = (i + start_ky + 1) % column_kernel_len;
                        *brow = &buffer[ky * slot_stride..ky * slot_stride + row_stride];
                    }

                    let dy = dy - half_kernel;

                    let dst =
                        &mut dst_rows[dy * dest_stride..dy * dest_stride + image_size.width * N];

                    column_handler(
                        Arena::new(image_size.width, half_kernel, 0, half_kernel, N),
                        &brows,
                        dst,
                        image_size,
                        &scanned_column_kernel,
                    );
                }

                start_ky += 1;
                start_ky %= column_kernel_len;
            }
            Ok(())
        };

    if thread_count > 1 {
        let error = WorkerError::default();
        destination
            .projected_channels(N)
            .tb_par_chunks_mut(dest_stride * tile_size as usize)
            .for_each_enumerated(&pool, |cy, dst_rows| {
                // the last row of the image is not padded to the full stride
                let rows_count = dst_rows.len().div_ceil(dest_stride);
                error.capture(filter_tile(cy * tile_size as usize, rows_count, dst_rows));
            });
        error.finish()?;
    } else {
        filter_tile(0, image_size.height, destination.projected_channels(N))?;
    }

    Ok(())
}

/// Spacing, in elements, of the rows in a buffer that a vertical pass reads.
///
/// A vertical pass reads the same offset of every row under the kernel. Rows
/// spaced by a multiple of a large power of two bytes share cache sets there:
/// a 4096 px RGBA row is exactly one way of a 128 KiB 8-way L1, so a tall
/// kernel keeps evicting its own rows. With an odd number of 64-byte blocks
/// between them, consecutive rows go over every set instead.
///
/// Short rows are left as they are: there is little to evict, and small
/// buffers stay on the stack.
pub(crate) fn spread_row_stride<T>(row_len: usize) -> usize {
    const BLOCK: usize = 64;
    const SHORTEST_ROW: usize = 512;
    let size = size_of::<T>();
    if size == 0 || !BLOCK.is_multiple_of(size) {
        return row_len;
    }
    match row_len.checked_mul(size) {
        Some(bytes) if bytes >= SHORTEST_ROW => (bytes.div_ceil(BLOCK) | 1)
            .checked_mul(BLOCK)
            .map_or(row_len, |bytes| bytes / size),
        _ => row_len,
    }
}

pub(crate) fn create_brows<'a, T>(
    image_size: ImageSize,
    column_kernel_shape: KernelShape,
    top_pad: &'a [T],
    bottom_pad: &'a [T],
    pad_h: usize,
    transient_image_slice: &'a [T],
    src_stride: usize,
    y: usize,
) -> Vec<&'a [T]> {
    let mut brows: Vec<&[T]> = vec![&transient_image_slice[0..]; column_kernel_shape.height];

    for (k, row) in (0..column_kernel_shape.height).zip(brows.iter_mut()) {
        let read_y = y as i64 - pad_h as i64 + k as i64;
        if read_y < 0 {
            *row = &top_pad[(read_y + pad_h as i64) as usize * src_stride..];
        } else if read_y >= image_size.height as i64 {
            *row = &bottom_pad[(read_y - image_size.height as i64) as usize * src_stride..];
        } else {
            *row = &transient_image_slice[read_y as usize * src_stride..];
        }
    }
    brows
}

#[cfg(test)]
mod tests {
    use super::spread_row_stride;
    use num_complex::Complex;

    #[test]
    fn long_rows_are_an_odd_number_of_blocks_apart() {
        fn check<T>() {
            let size = size_of::<T>();
            for row_len in 1..5000usize {
                let stride = spread_row_stride::<T>(row_len);
                let bytes = row_len * size;
                if bytes < 512 {
                    assert_eq!(stride, row_len);
                    continue;
                }
                assert!(stride >= row_len);
                assert!((stride - row_len) * size < 128);
                assert_eq!(stride * size % 64, 0);
                assert_eq!(stride * size / 64 % 2, 1);
            }
        }
        check::<u8>();
        check::<u16>();
        check::<f32>();
        check::<Complex<f32>>();
        check::<Complex<f64>>();
        // No whole number of these makes a block.
        assert_eq!(spread_row_stride::<[u8; 3]>(4096), 4096);
        assert_eq!(spread_row_stride::<u8>(usize::MAX), usize::MAX);
    }
}
