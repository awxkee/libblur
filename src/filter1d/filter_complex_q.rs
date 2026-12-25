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
use crate::filter1d::arena::{Arena, make_arena_columns, make_arena_row};
use crate::filter1d::filter::{
    EdgeRowWriter, create_brows, spread_row_stride, vertical_border_pixel,
};
use crate::filter1d::filter_complex::write_horizontal_pass_row_complex;
use crate::filter1d::filter_complex_dispatch_q::ComplexDispatchQ;
use crate::filter1d::filter_element::KernelShape;
use crate::filter1d::filter_scan::is_symmetric_1d;
use crate::filter1d::to_approx_storage_complex::{ApproxComplexLevel, ToApproxStorageComplex};
use crate::primitives::PrimitiveCast;
use crate::safe_math::{SafeAdd, SafeMul};
use crate::util::{WorkerError, try_vec};
use crate::{BlurError, BlurImage, BlurImageMut, EdgeMode2D, Scalar, ThreadingPolicy};
use novtb::{ParallelZonedIterator, TbSliceMut};
use num_complex::Complex;
use num_traits::{MulAdd, Num};
use std::fmt::Debug;
use std::ops::Mul;

/// Performs 2D separable convolution on the image with complex domain kernel in fixed point.
///
/// This method does exact convolution on the image without any approximations using required
/// intermediate type based on kernel data type.
///
/// Only `u8` with I = `i16` and `u16` with I = `i32` is supported.
/// `F` could be `f32` or `f64`
///
/// # Arguments
///
/// * `image`: Source image.
/// * `destination`: Destination image.
/// * `row_kernel`: Row kernel, *size must be odd*!
/// * `column_kernel`: Column kernel, *size must be odd*!
/// * `edge_modes`: See [EdgeMode] and [EdgeMode2D] for more info.
/// * `border_constant`: If [EdgeMode::Constant] border will be replaced with this provided [Scalar] value.
/// * `threading_policy`: See [ThreadingPolicy] for more info.
///
/// returns: Result<(), String>
///
/// # Examples
///
/// See [crate::gaussian_blur] for example
///
pub fn filter_1d_complex_fixed_point<T, I, F, const N: usize>(
    image: &BlurImage<T>,
    destination: &mut BlurImageMut<T>,
    row_kernel: &[Complex<F>],
    column_kernel: &[Complex<F>],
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
        + ComplexDispatchQ<T, I>
        + Debug
        + ApproxComplexLevel,
    I: Copy + 'static + Default + Send + Sync + Num + Debug,
    F: Mul<F>
        + MulAdd<F, Output = F>
        + Send
        + Sync
        + PartialEq
        + Default
        + Num
        + PrimitiveCast<f64>,
    i32: PrimitiveCast<F> + ToApproxStorageComplex<T>,
    f64: PrimitiveCast<T> + PrimitiveCast<I>,
{
    const SMALL_KERNEL_CUTOFF: usize = 61;
    if column_kernel.len() <= SMALL_KERNEL_CUTOFF {
        return filter_1d_complex_sliding_buffer_q::<T, I, F, N>(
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

    let is_column_kernel_symmetrical = is_symmetric_1d::<Complex<F>>(column_kernel);
    let is_row_kernel_symmetrical = is_symmetric_1d::<Complex<F>>(row_kernel);

    let row_kernel = row_kernel
        .iter()
        .map(|x| {
            let re: f64 = x.re.cast_();
            let im: f64 = x.im.cast_();
            Complex::new(
                (re * (1 << T::Q) as f64)
                    .min(i16::MAX as f64)
                    .max(i16::MIN as f64) as i16,
                (im * (1 << T::Q) as f64)
                    .min(i16::MAX as f64)
                    .max(i16::MIN as f64) as i16,
            )
        })
        .collect::<Vec<_>>();

    let column_kernel = column_kernel
        .iter()
        .map(|x| {
            let re: f64 = x.re.cast_();
            let im: f64 = x.im.cast_();
            Complex::new(
                (re * (1 << T::Q) as f64)
                    .min(i16::MAX as f64)
                    .max(i16::MIN as f64) as i16,
                (im * (1 << T::Q) as f64)
                    .min(i16::MAX as f64)
                    .max(i16::MIN as f64) as i16,
            )
        })
        .collect::<Vec<_>>();

    let image_size = image.size();

    let thread_count =
        threading_policy.thread_count(image_size.width as u32, image_size.height as u32) as u32;
    let pool = novtb::ThreadPool::new(thread_count as usize);

    let src_stride = spread_row_stride::<Complex<I>>(image_size.width * N);
    let mut transient_image = try_vec(
        Complex::<I>::default(),
        src_stride.safe_mul(image_size.height)?,
    )?;

    let row_handler = T::row_dispatch(is_row_kernel_symmetrical);
    let error = WorkerError::default();
    transient_image
        .tb_par_chunks_exact_mut(src_stride)
        .for_each_enumerated(&pool, |y, dst_row| {
            let dst_row = &mut dst_row[..image_size.width * N];
            let pad_w = row_kernel.len() / 2;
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
                &row_kernel,
            );
        });
    error.finish()?;

    let column_kernel_shape = KernelShape::new(0, column_kernel.len());

    let border_pixel = vertical_border_pixel::<T, Complex<I>, N>(
        edge_modes.vertical,
        row_kernel.len(),
        border_constant,
        |arena, src, dst, size| row_handler(arena, src, dst, size, &row_kernel),
    );

    let column_arena_k = make_arena_columns::<Complex<I>, N>(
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

    let column_handler = T::column_dispatch(is_column_kernel_symmetrical);

    let dst_stride = destination.row_stride() as usize;

    // the last row of the image is not required to be padded to the full stride
    destination
        .projected_channels(N)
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
                y,
            );

            let brows_slice = brows.as_slice();
            let row = &mut row[..image_size.width * N];

            column_handler(
                Arena::new(image_size.width, pad_h, 0, pad_h, N),
                brows_slice,
                row,
                image_size,
                &column_kernel,
            );
        });

    Ok(())
}

fn filter_1d_complex_sliding_buffer_q<T, I, F, const N: usize>(
    image: &BlurImage<T>,
    destination: &mut BlurImageMut<T>,
    row_kernel: &[Complex<F>],
    column_kernel: &[Complex<F>],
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
        + ComplexDispatchQ<T, I>
        + Debug
        + ApproxComplexLevel,
    I: Copy + 'static + Default + Send + Sync,
    F: Mul<F> + MulAdd<F, Output = F> + Send + Sync + PartialEq + Default + PrimitiveCast<f64>,
    i32: PrimitiveCast<F> + ToApproxStorageComplex<T>,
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

    let is_column_kernel_symmetrical = is_symmetric_1d::<Complex<F>>(column_kernel);
    let is_row_kernel_symmetrical = is_symmetric_1d::<Complex<F>>(row_kernel);

    let row_kernel = row_kernel
        .iter()
        .map(|x| {
            let re: f64 = x.re.cast_();
            let im: f64 = x.im.cast_();
            Complex::new(
                (re * (1 << T::Q) as f64)
                    .min(i16::MAX as f64)
                    .max(i16::MIN as f64) as i16,
                (im * (1 << T::Q) as f64)
                    .min(i16::MAX as f64)
                    .max(i16::MIN as f64) as i16,
            )
        })
        .collect::<Vec<_>>();

    let column_kernel = column_kernel
        .iter()
        .map(|x| {
            let re: f64 = x.re.cast_();
            let im: f64 = x.im.cast_();
            Complex::new(
                (re * (1 << T::Q) as f64)
                    .min(i16::MAX as f64)
                    .max(i16::MIN as f64) as i16,
                (im * (1 << T::Q) as f64)
                    .min(i16::MAX as f64)
                    .max(i16::MIN as f64) as i16,
            )
        })
        .collect::<Vec<_>>();

    let image_size = image.size();

    let thread_count =
        threading_policy.thread_count(image_size.width as u32, image_size.height as u32) as u32;
    let pool = novtb::ThreadPool::new(thread_count as usize);

    let tile_size = (image_size.height as u32 / thread_count).clamp(1, image_size.height as u32);

    let row_handler = T::row_dispatch(is_row_kernel_symmetrical);
    let column_handler = T::column_dispatch(is_column_kernel_symmetrical);

    let row_stride = image_size.width * N;
    let slot_stride = spread_row_stride::<Complex<I>>(row_stride);

    let dest_stride = destination.row_stride() as usize;

    let border_pixel = vertical_border_pixel::<T, Complex<I>, N>(
        edge_modes.vertical,
        row_kernel.len(),
        border_constant,
        |arena, src, dst, size| row_handler(arena, src, dst, size, &row_kernel),
    );

    let column_kernel_len = column_kernel.len();
    let half_kernel = column_kernel_len / 2;

    // Filters `rows_count` output rows starting at image row `source_y`.
    let filter_tile =
        |source_y: usize, rows_count: usize, dst_rows: &mut [T]| -> Result<(), BlurError> {
            let mut buffer = try_vec(
                Complex::<I>::default(),
                slot_stride.safe_mul(column_kernel_len)?,
            )?;

            let pad_w = row_kernel.len() / 2;
            let mut row_buffer = try_vec(T::default(), image_size.width * N + pad_w * 2 * N)?;

            let mut rows = EdgeRowWriter::<Complex<I>, N>::new(
                edge_modes.vertical,
                image_size.height,
                border_pixel,
            );
            let mut filter_row = |y: usize, dst: &mut [Complex<I>]| {
                write_horizontal_pass_row_complex::<T, I, i16, N>(
                    dst,
                    &mut row_buffer,
                    image,
                    y,
                    row_kernel.len(),
                    edge_modes.horizontal,
                    border_constant,
                    row_handler,
                    &row_kernel,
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
                    let mut brows = vec![buffer.as_slice(); column_kernel_len];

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
                        &column_kernel,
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
