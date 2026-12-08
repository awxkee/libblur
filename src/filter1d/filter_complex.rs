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
use crate::filter1d::filter::create_brows;
use crate::filter1d::filter_complex_dispatch::ComplexDispatch;
use crate::filter1d::filter_element::KernelShape;
use crate::filter1d::filter_scan::is_symmetric_1d;
use crate::primitives::PrimitiveCast;
use crate::safe_math::{SafeAdd, SafeMul};
use crate::to_storage::ToStorage;
use crate::{
    BlurError, BlurImage, BlurImageMut, EdgeMode, EdgeMode2D, ImageSize, Scalar, ThreadingPolicy,
};
use novtb::{ParallelZonedIterator, TbSliceMut};
use num_complex::Complex;
use num_traits::{MulAdd, Num};
use std::fmt::Debug;
use std::ops::Mul;

/// Performs 2D separable convolution on the image with complex domain kernel.
///
/// This method does exact convolution on the image without any approximations using required
/// intermediate type based on kernel data type.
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
pub fn filter_1d_complex<T, F, const N: usize>(
    image: &BlurImage<T>,
    destination: &mut BlurImageMut<T>,
    row_kernel: &[Complex<F>],
    column_kernel: &[Complex<F>],
    edge_modes: EdgeMode2D,
    border_constant: Scalar,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError>
where
    T: Copy + PrimitiveCast<F> + Default + Send + Sync + ComplexDispatch<T, F> + Debug,
    F: ToStorage<T>
        + Mul<F>
        + MulAdd<F, Output = F>
        + Send
        + Sync
        + PartialEq
        + Default
        + Num
        + Debug,
    i32: PrimitiveCast<F>,
    f64: PrimitiveCast<T> + PrimitiveCast<F>,
{
    const SMALL_KERNEL_CUTOFF: usize = 61;
    if column_kernel.len() <= SMALL_KERNEL_CUTOFF {
        return filter_1d_complex_sliding_buffer::<T, F, N>(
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

    let image_size = image.size();

    let thread_count =
        threading_policy.thread_count(image_size.width as u32, image_size.height as u32) as u32;
    let pool = novtb::ThreadPool::new(thread_count as usize);

    let mut transient_image =
        vec![Complex::<F>::default(); image_size.width * image_size.height * N];

    let row_handler = T::row_dispatch(is_row_kernel_symmetrical);
    transient_image
        .tb_par_chunks_exact_mut(image_size.width * N)
        .for_each_enumerated(&pool, |y, dst_row| {
            let pad_w = row_kernel.len() / 2;
            let (row, arena_width) = make_arena_row::<T, N>(
                image,
                y,
                KernelShape::new(row_kernel.len(), 0),
                edge_modes.horizontal,
                border_constant,
            )
            .unwrap();

            row_handler(
                Arena::new(arena_width, 1, pad_w, 0, N),
                &row,
                dst_row,
                image_size,
                row_kernel,
            );
        });

    let column_kernel_shape = KernelShape::new(0, column_kernel.len());

    let column_arena_k = make_arena_columns::<Complex<F>, N>(
        transient_image.as_slice(),
        image_size,
        column_kernel_shape,
        edge_modes.vertical,
        (0..N)
            .map(|x| Complex {
                re: border_constant[x].cast_(),
                im: 0f64.cast_(),
            })
            .collect::<Vec<Complex<F>>>()
            .try_into()
            .unwrap(),
    )?;

    let top_pad = column_arena_k.top_pad.as_slice();
    let bottom_pad = column_arena_k.bottom_pad.as_slice();

    let pad_h = column_kernel_shape.height / 2;

    let transient_image_slice = transient_image.as_slice();

    let column_handler = T::column_dispatch(is_column_kernel_symmetrical);

    let src_stride = image_size.width * N;
    let dst_stride = destination.row_stride() as usize;

    let mut _dest_slice = destination.data.borrow_mut();

    _dest_slice
        .tb_par_chunks_exact_mut(dst_stride)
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
                column_kernel,
            );
        });

    Ok(())
}

/// Fills `row` with the per-channel border constant as real values.
#[inline]
pub(crate) fn write_constant_complex_row<C, const N: usize>(
    row: &mut [Complex<C>],
    border_constant: Scalar,
) where
    C: Copy + 'static,
    f64: PrimitiveCast<C>,
{
    let constant: [Complex<C>; N] =
        std::array::from_fn(|i| Complex::new(border_constant[i].cast_(), 0f64.cast_()));
    for pixel in row.as_chunks_mut::<N>().0.iter_mut() {
        pixel.copy_from_slice(&constant);
    }
}

/// Writes the horizontally filtered row that a vertical tap reads at
/// `read_y`, honouring the vertical edge mode.
///
/// `EdgeMode::Constant` has no row to resolve: the row is the border
/// constant, which is how the padded-arena path fills its pad rows as well.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_vertical_edge_row_complex<T, C, K, const N: usize>(
    dst: &mut [Complex<C>],
    row_buffer: &mut [T],
    image: &BlurImage<T>,
    read_y: i64,
    vertical_mode: EdgeMode,
    row_kernel_len: usize,
    horizontal_mode: EdgeMode,
    border_constant: Scalar,
    row_handler: fn(Arena, &[T], &mut [Complex<C>], ImageSize, &[Complex<K>]),
    kernel: &[Complex<K>],
) -> Result<(), BlurError>
where
    T: Copy + Default + Debug + Send + Sync + 'static,
    C: Copy + 'static,
    f64: PrimitiveCast<T> + PrimitiveCast<C>,
{
    let height = image.size().height as i64;
    let in_bounds = read_y >= 0 && read_y < height;
    if !in_bounds && vertical_mode == EdgeMode::Constant {
        write_constant_complex_row::<C, N>(dst, border_constant);
        return Ok(());
    }
    let source_y = if in_bounds {
        read_y as usize
    } else {
        clamp_edge!(vertical_mode, read_y, 0i64, height)
    };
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
        kernel,
    );
    Ok(())
}

fn filter_1d_complex_sliding_buffer<T, F, const N: usize>(
    image: &BlurImage<T>,
    destination: &mut BlurImageMut<T>,
    row_kernel: &[Complex<F>],
    column_kernel: &[Complex<F>],
    edge_modes: EdgeMode2D,
    border_constant: Scalar,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError>
where
    T: Copy + PrimitiveCast<F> + Default + Send + Sync + ComplexDispatch<T, F> + Debug,
    F: ToStorage<T> + Mul<F> + MulAdd<F, Output = F> + Send + Sync + PartialEq + Default,
    i32: PrimitiveCast<F>,
    f64: PrimitiveCast<T> + PrimitiveCast<F>,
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

    let image_size = image.size();

    let thread_count =
        threading_policy.thread_count(image_size.width as u32, image_size.height as u32) as u32;

    let pool = novtb::ThreadPool::new(thread_count as usize);

    let tile_size = (image_size.height as u32 / thread_count).clamp(1, image_size.height as u32);

    let row_handler = T::row_dispatch(is_row_kernel_symmetrical);
    let column_handler = T::column_dispatch(is_column_kernel_symmetrical);

    let row_stride = image_size.width * N;

    let dest_stride = destination.row_stride() as usize;

    if thread_count > 1 {
        destination
            .data
            .borrow_mut()
            .tb_par_chunks_mut(dest_stride * tile_size as usize)
            .for_each_enumerated(&pool, |cy, dst_rows| {
                let source_y = cy * tile_size as usize;
                let mut buffer = vec![Complex::<F>::default(); row_stride * column_kernel.len()];

                let pad_w = row_kernel.len() / 2;
                let mut row_buffer = vec![T::default(); image_size.width * N + pad_w * 2 * N];

                let column_kernel_len = column_kernel.len();

                let mut start_ky = column_kernel_len / 2 + 1;

                start_ky %= column_kernel_len;

                let half_kernel = column_kernel_len / 2;

                // preload the rows above this tile; the first output row
                // overwrites slot 0, so the preload starts one row higher
                let first_read_y = source_y as i64 - half_kernel as i64 - 1;
                for (src_y, dst) in buffer[..(half_kernel + 1) * row_stride]
                    .chunks_exact_mut(row_stride)
                    .enumerate()
                {
                    write_vertical_edge_row_complex::<T, F, F, N>(
                        dst,
                        &mut row_buffer,
                        image,
                        first_read_y + src_y as i64,
                        edge_modes.vertical,
                        row_kernel.len(),
                        edge_modes.horizontal,
                        border_constant,
                        row_handler,
                        row_kernel,
                    )
                    .unwrap();
                }

                let rows_count = dst_rows.len() / dest_stride;

                for (y, dy) in
                    (source_y..source_y + rows_count + half_kernel).zip(0..rows_count + half_kernel)
                {
                    write_vertical_edge_row_complex::<T, F, F, N>(
                        &mut buffer[start_ky * row_stride..(start_ky + 1) * row_stride],
                        &mut row_buffer,
                        image,
                        y as i64,
                        edge_modes.vertical,
                        row_kernel.len(),
                        edge_modes.horizontal,
                        border_constant,
                        row_handler,
                        row_kernel,
                    )
                    .unwrap();

                    if dy >= half_kernel {
                        let mut brows = vec![buffer.as_slice(); column_kernel_len];

                        for (i, brow) in brows.iter_mut().enumerate() {
                            let ky = (i + start_ky + 1) % column_kernel_len;
                            *brow = &buffer[ky * row_stride..(ky + 1) * row_stride];
                        }

                        let dy = dy - half_kernel;

                        let dst = &mut dst_rows[dy * dest_stride..(dy + 1) * dest_stride];

                        column_handler(
                            Arena::new(image_size.width, half_kernel, 0, half_kernel, N),
                            &brows,
                            dst,
                            image_size,
                            column_kernel,
                        );
                    }

                    start_ky += 1;
                    start_ky %= column_kernel_len;
                }
            });
    } else {
        let mut buffer = vec![Complex::<F>::default(); row_stride * column_kernel.len()];

        let pad_w = row_kernel.len() / 2;
        let mut row_buffer = vec![T::default(); image_size.width * N + pad_w * 2 * N];

        let column_kernel_len = column_kernel.len();

        let half_kernel = column_kernel_len / 2;

        // preload the rows above the image
        for (src_y, dst) in buffer[..(half_kernel + 1) * row_stride]
            .chunks_exact_mut(row_stride)
            .enumerate()
        {
            write_vertical_edge_row_complex::<T, F, F, N>(
                dst,
                &mut row_buffer,
                image,
                src_y as i64 - half_kernel as i64,
                edge_modes.vertical,
                row_kernel.len(),
                edge_modes.horizontal,
                border_constant,
                row_handler,
                row_kernel,
            )?;
        }

        let mut start_ky = column_kernel_len / 2 + 1;

        start_ky %= column_kernel_len;

        for y in 1..image_size.height + half_kernel {
            write_vertical_edge_row_complex::<T, F, F, N>(
                &mut buffer[start_ky * row_stride..(start_ky + 1) * row_stride],
                &mut row_buffer,
                image,
                y as i64,
                edge_modes.vertical,
                row_kernel.len(),
                edge_modes.horizontal,
                border_constant,
                row_handler,
                row_kernel,
            )?;

            if y >= half_kernel {
                let mut brows = vec![buffer.as_slice(); column_kernel_len];

                for (i, brow) in brows.iter_mut().enumerate() {
                    let ky = (i + start_ky + 1) % column_kernel_len;
                    *brow = &buffer[ky * row_stride..(ky + 1) * row_stride];
                }

                let dy = y - half_kernel;

                let dst =
                    &mut destination.data.borrow_mut()[dy * dest_stride..(dy + 1) * dest_stride];

                column_handler(
                    Arena::new(image_size.width, half_kernel, 0, half_kernel, N),
                    &brows,
                    dst,
                    image_size,
                    column_kernel,
                );
            }

            start_ky += 1;
            start_ky %= column_kernel_len;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FastBlurChannels;
    use crate::filter1d::filter_1d_exact;
    use crate::filter1d::filter_complex_q::filter_1d_complex_fixed_point;

    fn zero_modes() -> EdgeMode2D {
        EdgeMode2D::new(EdgeMode::Constant)
    }

    fn real_kernel(values: &[f32]) -> Vec<Complex<f32>> {
        values.iter().map(|&v| Complex::new(v, 0.0)).collect()
    }

    fn asymmetric(len: usize) -> Vec<f32> {
        let mut kernel: Vec<f32> = (0..len).map(|i| (((i * 7 + 3) % 11) + 1) as f32).collect();
        let sum: f32 = kernel.iter().sum();
        for value in kernel.iter_mut() {
            *value /= sum;
        }
        kernel
    }

    fn gradient(width: usize, height: usize) -> Vec<u16> {
        (0..width * height)
            .map(|i| {
                let x = i % width;
                let y = i / width;
                (2000 + (x * 137 + y * 271) % 4000) as u16
            })
            .collect()
    }

    /// A 1x1 image under `Constant` keeps only the centre tap on each axis.
    #[test]
    fn complex_vertical_zero_1x1() {
        let src = [65535u16];
        let kernel = real_kernel(&[0.25, 0.5, 0.25]);
        let image = BlurImage::borrow(&src, 1, 1, FastBlurChannels::Plane);
        let mut dst = [0u16; 1];
        {
            let mut dst_mut = BlurImageMut::borrow(&mut dst, 1, 1, FastBlurChannels::Plane);
            filter_1d_complex::<u16, f32, 1>(
                &image,
                &mut dst_mut,
                &kernel,
                &kernel,
                zero_modes(),
                Scalar::default(),
                ThreadingPolicy::Single,
            )
            .unwrap();
        }
        assert!(
            (dst[0] as i32 - 16384).abs() <= 2,
            "got {}, expected about 16384",
            dst[0]
        );
    }

    #[test]
    fn complex_fixed_point_vertical_zero_1x1() {
        let src = [65535u16];
        let kernel = real_kernel(&[0.25, 0.5, 0.25]);
        let image = BlurImage::borrow(&src, 1, 1, FastBlurChannels::Plane);
        let mut dst = [0u16; 1];
        {
            let mut dst_mut = BlurImageMut::borrow(&mut dst, 1, 1, FastBlurChannels::Plane);
            filter_1d_complex_fixed_point::<u16, i32, f32, 1>(
                &image,
                &mut dst_mut,
                &kernel,
                &kernel,
                zero_modes(),
                Scalar::default(),
                ThreadingPolicy::Single,
            )
            .unwrap();
        }
        assert!(
            (dst[0] as i32 - 16384).abs() <= 16,
            "got {}, expected about 16384",
            dst[0]
        );
    }

    fn run_complex<const N: usize>(
        width: usize,
        height: usize,
        src: &[u16],
        row_kernel: &[Complex<f32>],
        column_kernel: &[Complex<f32>],
        modes: EdgeMode2D,
        threading: ThreadingPolicy,
    ) -> Vec<u16> {
        let channels = match N {
            1 => FastBlurChannels::Plane,
            3 => FastBlurChannels::Channels3,
            _ => panic!("unsupported channel count"),
        };
        let image = BlurImage::borrow(src, width as u32, height as u32, channels);
        let mut dst = vec![0u16; src.len()];
        {
            let mut dst_mut = BlurImageMut::borrow(&mut dst, width as u32, height as u32, channels);
            filter_1d_complex::<u16, f32, N>(
                &image,
                &mut dst_mut,
                row_kernel,
                column_kernel,
                modes,
                Scalar::default(),
                threading,
            )
            .unwrap();
        }
        dst
    }

    fn run_complex_q<const N: usize>(
        width: usize,
        height: usize,
        src: &[u16],
        row_kernel: &[Complex<f32>],
        column_kernel: &[Complex<f32>],
        modes: EdgeMode2D,
        threading: ThreadingPolicy,
    ) -> Vec<u16> {
        let channels = match N {
            1 => FastBlurChannels::Plane,
            3 => FastBlurChannels::Channels3,
            _ => panic!("unsupported channel count"),
        };
        let image = BlurImage::borrow(src, width as u32, height as u32, channels);
        let mut dst = vec![0u16; src.len()];
        {
            let mut dst_mut = BlurImageMut::borrow(&mut dst, width as u32, height as u32, channels);
            filter_1d_complex_fixed_point::<u16, i32, f32, N>(
                &image,
                &mut dst_mut,
                row_kernel,
                column_kernel,
                modes,
                Scalar::default(),
                threading,
            )
            .unwrap();
        }
        dst
    }

    fn run_exact<const N: usize>(
        width: usize,
        height: usize,
        src: &[u16],
        row_kernel: &[f32],
        column_kernel: &[f32],
        modes: EdgeMode2D,
        threading: ThreadingPolicy,
    ) -> Vec<u16> {
        let channels = match N {
            1 => FastBlurChannels::Plane,
            3 => FastBlurChannels::Channels3,
            _ => panic!("unsupported channel count"),
        };
        let image = BlurImage::borrow(src, width as u32, height as u32, channels);
        let mut dst = vec![0u16; src.len()];
        {
            let mut dst_mut = BlurImageMut::borrow(&mut dst, width as u32, height as u32, channels);
            filter_1d_exact::<u16, f32, N>(
                &image,
                &mut dst_mut,
                row_kernel,
                column_kernel,
                modes,
                Scalar::default(),
                threading,
            )
            .unwrap();
        }
        dst
    }

    fn assert_close(got: &[u16], want: &[u16], tolerance: i32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            let delta = (g as i32 - w as i32).abs();
            assert!(
                delta <= tolerance,
                "{what}: sample {i} is {g}, expected {w} (delta {delta})"
            );
        }
    }

    /// Complex filtering with a real kernel must agree with the exact path for
    /// every vertical edge mode, on both sides of the sliding-buffer cutoff.
    #[test]
    fn complex_vertical_edge_modes_match_exact() {
        let width = 6usize;
        let height = 34usize;
        let src = gradient(width, height);
        let row_values = asymmetric(3);
        let row_kernel = real_kernel(&row_values);

        for vertical in [
            EdgeMode::Clamp,
            EdgeMode::Wrap,
            EdgeMode::Reflect,
            EdgeMode::Reflect101,
            EdgeMode::Constant,
        ] {
            for &taps in &[3usize, 61, 63] {
                let column_values = asymmetric(taps);
                let column_kernel = real_kernel(&column_values);
                let modes = EdgeMode2D::anisotropy(EdgeMode::Clamp, vertical);
                for (label, threading) in [
                    ("single", ThreadingPolicy::Single),
                    (
                        "threaded",
                        ThreadingPolicy::Fixed(std::num::NonZeroUsize::new(2).unwrap()),
                    ),
                ] {
                    let what = format!("{vertical:?}, {taps} taps, {label}");
                    let got = run_complex::<1>(
                        width,
                        height,
                        &src,
                        &row_kernel,
                        &column_kernel,
                        modes,
                        threading,
                    );
                    let want = run_exact::<1>(
                        width,
                        height,
                        &src,
                        &row_values,
                        &column_values,
                        modes,
                        threading,
                    );
                    assert_close(&got, &want, 1, &what);
                }
            }
        }
    }

    /// The fixed-point complex path must follow the exact path as well.
    #[test]
    fn complex_fixed_point_vertical_edge_modes_match_exact() {
        let width = 6usize;
        let height = 34usize;
        let src = gradient(width, height);
        let row_values = asymmetric(3);
        let row_kernel = real_kernel(&row_values);

        for vertical in [
            EdgeMode::Clamp,
            EdgeMode::Wrap,
            EdgeMode::Reflect,
            EdgeMode::Reflect101,
            EdgeMode::Constant,
        ] {
            for &taps in &[3usize, 61, 63] {
                let column_values = asymmetric(taps);
                let column_kernel = real_kernel(&column_values);
                let modes = EdgeMode2D::anisotropy(EdgeMode::Clamp, vertical);
                for (label, threading) in [
                    ("single", ThreadingPolicy::Single),
                    (
                        "threaded",
                        ThreadingPolicy::Fixed(std::num::NonZeroUsize::new(2).unwrap()),
                    ),
                ] {
                    let what = format!("{vertical:?}, {taps} taps, {label}");
                    let got = run_complex_q::<1>(
                        width,
                        height,
                        &src,
                        &row_kernel,
                        &column_kernel,
                        modes,
                        threading,
                    );
                    let want = run_exact::<1>(
                        width,
                        height,
                        &src,
                        &row_values,
                        &column_values,
                        modes,
                        threading,
                    );
                    assert_close(&got, &want, 256, &what);
                }
            }
        }
    }
}
