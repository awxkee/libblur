// Copyright (c) Radzivon Bartoshyk. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
// 1.  Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
//
// 2.  Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution.
//
// 3.  Neither the name of the copyright holder nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

use crate::channels_configuration::FastBlurChannels;
use crate::unsafe_slice::UnsafeSlice;
use crate::{BlurError, BlurImage, BlurImageMut, ThreadingPolicy};

struct MedianHistogram {
    rgba: [[i32; 256]; 4],
    n: i32,
}

/// Adds `weight` (negative to remove) copies of the window column `x`, rows `[y - r, y + r]`,
/// to the histogram. Edges are replicated: rows and columns outside the image read the
/// nearest one inside, so rows above the image count as extra copies of row 0.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn add_column<const CN: usize>(
    src: &[u8],
    src_stride: u32,
    y: i64,
    x: i64,
    width: u32,
    height: u32,
    radius: u32,
    weight: i32,
    histogram: &mut MedianHistogram,
) {
    let px = x.clamp(0, width as i64 - 1) as usize * CN;
    let last = height as i64 - 1;
    let (top, bottom) = (y - radius as i64, y + radius as i64);
    let mut add_row = |i: i64, w: i32| {
        let bytes_offset = i as usize * src_stride as usize + px;
        for (c, channel) in histogram.rgba.iter_mut().take(CN).enumerate() {
            let v0 = unsafe { *src.get_unchecked(bytes_offset + c) };
            channel[v0 as usize] += w;
        }
    };
    for i in top.max(0)..=bottom.min(last) {
        add_row(i, weight);
    }
    if top < 0 {
        add_row(0, weight * (-top).min(bottom + 1) as i32);
    }
    if bottom > last {
        add_row(last, weight * (bottom - last).min(bottom - top + 1) as i32);
    }
    histogram.n += weight * (2 * radius as i32 + 1);
}

/// Fills the histogram with the window centerd on column 0 of row `y`.
#[inline(always)]
fn init_histogram<const CN: usize>(
    src: &[u8],
    src_stride: u32,
    y: u32,
    width: u32,
    height: u32,
    radius: u32,
    histogram: &mut MedianHistogram,
) {
    histogram.rgba = [[0; 256]; 4];
    histogram.n = 0;

    // Columns -r..=r, clamped: column 0 counts r + 1 times, the last column takes what runs
    // past the right edge, and each column between counts once.
    let r = radius as i64;
    let last = width as i64 - 1;
    for x in 0..=r.min(last) {
        let mut copies = 1;
        if x == 0 {
            copies += r as i32;
        }
        if x == last && r > last {
            copies += (r - last) as i32;
        }
        add_column::<CN>(
            src, src_stride, y as i64, x, width, height, radius, copies, histogram,
        );
    }
}

fn median_filter(x: &[i32; 256], n: i32) -> u8 {
    let mut remaining = n / 2 + 1;

    // Coarse pass: sum groups of 16 bins to find which group contains median
    let mut coarse_idx = 0usize;
    loop {
        let sum = x[coarse_idx]
            + x[coarse_idx + 1]
            + x[coarse_idx + 2]
            + x[coarse_idx + 3]
            + x[coarse_idx + 4]
            + x[coarse_idx + 5]
            + x[coarse_idx + 6]
            + x[coarse_idx + 7]
            + x[coarse_idx + 8]
            + x[coarse_idx + 9]
            + x[coarse_idx + 10]
            + x[coarse_idx + 11]
            + x[coarse_idx + 12]
            + x[coarse_idx + 13]
            + x[coarse_idx + 14]
            + x[coarse_idx + 15];
        remaining -= sum;
        if remaining <= 0 {
            remaining += sum; // undo — refine within this group
            break;
        }
        coarse_idx += 16;
        if coarse_idx >= 256 {
            return 255;
        }
    }

    // Fine pass: scan individual bins within the 16-bin group
    let end = coarse_idx + 16;
    let mut i = coarse_idx;
    while i < end {
        remaining -= unsafe { *x.get_unchecked(i) };
        if remaining <= 0 {
            break;
        }
        i += 1;
    }
    i as u8
}

/// 16 histogram bins: either the coarse level (one bin per 16 intensities)
/// or one fine segment (the 16 intensities of a single coarse bin).
type CtBins = [u16; 16];

/// Kernel area must fit `u16`: `(2 * 127 + 1)^2 = 65025`.
const CT_MAX_RADIUS: usize = 127;

/// Output columns handled per pass. Each source column carries 17 [CtBins] (544 bytes),
/// so the stripe bounds the working set to roughly 300 KB regardless of image width.
const CT_STRIPE: usize = 512;

#[inline(always)]
fn ct_add(a: &mut CtBins, b: &CtBins) {
    for (x, y) in a.iter_mut().zip(b) {
        *x = x.wrapping_add(*y);
    }
}

#[inline(always)]
fn ct_sub(a: &mut CtBins, b: &CtBins) {
    for (x, y) in a.iter_mut().zip(b) {
        *x = x.wrapping_sub(*y);
    }
}

/// Adds `d` (1 or `u16::MAX` as -1) for value `v` to the histogram of column `x`.
///
/// `fine` is laid out `[coarse bin][column]`, so the columns of one coarse bin are contiguous.
#[inline(always)]
fn ct_bump(coarse: &mut [CtBins], fine: &mut [CtBins], columns: usize, x: usize, v: u8, d: u16) {
    let (hi, lo) = ((v >> 4) as usize, (v & 15) as usize);
    coarse[x][hi] = coarse[x][hi].wrapping_add(d);
    let f = &mut fine[hi * columns + x][lo];
    *f = f.wrapping_add(d);
}

/// Median in constant time per pixel regardless of the radius.
///
/// S. Perreault, P. Hébert, "Median Filtering in Constant Time", 2007: one histogram per image
/// column, the kernel histogram is the sum of `2r + 1` of them, and a two-level (16 coarse,
/// 16x16 fine) layout so only the fine segment holding the median is brought up to date.
///
/// Produces exactly what the sliding histogram below does: edges are replicated, so every
/// window holds `(2r + 1)^2` samples, and the result is the first intensity whose cumulative
/// count reaches half of that plus one, as the 3x3, 5x5 and 7x7 SIMD paths do.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn median_blur_constant_time<const CN: usize>(
    src: &[u8],
    src_stride: usize,
    unsafe_dst: &UnsafeSlice<u8>,
    dst_stride: usize,
    width: usize,
    height: usize,
    radius: usize,
    start_y: usize,
    end_y: usize,
) {
    if width == 0 || start_y >= end_y {
        return;
    }
    let stripe = CT_STRIPE.min(width);
    let max_columns = (stripe + 2 * radius).min(width);
    let mut coarse = vec![[0u16; 16]; max_columns];
    let mut fine = vec![[0u16; 16]; max_columns * 16];

    let mut x0 = 0usize;
    while x0 < width {
        let x1 = (x0 + stripe).min(width);
        // Source columns this stripe reads.
        let s0 = x0.saturating_sub(radius);
        let columns = (x1 + radius).min(width) - s0;
        for c in 0..CN {
            median_ct_stripe::<CN>(
                src,
                src_stride,
                unsafe_dst,
                dst_stride,
                width,
                height,
                radius,
                start_y,
                end_y,
                c,
                s0,
                x0,
                x1,
                &mut coarse[..columns],
                &mut fine[..columns * 16],
            );
        }
        x0 = x1;
    }
}

// Kept out of line on purpose: inlined into the dispatcher.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn median_ct_stripe<const CN: usize>(
    src: &[u8],
    src_stride: usize,
    unsafe_dst: &UnsafeSlice<u8>,
    dst_stride: usize,
    width: usize,
    height: usize,
    radius: usize,
    start_y: usize,
    end_y: usize,
    c: usize,
    s0: usize,
    x0: usize,
    x1: usize,
    coarse: &mut [CtBins],
    fine: &mut [CtBins],
) {
    let columns = coarse.len();
    let kernel = 2 * radius + 1;
    coarse.fill([0; 16]);
    fine.fill([0; 16]);

    // Edges are replicated: a row or column outside the image reads the nearest one inside.
    let last_row = height as i64 - 1;
    let row = |y: i64| {
        let start = y.clamp(0, last_row) as usize * src_stride + s0 * CN;
        &src[start..start + columns * CN]
    };
    // Local index of source column `x`, clamped into the image. Every column this stripe
    // asks for, `[x0 - radius, x1 + radius)`, lands inside `[s0, s0 + columns)`.
    let column = |x: i64| x.clamp(0, width as i64 - 1) as usize - s0;
    let radius_i = radius as i64;

    // Column histograms hold rows [y - r, y + r]; before the first row they are one step behind.
    let start_i = start_y as i64;
    for y in start_i - radius_i - 1..start_i + radius_i {
        for (x, px) in row(y).as_chunks::<CN>().0.iter().enumerate() {
            ct_bump(coarse, fine, columns, x, px[c], 1);
        }
    }

    // Every window holds the full kernel, so the median rank never changes.
    let rank = ((kernel * kernel) / 2 + 1) as u16;

    for y in start_y..end_y {
        // Slide every column histogram down by one row.
        let y_i = y as i64;
        let (incoming, outgoing) = (row(y_i + radius_i), row(y_i - radius_i - 1));
        if incoming.as_ptr() != outgoing.as_ptr() {
            for (x, (a, b)) in incoming
                .as_chunks::<CN>()
                .0
                .iter()
                .zip(outgoing.as_chunks::<CN>().0)
                .enumerate()
            {
                if a[c] != b[c] {
                    ct_bump(coarse, fine, columns, x, a[c], 1);
                    ct_bump(coarse, fine, columns, x, b[c], u16::MAX);
                }
            }
        }

        let dst_offset = y * dst_stride + c;

        // Kernel histogram over source columns [x - r, x + r].
        let mut kernel_coarse = [0u16; 16];
        let mut kernel_fine = [[0u16; 16]; 16];
        // `kernel_fine[k]` holds the window centerd on column `fine_at[k]`, if any.
        let mut fine_at = [None::<i64>; 16];

        let x0_i = x0 as i64;
        for gx in x0_i - radius_i..=x0_i + radius_i {
            ct_add(&mut kernel_coarse, &coarse[column(gx)]);
        }

        for x in x0..x1 {
            let x_i = x as i64;
            if x > x0 {
                ct_add(&mut kernel_coarse, &coarse[column(x_i + radius_i)]);
                ct_sub(&mut kernel_coarse, &coarse[column(x_i - radius_i - 1)]);
            }

            // Coarse level: which 16-intensity segment holds the median.
            let mut below = 0u16;
            let mut k = 15usize;
            for (j, &count) in kernel_coarse.iter().enumerate() {
                let sum = below + count;
                if sum >= rank {
                    k = j;
                    break;
                }
                below = sum;
            }
            let rank_in_segment = rank - below;

            // Bring that fine segment up to this column: step it if it is close behind,
            // rebuild it from the column histograms otherwise.
            let segment = &mut kernel_fine[k];
            let segment_columns = &fine[k * columns..(k + 1) * columns];
            match fine_at[k] {
                Some(at) if 2 * (x_i - at) < kernel as i64 => {
                    for p in at + 1..=x_i {
                        ct_add(segment, &segment_columns[column(p + radius_i)]);
                        ct_sub(segment, &segment_columns[column(p - radius_i - 1)]);
                    }
                }
                _ => {
                    *segment = [0; 16];
                    for gx in x_i - radius_i..=x_i + radius_i {
                        ct_add(segment, &segment_columns[column(gx)]);
                    }
                }
            }
            fine_at[k] = Some(x_i);

            let mut sum = 0u16;
            let mut b = 15usize;
            for (j, &count) in segment.iter().enumerate() {
                sum += count;
                if sum >= rank_in_segment {
                    b = j;
                    break;
                }
            }
            // SAFETY: rows [start_y, end_y) belong to this thread only, and the layout
            // was checked by the caller.
            unsafe {
                unsafe_dst.write(dst_offset + x * CN, (k * 16 + b) as u8);
            }
        }
    }
}

fn median_blur_impl<const CN: usize>(
    src: &[u8],
    src_stride: u32,
    unsafe_dst: &UnsafeSlice<u8>,
    dst_stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start_y: u32,
    end_y: u32,
) {
    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "avx"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe {
                median_blur_impl_avx2::<CN>(
                    src, src_stride, unsafe_dst, dst_stride, width, height, radius, start_y, end_y,
                )
            };
        }
    }
    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            return unsafe {
                median_blur_impl_sse_4_1::<CN>(
                    src, src_stride, unsafe_dst, dst_stride, width, height, radius, start_y, end_y,
                )
            };
        }
    }
    median_blur_impl_exec::<CN>(
        src, src_stride, unsafe_dst, dst_stride, width, height, radius, start_y, end_y,
    );
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "avx"))]
#[target_feature(enable = "avx2")]
unsafe fn median_blur_impl_avx2<const CN: usize>(
    src: &[u8],
    src_stride: u32,
    unsafe_dst: &UnsafeSlice<u8>,
    dst_stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start_y: u32,
    end_y: u32,
) {
    median_blur_impl_exec::<CN>(
        src, src_stride, unsafe_dst, dst_stride, width, height, radius, start_y, end_y,
    );
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
#[target_feature(enable = "sse4.1")]
unsafe fn median_blur_impl_sse_4_1<const CN: usize>(
    src: &[u8],
    src_stride: u32,
    unsafe_dst: &UnsafeSlice<u8>,
    dst_stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start_y: u32,
    end_y: u32,
) {
    median_blur_impl_exec::<CN>(
        src, src_stride, unsafe_dst, dst_stride, width, height, radius, start_y, end_y,
    );
}

#[inline(always)]
fn median_blur_impl_exec<const CN: usize>(
    src: &[u8],
    src_stride: u32,
    unsafe_dst: &UnsafeSlice<u8>,
    dst_stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start_y: u32,
    end_y: u32,
) {
    if radius as usize <= CT_MAX_RADIUS {
        return median_blur_constant_time::<CN>(
            src,
            src_stride as usize,
            unsafe_dst,
            dst_stride as usize,
            width as usize,
            height as usize,
            radius as usize,
            start_y as usize,
            end_y as usize,
        );
    }
    for y in start_y..end_y {
        let mut histogram = MedianHistogram {
            rgba: [[0; 256]; 4],
            n: 0,
        };
        for x in 0..width {
            let px = x as usize * CN;
            if x == 0 {
                init_histogram::<CN>(src, src_stride, y, width, height, radius, &mut histogram);
            } else {
                let (outgoing, incoming) = (x as i64 - radius as i64 - 1, x as i64 + radius as i64);
                // Both clamp to the same edge column: the window does not change.
                if outgoing.clamp(0, width as i64 - 1) != incoming.clamp(0, width as i64 - 1) {
                    add_column::<CN>(
                        src,
                        src_stride,
                        y as i64,
                        outgoing,
                        width,
                        height,
                        radius,
                        -1,
                        &mut histogram,
                    );
                    add_column::<CN>(
                        src,
                        src_stride,
                        y as i64,
                        incoming,
                        width,
                        height,
                        radius,
                        1,
                        &mut histogram,
                    );
                }
            }

            let y_src_offset = y as usize * src_stride as usize;
            let y_dst_offset = y as usize * dst_stride as usize;

            push_hist::<CN>(src, unsafe_dst, y_src_offset, y_dst_offset, &histogram, px);
        }
    }
}

#[inline(always)]
fn push_hist<const CN: usize>(
    src: &[u8],
    unsafe_dst: &UnsafeSlice<u8>,
    y_src_offset: usize,
    y_dst_offset: usize,
    histogram: &MedianHistogram,
    px: usize,
) {
    if histogram.n > 0 {
        unsafe {
            let bytes_offset = y_dst_offset + px;
            for i in 0..CN {
                unsafe_dst.write(
                    bytes_offset + i,
                    median_filter(&histogram.rgba[i], histogram.n),
                );
            }
        }
    } else {
        unsafe {
            let bytes_offset = y_dst_offset + px;
            let src_offset = y_src_offset + px;
            for i in 0..CN {
                unsafe_dst.write(bytes_offset + i, *src.get_unchecked(src_offset + i));
            }
        }
    }
}

/// Performs median blur on the image.
///
/// This performs a median kernel filter on the image producing edge preserving blur result.
/// Preferred if you need to save edges.
/// O(1) complexity per pixel for radius up to 127, O(R) above.
///
/// # Arguments
///
/// * `src_image` - Src image, see [BlurImage] for more info
/// * `dst_image` - Destination image, see [BlurImageMut] for more info
/// * `radius` - Radius of kernel
/// * `channels` - Count of channels in the image, see [FastBlurChannels] for more info
///
/// # Panics
/// Panic is stride/width/height/channel configuration do not match provided
#[allow(clippy::too_many_arguments)]
pub fn median_blur(
    src_image: &BlurImage<u8>,
    dst_image: &mut BlurImageMut<u8>,
    radius: u32,
    threading_policy: ThreadingPolicy,
) -> Result<(), BlurError> {
    src_image.check_layout()?;
    dst_image.check_layout(Some(src_image))?;
    src_image.size_matches_mut(dst_image)?;

    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    {
        if radius == 1 {
            use crate::neon::median_blur_3x3;
            median_blur_3x3(
                src_image,
                dst_image,
                src_image.channels as usize,
                threading_policy,
            );
            return Ok(());
        } else if radius == 2 {
            use crate::neon::median_blur_5x5;
            median_blur_5x5(
                src_image,
                dst_image,
                src_image.channels as usize,
                threading_policy,
            );
            return Ok(());
        } else if radius == 3 {
            use crate::neon::median_blur_7x7;
            median_blur_7x7(
                src_image,
                dst_image,
                src_image.channels as usize,
                threading_policy,
            );
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            if radius == 1 {
                use crate::avx::avx_median_blur_3x3;
                avx_median_blur_3x3(
                    src_image,
                    dst_image,
                    src_image.channels as usize,
                    threading_policy,
                );
                return Ok(());
            } else if radius == 2 {
                use crate::avx::avx_median_blur_5x5;
                avx_median_blur_5x5(
                    src_image,
                    dst_image,
                    src_image.channels as usize,
                    threading_policy,
                );
                return Ok(());
            } else if radius == 3 {
                use crate::avx::avx_median_blur_7x7;
                avx_median_blur_7x7(
                    src_image,
                    dst_image,
                    src_image.channels as usize,
                    threading_policy,
                );
                return Ok(());
            }
        }
    }

    let _dispatcher = match src_image.channels {
        FastBlurChannels::Plane => median_blur_impl::<1>,
        FastBlurChannels::Channels3 => median_blur_impl::<3>,
        FastBlurChannels::Channels4 => median_blur_impl::<4>,
    };
    let width = src_image.width;
    let height = src_image.height;
    let src_stride = src_image.row_stride();
    let dst_stride = dst_image.row_stride();

    let thread_count = threading_policy.thread_count(width, height) as u32;

    let pool = novtb::ThreadPool::new(thread_count as usize);

    let unsafe_dst = UnsafeSlice::new(dst_image.data.borrow_mut());

    let src = src_image.data.as_ref();
    pool.parallel_for(|thread_index| {
        let segment_size = height / thread_count;
        let start_y = thread_index as u32 * segment_size;
        let mut end_y = (thread_index as u32 + 1) * segment_size;
        if thread_index as u32 == thread_count - 1 {
            end_y = height;
        }
        _dispatcher(
            src,
            src_stride,
            &unsafe_dst,
            dst_stride,
            width,
            height,
            radius,
            start_y,
            end_y,
        );
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHANNELS: [FastBlurChannels; 3] = [
        FastBlurChannels::Plane,
        FastBlurChannels::Channels3,
        FastBlurChannels::Channels4,
    ];

    fn run(src: &[u8], width: u32, height: u32, cn: FastBlurChannels, radius: u32) -> Vec<u8> {
        let img = BlurImage::borrow(src, width, height, cn);
        let mut dst = BlurImageMut::alloc(width, height, cn);
        median_blur(&img, &mut dst, radius, ThreadingPolicy::Single).unwrap();
        dst.data.borrow().to_vec()
    }

    #[test]
    fn median_images_smaller_than_kernel() {
        for radius in 1..=4u32 {
            for width in 1..=9u32 {
                for height in [1u32, 2, 3, 9] {
                    for cn in CHANNELS {
                        let len = (width * height) as usize * cn.channels();
                        let src = vec![77u8; len];
                        let dst = run(&src, width, height, cn, radius);
                        assert!(
                            dst.iter().all(|&v| v == 77),
                            "{width}x{height} cn={} radius={radius}",
                            cn.channels()
                        );
                    }
                }
            }
        }
    }

    fn pseudo_random(len: usize, seed: u32) -> Vec<u8> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            })
            .collect()
    }

    /// Full `(2r + 1)^2` window with replicated edges, its middle value.
    fn replicated_reference(src: &[u8], w: usize, h: usize, n: usize, r: usize) -> Vec<u8> {
        let mut dst = vec![0u8; src.len()];
        let mut window = Vec::new();
        let r = r as i64;
        for y in 0..h {
            for x in 0..w {
                for c in 0..n {
                    window.clear();
                    for dy in -r..=r {
                        let sy = (y as i64 + dy).clamp(0, h as i64 - 1) as usize;
                        for dx in -r..=r {
                            let sx = (x as i64 + dx).clamp(0, w as i64 - 1) as usize;
                            window.push(src[(sy * w + sx) * n + c]);
                        }
                    }
                    // counted, not sorted: a window of 257 x 257 for every sample
                    let mut counts = [0usize; 256];
                    window.iter().for_each(|&v| counts[v as usize] += 1);
                    let mut below = 0;
                    dst[(y * w + x) * n + c] = (0..=255u8)
                        .find(|&v| {
                            below += counts[v as usize];
                            below > window.len() / 2
                        })
                        .unwrap();
                }
            }
        }
        dst
    }

    /// Radii above 3 always take the histogram paths, whatever the platform.
    #[test]
    fn median_histogram_matches_replicated_reference() {
        for radius in [4u32, 5, 7, 10, 21, 127, 128] {
            for (width, height) in [(1u32, 1u32), (1, 9), (9, 1), (7, 5), (33, 17), (45, 26)] {
                // the reference takes the whole window for every sample: the
                // wide ones only on a few pixels
                if (width * height) as u64 * (2 * radius as u64 + 1).pow(2) > 600_000 {
                    continue;
                }
                for cn in CHANNELS {
                    let n = cn.channels();
                    for flat in [false, true] {
                        let mut src = pseudo_random((width * height) as usize * n, width + radius);
                        if flat {
                            // Few distinct values: medians sit on segment boundaries.
                            src.iter_mut().for_each(|v| *v = 120 + (*v >> 5));
                        }
                        let dst = run(&src, width, height, cn, radius);
                        let expected = replicated_reference(
                            &src,
                            width as usize,
                            height as usize,
                            n,
                            radius as usize,
                        );
                        assert_eq!(
                            dst, expected,
                            "{width}x{height} cn={n} radius={radius} flat={flat}"
                        );
                    }
                }
            }
        }
    }

    /// Wider than one stripe, and split between threads at arbitrary rows.
    #[test]
    fn median_histogram_stripes_and_threads() {
        let (width, height) = (CT_STRIPE as u32 * 2 + 37, 11u32);
        for cn in [FastBlurChannels::Plane, FastBlurChannels::Channels3] {
            let n = cn.channels();
            let src = pseudo_random((width * height) as usize * n, 77);
            for radius in [4u32, 17] {
                let expected =
                    replicated_reference(&src, width as usize, height as usize, n, radius as usize);
                assert_eq!(
                    run(&src, width, height, cn, radius),
                    expected,
                    "radius={radius}"
                );
                for threads in [2usize, 3, 5] {
                    let img = BlurImage::borrow(&src, width, height, cn);
                    let mut dst = BlurImageMut::alloc(width, height, cn);
                    let policy =
                        ThreadingPolicy::Fixed(std::num::NonZeroUsize::new(threads).unwrap());
                    median_blur(&img, &mut dst, radius, policy).unwrap();
                    assert_eq!(
                        dst.data.borrow().to_vec(),
                        expected,
                        "radius={radius} threads={threads}"
                    );
                }
            }
        }
    }

    /// Radius 1..=3 takes the SIMD sorting networks where available, the histogram otherwise;
    /// both replicate the border pixels.
    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    ))]
    #[test]
    fn median_simd_matches_clamped_reference() {
        fn pseudo_random(len: usize, seed: u32) -> Vec<u8> {
            let mut state = seed;
            (0..len)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 24) as u8
                })
                .collect()
        }

        for radius in 1..=3u32 {
            for width in 1..=40u32 {
                for height in [1u32, 2, 5] {
                    for cn in CHANNELS {
                        let n = cn.channels();
                        let src = pseudo_random(
                            (width * height) as usize * n,
                            width * 97 + height * 13 + radius,
                        );
                        let dst = run(&src, width, height, cn, radius);
                        let r = radius as i64;
                        for y in 0..height as i64 {
                            for x in 0..width as i64 {
                                for c in 0..n {
                                    let mut window = Vec::new();
                                    for dy in -r..=r {
                                        for dx in -r..=r {
                                            let sy = (y + dy).clamp(0, height as i64 - 1);
                                            let sx = (x + dx).clamp(0, width as i64 - 1);
                                            window.push(
                                                src[(sy * width as i64 + sx) as usize * n + c],
                                            );
                                        }
                                    }
                                    window.sort_unstable();
                                    let expected = window[window.len() / 2];
                                    let got = dst[(y * width as i64 + x) as usize * n + c];
                                    assert_eq!(
                                        got, expected,
                                        "{width}x{height} cn={n} radius={radius} at ({x},{y},{c})"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
