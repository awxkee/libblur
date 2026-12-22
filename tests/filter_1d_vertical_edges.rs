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

//! Vertical edge handling of [`filter_1d_exact`] and [`filter_1d_approx`].
//!
//! Kernels of at most 61 taps run through the sliding-buffer implementation,
//! longer kernels through the padded-arena implementation. Both have to honor
//! `EdgeMode2D::vertical` in the same way, so every case here is checked against
//! an independent scalar reference derived from the documented edge rules. The
//! fixed-point path is checked against the exact path and against hand-computed
//! values, with a tolerance that covers its quantisation.

use libblur::{
    BlurImage, BlurImageMut, ConvolutionMode, EdgeMode, EdgeMode2D, FastBlurChannels,
    GaussianBlurParams, Scalar, ThreadingPolicy, filter_1d_approx, filter_1d_exact,
    gaussian_blur_u16, gaussian_kernel_1d, sobel,
};
use std::num::NonZeroUsize;

const EPS: f32 = 1e-4;

/// Resolves a one-dimensional index with the documented edge rules.
///
/// `None` means "outside the image, use the border constant".
fn edge_index(i: i64, n: i64, mode: EdgeMode) -> Option<usize> {
    match mode {
        EdgeMode::Clamp => Some(i.clamp(0, n - 1) as usize),
        EdgeMode::Wrap => Some(i.rem_euclid(n) as usize),
        EdgeMode::Reflect => {
            // fedcba|abcdefgh|hgfedcb
            let period = 2 * n;
            let m = i.rem_euclid(period);
            Some(if m >= n {
                (period - m - 1) as usize
            } else {
                m as usize
            })
        }
        EdgeMode::Reflect101 => {
            // gfedcb|abcdefgh|gfedcba
            if n == 1 {
                return Some(0);
            }
            let period = 2 * (n - 1);
            let m = i.rem_euclid(period);
            Some(if m >= n {
                (period - m) as usize
            } else {
                m as usize
            })
        }
        EdgeMode::Constant => {
            if i >= 0 && i < n {
                Some(i as usize)
            } else {
                None
            }
        }
    }
}

/// Scalar separable convolution.
///
/// The horizontal pass is applied to the image rows with `horizontal` edge
/// rules. Out-of-image rows in the vertical pass are either a row of the
/// horizontally filtered image chosen by the vertical edge rule, or, for
/// `EdgeMode::Constant`, a horizontally filtered row of the border constant,
/// which is the constant scaled by the sum of the row kernel.
#[allow(clippy::too_many_arguments)]
fn reference(
    src: &[f32],
    width: usize,
    height: usize,
    channels: usize,
    row_kernel: &[f32],
    column_kernel: &[f32],
    horizontal: EdgeMode,
    vertical: EdgeMode,
    border: &[f64],
) -> Vec<f32> {
    let row_half = row_kernel.len() / 2;
    let column_half = column_kernel.len() / 2;
    let row_gain: f32 = row_kernel.iter().sum();

    let mut horiz = vec![0f32; src.len()];
    for y in 0..height {
        for x in 0..width {
            for c in 0..channels {
                let mut acc = 0f32;
                for (k, &weight) in row_kernel.iter().enumerate() {
                    let sx = x as i64 + k as i64 - row_half as i64;
                    let sample = match edge_index(sx, width as i64, horizontal) {
                        Some(ix) => src[(y * width + ix) * channels + c],
                        None => border[c] as f32,
                    };
                    acc += weight * sample;
                }
                horiz[(y * width + x) * channels + c] = acc;
            }
        }
    }

    let mut out = vec![0f32; src.len()];
    for y in 0..height {
        for x in 0..width {
            for c in 0..channels {
                let mut acc = 0f32;
                for (k, &weight) in column_kernel.iter().enumerate() {
                    let sy = y as i64 + k as i64 - column_half as i64;
                    let sample = match edge_index(sy, height as i64, vertical) {
                        Some(iy) => horiz[(iy * width + x) * channels + c],
                        None => border[c] as f32 * row_gain,
                    };
                    acc += weight * sample;
                }
                out[(y * width + x) * channels + c] = acc;
            }
        }
    }
    out
}

fn fast_channels(channels: usize) -> FastBlurChannels {
    match channels {
        1 => FastBlurChannels::Plane,
        3 => FastBlurChannels::Channels3,
        4 => FastBlurChannels::Channels4,
        other => panic!("unsupported channel count {other}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn run<const N: usize>(
    width: usize,
    height: usize,
    src: &[f32],
    row_kernel: &[f32],
    column_kernel: &[f32],
    modes: EdgeMode2D,
    border: Scalar,
    threading: ThreadingPolicy,
) -> Vec<f32> {
    let channels = fast_channels(N);
    let image = BlurImage::borrow(src, width as u32, height as u32, channels);
    let mut dst = vec![0f32; src.len()];
    {
        let mut dst_mut = BlurImageMut::borrow(&mut dst, width as u32, height as u32, channels);
        filter_1d_exact::<f32, f32, N>(
            &image,
            &mut dst_mut,
            row_kernel,
            column_kernel,
            modes,
            border,
            threading,
        )
        .unwrap();
    }
    dst
}

/// Deterministic asymmetric normalized kernel, so tap order matters.
fn asymmetric_kernel(len: usize) -> Vec<f32> {
    let mut kernel: Vec<f32> = (0..len).map(|i| (((i * 7 + 3) % 11) + 1) as f32).collect();
    let sum: f32 = kernel.iter().sum();
    for value in kernel.iter_mut() {
        *value /= sum;
    }
    kernel
}

/// Deterministic image with variation along both axes and channels.
fn test_image(width: usize, height: usize, channels: usize) -> Vec<f32> {
    (0..width * height * channels)
        .map(|i| {
            let c = i % channels;
            let x = (i / channels) % width;
            let y = i / (channels * width);
            (((x * 13 + y * 29 + c * 7) % 37) as f32 + 1.0) / 40.0
        })
        .collect()
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() <= EPS,
            "{what}: sample {i} is {g}, expected {w} (delta {})",
            (g - w).abs()
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn check<const N: usize>(
    width: usize,
    height: usize,
    row_kernel: &[f32],
    column_kernel: &[f32],
    modes: EdgeMode2D,
    border: Scalar,
    threading: ThreadingPolicy,
    what: &str,
) {
    let src = test_image(width, height, N);
    let got = run::<N>(
        width,
        height,
        &src,
        row_kernel,
        column_kernel,
        modes,
        border,
        threading,
    );
    let border = [border.v0, border.v1, border.v2, border.v3];
    let want = reference(
        &src,
        width,
        height,
        N,
        row_kernel,
        column_kernel,
        modes.horizontal,
        modes.vertical,
        &border,
    );
    assert_close(&got, &want, what);
}

/// Reproduces the reported corner: 4x5 constant 0.5, `Constant` border 0 on
/// both axes, five-tap kernel `[0.1, 0.2, 0.4, 0.2, 0.1]`.
///
/// Every row is the horizontal result `[0.35, 0.45, 0.45, 0.35]`; the vertical
/// pass with a zero border then weights the three visible rows with 0.4, 0.2
/// and 0.1. The top-left corner is `0.35 * 0.7 = 0.245`, not `0.35`.
#[test]
fn vertical_zero_corner_is_0_245() {
    let width = 4usize;
    let height = 5usize;
    let src = vec![0.5f32; width * height];
    let kernel = [0.1f32, 0.2, 0.4, 0.2, 0.1];
    let modes = EdgeMode2D::anisotropy(EdgeMode::Constant, EdgeMode::Constant);
    let border = Scalar::dup(0.0);

    #[rustfmt::skip]
    let want = [
        [0.245f32, 0.315, 0.315, 0.245],
        [0.315, 0.405, 0.405, 0.315],
        [0.35, 0.45, 0.45, 0.35],
        [0.315, 0.405, 0.405, 0.315],
        [0.245, 0.315, 0.315, 0.245],
    ];

    for (label, threading) in [
        ("single", ThreadingPolicy::Single),
        (
            "threaded",
            ThreadingPolicy::Fixed(NonZeroUsize::new(2).unwrap()),
        ),
    ] {
        let got = run::<1>(
            width, height, &src, &kernel, &kernel, modes, border, threading,
        );
        for (y, row) in want.iter().enumerate() {
            for (x, &expected) in row.iter().enumerate() {
                let actual = got[y * width + x];
                assert!(
                    (actual - expected).abs() <= 1e-5,
                    "{label}: sample ({x}, {y}) is {actual}, expected {expected}"
                );
            }
        }
    }
}

/// `Constant` above and below the image must use the border scalar, not the
/// nearest edge row. With a one-pixel-wide image the horizontal `Clamp` pass
/// is the identity, so the expected values are exact hand computations.
#[test]
fn vertical_constant_uses_border_scalar_above_and_below() {
    let width = 1usize;
    let height = 3usize;
    let src = [0.2f32, 0.6, 1.0];
    let kernel = [0.25f32, 0.5, 0.25];
    let modes = EdgeMode2D::anisotropy(EdgeMode::Clamp, EdgeMode::Constant);
    let border = Scalar::dup(0.1);

    let want = [0.275f32, 0.6, 0.675];
    for (label, threading) in [
        ("single", ThreadingPolicy::Single),
        (
            "threaded",
            ThreadingPolicy::Fixed(NonZeroUsize::new(2).unwrap()),
        ),
    ] {
        let got = run::<1>(
            width, height, &src, &kernel, &kernel, modes, border, threading,
        );
        for (y, &expected) in want.iter().enumerate() {
            assert!(
                (got[y] - expected).abs() <= 1e-5,
                "{label}: row {y} is {}, expected {expected}",
                got[y]
            );
        }
    }
}

/// All vertical edge modes, kernels on both sides of the sliding-buffer cutoff
/// (61 taps), single- and multi-threaded, one and three channels.
#[test]
fn vertical_edge_modes_match_reference() {
    // The wide one has rows long enough to be spaced out in the intermediate
    // buffers, see `spread_row_stride`.
    for width in [6usize, 150] {
        vertical_edge_modes_match_reference_at(width);
    }
}

fn vertical_edge_modes_match_reference_at(width: usize) {
    // Tall enough that a 63-tap kernel stays within one reflection period.
    let height = 34usize;
    let modes = [
        EdgeMode::Clamp,
        EdgeMode::Wrap,
        EdgeMode::Reflect,
        EdgeMode::Reflect101,
        EdgeMode::Constant,
    ];
    let row_kernel = asymmetric_kernel(3);
    let border = Scalar::new(0.15, 0.35, 0.55, 0.75);

    for &vertical in &modes {
        for &taps in &[3usize, 9, 61, 63] {
            let column_kernel = asymmetric_kernel(taps);
            let edge_modes = EdgeMode2D::anisotropy(EdgeMode::Clamp, vertical);
            for (thread_label, threading) in [
                ("single", ThreadingPolicy::Single),
                (
                    "threaded",
                    ThreadingPolicy::Fixed(NonZeroUsize::new(2).unwrap()),
                ),
            ] {
                let what =
                    format!("{vertical:?}, {taps} taps, {thread_label}, 1 channel, width {width}");
                check::<1>(
                    width,
                    height,
                    &row_kernel,
                    &column_kernel,
                    edge_modes,
                    border,
                    threading,
                    &what,
                );
                let what =
                    format!("{vertical:?}, {taps} taps, {thread_label}, 3 channels, width {width}");
                check::<3>(
                    width,
                    height,
                    &row_kernel,
                    &column_kernel,
                    edge_modes,
                    border,
                    threading,
                    &what,
                );
            }
        }
    }
}

/// Same matrix with both axes set to the same mode, which is the common case
/// for `EdgeMode2D::new`.
#[test]
fn uniform_edge_modes_match_reference() {
    // Large enough on both axes that a 63-tap kernel stays within one
    // reflection period.
    let width = 34usize;
    let height = 34usize;
    let border = Scalar::new(0.05, 0.25, 0.45, 0.65);

    for mode in [
        EdgeMode::Clamp,
        EdgeMode::Wrap,
        EdgeMode::Reflect,
        EdgeMode::Reflect101,
        EdgeMode::Constant,
    ] {
        for &taps in &[3usize, 61, 63] {
            let kernel = asymmetric_kernel(taps);
            let what = format!("{mode:?}, {taps} taps, both axes, 3 channels");
            check::<3>(
                width,
                height,
                &kernel,
                &kernel,
                EdgeMode2D::new(mode),
                border,
                ThreadingPolicy::Fixed(NonZeroUsize::new(3).unwrap()),
                &what,
            );
        }
    }
}

// ── fixed-point path ─────────────────────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
fn run_approx<const N: usize>(
    width: usize,
    height: usize,
    src: &[u16],
    row_kernel: &[f32],
    column_kernel: &[f32],
    modes: EdgeMode2D,
    border: Scalar,
    threading: ThreadingPolicy,
) -> Vec<u16> {
    let channels = fast_channels(N);
    let image = BlurImage::borrow(src, width as u32, height as u32, channels);
    let mut dst = vec![0u16; src.len()];
    {
        let mut dst_mut = BlurImageMut::borrow(&mut dst, width as u32, height as u32, channels);
        filter_1d_approx::<u16, f32, u32, N>(
            &image,
            &mut dst_mut,
            row_kernel,
            column_kernel,
            modes,
            border,
            threading,
        )
        .unwrap();
    }
    dst
}

#[allow(clippy::too_many_arguments)]
fn run_exact_u16<const N: usize>(
    width: usize,
    height: usize,
    src: &[u16],
    row_kernel: &[f32],
    column_kernel: &[f32],
    modes: EdgeMode2D,
    border: Scalar,
    threading: ThreadingPolicy,
) -> Vec<u16> {
    let channels = fast_channels(N);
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
            border,
            threading,
        )
        .unwrap();
    }
    dst
}

fn test_image_u16(width: usize, height: usize, channels: usize) -> Vec<u16> {
    (0..width * height * channels)
        .map(|i| {
            let c = i % channels;
            let x = (i / channels) % width;
            let y = i / (channels * width);
            (2000 + (x * 137 + y * 271 + c * 53) % 4000) as u16
        })
        .collect()
}

/// A 1x1 `u16` image under `Constant` (zero) must lose every tap outside the
/// image on both axes. With `[0.25, 0.5, 0.25]` that is `65535 * 0.5 * 0.5`.
#[test]
fn approx_vertical_zero_1x1() {
    let kernel = [0.25f32, 0.5, 0.25];
    let modes = EdgeMode2D::anisotropy(EdgeMode::Constant, EdgeMode::Constant);
    let src = [65535u16];

    for (label, threading) in [
        ("single", ThreadingPolicy::Single),
        (
            "threaded",
            ThreadingPolicy::Fixed(NonZeroUsize::new(2).unwrap()),
        ),
    ] {
        let got = run_approx::<1>(
            1,
            1,
            &src,
            &kernel,
            &kernel,
            modes,
            Scalar::default(),
            threading,
        );
        assert!(
            (got[0] as i32 - 16384).abs() <= 4,
            "{label}: got {}, expected about 16384",
            got[0]
        );
    }
}

/// The same hand-computed 3x3 matrix as the exact path, within the fixed-point
/// quantisation tolerance.
#[test]
fn approx_vertical_zero_3x3() {
    let kernel = [0.25f32, 0.5, 0.25];
    let modes = EdgeMode2D::anisotropy(EdgeMode::Constant, EdgeMode::Constant);
    let src = vec![65535u16; 9];

    #[rustfmt::skip]
    let want = [
        [36863i32, 49151, 36863],
        [49151, 65535, 49151],
        [36863, 49151, 36863],
    ];

    for (label, threading) in [
        ("single", ThreadingPolicy::Single),
        (
            "threaded",
            ThreadingPolicy::Fixed(NonZeroUsize::new(2).unwrap()),
        ),
    ] {
        let got = run_approx::<1>(
            3,
            3,
            &src,
            &kernel,
            &kernel,
            modes,
            Scalar::default(),
            threading,
        );
        for (y, row) in want.iter().enumerate() {
            for (x, &expected) in row.iter().enumerate() {
                let actual = got[y * 3 + x] as i32;
                assert!(
                    (actual - expected).abs() <= 8,
                    "{label}: sample ({x}, {y}) is {actual}, expected {expected}"
                );
            }
        }
    }
}

/// The reported citra shape: 1x1, one channel, `u16` Gaussian with `Zero`.
/// Checked against the kernel's center weight, not against the other path.
#[test]
fn approx_gaussian_u16_1x1_zero() {
    let params = GaussianBlurParams::new(7, 2.0);
    let modes = EdgeMode2D::anisotropy(EdgeMode::Constant, EdgeMode::Constant);
    let src = [65535u16];

    let kernel = gaussian_kernel_1d(7, 2.0);
    let center = kernel[3];
    let expected = (65535.0f32 * center * center).round();

    let image = BlurImage::borrow(&src, 1, 1, FastBlurChannels::Plane);
    let mut exact = [0u16; 1];
    let mut approx = [0u16; 1];
    {
        let mut dst = BlurImageMut::borrow(&mut exact, 1, 1, FastBlurChannels::Plane);
        gaussian_blur_u16(
            &image,
            &mut dst,
            params,
            modes,
            ThreadingPolicy::Single,
            ConvolutionMode::Exact,
        )
        .unwrap();
    }
    {
        let mut dst = BlurImageMut::borrow(&mut approx, 1, 1, FastBlurChannels::Plane);
        gaussian_blur_u16(
            &image,
            &mut dst,
            params,
            modes,
            ThreadingPolicy::Single,
            ConvolutionMode::FixedPoint,
        )
        .unwrap();
    }

    assert!(
        (exact[0] as f32 - expected).abs() <= 3.0,
        "exact {} vs expected {expected}",
        exact[0]
    );
    assert!(
        (approx[0] as f32 - expected).abs() <= 64.0,
        "fixed point {} vs expected {expected}",
        approx[0]
    );
}

fn check_approx_vs_exact<const N: usize>(
    width: usize,
    height: usize,
    row_kernel: &[f32],
    column_kernel: &[f32],
    modes: EdgeMode2D,
    threading: ThreadingPolicy,
    what: &str,
) {
    let src = test_image_u16(width, height, N);
    let border = Scalar::default();
    let exact = run_exact_u16::<N>(
        width,
        height,
        &src,
        row_kernel,
        column_kernel,
        modes,
        border,
        threading,
    );
    let approx = run_approx::<N>(
        width,
        height,
        &src,
        row_kernel,
        column_kernel,
        modes,
        border,
        threading,
    );
    for (i, (&a, &e)) in approx.iter().zip(exact.iter()).enumerate() {
        let delta = (a as i32 - e as i32).abs();
        assert!(
            delta <= 8,
            "{what}: sample {i} fixed point {a}, exact {e} (delta {delta})"
        );
    }
}

/// The fixed-point path must follow the exact path for every vertical edge mode
/// on both sides of the sliding-buffer cutoff.
#[test]
fn approx_vertical_edge_modes_match_exact() {
    let width = 6usize;
    let height = 34usize;
    let row_kernel = asymmetric_kernel(3);

    for vertical in [
        EdgeMode::Clamp,
        EdgeMode::Wrap,
        EdgeMode::Reflect,
        EdgeMode::Reflect101,
        EdgeMode::Constant,
    ] {
        for &taps in &[3usize, 9, 61, 63] {
            let column_kernel = asymmetric_kernel(taps);
            let modes = EdgeMode2D::anisotropy(EdgeMode::Clamp, vertical);
            for (thread_label, threading) in [
                ("single", ThreadingPolicy::Single),
                (
                    "threaded",
                    ThreadingPolicy::Fixed(NonZeroUsize::new(2).unwrap()),
                ),
            ] {
                let what = format!("{vertical:?}, {taps} taps, {thread_label}, 1 channel");
                check_approx_vs_exact::<1>(
                    width,
                    height,
                    &row_kernel,
                    &column_kernel,
                    modes,
                    threading,
                    &what,
                );
                let what = format!("{vertical:?}, {taps} taps, {thread_label}, 3 channels");
                check_approx_vs_exact::<3>(
                    width,
                    height,
                    &row_kernel,
                    &column_kernel,
                    modes,
                    threading,
                    &what,
                );
            }
        }
    }
}

// ── constant border and the row kernel gain ──────────────────────────────────

const THREADINGS: [(&str, ThreadingPolicy); 2] = [
    ("single", ThreadingPolicy::Single),
    (
        "threaded",
        ThreadingPolicy::Fixed(NonZeroUsize::new(2).unwrap()),
    ),
];

/// Rows outside the image under a vertical `Constant` are rows of the border
/// constant, and the row kernel filters them like any other row. A derivative
/// kernel turns them into zero, whatever the constant is.
///
/// 4x5 of 0.5 with border 0.3: the horizontal pass gives `[0.2, 0, 0, -0.2]`
/// in every image row and zero in the border rows, so row 0 keeps the weights
/// 0.5 and 0.25 of `[0.25, 0.5, 0.25]`.
#[test]
fn vertical_constant_border_row_goes_through_the_row_kernel() {
    let width = 4usize;
    let height = 5usize;
    let src = vec![0.5f32; width * height];
    let row_kernel = [-1.0f32, 0.0, 1.0];
    let modes = EdgeMode2D::new(EdgeMode::Constant);
    let border = Scalar::dup(0.3);

    let edge_row = [0.15f32, 0.0, 0.0, -0.15];
    let inner_row = [0.2f32, 0.0, 0.0, -0.2];

    // The same three taps, centerd in a kernel long enough for the padded
    // arena implementation.
    let mut long_column = vec![0f32; 63];
    long_column[30..33].copy_from_slice(&[0.25, 0.5, 0.25]);

    for column_kernel in [vec![0.25f32, 0.5, 0.25], long_column] {
        for (label, threading) in THREADINGS {
            let got = run::<1>(
                width,
                height,
                &src,
                &row_kernel,
                &column_kernel,
                modes,
                border,
                threading,
            );
            for y in 0..height {
                let want = if y == 0 || y == height - 1 {
                    &edge_row
                } else {
                    &inner_row
                };
                for (x, &expected) in want.iter().enumerate() {
                    let actual = got[y * width + x];
                    assert!(
                        (actual - expected).abs() <= 1e-5,
                        "{label}, {} taps: sample ({x}, {y}) is {actual}, expected {expected}",
                        column_kernel.len()
                    );
                }
            }
        }
    }
}

/// Row kernels with a gain other than one against the scalar reference, on
/// both sides of the sliding-buffer cutoff.
#[test]
fn vertical_constant_applies_row_kernel_gain() {
    let width = 5usize;
    let height = 6usize;
    let border = Scalar::new(0.3, 0.6, 0.9, 0.0);
    let row_kernels: [(&str, &[f32]); 3] = [
        ("derivative", &[-1.0, 0.0, 1.0]),
        ("gain 4", &[1.0, 2.0, 1.0]),
        ("asymmetric gain 3", &[0.5, 1.5, -0.25, 0.25, 1.0]),
    ];

    for (name, row_kernel) in row_kernels {
        for &taps in &[3usize, 9, 61, 63] {
            let column_kernel = asymmetric_kernel(taps);
            for horizontal in [EdgeMode::Clamp, EdgeMode::Constant] {
                for (label, threading) in THREADINGS {
                    let what = format!("{name}, {horizontal:?} rows, {taps} taps, {label}");
                    check::<3>(
                        width,
                        height,
                        row_kernel,
                        &column_kernel,
                        EdgeMode2D::anisotropy(horizontal, EdgeMode::Constant),
                        border,
                        threading,
                        &what,
                    );
                }
            }
        }
    }
}

/// Sobel of a flat image is zero, and a constant border must not change that,
/// for every channel layout.
#[test]
fn sobel_constant_border_on_flat_image_is_zero() {
    let width = 6usize;
    let height = 6usize;

    for channels in [
        FastBlurChannels::Plane,
        FastBlurChannels::Channels3,
        FastBlurChannels::Channels4,
    ] {
        let src = vec![100u8; width * height * channels.channels()];
        let image = BlurImage::borrow(&src, width as u32, height as u32, channels);

        for (label, threading) in THREADINGS {
            let mut dst = vec![255u8; src.len()];
            {
                let mut dst_mut =
                    BlurImageMut::borrow(&mut dst, width as u32, height as u32, channels);
                sobel(
                    &image,
                    &mut dst_mut,
                    EdgeMode2D::anisotropy(EdgeMode::Clamp, EdgeMode::Constant),
                    Scalar::dup(50.0),
                    threading,
                )
                .unwrap();
            }
            assert!(
                dst.iter().all(|&v| v == 0),
                "{} channels, {label}: expected all zeros, got {dst:?}",
                channels.channels()
            );
        }
    }
}

// ── kernel and image shapes at the limits ────────────────────────────────────

/// A one-tap column kernel leaves only the horizontal pass, and every output
/// row has to be written, the first one included.
#[test]
fn single_tap_column_kernel_writes_every_row() {
    let width = 7usize;
    let height = 5usize;
    let row_kernel = asymmetric_kernel(5);
    let column_kernel = [1.0f32];
    let modes = EdgeMode2D::new(EdgeMode::Clamp);

    for (label, threading) in THREADINGS {
        let what = format!("exact, {label}");
        check::<3>(
            width,
            height,
            &row_kernel,
            &column_kernel,
            modes,
            Scalar::default(),
            threading,
            &what,
        );
        let what = format!("fixed point, {label}");
        check_approx_vs_exact::<3>(
            width,
            height,
            &row_kernel,
            &column_kernel,
            modes,
            threading,
            &what,
        );
    }
}

/// `Reflect`, `Reflect101` and `Wrap` stay periodic when the kernel reaches
/// further than one image size past the edge, on either axis.
#[test]
fn edge_modes_are_periodic_on_images_smaller_than_the_kernel() {
    for mode in [
        EdgeMode::Clamp,
        EdgeMode::Wrap,
        EdgeMode::Reflect,
        EdgeMode::Reflect101,
    ] {
        for &(width, height) in &[(1usize, 1usize), (2, 2), (3, 3), (5, 2), (2, 5)] {
            for &taps in &[9usize, 21, 63] {
                let kernel = asymmetric_kernel(taps);
                for (label, threading) in THREADINGS {
                    let what = format!("{mode:?}, {width}x{height}, {taps} taps, {label}");
                    check::<1>(
                        width,
                        height,
                        &kernel,
                        &kernel,
                        EdgeMode2D::new(mode),
                        Scalar::default(),
                        threading,
                        &what,
                    );
                }
            }
        }
    }
}

/// A destination whose rows are padded to a wider stride ends right after the
/// last pixel of the last row. That row has to be written by the threaded
/// path as well.
#[test]
fn padded_destination_stride_writes_last_row() {
    let width = 5usize;
    let height = 9usize;
    let row_kernel = asymmetric_kernel(3);
    let modes = EdgeMode2D::new(EdgeMode::Clamp);
    let src = test_image(width, height, 1);
    let stride = width + 3;
    let image = BlurImage::borrow(&src, width as u32, height as u32, FastBlurChannels::Plane);

    for &taps in &[1usize, 5, 63] {
        let column_kernel = asymmetric_kernel(taps);
        let want = reference(
            &src,
            width,
            height,
            1,
            &row_kernel,
            &column_kernel,
            modes.horizontal,
            modes.vertical,
            &[0.0; 4],
        );
        for (label, threading) in THREADINGS {
            let mut dst = vec![-1f32; stride * (height - 1) + width];
            {
                let mut dst_mut = BlurImageMut::borrow(
                    &mut dst,
                    width as u32,
                    height as u32,
                    FastBlurChannels::Plane,
                );
                dst_mut.stride = stride as u32;
                filter_1d_exact::<f32, f32, 1>(
                    &image,
                    &mut dst_mut,
                    &row_kernel,
                    &column_kernel,
                    modes,
                    Scalar::default(),
                    threading,
                )
                .unwrap();
            }
            for y in 0..height {
                let got = &dst[y * stride..y * stride + width];
                let what = format!("{taps} taps, {label}, row {y}");
                assert_close(got, &want[y * width..(y + 1) * width], &what);
            }
        }
    }
}
