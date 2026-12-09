// Copyright (c) Radzivon Bartoshyk. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this
// list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

//! The separable filters against an f64 separable convolution.
//!
//! The image is 37 pixels wide, so for `N` = 1..6 a row holds 37 to 222
//! samples and reaches every vector loop width (32, 16, 8, 4) and the scalar
//! tail. The height is odd, so the column kernels that filter two rows at a
//! time also leave a remainder row. The u16 samples span the full range, so a
//! kernel that sign-extends samples above 32767 fails.
//!
//! The same tests run on every SIMD backend: build them with
//! `--no-default-features` for the scalar path, with `--features sse` for
//! SSE 4.1 and with the default features for AVX2.

use libblur::{
    BlurImage, BlurImageMut, BufferStore, EdgeMode, EdgeMode2D, FastBlurChannels, Scalar,
    ThreadingPolicy, filter_1d_approx, filter_1d_complex, filter_1d_complex_fixed_point,
    filter_1d_exact, gaussian_kernel_1d,
};
use num_complex::Complex;

const WIDTH: usize = 37;
const HEIGHT: usize = 9;

/// Kernel sizes on both sides of the 61-tap sliding-buffer cutoff.
const TAPS: [usize; 3] = [3, 63, 65];

fn source_u16(n: usize) -> Vec<u16> {
    (0..WIDTH * HEIGHT * n)
        .map(|i| (i.wrapping_mul(40_503) % 65_536) as u16)
        .collect()
}

fn source_u8(n: usize) -> Vec<u8> {
    (0..WIDTH * HEIGHT * n)
        .map(|i| (i.wrapping_mul(157) % 256) as u8)
        .collect()
}

fn source_f32(n: usize) -> Vec<f32> {
    source_u16(n)
        .into_iter()
        .map(|v| f32::from(v) / 65_535.0)
        .collect()
}

/// A real kernel and a complex kernel with an imaginary part, both normalised
/// so that the real part of the 2D response sums to one.
fn kernels(taps: usize) -> (Vec<f32>, Vec<Complex<f32>>) {
    let real = gaussian_kernel_1d(taps as u32, taps as f32 / 6.0);
    let complex = real
        .iter()
        .enumerate()
        .map(|(i, &w)| Complex::new(w, 0.25 * w * (i as f32 / taps as f32 - 0.5)))
        .collect::<Vec<_>>();
    let sum = complex.iter().sum::<Complex<f32>>();
    // Normalise so that sum(row) * sum(column) == 1.
    let scale = Complex::new(1.0, 0.0) / sum;
    let complex = complex.into_iter().map(|c| c * scale).collect();
    (real, complex)
}

fn clamp_index(i: isize, len: usize) -> usize {
    i.clamp(0, len as isize - 1) as usize
}

/// Correlates every row, then every column, of an `N`-channel image with
/// `EdgeMode::Clamp`. `round` is applied to the intermediate rows, so the
/// integer filters that store the row pass as `T` can be modelled.
fn reference(
    source: &[f64],
    n: usize,
    row_kernel: &[Complex<f64>],
    column_kernel: &[Complex<f64>],
    round: impl Fn(Complex<f64>) -> Complex<f64>,
) -> Vec<f64> {
    let half_row = (row_kernel.len() / 2) as isize;
    let half_column = (column_kernel.len() / 2) as isize;
    let rows = (0..HEIGHT * WIDTH * n)
        .map(|i| {
            let (y, x, c) = (i / (WIDTH * n), i / n % WIDTH, i % n);
            let sum = row_kernel
                .iter()
                .enumerate()
                .map(|(k, &w)| {
                    let sx = clamp_index(x as isize + k as isize - half_row, WIDTH);
                    w * source[(y * WIDTH + sx) * n + c]
                })
                .sum::<Complex<f64>>();
            round(sum)
        })
        .collect::<Vec<_>>();
    (0..HEIGHT * WIDTH * n)
        .map(|i| {
            let (y, x, c) = (i / (WIDTH * n), i / n % WIDTH, i % n);
            column_kernel
                .iter()
                .enumerate()
                .map(|(k, &w)| {
                    let sy = clamp_index(y as isize + k as isize - half_column, HEIGHT);
                    w * rows[(sy * WIDTH + x) * n + c]
                })
                .sum::<Complex<f64>>()
                .re
        })
        .collect()
}

fn to_complex_f64(kernel: &[f32]) -> Vec<Complex<f64>> {
    kernel
        .iter()
        .map(|&w| Complex::new(f64::from(w), 0.0))
        .collect()
}

fn complex_to_f64(kernel: &[Complex<f32>]) -> Vec<Complex<f64>> {
    kernel
        .iter()
        .map(|c| Complex::new(f64::from(c.re), f64::from(c.im)))
        .collect()
}

fn round_u16(c: Complex<f64>) -> Complex<f64> {
    Complex::new(c.re.round().clamp(0.0, 65_535.0), 0.0)
}

fn keep(c: Complex<f64>) -> Complex<f64> {
    c
}

/// Runs `filter` on `source` tagged `Plane` with an `N`-channel stride.
fn run<T: Copy + Default + std::fmt::Debug>(
    source: &[T],
    n: usize,
    filter: impl FnOnce(&BlurImage<T>, &mut BlurImageMut<T>),
) -> Vec<T> {
    let stride = (WIDTH * n) as u32;
    let image = BlurImage {
        data: std::borrow::Cow::Borrowed(source),
        width: WIDTH as u32,
        height: HEIGHT as u32,
        stride,
        channels: FastBlurChannels::Plane,
    };
    let mut target = vec![T::default(); source.len()];
    let mut destination = BlurImageMut {
        data: BufferStore::Borrowed(&mut target),
        width: WIDTH as u32,
        height: HEIGHT as u32,
        stride,
        channels: FastBlurChannels::Plane,
    };
    filter(&image, &mut destination);
    target
}

fn edges() -> EdgeMode2D {
    EdgeMode2D::new(EdgeMode::Clamp)
}

/// Returns the largest absolute error and the index where it occurs.
fn max_error(actual: impl Iterator<Item = f64>, expected: &[f64]) -> (f64, usize) {
    actual
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .enumerate()
        .fold(
            (0.0, 0),
            |(m, mi), (i, d)| if d > m { (d, i) } else { (m, mi) },
        )
}

fn check(name: &str, n: usize, taps: usize, error: (f64, usize), tolerance: f64) {
    let (error, index) = error;
    let (y, x, c) = (index / (WIDTH * n), index / n % WIDTH, index % n);
    assert!(
        error <= tolerance,
        "{name}, N = {n}, {taps} taps: error {error} > {tolerance} at x = {x}, y = {y}, channel {c}"
    );
}

fn complex_f32<const N: usize>() {
    let source = source_f32(N);
    let source_f64 = source.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    for taps in TAPS {
        let (_, kernel) = kernels(taps);
        let expected = reference(
            &source_f64,
            N,
            &complex_to_f64(&kernel),
            &complex_to_f64(&kernel),
            keep,
        );
        let actual = run(&source, N, |i, d| {
            filter_1d_complex::<f32, f32, N>(
                i,
                d,
                &kernel,
                &kernel,
                edges(),
                Scalar::default(),
                ThreadingPolicy::Single,
            )
            .unwrap()
        });
        let error = max_error(actual.iter().map(|&v| f64::from(v)), &expected);
        check("filter_1d_complex f32", N, taps, error, 1e-5);
    }
}

fn complex_u16<const N: usize>() {
    let source = source_u16(N);
    let source_f64 = source.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    for taps in TAPS {
        let (_, kernel) = kernels(taps);
        let expected = reference(
            &source_f64,
            N,
            &complex_to_f64(&kernel),
            &complex_to_f64(&kernel),
            keep,
        )
        .into_iter()
        .map(|v| v.round().clamp(0.0, 65_535.0))
        .collect::<Vec<_>>();
        let actual = run(&source, N, |i, d| {
            filter_1d_complex::<u16, f32, N>(
                i,
                d,
                &kernel,
                &kernel,
                edges(),
                Scalar::default(),
                ThreadingPolicy::Single,
            )
            .unwrap()
        });
        let error = max_error(actual.iter().map(|&v| f64::from(v)), &expected);
        check("filter_1d_complex u16", N, taps, error, 1.0);
    }
}

fn complex_u8<const N: usize>() {
    let source = source_u8(N);
    let source_f64 = source.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    for taps in TAPS {
        let (_, kernel) = kernels(taps);
        let expected = reference(
            &source_f64,
            N,
            &complex_to_f64(&kernel),
            &complex_to_f64(&kernel),
            keep,
        )
        .into_iter()
        .map(|v| v.round().clamp(0.0, 255.0))
        .collect::<Vec<_>>();
        let actual = run(&source, N, |i, d| {
            filter_1d_complex::<u8, f32, N>(
                i,
                d,
                &kernel,
                &kernel,
                edges(),
                Scalar::default(),
                ThreadingPolicy::Single,
            )
            .unwrap()
        });
        let error = max_error(actual.iter().map(|&v| f64::from(v)), &expected);
        check("filter_1d_complex u8", N, taps, error, 1.0);
    }
}

fn complex_fixed_point_u16<const N: usize>() {
    let source = source_u16(N);
    let source_f64 = source.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    for taps in TAPS {
        let (_, kernel) = kernels(taps);
        let expected = reference(
            &source_f64,
            N,
            &complex_to_f64(&kernel),
            &complex_to_f64(&kernel),
            keep,
        );
        let actual = run(&source, N, |i, d| {
            filter_1d_complex_fixed_point::<u16, i32, f32, N>(
                i,
                d,
                &kernel,
                &kernel,
                edges(),
                Scalar::default(),
                ThreadingPolicy::Single,
            )
            .unwrap()
        });
        let error = max_error(actual.iter().map(|&v| f64::from(v)), &expected);
        // Fixed-point coefficients: the scalar path is off by up to 188 at
        // 63 taps from quantisation alone.
        check("filter_1d_complex_fixed_point u16", N, taps, error, 256.0);
    }
}

fn complex_fixed_point_u8<const N: usize>() {
    let source = source_u8(N);
    let source_f64 = source.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    for taps in TAPS {
        let (_, kernel) = kernels(taps);
        let expected = reference(
            &source_f64,
            N,
            &complex_to_f64(&kernel),
            &complex_to_f64(&kernel),
            keep,
        );
        let actual = run(&source, N, |i, d| {
            filter_1d_complex_fixed_point::<u8, i16, f32, N>(
                i,
                d,
                &kernel,
                &kernel,
                edges(),
                Scalar::default(),
                ThreadingPolicy::Single,
            )
            .unwrap()
        });
        let error = max_error(actual.iter().map(|&v| f64::from(v)), &expected);
        check("filter_1d_complex_fixed_point u8", N, taps, error, 2.0);
    }
}

fn exact_u16<const N: usize>() {
    let source = source_u16(N);
    let source_f64 = source.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    for taps in TAPS {
        let (kernel, _) = kernels(taps);
        let kernel_f64 = to_complex_f64(&kernel);
        // The row pass is stored as u16, so the reference rounds it too.
        let expected = reference(&source_f64, N, &kernel_f64, &kernel_f64, round_u16);
        let actual = run(&source, N, |i, d| {
            filter_1d_exact::<u16, f32, N>(
                i,
                d,
                &kernel,
                &kernel,
                edges(),
                Scalar::default(),
                ThreadingPolicy::Single,
            )
            .unwrap()
        });
        let error = max_error(actual.iter().map(|&v| f64::from(v)), &expected);
        check("filter_1d_exact u16", N, taps, error, 1.0);
    }
}

fn exact_f32<const N: usize>() {
    let source = source_f32(N);
    let source_f64 = source.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    for taps in TAPS {
        let (kernel, _) = kernels(taps);
        let kernel_f64 = to_complex_f64(&kernel);
        let expected = reference(&source_f64, N, &kernel_f64, &kernel_f64, keep);
        let actual = run(&source, N, |i, d| {
            filter_1d_exact::<f32, f32, N>(
                i,
                d,
                &kernel,
                &kernel,
                edges(),
                Scalar::default(),
                ThreadingPolicy::Single,
            )
            .unwrap()
        });
        let error = max_error(actual.iter().map(|&v| f64::from(v)), &expected);
        check("filter_1d_exact f32", N, taps, error, 1e-5);
    }
}

fn approx_u16<const N: usize>() {
    let source = source_u16(N);
    let source_f64 = source.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    for taps in TAPS {
        let (kernel, _) = kernels(taps);
        let kernel_f64 = to_complex_f64(&kernel);
        let expected = reference(&source_f64, N, &kernel_f64, &kernel_f64, round_u16);
        let actual = run(&source, N, |i, d| {
            filter_1d_approx::<u16, f32, u32, N>(
                i,
                d,
                &kernel,
                &kernel,
                edges(),
                Scalar::default(),
                ThreadingPolicy::Single,
            )
            .unwrap()
        });
        let error = max_error(actual.iter().map(|&v| f64::from(v)), &expected);
        // Q15 coefficients and a rounded row pass: the scalar path is off by
        // up to 91 at 63 taps from quantisation alone.
        check("filter_1d_approx u16", N, taps, error, 128.0);
    }
}

macro_rules! per_channel_count {
    ($name:ident, $f:ident) => {
        mod $name {
            #[test]
            fn one_channel() {
                super::$f::<1>();
            }
            #[test]
            fn two_channels() {
                super::$f::<2>();
            }
            #[test]
            fn three_channels() {
                super::$f::<3>();
            }
            #[test]
            fn four_channels() {
                super::$f::<4>();
            }
            #[test]
            fn five_channels() {
                super::$f::<5>();
            }
            #[test]
            fn six_channels() {
                super::$f::<6>();
            }
        }
    };
}

per_channel_count!(complex_f32_matches_reference, complex_f32);
per_channel_count!(complex_u16_matches_reference, complex_u16);
per_channel_count!(complex_u8_matches_reference, complex_u8);
per_channel_count!(
    complex_fixed_point_u16_matches_reference,
    complex_fixed_point_u16
);
per_channel_count!(
    complex_fixed_point_u8_matches_reference,
    complex_fixed_point_u8
);
per_channel_count!(exact_u16_matches_reference, exact_u16);
per_channel_count!(exact_f32_matches_reference, exact_f32);
per_channel_count!(approx_u16_matches_reference, approx_u16);

/// A unit impulse through a 63-tap complex kernel returns the outer product of
/// the kernels' real parts, in place. This is the smallest case that shows a
/// lane permutation: the response lands at the wrong pixel.
#[test]
fn complex_f32_impulse_two_channels() {
    const N: usize = 2;
    let (_, kernel) = kernels(63);
    let mut source = vec![0f32; WIDTH * HEIGHT * N];
    let (cx, cy) = (WIDTH / 2, HEIGHT / 2);
    source[(cy * WIDTH + cx) * N + 1] = 1.0;
    let actual = run(&source, N, |i, d| {
        filter_1d_complex::<f32, f32, N>(
            i,
            d,
            &kernel,
            &kernel,
            edges(),
            Scalar::default(),
            ThreadingPolicy::Single,
        )
        .unwrap()
    });
    let half = 63 / 2;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let k = |p: usize, c: usize| kernel[c + half - p];
            let expected = (k(x, cx) * k(y, cy)).re;
            assert_eq!(actual[(y * WIDTH + x) * N], 0.0, "channel 0 at {x}, {y}");
            let got = actual[(y * WIDTH + x) * N + 1];
            assert!(
                (got - expected).abs() <= 1e-6,
                "channel 1 at {x}, {y}: {got} != {expected}"
            );
        }
    }
}
