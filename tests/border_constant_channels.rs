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

//! Under [EdgeMode::Constant] the separable and 2D filters read the border
//! constant per channel. With more than four channels the channels past the
//! fourth take the fourth value of [Scalar]; reading them used to panic with
//! `Index out of bounds: 4`.

use libblur::{
    BlurImage, BlurImageMut, BufferStore, EdgeMode, EdgeMode2D, FastBlurChannels, KernelShape,
    Scalar, ThreadingPolicy, filter_1d_exact, filter_2d_arbitrary,
};
use std::num::NonZeroUsize;

const WIDTH: usize = 7;
const HEIGHT: usize = 5;

const THREADINGS: [ThreadingPolicy; 2] = [
    ThreadingPolicy::Single,
    ThreadingPolicy::Fixed(NonZeroUsize::new(2).unwrap()),
];

fn constants() -> [Scalar; 2] {
    [Scalar::dup(0.25), Scalar::new(0.1, 0.2, 0.3, 0.4)]
}

fn source<const N: usize>() -> Vec<f32> {
    (0..WIDTH * HEIGHT * N)
        .map(|i| ((i * 37 % 101) as f32) / 101.0)
        .collect()
}

/// An asymmetric kernel of `taps` that sums to one.
fn kernel(taps: usize) -> Vec<f32> {
    let raw: Vec<f32> = (0..taps).map(|t| 1.0 + (t % 3) as f32).collect();
    let sum: f32 = raw.iter().sum();
    raw.iter().map(|v| v / sum).collect()
}

/// The expected border value of channel `c`, read from the fields so the
/// reference does not depend on the indexing under test.
fn lane(constant: Scalar, c: usize) -> f64 {
    [constant.v0, constant.v1, constant.v2, constant.v3][c.min(3)]
}

/// The sample at `(x, y)` channel `c`, or the border constant outside.
fn sample<const N: usize>(src: &[f32], x: isize, y: isize, c: usize, constant: Scalar) -> f64 {
    if (0..WIDTH as isize).contains(&x) && (0..HEIGHT as isize).contains(&y) {
        f64::from(src[(y as usize * WIDTH + x as usize) * N + c])
    } else {
        lane(constant, c)
    }
}

/// 2D correlation anchored at the kernel centre.
fn reference_2d<const N: usize>(
    src: &[f32],
    kernel: &[f32],
    [kw, kh]: [usize; 2],
    constant: Scalar,
) -> Vec<f64> {
    (0..WIDTH * HEIGHT * N)
        .map(|at| {
            let (p, c) = (at / N, at % N);
            let (x, y) = ((p % WIDTH) as isize, (p / WIDTH) as isize);
            let mut sum = 0.0;
            for j in 0..kh {
                for i in 0..kw {
                    let sx = x + i as isize - (kw / 2) as isize;
                    let sy = y + j as isize - (kh / 2) as isize;
                    sum += f64::from(kernel[j * kw + i]) * sample::<N>(src, sx, sy, c, constant);
                }
            }
            sum
        })
        .collect()
}

/// Separable: rows, then columns, each padded with the constant. The row
/// pass also runs on the border rows, as the filter does.
fn reference_separable<const N: usize>(
    src: &[f32],
    row: &[f32],
    column: &[f32],
    constant: Scalar,
) -> Vec<f64> {
    let (rw, ch) = (row.len() as isize / 2, column.len() as isize / 2);
    let row_pass = |x: isize, y: isize, c: usize| -> f64 {
        row.iter()
            .enumerate()
            .map(|(t, &k)| f64::from(k) * sample::<N>(src, x + t as isize - rw, y, c, constant))
            .sum()
    };
    (0..WIDTH * HEIGHT * N)
        .map(|at| {
            let (p, c) = (at / N, at % N);
            let (x, y) = ((p % WIDTH) as isize, (p / WIDTH) as isize);
            column
                .iter()
                .enumerate()
                .map(|(t, &k)| f64::from(k) * row_pass(x, y + t as isize - ch, c))
                .sum()
        })
        .collect()
}

fn images<'a>(
    src: &'a [f32],
    target: &'a mut [f32],
    n: usize,
) -> (BlurImage<'a, f32>, BlurImageMut<'a, f32>) {
    let stride = (WIDTH * n) as u32;
    let image = BlurImage {
        data: std::borrow::Cow::Borrowed(src),
        width: WIDTH as u32,
        height: HEIGHT as u32,
        stride,
        channels: FastBlurChannels::Plane,
    };
    let destination = BlurImageMut {
        data: BufferStore::Borrowed(target),
        width: WIDTH as u32,
        height: HEIGHT as u32,
        stride,
        channels: FastBlurChannels::Plane,
    };
    (image, destination)
}

#[track_caller]
fn assert_close(what: &str, got: &[f32], want: &[f64]) {
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            (f64::from(g) - w).abs() < 1e-5,
            "{what}: sample {i} is {g}, expected {w}"
        );
    }
}

fn check_1d<const N: usize>() {
    let src = source::<N>();
    for taps in [3, 63] {
        let (row, column) = (kernel(taps), kernel(taps.min(9)));
        for constant in constants() {
            let want = reference_separable::<N>(&src, &row, &column, constant);
            for threading in THREADINGS {
                let mut target = vec![0.0f32; src.len()];
                let (image, mut destination) = images(&src, &mut target, N);
                filter_1d_exact::<f32, f32, N>(
                    &image,
                    &mut destination,
                    &row,
                    &column,
                    EdgeMode2D::new(EdgeMode::Constant),
                    constant,
                    threading,
                )
                .unwrap();
                assert_close(
                    &format!("filter_1d_exact N={N} {taps} taps {constant:?}"),
                    &target,
                    &want,
                );
            }
        }
    }
}

fn check_2d<const N: usize>() {
    let src = source::<N>();
    for shape in [[3, 3], [9, 7]] {
        let k = kernel(shape[0] * shape[1]);
        for constant in constants() {
            let want = reference_2d::<N>(&src, &k, shape, constant);
            for threading in THREADINGS {
                let mut target = vec![0.0f32; src.len()];
                let (image, mut destination) = images(&src, &mut target, N);
                filter_2d_arbitrary::<f32, f32, N>(
                    &image,
                    &mut destination,
                    &k,
                    KernelShape::new(shape[0], shape[1]),
                    EdgeMode2D::new(EdgeMode::Constant),
                    constant,
                    threading,
                )
                .unwrap();
                assert_close(
                    &format!("filter_2d_arbitrary N={N} {shape:?} {constant:?}"),
                    &target,
                    &want,
                );
            }
        }
    }
}

#[test]
fn scalar_lanes_past_the_fourth_take_the_fourth() {
    let scalar = Scalar::new(0.1, 0.2, 0.3, 0.4);
    assert_eq!(
        [scalar[0], scalar[3], scalar[4], scalar[7]],
        [0.1, 0.4, 0.4, 0.4]
    );
}

#[test]
fn filter_1d_exact_constant_border_over_four_channels() {
    check_1d::<4>();
    check_1d::<5>();
    check_1d::<6>();
    check_1d::<8>();
}

#[test]
fn filter_2d_arbitrary_constant_border_over_four_channels() {
    check_2d::<4>();
    check_2d::<5>();
    check_2d::<6>();
    check_2d::<8>();
}
