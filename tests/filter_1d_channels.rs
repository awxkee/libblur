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

//! The separable filters take their channel count from `N`, not from
//! `FastBlurChannels`. A caller with a channel count that `FastBlurChannels`
//! cannot name (2, 5, 6, ...) tags the image `Plane` and sets the stride.

use libblur::{
    BlurImage, BlurImageMut, BufferStore, EdgeMode, EdgeMode2D,
    FastBlurChannels, Scalar, ThreadingPolicy, filter_1d_approx,
    filter_1d_complex, filter_1d_complex_fixed_point, filter_1d_exact,
    gaussian_kernel_1d,
};
use num_complex::Complex;
use std::num::NonZeroUsize;

const WIDTH: u32 = 7;
const HEIGHT: u32 = 5;

/// Kernel sizes on both sides of the 61-tap sliding-buffer cutoff.
const TAPS: [u32; 2] = [3, 63];

const THREADINGS: [ThreadingPolicy; 2] = [
    ThreadingPolicy::Single,
    ThreadingPolicy::Fixed(NonZeroUsize::new(2).unwrap()),
];

/// Defines `$name::<N>(source, kernel, threading)`, which runs `$call` on
/// `source` tagged `Plane` with an `N`-channel stride.
macro_rules! filter {
    ($name:ident, $t:ty, |$i:ident, $d:ident, $k:ident, $c:ident, $p:ident| $call:expr) => {
        fn $name<const N: usize>(
            source: &[$t],
            $k: &[f32],
            $p: ThreadingPolicy,
        ) -> Vec<$t> {
            let stride = WIDTH * N as u32;
            let $i = BlurImage {
                data: std::borrow::Cow::Borrowed(source),
                width: WIDTH,
                height: HEIGHT,
                stride,
                channels: FastBlurChannels::Plane,
            };
            let mut target = vec![<$t>::default(); source.len()];
            let mut $d = BlurImageMut {
                data: BufferStore::Borrowed(&mut target),
                width: WIDTH,
                height: HEIGHT,
                stride,
                channels: FastBlurChannels::Plane,
            };
            let $c: Vec<Complex<f32>> =
                $k.iter().map(|&w| Complex::new(w, 0.0)).collect();
            let _ = &$c;
            $call.unwrap();
            target
        }
    };
}

fn edges() -> EdgeMode2D {
    EdgeMode2D::new(EdgeMode::Reflect)
}

filter!(
    exact_f32,
    f32,
    |i, d, k, c, p| filter_1d_exact::<f32, f32, N>(
        &i,
        &mut d,
        k,
        k,
        edges(),
        Scalar::default(),
        p
    )
);
filter!(complex_f32, f32, |i, d, k, c, p| filter_1d_complex::<
    f32,
    f32,
    N,
>(
    &i,
    &mut d,
    &c,
    &c,
    edges(),
    Scalar::default(),
    p
));
filter!(
    exact_u16,
    u16,
    |i, d, k, c, p| filter_1d_exact::<u16, f32, N>(
        &i,
        &mut d,
        k,
        k,
        edges(),
        Scalar::default(),
        p
    )
);
filter!(approx_u16, u16, |i, d, k, c, p| filter_1d_approx::<
    u16,
    f32,
    u32,
    N,
>(
    &i,
    &mut d,
    k,
    k,
    edges(),
    Scalar::default(),
    p
));
filter!(complex_u16, u16, |i, d, k, c, p| filter_1d_complex::<
    u16,
    f32,
    N,
>(
    &i,
    &mut d,
    &c,
    &c,
    edges(),
    Scalar::default(),
    p
));
filter!(complex_q_u16, u16, |i, d, k, c, p| {
    filter_1d_complex_fixed_point::<u16, i32, f32, N>(
        &i,
        &mut d,
        &c,
        &c,
        edges(),
        Scalar::default(),
        p,
    )
});

fn source_f32(n: usize) -> Vec<f32> {
    (0..WIDTH as usize * HEIGHT as usize * n)
        .map(|i| (i * 977 % 65_536) as f32 / 65_535.0)
        .collect()
}

fn source_u16(n: usize) -> Vec<u16> {
    (0..WIDTH as usize * HEIGHT as usize * n)
        .map(|i| (i * 977 % 65_536) as u16)
        .collect()
}

/// Every separable filter accepts an `N`-channel `Plane` image: on 0.24.2
/// each of them panics while slicing the last destination row.
fn runs_without_panic<const N: usize>() {
    for taps in TAPS {
        let kernel = gaussian_kernel_1d(taps, taps as f32 / 6.0);
        for threading in THREADINGS {
            exact_f32::<N>(&source_f32(N), &kernel, threading);
            complex_f32::<N>(&source_f32(N), &kernel, threading);
            exact_u16::<N>(&source_u16(N), &kernel, threading);
            approx_u16::<N>(&source_u16(N), &kernel, threading);
            complex_u16::<N>(&source_u16(N), &kernel, threading);
            complex_q_u16::<N>(&source_u16(N), &kernel, threading);
        }
    }
}

/// `filter_1d_exact` on an `N`-channel image equals `N` one-channel runs.
fn exact_matches_planes<const N: usize>() {
    let source = source_f32(N);
    for taps in TAPS {
        let kernel = gaussian_kernel_1d(taps, taps as f32 / 6.0);
        for threading in THREADINGS {
            let interleaved = exact_f32::<N>(&source, &kernel, threading);
            for channel in 0..N {
                let plane: Vec<f32> =
                    source.iter().skip(channel).step_by(N).copied().collect();
                let expected = exact_f32::<1>(&plane, &kernel, threading);
                let actual: Vec<f32> = interleaved
                    .iter()
                    .skip(channel)
                    .step_by(N)
                    .copied()
                    .collect();
                assert_eq!(
                    actual, expected,
                    "N = {N}, {taps} taps, {threading:?}, channel {channel}"
                );
            }
        }
    }
}

#[test]
fn two_channels_run_without_panic() {
    runs_without_panic::<2>();
}

#[test]
fn five_channels_run_without_panic() {
    runs_without_panic::<5>();
}

#[test]
fn six_channels_run_without_panic() {
    runs_without_panic::<6>();
}

#[test]
fn two_channels_exact_matches_planes() {
    exact_matches_planes::<2>();
}

#[test]
fn five_channels_exact_matches_planes() {
    exact_matches_planes::<5>();
}
