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

//! What the path-covering targets share: images with noise in them, padding
//! that is watched, and the checks every blur has to pass.
#![allow(dead_code)]

use libblur::{BlurImage, BlurImageMut, BufferStore, FastBlurChannels, ThreadingPolicy};
use std::fmt::Debug;
use std::num::NonZeroUsize;

/// A sample type the targets blur.
pub trait Sample: Copy + Debug + Default + PartialOrd + PartialEq + Send + Sync + 'static {
    /// Any value of the type's working range, from 24 random bits.
    fn from_bits(bits: u32) -> Self;
    /// The value padding is filled with; `which` picks one of two fills.
    fn padding(which: bool) -> Self;
    fn as_f64(self) -> f64;
    /// How far past the input's range a blurred value may land: the rounding
    /// of an exact mean.
    const SLACK: f64;
    /// The same for the blurs that approximate, which round at more places.
    const LOOSE: f64;
}

impl Sample for u8 {
    fn from_bits(bits: u32) -> Self {
        (bits >> 16) as u8
    }
    fn padding(which: bool) -> Self {
        if which {
            0xA5
        } else {
            0x3C
        }
    }
    fn as_f64(self) -> f64 {
        self as f64
    }
    const SLACK: f64 = 1.;
    const LOOSE: f64 = 3.;
}

impl Sample for u16 {
    fn from_bits(bits: u32) -> Self {
        (bits >> 8) as u16
    }
    fn padding(which: bool) -> Self {
        if which {
            0xA5A5
        } else {
            0x3C3C
        }
    }
    fn as_f64(self) -> f64 {
        self as f64
    }
    const SLACK: f64 = 1.;
    const LOOSE: f64 = 8.;
}

impl Sample for f32 {
    fn from_bits(bits: u32) -> Self {
        (bits & 0xFF_FFFF) as f32 / (1u32 << 24) as f32
    }
    fn padding(which: bool) -> Self {
        if which {
            7.25
        } else {
            -3.5
        }
    }
    fn as_f64(self) -> f64 {
        self as f64
    }
    const SLACK: f64 = 1e-3;
    const LOOSE: f64 = 2e-2;
}

pub fn channels(pick: u8) -> FastBlurChannels {
    match pick % 3 {
        0 => FastBlurChannels::Plane,
        1 => FastBlurChannels::Channels3,
        _ => FastBlurChannels::Channels4,
    }
}

/// One to six threads, whatever the image size.
pub fn threads(pick: u8) -> ThreadingPolicy {
    match pick % 7 {
        0 => ThreadingPolicy::Single,
        6 => ThreadingPolicy::Adaptive,
        n => ThreadingPolicy::Fixed(NonZeroUsize::new(n as usize + 1).unwrap()),
    }
}

/// How the image's samples are chosen.
#[derive(Copy, Clone, Debug)]
pub enum Content {
    Noise,
    /// Every sample the same: a blur has to give it back.
    Flat,
    /// Only the largest and the smallest value, so sums run as high as they can.
    Extremes,
}

pub fn content(pick: u8) -> Content {
    match pick % 4 {
        0 => Content::Flat,
        1 => Content::Extremes,
        _ => Content::Noise,
    }
}

/// Rows of `width * cn` samples, `stride` apart; the last row has no padding
/// after it, which is the shortest buffer the library takes.
#[derive(Clone)]
pub struct Rows<T> {
    pub data: Vec<T>,
    pub row: usize,
    pub stride: usize,
    pub height: usize,
}

impl<T: Sample> Rows<T> {
    /// The image with `fill` in its padding and the content `seed` gives.
    pub fn new(
        width: usize,
        height: usize,
        cn: usize,
        padding: usize,
        fill: T,
        seed: u64,
        content: Content,
    ) -> Self {
        let row = width * cn;
        let stride = row + padding;
        let mut data = vec![fill; stride * (height - 1) + row];
        let mut state = seed | 1;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let flat = T::from_bits(next());
        for y in 0..height {
            for v in data[y * stride..y * stride + row].iter_mut() {
                *v = match content {
                    Content::Noise => T::from_bits(next()),
                    Content::Flat => flat,
                    Content::Extremes => {
                        if next() & 1 == 0 {
                            T::from_bits(0)
                        } else {
                            T::from_bits(u32::MAX)
                        }
                    }
                };
            }
        }
        Rows {
            data,
            row,
            stride,
            height,
        }
    }

    /// Room for a blurred image, all of it `fill`.
    pub fn blank(width: usize, height: usize, cn: usize, padding: usize, fill: T) -> Self {
        let row = width * cn;
        let stride = row + padding;
        Rows {
            data: vec![fill; stride * (height - 1) + row],
            row,
            stride,
            height,
        }
    }

    pub fn line(&self, y: usize) -> &[T] {
        &self.data[y * self.stride..y * self.stride + self.row]
    }

    /// The smallest and the largest sample of the image itself.
    pub fn range(&self) -> (f64, f64) {
        let mut range = (f64::INFINITY, f64::NEG_INFINITY);
        for y in 0..self.height {
            for v in self.line(y) {
                range = (range.0.min(v.as_f64()), range.1.max(v.as_f64()));
            }
        }
        range
    }

    /// The padding has to be as it was filled: a blur writes rows, nothing else.
    pub fn padding_is(&self, fill: T, what: &str) {
        for y in 0..self.height - 1 {
            let between = &self.data[y * self.stride + self.row..(y + 1) * self.stride];
            if let Some(at) = between.iter().position(|&v| v != fill) {
                panic!(
                    "{what}: padding after row {y} was written at {at}: {:?}",
                    between[at]
                );
            }
        }
    }

    /// Every sample has to sit inside `range`, give or take `slack`.
    pub fn within(&self, range: (f64, f64), slack: f64, what: &str) {
        for y in 0..self.height {
            for (x, v) in self.line(y).iter().enumerate() {
                let v = v.as_f64();
                // `!(..)` so that a NaN fails too
                if !(v >= range.0 - slack && v <= range.1 + slack) {
                    panic!("{what}: {v} at row {y}, sample {x} is outside {:?}", range);
                }
            }
        }
    }

    /// Both blurs saw the same image, so they have to agree on every sample.
    pub fn same_rows(&self, other: &Rows<T>, what: &str) {
        for y in 0..self.height {
            let (a, b) = (self.line(y), other.line(y));
            if let Some(x) = (0..self.row).find(|&x| a[x] != b[x]) {
                panic!(
                    "{what}: row {y}, sample {x} depends on the padding: {:?} against {:?}",
                    a[x], b[x]
                );
            }
        }
    }
}

impl<T: Sample> Rows<T> {
    pub fn image(&self, width: usize, channels: FastBlurChannels) -> BlurImage<'_, T> {
        BlurImage {
            data: std::borrow::Cow::Borrowed(&self.data),
            width: width as u32,
            height: self.height as u32,
            stride: self.stride as u32,
            channels,
        }
    }

    pub fn image_mut(&mut self, width: usize, channels: FastBlurChannels) -> BlurImageMut<'_, T> {
        BlurImageMut {
            data: BufferStore::Borrowed(&mut self.data),
            width: width as u32,
            height: self.height as u32,
            stride: self.stride as u32,
            channels,
        }
    }
}
