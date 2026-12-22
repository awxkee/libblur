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

//! Box blur of images past the size where x86 switches to the row ring, with
//! the tall kernels that only take the ring there. Slow per run: an image is
//! 8 MiB or more.
#![no_main]

#[path = "../common/mod.rs"]
mod common;

use arbitrary::Arbitrary;
use common::{Rows, Sample};
use libblur::{BlurError, BlurImage, BlurImageMut, BoxBlurParameters, ThreadingPolicy};
use libfuzzer_sys::fuzz_target;

#[derive(Clone, Debug, Arbitrary)]
pub struct Input {
    pub height: u16,
    pub extra_width: u8,
    pub x_kernel: u8,
    pub y_kernel: u16,
    pub sample: u8,
    pub channels: u8,
    pub threads: u8,
    pub src_padding: u8,
    pub dst_padding: u8,
    pub content: u8,
    pub seed: u64,
}

type Blur<T> = fn(
    &BlurImage<T>,
    &mut BlurImageMut<T>,
    BoxBlurParameters,
    ThreadingPolicy,
) -> Result<(), BlurError>;

fuzz_target!(|data: Input| {
    match data.sample % 3 {
        0 => run::<u8>(&data, libblur::box_blur),
        1 => run::<u16>(&data, libblur::box_blur_u16),
        _ => run::<f32>(&data, libblur::box_blur_f32),
    }
});

fn run<T: Sample>(data: &Input, blur: Blur<T>) {
    let channels = common::channels(data.channels);
    let cn = channels.channels();
    let height = data.height as usize % 1200 + 8;
    // just past 8 MiB of samples, or just short of it
    let samples = (8usize << 20) / size_of::<T>();
    let width = (samples / (height * cn) + data.extra_width as usize % 8)
        .saturating_sub(3)
        .max(1);
    let policy = common::threads(data.threads);
    let x_kernel = (data.x_kernel as u32 % 40) * 2 + 1;
    let y_kernel = (data.y_kernel as u32 % 400) * 2 + 1;

    let src = Rows::<T>::new(
        width,
        height,
        cn,
        data.src_padding as usize % 9,
        T::padding(false),
        data.seed,
        common::content(data.content),
    );
    let mut dst = Rows::<T>::blank(
        width,
        height,
        cn,
        data.dst_padding as usize % 9,
        T::padding(true),
    );
    {
        let source = src.image(width, channels);
        let mut target = dst.image_mut(width, channels);
        blur(
            &source,
            &mut target,
            BoxBlurParameters {
                x_axis_kernel: x_kernel,
                y_axis_kernel: y_kernel,
            },
            policy,
        )
        .unwrap();
    }
    dst.padding_is(T::padding(true), "large box");
    dst.within(src.range(), T::SLACK, "large box");
}
