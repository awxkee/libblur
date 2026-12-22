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

//! Box, tent and box-Gaussian blur of every sample type, through the paths the
//! size-limited targets never reach: a kernel of 1 on one axis, kernels wider
//! than the image, source and destination with different strides, a set
//! number of threads, and images with noise in them.
#![no_main]

#[path = "../common/mod.rs"]
mod common;

use arbitrary::Arbitrary;
use common::{Content, Rows, Sample};
use libblur::{
    BlurError, BlurImage, BlurImageMut, BoxBlurParameters, CLTParameters, ThreadingPolicy,
};
use libfuzzer_sys::fuzz_target;

#[derive(Clone, Debug, Arbitrary)]
pub struct Input {
    pub width: u16,
    pub height: u16,
    pub x_kernel: u16,
    pub y_kernel: u16,
    pub sigma: u16,
    pub sample: u8,
    pub blur: u8,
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
type CltBlur<T> = fn(
    &BlurImage<T>,
    &mut BlurImageMut<T>,
    CLTParameters,
    ThreadingPolicy,
) -> Result<(), BlurError>;

fuzz_target!(|data: Input| {
    match data.sample % 3 {
        0 => run::<u8>(
            &data,
            libblur::box_blur,
            libblur::tent_blur,
            libblur::gaussian_box_blur,
        ),
        1 => run::<u16>(
            &data,
            libblur::box_blur_u16,
            libblur::tent_blur_u16,
            libblur::gaussian_box_blur_u16,
        ),
        _ => run::<f32>(
            &data,
            libblur::box_blur_f32,
            libblur::tent_blur_f32,
            libblur::gaussian_box_blur_f32,
        ),
    }
});

fn run<T: Sample>(data: &Input, plain: Blur<T>, tent: CltBlur<T>, gaussian: CltBlur<T>) {
    let width = data.width as usize % 300 + 1;
    let height = data.height as usize % 300 + 1;
    let channels = common::channels(data.channels);
    let cn = channels.channels();
    let policy = common::threads(data.threads);
    let content = common::content(data.content);
    // odd, from 1, often wider than the image, and now and then past any
    // image there is
    let kernel = |pick: u16| match pick % 64 {
        63 => ((pick as u32) << 16) | 0xFFFF,
        62 => 32761 + (pick as u32 >> 6) % 8 * 2,
        _ => (pick as u32 % 450) * 2 + 1,
    };
    let (x_kernel, y_kernel) = match data.blur % 8 {
        // one axis left alone
        0 => (kernel(data.x_kernel), 1),
        1 => (1, kernel(data.y_kernel)),
        _ => (kernel(data.x_kernel), kernel(data.y_kernel)),
    };
    let sigma = match data.sigma % 61 {
        60 => (data.sigma as f32).powi(4) + 9000.,
        _ => (data.sigma % 6000) as f32 / 100. + 0.05,
    };

    let blur = |fill: bool| -> Rows<T> {
        let src = Rows::<T>::new(
            width,
            height,
            cn,
            data.src_padding as usize % 40,
            T::padding(fill),
            data.seed,
            content,
        );
        let mut dst = Rows::<T>::blank(
            width,
            height,
            cn,
            data.dst_padding as usize % 40,
            T::padding(!fill),
        );
        {
            let source = src.image(width, channels);
            let mut target = dst.image_mut(width, channels);
            match data.blur % 8 {
                6 => tent(&source, &mut target, CLTParameters::new(sigma), policy).unwrap(),
                7 => gaussian(&source, &mut target, CLTParameters::new(sigma), policy).unwrap(),
                _ => plain(
                    &source,
                    &mut target,
                    BoxBlurParameters {
                        x_axis_kernel: x_kernel,
                        y_axis_kernel: y_kernel,
                    },
                    policy,
                )
                .unwrap(),
            }
        }
        dst.padding_is(T::padding(!fill), "box");
        dst.within(src.range(), T::SLACK, "box");
        if x_kernel == 1 && y_kernel == 1 && data.blur % 8 < 6 {
            for y in 0..height {
                assert!(dst.line(y) == src.line(y), "a 1x1 box has to copy row {y}");
            }
        }
        if matches!(content, Content::Flat) && data.sample % 3 != 2 {
            for y in 0..height {
                assert!(
                    dst.line(y) == src.line(y),
                    "a flat image has to stay flat, row {y}"
                );
            }
        }
        dst
    };
    blur(false).same_rows(&blur(true), "box");
}
