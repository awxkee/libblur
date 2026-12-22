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

//! Both fast Gaussian blurs of every sample type: radii on both sides of the
//! cutoff between the narrow and the wide sums, every edge mode on each axis,
//! images narrower than the radius, a set number of threads and noise.
#![no_main]

#[path = "../common/mod.rs"]
mod common;

use arbitrary::Arbitrary;
use common::{Rows, Sample};
use libblur::{AnisotropicRadius, BlurError, BlurImageMut, EdgeMode, EdgeMode2D, ThreadingPolicy};
use libfuzzer_sys::fuzz_target;

#[derive(Clone, Debug, Arbitrary)]
pub struct Input {
    pub width: u16,
    pub height: u16,
    pub x_radius: u16,
    pub y_radius: u16,
    pub sample: u8,
    pub next: bool,
    pub channels: u8,
    pub threads: u8,
    pub padding: u8,
    pub x_edge: u8,
    pub y_edge: u8,
    pub content: u8,
    pub seed: u64,
}

type Blur<T> = fn(
    &mut BlurImageMut<T>,
    AnisotropicRadius,
    ThreadingPolicy,
    EdgeMode2D,
) -> Result<(), BlurError>;

fuzz_target!(|data: Input| {
    match (data.sample % 3, data.next) {
        (0, false) => run::<u8>(&data, libblur::fast_gaussian),
        (1, false) => run::<u16>(&data, libblur::fast_gaussian_u16),
        (_, false) => run::<f32>(&data, libblur::fast_gaussian_f32),
        (0, true) => run::<u8>(&data, libblur::fast_gaussian_next),
        (1, true) => run::<u16>(&data, libblur::fast_gaussian_next_u16),
        (_, true) => run::<f32>(&data, libblur::fast_gaussian_next_f32),
    }
});

fn edge(pick: u8) -> EdgeMode {
    match pick % 5 {
        0 => EdgeMode::Clamp,
        1 => EdgeMode::Wrap,
        2 => EdgeMode::Reflect,
        3 => EdgeMode::Reflect101,
        _ => EdgeMode::Constant,
    }
}

fn run<T: Sample>(data: &Input, blur: Blur<T>) {
    let width = data.width as usize % 300 + 1;
    let height = data.height as usize % 300 + 1;
    let channels = common::channels(data.channels);
    let cn = channels.channels();
    let policy = common::threads(data.threads);
    let radii = AnisotropicRadius::create(data.x_radius as u32 % 1400, data.y_radius as u32 % 1400);
    let edges = EdgeMode2D {
        horizontal: edge(data.x_edge),
        vertical: edge(data.y_edge),
    };
    let constant = matches!(edges.horizontal, EdgeMode::Constant)
        || matches!(edges.vertical, EdgeMode::Constant);

    let once = |fill: bool| -> Rows<T> {
        let mut image = Rows::<T>::new(
            width,
            height,
            cn,
            data.padding as usize % 40,
            T::padding(fill),
            data.seed,
            common::content(data.content),
        );
        let mut range = image.range();
        if constant {
            // the image is continued with zeros
            range.0 = range.0.min(0.);
        }
        blur(&mut image.image_mut(width, channels), radii, policy, edges).unwrap();
        image.padding_is(T::padding(fill), "fast gaussian");
        image.within(range, T::LOOSE, "fast gaussian");
        image
    };
    once(false).same_rows(&once(true), "fast gaussian");
}
