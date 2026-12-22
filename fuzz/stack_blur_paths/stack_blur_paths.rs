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

//! Stack blur of every sample type with radii on both sides of each kernel's
//! cutoff, images smaller than a block of rows, a set number of threads and
//! noise in the image.
#![no_main]

#[path = "../common/mod.rs"]
mod common;

use arbitrary::Arbitrary;
use common::{Rows, Sample};
use libblur::{AnisotropicRadius, BlurError, BlurImageMut, ThreadingPolicy};
use libfuzzer_sys::fuzz_target;

#[derive(Clone, Debug, Arbitrary)]
pub struct Input {
    pub width: u16,
    pub height: u16,
    pub x_radius: u16,
    pub y_radius: u16,
    pub sample: u8,
    pub channels: u8,
    pub threads: u8,
    pub padding: u8,
    pub content: u8,
    pub seed: u64,
}

type Blur<T> =
    fn(&mut BlurImageMut<T>, AnisotropicRadius, ThreadingPolicy) -> Result<(), BlurError>;

fuzz_target!(|data: Input| {
    match data.sample % 3 {
        0 => run::<u8>(&data, libblur::stack_blur),
        1 => run::<u16>(&data, libblur::stack_blur_u16),
        _ => run::<f32>(&data, libblur::stack_blur_f32),
    }
});

/// Mostly small radii, where the kernels differ, and now and then a huge one.
fn radius(pick: u16) -> u32 {
    match pick % 4 {
        0 => (pick as u32 >> 2) % 2200,
        1 => 120 + (pick as u32 >> 2) % 40,
        _ => (pick as u32 >> 2) % 300,
    }
}

fn run<T: Sample>(data: &Input, blur: Blur<T>) {
    let width = data.width as usize % 300 + 1;
    let height = data.height as usize % 300 + 1;
    let channels = common::channels(data.channels);
    let cn = channels.channels();
    let policy = common::threads(data.threads);
    let radii = AnisotropicRadius::create(radius(data.x_radius), radius(data.y_radius));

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
        let range = image.range();
        blur(&mut image.image_mut(width, channels), radii, policy).unwrap();
        image.padding_is(T::padding(fill), "stack blur");
        image.within(range, T::LOOSE, "stack blur");
        image
    };
    once(false).same_rows(&once(true), "stack blur");
}
