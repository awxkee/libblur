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

//! Gaussian blur of f32 with a kernel much wider than its sigma, where the
//! taps at both ends are dropped, in both weight precisions.
#![no_main]

#[path = "../common/mod.rs"]
mod common;

use arbitrary::Arbitrary;
use common::{Rows, Sample};
use libblur::{EdgeMode, EdgeMode2D, GaussianBlurParams, IeeeBinaryConvolutionMode};
use libfuzzer_sys::fuzz_target;

#[derive(Clone, Debug, Arbitrary)]
pub struct Input {
    pub width: u8,
    pub height: u8,
    pub x_kernel: u16,
    pub y_kernel: u16,
    pub x_sigma: u16,
    pub y_sigma: u16,
    pub double_precision: bool,
    pub channels: u8,
    pub threads: u8,
    pub src_padding: u8,
    pub dst_padding: u8,
    pub x_edge: u8,
    pub y_edge: u8,
    pub content: u8,
    pub seed: u64,
}

fn edge(pick: u8) -> EdgeMode {
    match pick % 4 {
        0 => EdgeMode::Clamp,
        1 => EdgeMode::Wrap,
        2 => EdgeMode::Reflect,
        _ => EdgeMode::Reflect101,
    }
}

fuzz_target!(|data: Input| {
    let width = data.width as usize % 96 + 1;
    let height = data.height as usize % 96 + 1;
    let channels = common::channels(data.channels);
    let cn = channels.channels();
    // a sigma from 0.02, so that a kernel of a few hundred taps is mostly dead
    let sigma = |pick: u16| (pick % 2000) as f64 / 50. + 0.02;
    let kernel = |pick: u16| (pick as u32 % 330) * 2 + 1;
    let params = GaussianBlurParams::new_asymmetric(
        kernel(data.x_kernel),
        sigma(data.x_sigma),
        kernel(data.y_kernel),
        sigma(data.y_sigma),
    );
    let mode = if data.double_precision {
        IeeeBinaryConvolutionMode::Zealous
    } else {
        IeeeBinaryConvolutionMode::Normal
    };
    let edges = EdgeMode2D {
        horizontal: edge(data.x_edge),
        vertical: edge(data.y_edge),
    };

    let blur = |fill: bool| -> Rows<f32> {
        let src = Rows::<f32>::new(
            width,
            height,
            cn,
            data.src_padding as usize % 40,
            f32::padding(fill),
            data.seed,
            common::content(data.content),
        );
        let mut dst = Rows::<f32>::blank(
            width,
            height,
            cn,
            data.dst_padding as usize % 40,
            f32::padding(!fill),
        );
        libblur::gaussian_blur_f32(
            &src.image(width, channels),
            &mut dst.image_mut(width, channels),
            params,
            edges,
            common::threads(data.threads),
            mode,
        )
        .unwrap();
        dst.padding_is(f32::padding(!fill), "gaussian f32");
        dst.within(src.range(), f32::SLACK, "gaussian f32");
        dst
    };
    blur(false).same_rows(&blur(true), "gaussian f32");
});
