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

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
mod avx;
mod box_blur;
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
    all(target_arch = "x86_64", feature = "avx")
))]
mod float_rows;
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
mod neon;
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse")
))]
mod plane_rows;
#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
mod sse;
#[cfg(all(target_arch = "aarch64", feature = "sve"))]
mod sve;

pub use box_blur::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BlurImage, BlurImageMut, FastBlurChannels, ThreadingPolicy};

    macro_rules! compare_u8_stat {
        ($dst: expr, $radius: expr, $threading: expr) => {
            for (i, cn) in $dst.data.borrow_mut().chunks_exact(3).enumerate() {
                let diff0 = (cn[0] as i32 - 126).abs();
                let rad = $radius as i32;
                let threading = $threading;
                assert!(
                    diff0 <= 3,
                    "Diff expected to be less than 3, but it was {diff0} at {i} in channel 0, on radius {rad}, with threading {threading}"
                );
                let diff1 = (cn[1] as i32 - 66).abs();
                assert!(
                    diff1 <= 3,
                    "Diff expected to be less than 3, but it was {diff1} at {i} in channel 1, on radius {rad}, with threading {threading}"
                );
                let diff2 = (cn[2] as i32 - 77).abs();
                assert!(
                    diff2 <= 3,
                    "Diff expected to be less than 3, but it was {diff2} at {i} in channel 2, on radius {rad}, with threading {threading}"
                );
            }
        };
    }

    macro_rules! compare_f32_stat {
        ($dst: expr, $radius: expr, $threading: expr) => {
            for (i, cn) in $dst.data.borrow_mut().chunks_exact(3).enumerate() {
                let diff0 = (cn[0] as f32 - 0.532).abs();
                let rad = $radius as i32;
                let threading = $threading;
                assert!(
                    diff0 <= 1e-4,
                    "Diff expected to be less than 1e-4, but it was {diff0} at {i} in channel 0, on radius {rad}, with threading {threading}"
                );
                let diff1 = (cn[1] as f32 - 0.123).abs();
                assert!(
                    diff1 <= 1e-4,
                    "Diff expected to be less than 1e-4, but it was {diff1} at {i} in channel 1, on radius {rad}, with threading {threading}"
                );
                let diff2 = (cn[2] as f32 - 0.654).abs();
                assert!(
                    diff2 <= 1e-4,
                    "Diff expected to be less than 1e-4, but it was {diff2} at {i} in channel 2, on radius {rad}, with threading {threading}"
                );
            }
        };
    }

    fn test_box_rgb8(k_size: u32, threading_policy: ThreadingPolicy) {
        let width: usize = 148;
        let height: usize = 148;
        let mut src = vec![126; width * height * 3];
        for dst in src.chunks_exact_mut(3) {
            dst[0] = 126;
            dst[1] = 66;
            dst[2] = 77;
        }
        let src_image = BlurImage::borrow(
            &src,
            width as u32,
            height as u32,
            FastBlurChannels::Channels3,
        );
        let mut dst = BlurImageMut::default();
        box_blur(
            &src_image,
            &mut dst,
            BoxBlurParameters::new(k_size),
            threading_policy,
        )
        .unwrap();
        compare_u8_stat!(dst, k_size, threading_policy);
    }

    fn test_box_rgb16(k_size: u32, threading_policy: ThreadingPolicy) {
        let width: usize = 148;
        let height: usize = 148;
        let mut src = vec![126u16; width * height * 3];
        for dst in src.chunks_exact_mut(3) {
            dst[0] = 126;
            dst[1] = 66;
            dst[2] = 77;
        }
        let src_image = BlurImage::borrow(
            &src,
            width as u32,
            height as u32,
            FastBlurChannels::Channels3,
        );
        let mut dst = BlurImageMut::default();
        box_blur_u16(
            &src_image,
            &mut dst,
            BoxBlurParameters::new(k_size),
            threading_policy,
        )
        .unwrap();
        compare_u8_stat!(dst, k_size, threading_policy);
    }

    fn test_box_rgb_f32(k_size: u32, threading_policy: ThreadingPolicy) {
        let width: usize = 148;
        let height: usize = 148;
        let mut src = vec![126.; width * height * 3];
        for dst in src.chunks_exact_mut(3) {
            dst[0] = 0.532;
            dst[1] = 0.123;
            dst[2] = 0.654;
        }
        let src_image = BlurImage::borrow(
            &src,
            width as u32,
            height as u32,
            FastBlurChannels::Channels3,
        );
        let mut dst = BlurImageMut::default();
        box_blur_f32(
            &src_image,
            &mut dst,
            BoxBlurParameters::new(k_size),
            threading_policy,
        )
        .unwrap();
        compare_f32_stat!(dst, k_size, threading_policy);
    }

    #[test]
    fn test_box_u8() {
        test_box_rgb8(5, ThreadingPolicy::Single);
        test_box_rgb8(71, ThreadingPolicy::Single);
        test_box_rgb8(5, ThreadingPolicy::Adaptive);
        test_box_rgb8(71, ThreadingPolicy::Adaptive);
    }

    #[test]
    fn test_box_u16() {
        test_box_rgb16(5, ThreadingPolicy::Single);
        test_box_rgb16(71, ThreadingPolicy::Single);
        test_box_rgb16(5, ThreadingPolicy::Adaptive);
        test_box_rgb16(71, ThreadingPolicy::Adaptive);
    }

    #[test]
    fn test_box_f32() {
        test_box_rgb_f32(5, ThreadingPolicy::Single);
        test_box_rgb_f32(71, ThreadingPolicy::Single);
        test_box_rgb_f32(5, ThreadingPolicy::Adaptive);
        test_box_rgb_f32(71, ThreadingPolicy::Adaptive);
    }
    /// Blurs `src` (`width` by `height`, one channel) with the kernels given.
    fn box_plane(
        src: &[u8],
        width: u32,
        height: u32,
        x_axis_kernel: u32,
        y_axis_kernel: u32,
        threading_policy: ThreadingPolicy,
    ) -> Vec<u8> {
        let image = BlurImage::borrow(src, width, height, FastBlurChannels::Plane);
        let mut dst = BlurImageMut::alloc(width, height, FastBlurChannels::Plane);
        let parameters = BoxBlurParameters {
            x_axis_kernel,
            y_axis_kernel,
        };
        box_blur(&image, &mut dst, parameters, threading_policy).unwrap();
        dst.data.borrow().to_vec()
    }

    /// A kernel of 1 leaves its axis alone, with one thread and with several.
    #[test]
    fn test_box_u8_kernel_of_one_keeps_its_axis() {
        let (width, height) = (96u32, 80u32);
        let threads = ThreadingPolicy::Fixed(std::num::NonZeroUsize::new(4).unwrap());
        for policy in [ThreadingPolicy::Single, threads] {
            // nothing to average: the image stays as bright as it was
            let flat = vec![200u8; (width * height) as usize];
            for (x_kernel, y_kernel) in [(5, 1), (1, 5), (1, 1), (31, 1), (1, 31)] {
                let blurred = box_plane(&flat, width, height, x_kernel, y_kernel, policy);
                assert!(
                    blurred.iter().all(|&v| v == 200),
                    "kernel {x_kernel}x{y_kernel}"
                );
            }

            // every row alike: blurring down changes nothing, so a kernel of 5
            // down gives what a kernel of 1 down has to give
            let rows_alike: Vec<u8> = (0..width * height)
                .map(|i| ((i % width) * 37 % 251) as u8)
                .collect();
            for kernel in [3, 5, 31] {
                assert_eq!(
                    box_plane(&rows_alike, width, height, kernel, 1, policy),
                    box_plane(&rows_alike, width, height, kernel, 5, policy),
                    "kernel {kernel} across"
                );
            }
            // every column alike: the same for blurring across
            let columns_alike: Vec<u8> = (0..width * height)
                .map(|i| ((i / width) * 37 % 251) as u8)
                .collect();
            for kernel in [3, 5, 31] {
                assert_eq!(
                    box_plane(&columns_alike, width, height, 1, kernel, policy),
                    box_plane(&columns_alike, width, height, 5, kernel, policy),
                    "kernel {kernel} down"
                );
            }

            // and 1x1 is the image itself
            assert_eq!(
                box_plane(&rows_alike, width, height, 1, 1, policy),
                rows_alike
            );
        }
    }
    /// The widest windows that still sum up in 16 bits, and the first that do
    /// not: an image of the largest value has to stay as it is.
    #[test]
    fn test_box_u8_bright_image_stays_bright() {
        let (width, height) = (64u32, 24u32);
        let threads = ThreadingPolicy::Fixed(std::num::NonZeroUsize::new(3).unwrap());
        for channels in [
            FastBlurChannels::Plane,
            FastBlurChannels::Channels3,
            FastBlurChannels::Channels4,
        ] {
            let src = vec![255u8; (width * height) as usize * channels.channels()];
            let image = BlurImage::borrow(&src, width, height, channels);
            for radius in [100u32, 118, 119, 127, 128, 129, 130, 180, 239, 240, 300] {
                for policy in [ThreadingPolicy::Single, threads] {
                    for (x_kernel, y_kernel) in [(radius * 2 + 1, 3), (3, radius * 2 + 1)] {
                        let mut dst = BlurImageMut::alloc(width, height, channels);
                        let parameters = BoxBlurParameters {
                            x_axis_kernel: x_kernel,
                            y_axis_kernel: y_kernel,
                        };
                        box_blur(&image, &mut dst, parameters, policy).unwrap();
                        assert!(
                            dst.data.borrow().iter().all(|&v| v == 255),
                            "kernel {x_kernel}x{y_kernel}, {} channel(s)",
                            channels.channels()
                        );
                    }
                }
            }
        }
    }
}
