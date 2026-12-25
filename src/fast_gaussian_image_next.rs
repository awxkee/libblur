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
use crate::util::{try_to_vec, try_vec};
use crate::{
    AnisotropicRadius, BlurImageMut, EdgeMode2D, FastBlurChannels, ThreadingPolicy,
    fast_gaussian_next, fast_gaussian_next_f32, fast_gaussian_next_u16,
};
use image::{
    DynamicImage, GrayAlphaImage, GrayImage, ImageBuffer, Luma, LumaA, Rgb, Rgb32FImage, RgbImage,
    Rgba, Rgba32FImage, RgbaImage,
};

/// Performs fast gaussian next blur on the image
///
/// NOTE: Alpha must be associated if this image with alpha
///
/// # Arguments
///
/// * `image`: Dynamic image provided by image crate.
/// * `radius`: radius.
/// * `edge_mode` - Rule to handle edge mode.
/// * `threading_policy` - Threads usage policy.
///
#[must_use]
pub fn fast_gaussian_next_blur_image(
    image: DynamicImage,
    radius: AnisotropicRadius,
    edge_modes: EdgeMode2D,
    threading_policy: ThreadingPolicy,
) -> Option<DynamicImage> {
    match image {
        DynamicImage::ImageLuma8(gray) => {
            let mut new_image = try_to_vec(gray.as_raw()).ok()?;
            let mut blur_image = BlurImageMut::borrow(
                &mut new_image,
                gray.width(),
                gray.height(),
                FastBlurChannels::Plane,
            );
            fast_gaussian_next(&mut blur_image, radius, threading_policy, edge_modes).ok()?;
            let new_gray_image = GrayImage::from_raw(gray.width(), gray.height(), new_image)?;
            Some(DynamicImage::ImageLuma8(new_gray_image))
        }
        DynamicImage::ImageLumaA8(luma_alpha_image) => {
            let mut intensity_plane = try_vec(
                0u8,
                luma_alpha_image.width() as usize * luma_alpha_image.height() as usize,
            )
            .ok()?;
            let mut alpha_plane = try_vec(
                0u8,
                luma_alpha_image.width() as usize * luma_alpha_image.height() as usize,
            )
            .ok()?;
            let raw_buffer = luma_alpha_image.as_raw();

            for ((intensity, alpha), raw_buffer) in intensity_plane
                .iter_mut()
                .zip(alpha_plane.iter_mut())
                .zip(raw_buffer.as_chunks::<2>().0.iter())
            {
                *intensity = raw_buffer[0];
                *alpha = raw_buffer[1];
            }

            let mut intensity_image = BlurImageMut::borrow(
                &mut intensity_plane,
                luma_alpha_image.width(),
                luma_alpha_image.height(),
                FastBlurChannels::Plane,
            );

            fast_gaussian_next(&mut intensity_image, radius, threading_policy, edge_modes).ok()?;

            let mut alpha_image = BlurImageMut::borrow(
                &mut alpha_plane,
                luma_alpha_image.width(),
                luma_alpha_image.height(),
                FastBlurChannels::Plane,
            );

            fast_gaussian_next(&mut alpha_image, radius, threading_policy, edge_modes).ok()?;

            let mut new_raw_buffer = try_vec(
                0u8,
                luma_alpha_image.width() as usize * luma_alpha_image.height() as usize * 2,
            )
            .ok()?;

            for ((intensity, alpha), raw_buffer) in intensity_plane
                .iter()
                .zip(alpha_plane.iter())
                .zip(new_raw_buffer.as_chunks_mut::<2>().0.iter_mut())
            {
                raw_buffer[0] = *intensity;
                raw_buffer[1] = *alpha;
            }

            let new_gray_image = GrayAlphaImage::from_raw(
                luma_alpha_image.width(),
                luma_alpha_image.height(),
                new_raw_buffer,
            )?;
            Some(DynamicImage::ImageLumaA8(new_gray_image))
        }
        DynamicImage::ImageRgb8(rgb_image) => {
            let mut new_image = try_to_vec(rgb_image.as_raw()).ok()?;

            let mut b_rgb_image = BlurImageMut::borrow(
                &mut new_image,
                rgb_image.width(),
                rgb_image.height(),
                FastBlurChannels::Channels3,
            );

            fast_gaussian_next(&mut b_rgb_image, radius, threading_policy, edge_modes).ok()?;
            let new_rgb_image =
                RgbImage::from_raw(rgb_image.width(), rgb_image.height(), new_image)?;
            Some(DynamicImage::ImageRgb8(new_rgb_image))
        }
        DynamicImage::ImageRgba8(rgba_image) => {
            let mut new_image = try_to_vec(rgba_image.as_raw()).ok()?;

            let mut b_rgba_image = BlurImageMut::borrow(
                &mut new_image,
                rgba_image.width(),
                rgba_image.height(),
                FastBlurChannels::Channels4,
            );

            fast_gaussian_next(&mut b_rgba_image, radius, threading_policy, edge_modes).ok()?;
            let new_rgba_image =
                RgbaImage::from_raw(rgba_image.width(), rgba_image.height(), new_image)?;
            Some(DynamicImage::ImageRgba8(new_rgba_image))
        }
        DynamicImage::ImageLuma16(luma_16) => {
            let mut new_image = try_to_vec(luma_16.as_raw()).ok()?;

            let mut intensity_image = BlurImageMut::borrow(
                &mut new_image,
                luma_16.width(),
                luma_16.height(),
                FastBlurChannels::Plane,
            );

            fast_gaussian_next_u16(&mut intensity_image, radius, threading_policy, edge_modes)
                .ok()?;

            let new_rgb_image = ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(
                luma_16.width(),
                luma_16.height(),
                new_image,
            )?;
            Some(DynamicImage::ImageLuma16(new_rgb_image))
        }
        DynamicImage::ImageLumaA16(gray_alpha_16) => {
            let mut intensity_plane = try_vec(
                0u16,
                gray_alpha_16.width() as usize * gray_alpha_16.height() as usize,
            )
            .ok()?;
            let mut alpha_plane = try_vec(
                0u16,
                gray_alpha_16.width() as usize * gray_alpha_16.height() as usize,
            )
            .ok()?;
            let raw_buffer = gray_alpha_16.as_raw();

            for ((intensity, alpha), raw_buffer) in intensity_plane
                .iter_mut()
                .zip(alpha_plane.iter_mut())
                .zip(raw_buffer.as_chunks::<2>().0.iter())
            {
                *intensity = raw_buffer[0];
                *alpha = raw_buffer[1];
            }

            let mut intensity_image = BlurImageMut::borrow(
                &mut intensity_plane,
                gray_alpha_16.width(),
                gray_alpha_16.height(),
                FastBlurChannels::Plane,
            );

            fast_gaussian_next_u16(&mut intensity_image, radius, threading_policy, edge_modes)
                .ok()?;

            let mut alpha_image = BlurImageMut::borrow(
                &mut alpha_plane,
                gray_alpha_16.width(),
                gray_alpha_16.height(),
                FastBlurChannels::Plane,
            );

            fast_gaussian_next_u16(&mut alpha_image, radius, threading_policy, edge_modes).ok()?;

            let mut new_raw_buffer = try_vec(
                0u16,
                gray_alpha_16.width() as usize * gray_alpha_16.height() as usize * 2,
            )
            .ok()?;

            for ((intensity, alpha), raw_buffer) in intensity_plane
                .iter()
                .zip(alpha_plane.iter())
                .zip(new_raw_buffer.as_chunks_mut::<2>().0.iter_mut())
            {
                raw_buffer[0] = *intensity;
                raw_buffer[1] = *alpha;
            }

            let new_gray_image = ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(
                gray_alpha_16.width(),
                gray_alpha_16.height(),
                new_raw_buffer,
            )?;
            Some(DynamicImage::ImageLumaA16(new_gray_image))
        }
        DynamicImage::ImageRgb16(rgb_16_image) => {
            let mut new_image = try_to_vec(rgb_16_image.as_raw()).ok()?;

            let mut rgb_image = BlurImageMut::borrow(
                &mut new_image,
                rgb_16_image.width(),
                rgb_16_image.height(),
                FastBlurChannels::Channels3,
            );

            fast_gaussian_next_u16(&mut rgb_image, radius, threading_policy, edge_modes).ok()?;

            let new_rgb_image = ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(
                rgb_16_image.width(),
                rgb_16_image.height(),
                new_image,
            )?;
            Some(DynamicImage::ImageRgb16(new_rgb_image))
        }
        DynamicImage::ImageRgba16(rgba_16_image) => {
            let mut new_image = try_to_vec(rgba_16_image.as_raw()).ok()?;

            let mut rgba_image = BlurImageMut::borrow(
                &mut new_image,
                rgba_16_image.width(),
                rgba_16_image.height(),
                FastBlurChannels::Channels4,
            );

            fast_gaussian_next_u16(&mut rgba_image, radius, threading_policy, edge_modes).ok()?;

            let new_rgba_image = ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(
                rgba_16_image.width(),
                rgba_16_image.height(),
                new_image,
            )?;
            Some(DynamicImage::ImageRgba16(new_rgba_image))
        }
        DynamicImage::ImageRgb32F(rgb_image_f32) => {
            let mut new_image = try_to_vec(rgb_image_f32.as_raw()).ok()?;

            let mut rgb_image = BlurImageMut::borrow(
                &mut new_image,
                rgb_image_f32.width(),
                rgb_image_f32.height(),
                FastBlurChannels::Channels3,
            );

            fast_gaussian_next_f32(&mut rgb_image, radius, threading_policy, edge_modes).ok()?;
            let new_rgb_image =
                Rgb32FImage::from_raw(rgb_image_f32.width(), rgb_image_f32.height(), new_image)?;
            Some(DynamicImage::ImageRgb32F(new_rgb_image))
        }
        DynamicImage::ImageRgba32F(rgba_image_f32) => {
            let mut new_image = try_to_vec(rgba_image_f32.as_raw()).ok()?;

            let mut rgb_image = BlurImageMut::borrow(
                &mut new_image,
                rgba_image_f32.width(),
                rgba_image_f32.height(),
                FastBlurChannels::Channels4,
            );

            fast_gaussian_next_f32(&mut rgb_image, radius, threading_policy, edge_modes).ok()?;

            let new_rgb_image =
                Rgba32FImage::from_raw(rgba_image_f32.width(), rgba_image_f32.height(), new_image)?;
            Some(DynamicImage::ImageRgba32F(new_rgb_image))
        }
        _ => None,
    }
}
