use criterion::{criterion_group, criterion_main, Criterion};
use image::{EncodableLayout, GenericImageView, ImageReader};

use libblur::{
    AnisotropicRadius, BlurImageMut, EdgeMode, EdgeMode2D, FastBlurChannels, ThreadingPolicy,
};

pub fn criterion_benchmark(c: &mut Criterion) {
    let img = ImageReader::open("../assets/test_image_4.png")
        .unwrap()
        .decode()
        .unwrap();
    let dimensions = img.dimensions();
    let src_bytes = img.as_bytes();
    c.bench_function("RGBA fast gaussian next", |b| {
        let mut dst_bytes: Vec<u8> = src_bytes.to_vec();
        let mut dst_image = BlurImageMut::borrow(
            &mut dst_bytes,
            dimensions.0,
            dimensions.1,
            FastBlurChannels::Channels4,
        );
        b.iter(|| {
            libblur::fast_gaussian_next(
                &mut dst_image,
                AnisotropicRadius::new(77),
                ThreadingPolicy::Adaptive,
                EdgeMode2D::new(EdgeMode::Clamp),
            )
            .unwrap();
        })
    });

    c.bench_function("RGBA fast gaussian next (Single Thread)", |b| {
        let mut dst_bytes: Vec<u8> = src_bytes.to_vec();
        let mut dst_image = BlurImageMut::borrow(
            &mut dst_bytes,
            dimensions.0,
            dimensions.1,
            FastBlurChannels::Channels4,
        );
        b.iter(|| {
            libblur::fast_gaussian_next(
                &mut dst_image,
                AnisotropicRadius::new(77),
                ThreadingPolicy::Single,
                EdgeMode2D::new(EdgeMode::Clamp),
            )
            .unwrap();
        })
    });

    let rgba_u16 = img.to_rgba16();

    c.bench_function("RGBA16 fast gaussian next (Single Thread)", |b| {
        let mut dst_bytes: Vec<u16> = rgba_u16.to_vec();
        let mut dst_image = BlurImageMut::borrow(
            &mut dst_bytes,
            dimensions.0,
            dimensions.1,
            FastBlurChannels::Channels4,
        );
        b.iter(|| {
            libblur::fast_gaussian_next_u16(
                &mut dst_image,
                AnisotropicRadius::new(77),
                ThreadingPolicy::Single,
                EdgeMode2D::new(EdgeMode::Clamp),
            )
            .unwrap();
        })
    });

    c.bench_function("RGBA16 fast gaussian next (small Single Thread)", |b| {
        let mut dst_bytes: Vec<u16> = rgba_u16.to_vec();
        let mut dst_image = BlurImageMut::borrow(
            &mut dst_bytes,
            dimensions.0,
            dimensions.1,
            FastBlurChannels::Channels4,
        );
        b.iter(|| {
            libblur::fast_gaussian_next_u16(
                &mut dst_image,
                AnisotropicRadius::new(15),
                ThreadingPolicy::Single,
                EdgeMode2D::new(EdgeMode::Clamp),
            )
            .unwrap();
        })
    });

    let rgba_f32 = img.to_rgba32f();

    c.bench_function("RGBA f32 fast gaussian next (Single Thread)", |b| {
        let mut dst_bytes: Vec<f32> = rgba_f32.to_vec();
        let mut dst_image = BlurImageMut::borrow(
            &mut dst_bytes,
            dimensions.0,
            dimensions.1,
            FastBlurChannels::Channels4,
        );
        b.iter(|| {
            libblur::fast_gaussian_next_f32(
                &mut dst_image,
                AnisotropicRadius::new(77),
                ThreadingPolicy::Single,
                EdgeMode2D::new(EdgeMode::Clamp),
            )
            .unwrap();
        })
    });

    let img = ImageReader::open("../assets/test_image_1.jpg")
        .unwrap()
        .decode()
        .unwrap();

    // this image's own size, not the one of the image before
    let dimensions = img.dimensions();
    let rgb_image = img.to_rgb8();
    let rgb_src_bytes = rgb_image.as_bytes();

    c.bench_function("RGB fast gaussian next", |b| {
        let mut dst_bytes: Vec<u8> = rgb_src_bytes.to_vec();
        let mut dst_image = BlurImageMut::borrow(
            &mut dst_bytes,
            dimensions.0,
            dimensions.1,
            FastBlurChannels::Channels3,
        );
        b.iter(|| {
            libblur::fast_gaussian_next(
                &mut dst_image,
                AnisotropicRadius::new(77),
                ThreadingPolicy::Adaptive,
                EdgeMode2D::new(EdgeMode::Clamp),
            )
            .unwrap();
        })
    });

    c.bench_function("RGB fast gaussian next ( Single Thread )", |b| {
        let mut dst_bytes: Vec<u8> = rgb_src_bytes.to_vec();
        let mut dst_image = BlurImageMut::borrow(
            &mut dst_bytes,
            dimensions.0,
            dimensions.1,
            FastBlurChannels::Channels3,
        );
        b.iter(|| {
            libblur::fast_gaussian_next(
                &mut dst_image,
                AnisotropicRadius::new(77),
                ThreadingPolicy::Single,
                EdgeMode2D::new(EdgeMode::Clamp),
            )
            .unwrap();
        })
    });
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
