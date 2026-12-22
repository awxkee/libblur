use criterion::{criterion_group, criterion_main, Criterion};
use image::{EncodableLayout, GenericImageView, ImageReader};
use libblur::{AnisotropicRadius, BlurImageMut, FastBlurChannels, ThreadingPolicy};
use opencv::core::{find_file, AlgorithmHint, Mat, Size};
use opencv::imgcodecs::{imread, IMREAD_COLOR};

pub fn criterion_benchmark(c: &mut Criterion) {
    let img = ImageReader::open("../assets/test_image_4.png")
        .unwrap()
        .decode()
        .unwrap();
    let dimensions = img.dimensions();
    let src_bytes = img.as_bytes();
    c.bench_function("libblur: RGBA stack blur", |b| {
        let mut dst_bytes: Vec<u8> = src_bytes.to_vec();
        let mut dst_image = BlurImageMut::borrow(
            &mut dst_bytes,
            dimensions.0,
            dimensions.1,
            FastBlurChannels::Channels4,
        );
        b.iter(|| {
            libblur::stack_blur(
                &mut dst_image,
                AnisotropicRadius::new(77),
                ThreadingPolicy::Adaptive,
            )
            .unwrap();
        })
    });

    c.bench_function("libblur: RGBA stack blur (Single Thread)", |b| {
        let mut dst_bytes: Vec<u8> = src_bytes.to_vec();
        let mut dst_image = BlurImageMut::borrow(
            &mut dst_bytes,
            dimensions.0,
            dimensions.1,
            FastBlurChannels::Channels4,
        );
        b.iter(|| {
            libblur::stack_blur(
                &mut dst_image,
                AnisotropicRadius::new(77),
                ThreadingPolicy::Single,
            )
            .unwrap();
        })
    });

    let src0 = imread(
        &find_file("../assets/test_image_4.png", false, false).unwrap(),
        IMREAD_COLOR,
    )
    .unwrap();

    let mut src = Mat::default();
    opencv::imgproc::cvt_color(
        &src0,
        &mut src,
        opencv::imgproc::COLOR_BGR2BGRA,
        0,
        AlgorithmHint::ALGO_HINT_DEFAULT,
    )
    .unwrap();

    c.bench_function("OpenCV: RGBA stack blur", |b| {
        let mut dst = Mat::default();
        b.iter(|| {
            opencv::imgproc::stack_blur(&src, &mut dst, Size::new(77, 77)).unwrap();
        })
    });

    c.bench_function("libblur: RGBA F32 stack blur", |b| {
        let mut dst_bytes: Vec<f32> = src_bytes.iter().map(|&x| x as f32).collect::<Vec<f32>>();
        let mut dst_image = BlurImageMut::borrow(
            &mut dst_bytes,
            dimensions.0,
            dimensions.1,
            FastBlurChannels::Channels4,
        );
        b.iter(|| {
            libblur::stack_blur_f32(
                &mut dst_image,
                AnisotropicRadius::new(77),
                ThreadingPolicy::Adaptive,
            )
            .unwrap();
        })
    });

    c.bench_function("OpenCV: RGBA F32 stack blur", |b| {
        let mut src = Mat::default();
        let mut bgra = Mat::default();
        opencv::imgproc::cvt_color(
            &src0,
            &mut bgra,
            opencv::imgproc::COLOR_BGR2BGRA,
            0,
            AlgorithmHint::ALGO_HINT_DEFAULT,
        )
        .unwrap();
        opencv::prelude::MatTraitConst::convert_to(
            &bgra,
            &mut src,
            opencv::core::CV_32F,
            1. / 255.,
            0.,
        )
        .unwrap();

        let mut dst = Mat::default();
        b.iter(|| {
            opencv::imgproc::stack_blur(&src, &mut dst, Size::new(77, 77)).unwrap();
        })
    });

    let img = ImageReader::open("../assets/test_image_1.jpg")
        .unwrap()
        .decode()
        .unwrap();
    let rgb_img = img.to_rgb8();
    let rgb_image = rgb_img.as_bytes();

    c.bench_function("libblur: RGB stack blur", |b| {
        let mut dst = rgb_image.to_vec();
        let mut dst_image = BlurImageMut::borrow(
            &mut dst,
            dimensions.0,
            dimensions.1,
            FastBlurChannels::Channels3,
        );
        b.iter(|| {
            libblur::stack_blur(
                &mut dst_image,
                AnisotropicRadius::new(77),
                ThreadingPolicy::Adaptive,
            )
            .unwrap();
        });
    });

    c.bench_function("libblur: RGB stack blur ( Single Thread )", |b| {
        let mut dst = rgb_image.to_vec();
        let mut dst_image = BlurImageMut::borrow(
            &mut dst,
            dimensions.0,
            dimensions.1,
            FastBlurChannels::Channels3,
        );
        b.iter(|| {
            libblur::stack_blur(
                &mut dst_image,
                AnisotropicRadius::new(77),
                ThreadingPolicy::Single,
            )
            .unwrap();
        });
    });

    let src_rgb = imread(
        &find_file("../assets/test_image_1.jpg", false, false).unwrap(),
        IMREAD_COLOR,
    )
    .unwrap();

    let mut src_rgb0 = Mat::default();
    // three channels, as libblur's RGB runs
    opencv::prelude::MatTraitConst::copy_to(&src_rgb, &mut src_rgb0).unwrap();

    c.bench_function("OpenCV: RGB stack blur", |b| {
        b.iter(|| {
            let mut dst = Mat::default();
            opencv::imgproc::stack_blur(&src_rgb0, &mut dst, Size::new(77, 77)).unwrap();
        })
    });

    opencv::core::set_num_threads(1).unwrap();

    c.bench_function("OpenCV: RGBA stack blur (Single Thread)", |b| {
        b.iter(|| {
            let mut dst = Mat::default();
            opencv::imgproc::stack_blur(&src, &mut dst, Size::new(77, 77)).unwrap();
        })
    });

    c.bench_function("OpenCV: RGB stack blur (Single Thread)", |b| {
        b.iter(|| {
            let mut dst = Mat::default();
            opencv::imgproc::stack_blur(&src_rgb0, &mut dst, Size::new(77, 77)).unwrap();
        })
    });
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
