//! A column kernel that filters several rows in one call must write each row
//! exactly as the single-row kernel writes it. The filters hand whole groups
//! of rows to the first and the leftover rows to the second, and the split
//! moves with the image height and the thread count, so any difference between
//! the two shows up as output that depends on either.
use crate::ImageSize;
use crate::filter1d::arena::Arena;
use crate::filter1d::filter_1d_column_handler::{
    Filter1DColumnHandler, Filter1DColumnHandlerMultipleRows, FilterBrows,
};
use crate::filter1d::filter_1d_column_handler_approx::BuildColumnHandlerApprox;
use std::fmt::Debug;

/// Rows the filters pass per call: three on aarch64, two elsewhere.
const GROUP: usize = if cfg!(target_arch = "aarch64") { 3 } else { 2 };
/// Slack after each destination row, as in an image with a padded stride.
const DST_SLACK: usize = 5;
const TAPS: [usize; 5] = [3, 9, 15, 63, 151];
const MAX_WIDTH: usize = 72;

struct Noise(u64);

impl Noise {
    fn next(&mut self, max: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % (max as u64 + 1)) as u32
    }
}

fn gaussian(taps: usize) -> Vec<f32> {
    let sigma = taps as f32 / 6. + 0.5;
    let half = (taps / 2) as f32;
    let weights: Vec<f32> = (0..taps)
        .map(|i| (-(i as f32 - half).powi(2) / (2. * sigma * sigma)).exp())
        .collect();
    let sum: f32 = weights.iter().sum();
    weights.iter().map(|w| w / sum).collect()
}

/// Q15 taps that sum to exactly one.
fn gaussian_q15(taps: usize) -> Vec<i32> {
    let mut q: Vec<i32> = gaussian(taps)
        .iter()
        .map(|w| (w * 32768.).round() as i32)
        .collect();
    let sum: i32 = q.iter().sum();
    q[taps / 2] += 32768 - sum;
    q
}

/// Runs `single` and `multiple` over the same random rows for every row
/// length up to `MAX_WIDTH` pixels of one to four channels.
fn check<T, F>(
    name: &str,
    max_value: u32,
    kernel: &[F],
    single: impl Fn(Arena, &[&[T]], &mut [T], ImageSize),
    multiple: impl Fn(Arena, FilterBrows<T>, &mut [T], ImageSize, usize),
) where
    T: Copy + Default + PartialEq + Debug + TryFrom<u32>,
    <T as TryFrom<u32>>::Error: Debug,
{
    let taps = kernel.len();
    let mut noise = Noise(0x9E3779B97F4A7C15 ^ taps as u64);
    for channels in 1..=4usize {
        for width in 1..=MAX_WIDTH {
            let row_len = width * channels;
            let image_size = ImageSize::new(width, GROUP);
            let arena = Arena::new(width, taps / 2, 0, taps / 2, channels);

            let windows: Vec<Vec<Vec<T>>> = (0..GROUP)
                .map(|_| {
                    (0..taps)
                        .map(|_| {
                            (0..row_len)
                                .map(|_| T::try_from(noise.next(max_value)).unwrap())
                                .collect()
                        })
                        .collect()
                })
                .collect();
            let windows: Vec<Vec<&[T]>> = windows
                .iter()
                .map(|w| w.iter().map(|r| r.as_slice()).collect())
                .collect();

            let dst_stride = row_len + DST_SLACK;
            let mut together = vec![T::default(); dst_stride * GROUP];
            let brows = FilterBrows {
                brows: [
                    windows[0].as_slice(),
                    windows[1].as_slice(),
                    windows[GROUP - 1].as_slice(),
                ],
            };
            multiple(arena, brows, &mut together, image_size, dst_stride);

            for (row, window) in windows.iter().enumerate() {
                let mut alone = vec![T::default(); row_len];
                single(arena, window, &mut alone, image_size);
                let got = &together[row * dst_stride..row * dst_stride + row_len];
                if let Some(x) = (0..row_len).find(|&x| got[x] != alone[x]) {
                    panic!(
                        "{name}, {taps} taps, {channels} channels, width {width}: row {row} of \
                         the group differs at element {x} of {row_len}: {:?} together, {:?} alone",
                        got[x], alone[x]
                    );
                }
            }
        }
    }
}

#[test]
fn fixed_point_u8_rows_match_single_row_kernel() {
    for taps in TAPS {
        let kernel = gaussian_q15(taps);
        let handler =
            <u8 as BuildColumnHandlerApprox<u8, i32>>::build_column_handler(true, &kernel);
        if !handler.has_multiple_rows() {
            continue;
        }
        check::<u8, i32>(
            "u8 fixed point",
            255,
            &kernel,
            |arena, rows, dst, size| handler.single_row(arena, rows, dst, size),
            |arena, rows, dst, size, stride| {
                handler.multiple_rows(arena, rows, dst, size, stride);
            },
        );
    }
}

#[test]
fn fixed_point_u16_rows_match_single_row_kernel() {
    for max_value in [1023u32, 4095, 65535] {
        for taps in TAPS {
            let kernel: Vec<u32> = gaussian_q15(taps).iter().map(|&w| w as u32).collect();
            let handler =
                <u16 as BuildColumnHandlerApprox<u16, u32>>::build_column_handler(true, &kernel);
            if !handler.has_multiple_rows() {
                continue;
            }
            check::<u16, u32>(
                "u16 fixed point",
                max_value,
                &kernel,
                |arena, rows, dst, size| handler.single_row(arena, rows, dst, size),
                |arena, rows, dst, size, stride| {
                    handler.multiple_rows(arena, rows, dst, size, stride);
                },
            );
        }
    }
}

fn check_exact<T>(name: &str, max_value: u32)
where
    T: Copy
        + Default
        + PartialEq
        + Debug
        + TryFrom<u32>
        + Filter1DColumnHandler<T, f32>
        + Filter1DColumnHandlerMultipleRows<T, f32>,
    <T as TryFrom<u32>>::Error: Debug,
{
    let Some(multiple) = T::get_column_handler_multiple_rows(true) else {
        return;
    };
    let single = T::get_column_handler(true);
    for taps in TAPS {
        let kernel = gaussian(taps);
        check::<T, f32>(
            name,
            max_value,
            &kernel,
            |arena, rows, dst, size| single(arena, rows, dst, size, &kernel),
            |arena, rows, dst, size, stride| multiple(arena, rows, dst, size, stride, &kernel),
        );
    }
}

#[test]
fn exact_u8_rows_match_single_row_kernel() {
    check_exact::<u8>("u8 exact", 255);
}

#[test]
fn exact_u16_rows_match_single_row_kernel() {
    for max_value in [1023u32, 65535] {
        check_exact::<u16>("u16 exact", max_value);
    }
}
