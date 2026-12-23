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
use super::rows_u8::StackScale;
use crate::EdgeMode;
use crate::neon::triangular_rows_u8;
use crate::row_simd::Finish;
use crate::stackblur::StackBlurWorkingPass;
use crate::unsafe_slice::UnsafeSlice;

#[derive(Default)]
pub(crate) struct PackedRows<const CN: usize, const Q31: bool>;

pub(crate) type HorizontalNeonStackBlurPass<const CN: usize> = PackedRows<CN, false>;
#[cfg(feature = "rdm")]
pub(crate) type HorizontalNeonStackBlurPassQ0_31<const CN: usize> = PackedRows<CN, true>;

impl<const CN: usize, const Q31: bool> StackBlurWorkingPass<u8, CN> for PackedRows<CN, Q31> {
    fn pass(
        &self,
        pixels: &UnsafeSlice<u8>,
        stride: u32,
        width: u32,
        height: u32,
        radius: u32,
        thread: usize,
        total_threads: usize,
    ) {
        let start = (thread * height as usize / total_threads) as u32;
        let end = ((thread + 1) * height as usize / total_threads) as u32;
        if start == end || width == 1 {
            return;
        }

        // The center has weight radius + 1. Keep the original per-backend
        // rounding, including the truncated multiplier for the Q31 path.
        let side = radius + 1;
        let (scale, bias) = StackScale::<Q31>::with_initial(side);
        let finish = |v| unsafe { scale.apply(v) };
        if side <= crate::fast_gaussian_rows::FG_NARROW_RADIUS {
            triangular_rows_u8::<CN, true, 256>(
                pixels,
                stride,
                width,
                side,
                start,
                end,
                EdgeMode::Clamp,
                bias,
                finish,
            );
        } else {
            triangular_rows_u8::<CN, false, 4096>(
                pixels,
                stride,
                width,
                side,
                start,
                end,
                EdgeMode::Clamp,
                bias,
                finish,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The vertical pass has independent direct-convolution tests. Running it
    // on the transpose exercises the packed RGB and grayscale paths against
    // that reference, including the ring wrap and the final unpadded row.
    fn compare<const CN: usize, const Q31: bool>() {
        for (r, width) in [
            (1, 2usize),
            (1, 21),
            (15, 32),
            (127, 331),
            (128, 19),
            (1449, 4113),
        ] {
            let height = 9usize;
            let stride = width * CN + 3;
            let mut seed = 35423u32;
            let mut data: Vec<u8> = (0..stride * (height - 1) + width * CN)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8
                })
                .collect();
            let mut columns = vec![0; height * width * CN];
            let mut expected = data.clone();
            for y in 0..height {
                for x in 0..width {
                    let i = y * stride + x * CN;
                    let j = (x * height + y) * CN;
                    columns[j..j + CN].copy_from_slice(&data[i..i + CN]);
                }
            }
            super::super::rows_u8::blur_rows::<CN, Q31>(
                &UnsafeSlice::new(&mut columns),
                (height * CN) as u32,
                height as u32,
                width as u32,
                r,
                0,
                height as u32,
            );
            for y in 0..height {
                for x in 0..width {
                    let i = y * stride + x * CN;
                    let j = (x * height + y) * CN;
                    expected[i..i + CN].copy_from_slice(&columns[j..j + CN]);
                }
            }
            PackedRows::<CN, Q31>.pass(
                &UnsafeSlice::new(&mut data),
                stride as u32,
                width as u32,
                height as u32,
                r,
                0,
                1,
            );
            assert_eq!(
                data, expected,
                "width {width}, {CN} channels, Q31={Q31}, r={r}"
            );
        }
    }

    #[test]
    fn packed_rows_match_transposed_columns() {
        compare::<1, false>();
        compare::<3, false>();
        compare::<4, false>();
        compare::<1, true>();
        compare::<3, true>();
        compare::<4, true>();
    }
}
