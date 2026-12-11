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
use crate::ImageSize;
use crate::filter1d::arena::Arena;
use crate::filter1d::filter_1d_column_handler::FilterBrows;
use crate::filter1d::filter_column_approx::filter_column_approx;
use crate::filter1d::filter_column_approx_symmetric::filter_column_symmetric_approx;
use std::sync::Arc;

pub trait ResolveColumnHandlerApprox<T>: Send + Sync {
    fn single_row(&self, arena: Arena, rows: &[&[T]], dst: &mut [T], image_size: ImageSize);

    fn multiple_rows(
        &self,
        arena: Arena,
        rows: FilterBrows<T>,
        dst: &mut [T],
        image_size: ImageSize,
        dst_stride: usize,
    ) -> bool; // returns false if no multi-row impl available
    fn has_multiple_rows(&self) -> bool;
}

#[allow(unused)]
/// Quantizes a Q15 kernel to Q0.7: each tap is rounded to the nearest 1/128
/// and the center tap takes the remainder, so the taps sum to exactly 128 and
/// a flat area keeps its brightness.
fn quantize_q07(weights: &[i32]) -> Vec<i32> {
    let mut q: Vec<i32> = weights.iter().map(|&x| (x + (1 << 7)) >> 8).collect();
    let sum: i32 = q.iter().sum();
    let half = q.len() / 2;
    q[half] += 128 - sum;
    q
}

/// Whether the 7-bit kernels can run `weights`: every tap positive, and every
/// quantized tap, the centre included, fitting in 0..=127. The x86 kernels
/// multiply by signed bytes, so a centre of 128 (a kernel close to identity)
/// cannot be held and goes to the 16-bit path instead.
pub(crate) fn q07_eligible(weights: &[i32]) -> bool {
    weights.iter().all(|&x| x > 0)
        && quantize_q07(weights)
            .iter()
            .all(|&x| (0..=127).contains(&x))
}

/// Whether the 16-bit SIMD kernels for u8 can run a Q15 `kernel`. They hold
/// each tap in an `i16` and accumulate Q6 pixels in `i16`, so a tap must stay
/// below 1.0 and the taps' absolute sum at most 1.5; sharpening kernels and the
/// like go to the scalar fixed-point path instead.
pub(crate) fn q15_i16_safe(kernel: &[i32]) -> bool {
    kernel.iter().all(|&x| x.unsigned_abs() <= i16::MAX as u32)
        && kernel.iter().map(|&x| x.unsigned_abs() as u64).sum::<u64>() <= 3 << 14
}

/// Q0.7 weights summing to 128. Only valid when [q07_eligible] holds.
#[allow(unused)]
pub(crate) fn make_q07_weights(weights: &[i32]) -> Vec<i8> {
    debug_assert!(q07_eligible(weights));
    quantize_q07(weights).iter().map(|&x| x as i8).collect()
}

/// UQ0.7 weights summing to 128. Only valid when [q07_eligible] holds.
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
#[allow(unused)]
pub(crate) fn make_uq07_weights(weights: &[i32]) -> Vec<u8> {
    debug_assert!(q07_eligible(weights));
    quantize_q07(weights).iter().map(|&x| x as u8).collect()
}

struct ColumnHandlerApprox<T, F> {
    single_row: fn(Arena, &[&[T]], &mut [T], ImageSize, &[F]),
    multiple_rows: Option<fn(Arena, FilterBrows<T>, &mut [T], ImageSize, usize, &[F])>,
    kernel: Vec<F>,
}

impl<T: Send + Sync, F: Send + Sync> ResolveColumnHandlerApprox<T> for ColumnHandlerApprox<T, F> {
    fn single_row(&self, arena: Arena, rows: &[&[T]], dst: &mut [T], image_size: ImageSize) {
        (self.single_row)(arena, rows, dst, image_size, &self.kernel)
    }

    fn multiple_rows(
        &self,
        arena: Arena,
        rows: FilterBrows<T>,
        dst: &mut [T],
        image_size: ImageSize,
        dst_stride: usize,
    ) -> bool {
        match self.multiple_rows {
            Some(f) => {
                f(arena, rows, dst, image_size, dst_stride, &self.kernel);
                true
            }
            None => false,
        }
    }

    fn has_multiple_rows(&self) -> bool {
        self.multiple_rows.is_some()
    }
}

pub trait BuildColumnHandlerApprox<T, F> {
    fn build_column_handler(
        is_kernel_symmetric: bool,
        kernel: &[F],
    ) -> Arc<dyn ResolveColumnHandlerApprox<T> + Send + Sync>;
}

macro_rules! default_1d_column_handler {
    ($store:ty, $intermediate:ty) => {
        impl BuildColumnHandlerApprox<$store, $intermediate> for $store {
            fn build_column_handler(
                is_kernel_symmetric: bool,
                kernel: &[$intermediate],
            ) -> Arc<dyn ResolveColumnHandlerApprox<$store> + Send + Sync> {
                Arc::new(ColumnHandlerApprox {
                    single_row: if is_kernel_symmetric {
                        filter_column_symmetric_approx
                    } else {
                        filter_column_approx
                    },
                    multiple_rows: None,
                    kernel: kernel.to_vec(),
                })
            }
        }
    };
}

impl BuildColumnHandlerApprox<u8, i32> for u8 {
    fn build_column_handler(
        is_kernel_symmetric: bool,
        kernel: &[i32],
    ) -> Arc<dyn ResolveColumnHandlerApprox<u8> + Send + Sync> {
        if !q15_i16_safe(kernel) {
            return Arc::new(ColumnHandlerApprox {
                single_row: if is_kernel_symmetric {
                    filter_column_symmetric_approx
                } else {
                    filter_column_approx
                },
                multiple_rows: None,
                kernel: kernel.to_vec(),
            });
        }
        let _single_row: fn(Arena, &[&[u8]], &mut [u8], ImageSize, &[i32]);
        let _multiple_rows: Option<
            fn(Arena, FilterBrows<u8>, &mut [u8], ImageSize, usize, &[i32]),
        >;

        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if is_kernel_symmetric && std::arch::is_x86_feature_detected!("avx512bw") {
            use crate::filter1d::avx512::filter_column_avx512_symm_u8_i32_app;
            let single_row = filter_column_avx512_symm_u8_i32_app;
            if is_kernel_symmetric && kernel.len() <= 7 && q07_eligible(kernel) {
                let q07_weights = make_q07_weights(kernel);
                use crate::filter1d::avx512::filter_column_avx512_symm_u8_uq0_7;
                let v_prepared = q07_weights
                    .iter()
                    .map(|&x| {
                        let z = x.to_ne_bytes();
                        i32::from_ne_bytes([z[0], z[0], z[0], z[0]])
                    })
                    .collect::<Vec<_>>();
                return Arc::new(ColumnHandlerApprox {
                    single_row: filter_column_avx512_symm_u8_uq0_7,
                    multiple_rows: None,
                    kernel: v_prepared,
                });
            }
            let v_packed_i16 = kernel
                .iter()
                .map(|&x| {
                    let z = x.to_ne_bytes();
                    i32::from_ne_bytes([z[0], z[1], z[0], z[1]])
                })
                .collect::<Vec<_>>();
            return Arc::new(ColumnHandlerApprox {
                single_row,
                multiple_rows: None,
                kernel: v_packed_i16,
            });
        }

        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            use crate::filter1d::avx::{
                filter_column_avx_symm_u8_i32_app, filter_column_avx_symm_u8_i32_app_x2,
                filter_column_avx_u8_i32_app,
            };
            if is_kernel_symmetric && kernel.len() <= 7 && q07_eligible(kernel) {
                let q07_weights = make_q07_weights(kernel);
                let v_prepared = q07_weights
                    .iter()
                    .map(|&x| {
                        let z = x.to_ne_bytes();
                        i32::from_ne_bytes([z[0], z[0], z[0], z[0]])
                    })
                    .collect::<Vec<_>>();
                use crate::filter1d::avx::filter_column_avx_symm_u8_uq0_7;
                return Arc::new(ColumnHandlerApprox {
                    single_row: filter_column_avx_symm_u8_uq0_7,
                    multiple_rows: None,
                    kernel: v_prepared,
                });
            }
            let v_packed_i16 = kernel
                .iter()
                .map(|&x| {
                    let z = x.to_ne_bytes();
                    i32::from_ne_bytes([z[0], z[1], z[0], z[1]])
                })
                .collect::<Vec<_>>();
            if is_kernel_symmetric {
                _single_row = filter_column_avx_symm_u8_i32_app;
                _multiple_rows = Some(filter_column_avx_symm_u8_i32_app_x2);
            } else {
                _single_row = filter_column_avx_u8_i32_app;
                _multiple_rows = None;
            }
            return Arc::new(ColumnHandlerApprox {
                single_row: _single_row,
                multiple_rows: _multiple_rows,
                kernel: v_packed_i16,
            });
        }

        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        if std::arch::is_x86_feature_detected!("sse4.1") {
            use crate::filter1d::sse::{
                filter_column_sse_symm_u8_uq0_7, filter_column_sse_u8_i32_app,
                filter_column_symm_u8_i32_app,
            };
            if is_kernel_symmetric && kernel.len() <= 7 && q07_eligible(kernel) {
                let q07_weights = make_q07_weights(kernel);
                let v_prepared = q07_weights
                    .iter()
                    .map(|&x| {
                        let z = x.to_ne_bytes();
                        i32::from_ne_bytes([z[0], z[0], z[0], z[0]])
                    })
                    .collect::<Vec<_>>();
                return Arc::new(ColumnHandlerApprox {
                    single_row: filter_column_sse_symm_u8_uq0_7,
                    multiple_rows: None,
                    kernel: v_prepared,
                });
            }
            let v_packed_i16 = kernel
                .iter()
                .map(|&x| {
                    let z = x.to_ne_bytes();
                    i32::from_ne_bytes([z[0], z[1], z[0], z[1]])
                })
                .collect::<Vec<_>>();
            let single_row = if is_kernel_symmetric {
                filter_column_symm_u8_i32_app
            } else {
                filter_column_sse_u8_i32_app
            };
            return Arc::new(ColumnHandlerApprox {
                single_row,
                multiple_rows: None,
                kernel: v_packed_i16,
            });
        }

        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::filter1d::neon::{
                filter_column_neon_u8_i32_app, filter_column_symm_neon_u8_i32_app,
            };
            if is_kernel_symmetric {
                if kernel.len() <= 7 && q07_eligible(kernel) {
                    let q07_weights = make_uq07_weights(kernel);
                    use crate::filter1d::neon::filter_column_symm_neon_u8_uq0_7;
                    return Arc::new(ColumnHandlerApprox {
                        single_row: filter_column_symm_neon_u8_uq0_7,
                        multiple_rows: None,
                        kernel: q07_weights,
                    });
                }

                #[cfg(feature = "rdm")]
                if std::arch::is_aarch64_feature_detected!("rdm") {
                    use crate::filter1d::neon::{
                        filter_column_symm_neon_u8_i32_rdm, filter_column_symm_neon_u8_i32_rdm_x3,
                    };
                    return Arc::new(ColumnHandlerApprox {
                        single_row: filter_column_symm_neon_u8_i32_rdm,
                        multiple_rows: Some(filter_column_symm_neon_u8_i32_rdm_x3),
                        kernel: kernel.to_vec(),
                    });
                }
                Arc::new(ColumnHandlerApprox {
                    single_row: filter_column_symm_neon_u8_i32_app,
                    multiple_rows: None,
                    kernel: kernel.to_vec(),
                })
            } else {
                #[cfg(feature = "rdm")]
                if std::arch::is_aarch64_feature_detected!("rdm") {
                    use crate::filter1d::neon::filter_column_neon_u8_i32_i16_qrdm_app;
                    return Arc::new(ColumnHandlerApprox {
                        single_row: filter_column_neon_u8_i32_i16_qrdm_app,
                        multiple_rows: None,
                        kernel: kernel.to_vec(),
                    });
                }
                Arc::new(ColumnHandlerApprox {
                    single_row: filter_column_neon_u8_i32_app,
                    multiple_rows: None,
                    kernel: kernel.to_vec(),
                })
            }
        }

        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        Arc::new(ColumnHandlerApprox {
            single_row: if is_kernel_symmetric {
                filter_column_symmetric_approx
            } else {
                filter_column_approx
            },
            multiple_rows: None,
            kernel: kernel.to_vec(),
        })
    }
}

impl BuildColumnHandlerApprox<u16, u32> for u16 {
    fn build_column_handler(
        is_kernel_symmetric: bool,
        kernel: &[u32],
    ) -> Arc<dyn ResolveColumnHandlerApprox<u16> + Send + Sync> {
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        if std::arch::is_x86_feature_detected!("avx2") && is_kernel_symmetric {
            use crate::filter1d::avx::{
                filter_column_avx_symm_uq15_u16, filter_column_avx_symm_uq15_u16_x2,
            };
            return Arc::new(ColumnHandlerApprox {
                single_row: filter_column_avx_symm_uq15_u16,
                multiple_rows: Some(filter_column_avx_symm_uq15_u16_x2),
                kernel: kernel.to_vec(),
            });
        }

        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        if std::arch::is_x86_feature_detected!("sse4.1") && is_kernel_symmetric {
            use crate::filter1d::sse::filter_column_sse_symm_uq15_u16;
            return Arc::new(ColumnHandlerApprox {
                single_row: filter_column_sse_symm_uq15_u16,
                multiple_rows: None,
                kernel: kernel.to_vec(),
            });
        }

        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        if is_kernel_symmetric {
            use crate::filter1d::neon::{
                filter_column_symm_neon_uq15_u16, filter_symm_column_neon_uq15_u16_x3,
            };
            return Arc::new(ColumnHandlerApprox {
                single_row: filter_column_symm_neon_uq15_u16,
                multiple_rows: Some(filter_symm_column_neon_uq15_u16_x3),
                kernel: kernel.to_vec(),
            });
        }

        Arc::new(ColumnHandlerApprox {
            single_row: if is_kernel_symmetric {
                filter_column_symmetric_approx
            } else {
                filter_column_approx
            },
            multiple_rows: None,
            kernel: kernel.to_vec(),
        })
    }
}

default_1d_column_handler!(u8, i64);
default_1d_column_handler!(u8, u16);
default_1d_column_handler!(u8, i16);
default_1d_column_handler!(u8, u32);
default_1d_column_handler!(u8, u64);
default_1d_column_handler!(i8, i32);
default_1d_column_handler!(i8, i64);
default_1d_column_handler!(i8, i16);
default_1d_column_handler!(u16, i32);
default_1d_column_handler!(u16, i64);
default_1d_column_handler!(u16, u64);
default_1d_column_handler!(i16, i32);
default_1d_column_handler!(i16, i64);
