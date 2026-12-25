/*
 * // Copyright (c) Radzivon Bartoshyk 2/2025. All rights reserved.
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
use std::error::Error;

#[derive(Debug, Copy, Clone, Ord, PartialOrd, Eq, PartialEq)]
/// Shows size mismatching
pub struct MismatchedSize {
    pub expected: usize,
    pub received: usize,
}

#[derive(Clone, Debug)]
pub enum BlurError {
    ZeroBaseSize,
    MinimumSliceSizeMismatch(MismatchedSize),
    MinimumStrideSizeMismatch(MismatchedSize),
    OddKernel(usize),
    KernelSizeMismatch(MismatchedSize),
    ImagesMustMatch,
    StrideIsNotSupported,
    FftChannelsNotSupported,
    ExceedingPointerSize,
    NegativeOrZeroSigma,
    InvalidArguments,
    FftError(String),
    /// A buffer could not be allocated, holds the requested amount of elements
    OutOfMemory(usize),
}

impl Error for BlurError {}

impl std::fmt::Display for BlurError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            BlurError::MinimumSliceSizeMismatch(size) => f.write_fmt(format_args!(
                "Minimum image slice size mismatch: expected={}, received={}",
                size.expected, size.received
            )),
            BlurError::MinimumStrideSizeMismatch(size) => f.write_fmt(format_args!(
                "Minimum stride must have size at least {} but it is {}",
                size.expected, size.received
            )),
            BlurError::ZeroBaseSize => f.write_str("Image size must not be zero"),
            BlurError::OddKernel(size) => {
                f.write_fmt(format_args!("Kernel size must be odd, but received {size}",))
            }
            BlurError::KernelSizeMismatch(size) => f.write_fmt(format_args!(
                "Kernel size mismatch: expected={}, received={}",
                size.expected, size.received
            )),
            BlurError::ImagesMustMatch => {
                f.write_str("Source and destination images must match in their dimensions")
            }
            BlurError::StrideIsNotSupported => f.write_str("Stride is not supported"),
            BlurError::FftChannelsNotSupported => f.write_str("Fft supports only planar images"),
            BlurError::ExceedingPointerSize => {
                f.write_str("Image bounds and blurring kernel/radius exceeds pointer capacity")
            }
            BlurError::NegativeOrZeroSigma => {
                f.write_str("Negative or zero sigma is not supported")
            }
            BlurError::InvalidArguments => f.write_str("Invalid arguments"),
            BlurError::FftError(msg) => f.write_str(msg),
            BlurError::OutOfMemory(len) => f.write_fmt(format_args!(
                "Failed to allocate a buffer of {len} elements"
            )),
        }
    }
}

/// `vec![value; len]` that reports a failed allocation instead of aborting.
///
/// Everything that grows with the image or with the kernel has to be allocated
/// by this function or one of its siblings below.
pub(crate) fn try_vec<T: Clone>(value: T, len: usize) -> Result<Vec<T>, BlurError> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| BlurError::OutOfMemory(len))?;
    vec.resize(len, value);
    Ok(vec)
}

/// `slice.to_vec()` that reports a failed allocation instead of aborting.
pub(crate) fn try_to_vec<T: Copy>(slice: &[T]) -> Result<Vec<T>, BlurError> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(slice.len())
        .map_err(|_| BlurError::OutOfMemory(slice.len()))?;
    vec.extend_from_slice(slice);
    Ok(vec)
}

/// `iter.collect()` that reports a failed allocation instead of aborting.
pub(crate) fn try_collect<T>(iter: impl ExactSizeIterator<Item = T>) -> Result<Vec<T>, BlurError> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(iter.len())
        .map_err(|_| BlurError::OutOfMemory(iter.len()))?;
    vec.extend(iter);
    Ok(vec)
}

/// Carries the first error out of the workers of a parallel pass, whose
/// closures have no way to return one.
#[derive(Default)]
pub(crate) struct WorkerError(std::sync::OnceLock<BlurError>);

impl WorkerError {
    /// The value of `result`, or `None` once its error is kept.
    pub(crate) fn capture<T>(&self, result: Result<T, BlurError>) -> Option<T> {
        result
            .map_err(|error| {
                // only the first error is reported
                _ = self.0.set(error);
            })
            .ok()
    }

    /// The first error captured, if there was any.
    pub(crate) fn finish(self) -> Result<(), BlurError> {
        self.0.into_inner().map_or(Ok(()), Err)
    }
}

pub(crate) fn check_slice_size<T>(
    arr: &[T],
    stride: usize,
    width: usize,
    height: usize,
    cn: usize,
) -> Result<(), BlurError> {
    if width == 0 || height == 0 {
        return Err(BlurError::ZeroBaseSize);
    }
    if arr.len() < stride * (height - 1) + width * cn {
        return Err(BlurError::MinimumSliceSizeMismatch(MismatchedSize {
            expected: stride * height,
            received: arr.len(),
        }));
    }
    if (stride) < (width * cn) {
        return Err(BlurError::MinimumStrideSizeMismatch(MismatchedSize {
            expected: width * cn,
            received: stride,
        }));
    }
    Ok(())
}

/// Length of the ring a fast gaussian pass keeps the samples it reads again
/// in, and the mask that wraps a position into it: `reach` is how many radii
/// lie between the sample that enters the window and the oldest one still
/// read, two for the fast gaussian and three for the next one.
///
/// A power of two longer than the `reach * radius` samples a pass reads
/// again, and 1024 wherever that is enough. In a shorter ring a sample is
/// overwritten before its last read, and the blur is wrong without a fault.
pub(crate) fn fast_gaussian_ring(radius: u32, reach: u64) -> (usize, i64) {
    let len = (reach * radius as u64 + 1).next_power_of_two().max(1024);
    let len = usize::try_from(len).expect("the blur's ring has to fit the address space");
    (len, len as i64 - 1)
}

/// `rows` rows of `n` elements kept by a pass, as a length. The product is
/// checked: where `usize` is 32 bits a wide image and a large radius pass it,
/// and a state shorter than the pass believes is written out of bounds.
#[inline]
pub(crate) fn state_len(n: usize, rows: usize) -> usize {
    n.checked_mul(rows)
        .expect("the blur's state has to fit the address space")
}

pub(crate) enum ScratchBuffer<T, const N: usize> {
    Stack([T; N], usize),
    Heap(Vec<T>),
}

impl<T: Default + Copy, const N: usize> ScratchBuffer<T, N> {
    pub(crate) fn new(size: usize) -> Self {
        if size <= N {
            Self::Stack([T::default(); N], size)
        } else {
            Self::Heap(vec![T::default(); size])
        }
    }

    /// As [ScratchBuffer::new], reporting a failed allocation.
    pub(crate) fn try_new(size: usize) -> Result<Self, BlurError> {
        if size <= N {
            Ok(Self::Stack([T::default(); N], size))
        } else {
            Ok(Self::Heap(try_vec(T::default(), size)?))
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Stack(buf, len) => &mut buf[..*len],
            Self::Heap(buf) => buf.as_mut_slice(),
        }
    }

    // pub(crate) fn as_slice(&self) -> &[T] {
    //     match self {
    //         Self::Stack(buf, len) => &buf[..*len],
    //         Self::Heap(buf) => buf.as_slice(),
    //     }
    // }
}

use std::fmt::Debug;

pub(crate) enum CowScratch<T: Copy + Debug + Default, const N: usize> {
    Uninit,
    Stack([T; N], usize),
    Heap(Vec<T>),
}

impl<T: Copy + Debug + Default, const N: usize> CowScratch<T, N> {
    pub(crate) const fn new() -> Self {
        Self::Uninit
    }

    pub(crate) fn is_empty(&self) -> bool {
        matches!(self, Self::Uninit)
    }

    /// Lazily initialize with a given size, no-op if already initialized
    pub(crate) fn get_or_init(&mut self, size: usize) -> Result<&mut [T], BlurError> {
        if self.is_empty() {
            *self = if size <= N {
                Self::Stack([T::default(); N], size)
            } else {
                Self::Heap(try_vec(T::default(), size)?)
            };
        }
        Ok(self.borrow_mut())
    }

    // pub(crate) fn borrow(&self) -> &[T] {
    //     match self {
    //         Self::Uninit => &[],
    //         Self::Stack(buf, len) => &buf[..*len],
    //         Self::Heap(v) => v,
    //     }
    // }

    pub(crate) fn borrow_mut(&mut self) -> &mut [T] {
        match self {
            Self::Uninit => &mut [],
            Self::Stack(buf, len) => &mut buf[..*len],
            Self::Heap(v) => v,
        }
    }
}
