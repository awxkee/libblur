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
use crate::safe_math::SafeMul;
use crate::util::{try_to_vec, try_vec};
use crate::{BlurError, FastBlurChannels, ImageSize, MismatchedSize};
use std::fmt::Debug;

pub(crate) fn check_image_size_overflow_with_stride(
    width: u32,
    height: u32,
    stride: u32,
    chan: usize,
    t_size: isize,
) -> bool {
    let Ok(w) = isize::try_from(width) else {
        return true;
    };
    let Ok(h) = isize::try_from(height) else {
        return true;
    };
    let Ok(n) = isize::try_from(chan) else {
        return true;
    };
    let Ok(stride) = isize::try_from(stride) else {
        return true;
    };

    // stride * (height - 1) + width * N
    let Some(h_minus_1) = h.checked_sub(1) else {
        return true;
    };
    let Some(lhs) = stride.checked_mul(h_minus_1) else {
        return true;
    };
    let Some(rhs) = w.checked_mul(n) else {
        return true;
    };
    lhs.checked_add(rhs)
        .and_then(|x| x.checked_mul(t_size))
        .is_none()
}

#[derive(Debug)]
pub enum BufferStore<'a, T: Copy + Debug> {
    Borrowed(&'a mut [T]),
    Owned(Vec<T>),
}

impl<T: Copy + Debug> BufferStore<'_, T> {
    #[allow(clippy::should_implement_trait)]
    pub fn borrow(&self) -> &[T] {
        match self {
            Self::Borrowed(p_ref) => p_ref,
            Self::Owned(vec) => vec,
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn borrow_mut(&mut self) -> &mut [T] {
        match self {
            Self::Borrowed(p_ref) => p_ref,
            Self::Owned(vec) => vec,
        }
    }

    /// Leaves the store as it is if the allocation fails.
    pub(crate) fn try_resize(&mut self, new_size: usize, value: T) -> Result<(), BlurError> {
        if let Self::Owned(vec) = self {
            vec.try_reserve_exact(new_size.saturating_sub(vec.len()))
                .map_err(|_| BlurError::OutOfMemory(new_size))?;
            vec.resize(new_size, value);
        }
        Ok(())
    }

    /// The samples as a vector, without a copy if the store owns one.
    #[cfg(feature = "image")]
    pub(crate) fn try_into_vec(self) -> Result<Vec<T>, BlurError> {
        match self {
            Self::Borrowed(p_ref) => try_to_vec(p_ref),
            Self::Owned(vec) => Ok(vec),
        }
    }
}

/// Row stride and total length of a tightly packed image, in elements.
fn packed_layout(width: u32, height: u32, cn: usize) -> Result<(u32, usize), BlurError> {
    let stride = u32::try_from(cn)
        .map_err(|_| BlurError::ExceedingPointerSize)?
        .safe_mul(width)?;
    let len = (stride as usize).safe_mul(height as usize)?;
    Ok((stride, len))
}

/// Immutable image store
pub struct BlurImage<'a, T: Clone + Copy + Default + Debug> {
    pub data: std::borrow::Cow<'a, [T]>,
    pub width: u32,
    pub height: u32,
    /// Image stride, items per row, might be 0
    pub stride: u32,
    pub channels: FastBlurChannels,
}

/// Mutable image store
/// If it owns vector it does auto resizing on methods that working out-of-place.
pub struct BlurImageMut<'a, T: Clone + Copy + Default + Debug> {
    pub data: BufferStore<'a, T>,
    pub width: u32,
    pub height: u32,
    /// Image stride, items per row, might be 0
    pub stride: u32,
    pub channels: FastBlurChannels,
}

impl<T: Clone + Copy + Default + Debug> Default for BlurImageMut<'_, T> {
    fn default() -> Self {
        BlurImageMut {
            data: BufferStore::Owned(Vec::new()),
            width: 0,
            height: 0,
            stride: 0,
            channels: FastBlurChannels::Plane,
        }
    }
}

impl<'a, T: Clone + Copy + Default + Debug> BlurImage<'a, T> {
    /// Allocates default image layout for given [FastBlurChannels]
    ///
    /// Returns [BlurError] if the image is too large to be allocated, where
    /// [Self::alloc] aborts or panics.
    pub fn try_alloc(
        width: u32,
        height: u32,
        channels: FastBlurChannels,
    ) -> Result<Self, BlurError> {
        let (stride, len) = packed_layout(width, height, channels.channels())?;
        Ok(Self {
            data: std::borrow::Cow::Owned(try_vec(T::default(), len)?),
            width,
            height,
            stride,
            channels,
        })
    }

    /// Allocates default image layout for given [FastBlurChannels]
    ///
    /// Aborts or panics if the image is too large, see [Self::try_alloc].
    pub fn alloc(width: u32, height: u32, channels: FastBlurChannels) -> Self {
        Self {
            data: std::borrow::Cow::Owned(vec![
                T::default();
                width as usize
                    * height as usize
                    * channels.channels()
            ]),
            width,
            height,
            stride: width * channels.channels() as u32,
            channels,
        }
    }

    /// Borrows existing data
    /// Stride will be default `width * channels.channels()`
    pub fn borrow(arr: &'a [T], width: u32, height: u32, channels: FastBlurChannels) -> Self {
        Self {
            data: std::borrow::Cow::Borrowed(arr),
            width,
            height,
            stride: width * channels.channels() as u32,
            channels,
        }
    }

    /// Deep copy immutable image to mutable
    pub fn copy_to_mut(&self, dst: &mut BlurImageMut<T>) -> Result<(), BlurError> {
        self.check_layout()?;
        dst.check_layout(Some(self))?;
        self.size_matches_mut(dst)?;
        let src_data = self.projected();
        let dst_stride = dst.row_stride() as usize;
        let dst_data = dst.projected();
        for (src, dst) in src_data
            .chunks(self.row_stride() as usize)
            .zip(dst_data.chunks_mut(dst_stride))
        {
            let src = &src[..self.width as usize * self.channels.channels()];
            let dst = &mut dst[..self.width as usize * self.channels.channels()];
            for (src, dst) in src.iter().zip(dst.iter_mut()) {
                *dst = *src;
            }
        }
        Ok(())
    }

    pub fn projected(&self) -> &[T] {
        let cn = self.channels.channels();
        let total_size =
            self.row_stride() as usize * (self.height as usize - 1) + self.width as usize * cn;
        &self.data.as_ref()[..total_size]
    }

    /// Checks if it is matches the size of the other image
    #[inline]
    pub fn size_matches(&self, other: &BlurImage<'_, T>) -> Result<(), BlurError> {
        if self.width == other.width
            && self.height == other.height
            && self.channels == other.channels
        {
            return Ok(());
        }
        Err(BlurError::ImagesMustMatch)
    }

    #[inline]
    pub fn size(&self) -> ImageSize {
        ImageSize::new(self.width as usize, self.height as usize)
    }

    /// Checks if it is matches the size of the other image
    #[inline]
    pub fn size_matches_mut(&self, other: &BlurImageMut<'_, T>) -> Result<(), BlurError> {
        if self.width == other.width
            && self.height == other.height
            && self.channels == other.channels
        {
            return Ok(());
        }
        Err(BlurError::ImagesMustMatch)
    }

    /// Checks if it is matches the size of the other image
    #[inline]
    pub fn only_size_matches_mut(&self, other: &BlurImageMut<'_, T>) -> Result<(), BlurError> {
        if self.width == other.width && self.height == other.height {
            return Ok(());
        }
        Err(BlurError::ImagesMustMatch)
    }

    /// Checks if layout matches necessary requirements by using external channels count
    pub fn check_layout_channels(&self, cn: usize) -> Result<(), BlurError> {
        if self.width == 0 || self.height == 0 {
            return Err(BlurError::ZeroBaseSize);
        }
        let data_len = self.data.as_ref().len();
        if data_len
            < self.row_stride() as usize * (self.height as usize - 1) + self.width as usize * cn
        {
            return Err(BlurError::MinimumSliceSizeMismatch(MismatchedSize {
                expected: self.row_stride() as usize * self.height as usize,
                received: data_len,
            }));
        }
        if (self.row_stride() as usize) < (self.width as usize * cn) {
            return Err(BlurError::MinimumStrideSizeMismatch(MismatchedSize {
                expected: self.width as usize * cn,
                received: self.row_stride() as usize,
            }));
        }
        Ok(())
    }

    /// Returns row stride
    #[inline]
    pub fn row_stride(&self) -> u32 {
        if self.stride == 0 {
            self.width * self.channels.channels() as u32
        } else {
            self.stride
        }
    }

    pub fn check_layout(&self) -> Result<(), BlurError> {
        if self.width == 0 || self.height == 0 {
            return Err(BlurError::ZeroBaseSize);
        }
        let cn = self.channels.channels();
        if check_image_size_overflow_with_stride(
            self.width,
            self.height,
            self.row_stride(),
            cn,
            size_of::<T>() as isize,
        ) {
            return Err(BlurError::ExceedingPointerSize);
        }
        if self.data.len()
            < self.row_stride() as usize * (self.height as usize - 1) + self.width as usize * cn
        {
            return Err(BlurError::MinimumSliceSizeMismatch(MismatchedSize {
                expected: self.row_stride() as usize * self.height as usize,
                received: self.data.len(),
            }));
        }
        if (self.row_stride() as usize) < (self.width as usize * cn) {
            return Err(BlurError::MinimumStrideSizeMismatch(MismatchedSize {
                expected: self.width as usize * cn,
                received: self.row_stride() as usize,
            }));
        }
        Ok(())
    }

    /// Deep clone as mutable image
    ///
    /// Returns [BlurError] if the copy cannot be allocated, where
    /// [Self::clone_as_mut] aborts.
    pub fn try_clone_as_mut<'f>(&self) -> Result<BlurImageMut<'f, T>, BlurError> {
        Ok(BlurImageMut {
            data: BufferStore::Owned(try_to_vec(&self.data)?),
            width: self.width,
            height: self.height,
            stride: self.stride,
            channels: self.channels,
        })
    }

    /// Deep clone as mutable image
    ///
    /// Aborts if the copy cannot be allocated, see [Self::try_clone_as_mut].
    pub fn clone_as_mut<'f>(&self) -> BlurImageMut<'f, T> {
        BlurImageMut {
            data: BufferStore::Owned(self.data.to_vec()),
            width: self.width,
            height: self.height,
            stride: self.stride,
            channels: self.channels,
        }
    }
}

impl<'a, T: Clone + Copy + Default + Debug> BlurImageMut<'a, T> {
    /// Allocates default image layout for given [FastBlurChannels]
    ///
    /// Returns [BlurError] if the image is too large to be allocated, where
    /// [Self::alloc] aborts or panics.
    pub fn try_alloc(
        width: u32,
        height: u32,
        channels: FastBlurChannels,
    ) -> Result<Self, BlurError> {
        let (stride, len) = packed_layout(width, height, channels.channels())?;
        Ok(Self {
            data: BufferStore::Owned(try_vec(T::default(), len)?),
            width,
            height,
            stride,
            channels,
        })
    }

    /// Allocates default image layout for given [FastBlurChannels]
    ///
    /// Aborts or panics if the image is too large, see [Self::try_alloc].
    pub fn alloc(width: u32, height: u32, channels: FastBlurChannels) -> Self {
        Self {
            data: BufferStore::Owned(vec![
                T::default();
                width as usize * height as usize * channels.channels()
            ]),
            width,
            height,
            stride: width * channels.channels() as u32,
            channels,
        }
    }

    /// Mutable borrows existing data
    /// Stride will be default `width * channels.channels()`
    pub fn borrow(arr: &'a mut [T], width: u32, height: u32, channels: FastBlurChannels) -> Self {
        Self {
            data: BufferStore::Borrowed(arr),
            width,
            height,
            stride: width * channels.channels() as u32,
            channels,
        }
    }

    /// Returns row stride
    #[inline]
    pub fn row_stride(&self) -> u32 {
        if self.stride == 0 {
            self.width * self.channels.channels() as u32
        } else {
            self.stride
        }
    }

    pub fn projected(&mut self) -> &mut [T] {
        self.projected_channels(self.channels.channels())
    }

    /// Like [`Self::projected`], but sizes the last row from `cn` channels.
    ///
    /// Filters generic over the channel count pass their `N` here, because
    /// `FastBlurChannels` cannot name every count (an image with 2 or 5
    /// channels is tagged `Plane`, and its stride carries the real count).
    pub(crate) fn projected_channels(&mut self, cn: usize) -> &mut [T] {
        let total_size =
            self.row_stride() as usize * (self.height as usize - 1) + self.width as usize * cn;
        &mut self.data.borrow_mut()[..total_size]
    }

    pub fn layout_test(&self) -> Result<(), BlurError> {
        if self.width == 0 || self.height == 0 {
            return Err(BlurError::ZeroBaseSize);
        }
        let cn = self.channels.channels();
        if check_image_size_overflow_with_stride(
            self.width,
            self.height,
            self.row_stride(),
            cn,
            size_of::<T>() as isize,
        ) {
            return Err(BlurError::ExceedingPointerSize);
        }
        let data_len = self.data.borrow().len();
        if data_len
            < self.row_stride() as usize * (self.height as usize - 1) + self.width as usize * cn
        {
            return Err(BlurError::MinimumSliceSizeMismatch(MismatchedSize {
                expected: self.row_stride() as usize * self.height as usize,
                received: data_len,
            }));
        }
        if (self.stride as usize) < (self.width as usize * cn) {
            return Err(BlurError::MinimumStrideSizeMismatch(MismatchedSize {
                expected: self.width as usize * cn,
                received: self.stride as usize,
            }));
        }
        Ok(())
    }

    /// Checks if layout matches necessary requirements
    #[inline]
    pub fn check_layout(&mut self, other: Option<&BlurImage<'_, T>>) -> Result<(), BlurError> {
        if let Some(other) = other
            && matches!(self.data, BufferStore::Owned(_))
        {
            return self.try_resize(other.width, other.height, other.channels);
        }
        if self.width == 0 || self.height == 0 {
            return Err(BlurError::ZeroBaseSize);
        }
        let cn = self.channels.channels();
        if check_image_size_overflow_with_stride(
            self.width,
            self.height,
            self.row_stride(),
            cn,
            size_of::<T>() as isize,
        ) {
            return Err(BlurError::ExceedingPointerSize);
        }
        let data_len = self.data.borrow().len();
        if data_len
            < self.row_stride() as usize * (self.height as usize - 1) + self.width as usize * cn
        {
            return Err(BlurError::MinimumSliceSizeMismatch(MismatchedSize {
                expected: self.row_stride() as usize * self.height as usize,
                received: data_len,
            }));
        }
        if (self.row_stride() as usize) < (self.width as usize * cn) {
            return Err(BlurError::MinimumStrideSizeMismatch(MismatchedSize {
                expected: self.width as usize * cn,
                received: self.row_stride() as usize,
            }));
        }
        Ok(())
    }

    /// Checks if layout matches necessary requirements by using external channels count
    pub fn check_layout_channels(
        &mut self,
        cn: usize,
        other: Option<&BlurImage<'_, T>>,
    ) -> Result<(), BlurError> {
        if let Some(other) = other
            && matches!(self.data, BufferStore::Owned(_))
        {
            return self.try_resize_arbitrary(other.width, other.height, cn);
        }
        if self.width == 0 || self.height == 0 {
            return Err(BlurError::ZeroBaseSize);
        }
        if check_image_size_overflow_with_stride(
            self.width,
            self.height,
            self.row_stride(),
            cn,
            size_of::<T>() as isize,
        ) {
            return Err(BlurError::ExceedingPointerSize);
        }
        let data_len = self.data.borrow().len();
        if data_len
            < self.row_stride() as usize * (self.height as usize - 1) + self.width as usize * cn
        {
            return Err(BlurError::MinimumSliceSizeMismatch(MismatchedSize {
                expected: self.row_stride() as usize * self.height as usize,
                received: data_len,
            }));
        }
        if (self.row_stride() as usize) < (self.width as usize * cn) {
            return Err(BlurError::MinimumStrideSizeMismatch(MismatchedSize {
                expected: self.width as usize * cn,
                received: self.row_stride() as usize,
            }));
        }
        Ok(())
    }

    /// Checks if it is matches the size of the other image
    #[inline]
    pub fn size_matches(&self, other: &BlurImage<'_, T>) -> Result<(), BlurError> {
        if self.width == other.width
            && self.height == other.height
            && self.channels == other.channels
        {
            return Ok(());
        }
        Err(BlurError::ImagesMustMatch)
    }

    /// Checks if it is matches the size of the other image
    #[inline]
    pub fn size_matches_mut(&self, other: &BlurImageMut<'_, T>) -> Result<(), BlurError> {
        if self.width == other.width
            && self.height == other.height
            && self.channels == other.channels
        {
            return Ok(());
        }
        Err(BlurError::ImagesMustMatch)
    }

    #[inline]
    pub fn to_immutable_ref(&self) -> BlurImage<'_, T> {
        BlurImage {
            data: std::borrow::Cow::Borrowed(self.data.borrow()),
            stride: self.row_stride(),
            width: self.width,
            height: self.height,
            channels: self.channels,
        }
    }

    /// Resizes the image, its samples are not kept in place.
    ///
    /// Panics if the image is too large, see [Self::try_resize].
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn resize(&mut self, width: u32, height: u32, channels: FastBlurChannels) {
        self.try_resize(width, height, channels)
            .expect("Failed to resize the image");
    }

    /// Resizes the image, its samples are not kept in place.
    ///
    /// Returns [BlurError] if the image is too large to be allocated, and
    /// leaves the image as it was.
    #[inline]
    pub fn try_resize(
        &mut self,
        width: u32,
        height: u32,
        channels: FastBlurChannels,
    ) -> Result<(), BlurError> {
        let (stride, len) = packed_layout(width, height, channels.channels())?;
        self.data.try_resize(len, T::default())?;
        self.height = height;
        self.width = width;
        self.channels = channels;
        self.stride = stride;
        Ok(())
    }

    /// As [Self::resize] for any count of channels.
    ///
    /// Panics if the image is too large, see [Self::try_resize_arbitrary].
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn resize_arbitrary(&mut self, width: u32, height: u32, cn: usize) {
        self.try_resize_arbitrary(width, height, cn)
            .expect("Failed to resize the image");
    }

    /// As [Self::try_resize] for any count of channels.
    #[inline]
    pub fn try_resize_arbitrary(
        &mut self,
        width: u32,
        height: u32,
        cn: usize,
    ) -> Result<(), BlurError> {
        let (stride, len) = packed_layout(width, height, cn)?;
        self.data.try_resize(len, T::default())?;
        self.height = height;
        self.width = width;
        self.channels = if cn == 4 {
            FastBlurChannels::Channels4
        } else if cn == 3 {
            FastBlurChannels::Channels3
        } else {
            FastBlurChannels::Plane
        };
        self.stride = stride;
        Ok(())
    }
}
