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
use crate::primitives::PrimitiveCast;
use crate::unsafe_slice::UnsafeSlice;

/// Half-open range of rows or columns assigned to one worker. The product
/// can exceed usize on 32-bit targets even when the image fits in memory.
#[inline]
pub(super) fn worker_bounds(len: u32, thread: usize, threads: usize) -> (usize, usize) {
    let boundary = |i: usize| (i as u64 * u64::from(len) / threads as u64) as usize;
    (boundary(thread), boundary(thread + 1))
}

pub(crate) trait StackBlurWorkingPass<T, const CN: usize>
where
    T: Copy + Default + 'static,
    f32: PrimitiveCast<T>,
{
    ///
    ///
    /// # Generics
    /// `T` - buffer type u8, u16 etc., this method expected only integral types
    /// `J` - accumulator type, i32, i64
    /// `I` - intermediate multiplication type, when sum will be adopting into higher it may overflow, use this parameter to control overflowing
    fn pass(
        &self,
        pixels: &UnsafeSlice<T>,
        stride: u32,
        width: u32,
        height: u32,
        radius: u32,
        thread: usize,
        total_threads: usize,
    );
}

#[test]
fn worker_bounds_cover_large_axes() {
    // The last boundary needs an intermediate product of exactly 2^32.
    assert_eq!(worker_bounds(1 << 26, 63, 64), (63 << 20, 1 << 26));
    assert_eq!(worker_bounds(7, 1, 3), (2, 4));
    assert_eq!(worker_bounds(1, 0, 3), (0, 0));
}
