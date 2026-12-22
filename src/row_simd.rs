/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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
//! The vector operations the row-by-row vertical passes are written in.
//!
//! A vertical pass that walks one column down the image touches a new cache
//! line on every step. The row-by-row passes keep the running state of every
//! column of a strip in arrays instead and read and write each image row once,
//! left to right. Their arithmetic is the same on every instruction set, so it
//! is written once over [RowSimd] and compiled for each.
// without vector instructions only the scalar kernels are built
#![cfg_attr(
    not(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
        all(target_arch = "x86_64", feature = "avx")
    )),
    allow(dead_code)
)]
#[cfg(feature = "nightly_f16")]
use core::f16;
use std::marker::PhantomData;

/// Zeroed storage for plain numbers that starts on a cache line, so that a
/// 32-byte load or store of the state never straddles two lines.
pub(crate) struct Lines<T> {
    lines: Vec<CacheLine>,
    /// cache lines left unused at the start
    skip: usize,
    of: PhantomData<T>,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct CacheLine([u8; 64]);

/// Cache lines between the starts of the arrays of one kernel, and what a row
/// of kept rows is moved by when rows would land on top of each other. Odd,
/// so that its multiples go through every set of a cache before they repeat.
const STAGGER: usize = 17;

impl<T: Copy> Lines<T> {
    /// Room for `len` values, all zero. `T` is an integer or a float.
    pub(crate) fn zeroed(len: usize) -> Self {
        Self::staggered(len, 0)
    }

    /// As [Lines::zeroed], for the `order`-th array of a kernel. A pass reads
    /// all its arrays at the same index, and big allocations all start on a
    /// page, which would put every one of those reads in the same set of the
    /// cache: each array starts a little further into its page instead.
    pub(crate) fn staggered(len: usize, order: usize) -> Self {
        const { assert!(align_of::<T>() <= 64 && size_of::<T>() <= 64) };
        let skip = order * STAGGER;
        Lines {
            lines: vec![
                CacheLine([0; 64]);
                skip + crate::util::state_len(len, size_of::<T>()).div_ceil(64)
            ],
            skip,
            of: PhantomData,
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    pub(crate) fn as_ptr(&self) -> *const T {
        unsafe { self.lines.as_ptr().add(self.skip).cast() }
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        unsafe { self.lines.as_mut_ptr().add(self.skip).cast() }
    }
}

/// Elements in a row of kept rows for a strip of `n`: whole blocks, and not a
/// length that puts the same index of every row in the same set of the cache,
/// as rows a multiple of half a page long would.
pub(crate) fn row_pitch<T>(n: usize, block: usize) -> usize {
    const PAGE: usize = 4096;
    const NEAR: usize = 192;
    let pitch = n.next_multiple_of(block);
    let bytes = pitch * size_of::<T>();
    let past = (bytes + NEAR) % (PAGE / 2);
    if bytes >= PAGE / 2 - NEAR && past <= 2 * NEAR {
        pitch + (STAGGER * 64).div_ceil(block * size_of::<T>()) * block
    } else {
        pitch
    }
}

/// The most elements a block of any instruction set holds.
pub(crate) const WIDEST_BLOCK: usize = 32;

/// Vectors of one instruction set. A vector of bytes widens to two vectors of
/// 16-bit and four of 32-bit values; a vector of `u16` to two of 32-bit.
///
/// The order of the widened values is the implementation's own; narrowing
/// undoes it, and everything in between works lane by lane.
///
/// # Safety
/// Every function needs the CPU to have the instruction set, and pointers
/// valid for one vector.
pub(crate) trait RowSimd: Copy + 'static {
    /// 32-bit values in a vector.
    const LANES: usize;
    /// Whether [RowSimd::fma_f32] may be used.
    const FMA: bool;
    /// Whether the f16 loads and stores may be used.
    const F16: bool;
    type U8: Copy;
    type U16: Copy;
    type I16: Copy;
    type I32: Copy;
    type F32: Copy;

    /// Runs `f` compiled for the instruction set, so that the operations
    /// inline into it.
    ///
    /// They only do if `f` itself is inlined into the function that enables
    /// the instruction set, which the compiler does not do on its own for a
    /// closure the size of a kernel: pass it as `#[inline(always)] || ...`,
    /// and likewise every closure used inside it. Left out, the output is the
    /// same and every operation is a call.
    unsafe fn run<R>(f: impl FnOnce() -> R) -> R;

    unsafe fn load_u8(p: *const u8) -> Self::U8;
    unsafe fn store_u8(p: *mut u8, v: Self::U8);
    /// Saturates to `0..=255`.
    unsafe fn narrow_u8(v: [Self::I32; 4]) -> Self::U8;

    unsafe fn load_i16(p: *const i16) -> Self::I16;
    unsafe fn store_i16(p: *mut i16, v: Self::I16);
    unsafe fn add_i16(a: Self::I16, b: Self::I16) -> Self::I16;
    unsafe fn widen_u8_i16(v: Self::U8) -> [Self::I16; 2];
    /// `a - b`.
    unsafe fn diff_u8(a: Self::U8, b: Self::U8) -> [Self::I16; 2];
    /// `acc + v`, wrapping.
    unsafe fn add_u8_i16(acc: [Self::I16; 2], v: Self::U8) -> [Self::I16; 2];
    /// `acc - v`, wrapping.
    unsafe fn sub_u8_i16(acc: [Self::I16; 2], v: Self::U8) -> [Self::I16; 2];
    /// `acc - 2 * v`, wrapping.
    unsafe fn sub_2u8_i16(acc: [Self::I16; 2], v: Self::U8) -> [Self::I16; 2];
    /// `acc + v` with `v` sign-extended.
    unsafe fn add_i16_i32(acc: [Self::I32; 4], v: [Self::I16; 2]) -> [Self::I32; 4];

    unsafe fn load_u16(p: *const u16) -> Self::U16;
    unsafe fn store_u16(p: *mut u16, v: Self::U16);
    unsafe fn widen_u16(v: Self::U16) -> [Self::I32; 2];
    /// `a - b`.
    unsafe fn diff_u16(a: Self::U16, b: Self::U16) -> [Self::I32; 2];
    /// `acc + v`, wrapping.
    unsafe fn add_u16_i32(acc: [Self::I32; 2], v: Self::U16) -> [Self::I32; 2];
    /// `acc - v`, wrapping.
    unsafe fn sub_u16_i32(acc: [Self::I32; 2], v: Self::U16) -> [Self::I32; 2];
    /// Saturates to `0..=65535`.
    unsafe fn narrow_u16(v: [Self::I32; 2]) -> Self::U16;

    unsafe fn load_i32(p: *const i32) -> Self::I32;
    unsafe fn store_i32(p: *mut i32, v: Self::I32);
    unsafe fn add_i32(a: Self::I32, b: Self::I32) -> Self::I32;
    /// `v as f32 * scale`, rounded as the instruction set's column loops
    /// round it: half away from zero on NEON, half to even on x86.
    unsafe fn scale_i32(v: Self::I32, scale: f32) -> Self::I32;
    /// `v as f32 * scale` with the fraction dropped, as a cast drops it.
    unsafe fn trunc_scale_i32(v: Self::I32, scale: f32) -> Self::I32;
    /// `v * n`, wrapping.
    unsafe fn mul_i32_n(v: Self::I32, n: i32) -> Self::I32;

    unsafe fn load_f32(p: *const f32) -> Self::F32;
    unsafe fn store_f32(p: *mut f32, v: Self::F32);
    unsafe fn splat_f32(v: f32) -> Self::F32;
    unsafe fn add_f32(a: Self::F32, b: Self::F32) -> Self::F32;
    unsafe fn sub_f32(a: Self::F32, b: Self::F32) -> Self::F32;
    unsafe fn mul_f32(a: Self::F32, b: Self::F32) -> Self::F32;
    unsafe fn neg_f32(a: Self::F32) -> Self::F32;
    /// `a * b + c`, rounded once. Only where the instruction set has it.
    unsafe fn fma_f32(a: Self::F32, b: Self::F32, c: Self::F32) -> Self::F32;

    #[cfg(feature = "nightly_f16")]
    unsafe fn load_f16(p: *const f16) -> Self::F32;
    #[cfg(feature = "nightly_f16")]
    unsafe fn store_f16(p: *mut f16, v: Self::F32);
}

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
/// 64-bit sums, for the radii where 32 bits overflow.
///
/// # Safety
/// As [RowSimd].
pub(crate) trait RowSimdLarge: RowSimd {
    type I64: Copy;

    /// As many values as a 32-bit vector holds.
    unsafe fn load_i64(p: *const i64) -> [Self::I64; 2];
    unsafe fn store_i64(p: *mut i64, v: [Self::I64; 2]);
    unsafe fn add_i64(a: [Self::I64; 2], b: [Self::I64; 2]) -> [Self::I64; 2];
    /// `acc + v` with `v` sign-extended.
    unsafe fn add_i32_i64(acc: [Self::I64; 2], v: Self::I32) -> [Self::I64; 2];
    /// `v as f64 * scale` as the instruction set's column loop rounds and
    /// narrows it.
    unsafe fn scale_i64(v: [Self::I64; 2], scale: f64) -> Self::I32;
}

/// An integer sample: how a block of them is read and written, and how the
/// few samples a step combines are added up before they join a 32-bit sum.
pub(crate) trait IntSample<S: RowSimd>: Copy + Default + 'static {
    /// 32-bit vectors a block widens to; the rest of the four repeat them.
    const VECTORS: usize;
    type Block: Copy;
    /// A block of sums of up to eight samples, signs mixed, in the narrowest
    /// lanes that hold them.
    type Diff: Copy;

    unsafe fn load(p: *const Self) -> Self::Block;
    unsafe fn store(p: *mut Self, v: Self::Block);
    /// Saturates to the range of the sample.
    unsafe fn narrow(v: [S::I32; 4]) -> Self::Block;

    unsafe fn to_diff(v: Self::Block) -> Self::Diff;
    /// `a - b`.
    unsafe fn diff(a: Self::Block, b: Self::Block) -> Self::Diff;
    unsafe fn diff_add(d: Self::Diff, v: Self::Block) -> Self::Diff;
    unsafe fn diff_sub(d: Self::Diff, v: Self::Block) -> Self::Diff;
    /// `3 * d`.
    unsafe fn triple(d: Self::Diff) -> Self::Diff;
    /// `acc + d`, wrapping.
    unsafe fn accumulate(acc: [S::I32; 4], d: Self::Diff) -> [S::I32; 4];
}

impl<S: RowSimd> IntSample<S> for u8 {
    const VECTORS: usize = 4;
    type Block = S::U8;
    type Diff = [S::I16; 2];

    #[inline(always)]
    unsafe fn load(p: *const u8) -> S::U8 {
        unsafe { S::load_u8(p) }
    }

    #[inline(always)]
    unsafe fn store(p: *mut u8, v: S::U8) {
        unsafe { S::store_u8(p, v) }
    }

    #[inline(always)]
    unsafe fn narrow(v: [S::I32; 4]) -> S::U8 {
        unsafe { S::narrow_u8(v) }
    }

    #[inline(always)]
    unsafe fn to_diff(v: S::U8) -> [S::I16; 2] {
        unsafe { S::widen_u8_i16(v) }
    }

    #[inline(always)]
    unsafe fn diff(a: S::U8, b: S::U8) -> [S::I16; 2] {
        unsafe { S::diff_u8(a, b) }
    }

    #[inline(always)]
    unsafe fn diff_add(d: [S::I16; 2], v: S::U8) -> [S::I16; 2] {
        unsafe { S::add_u8_i16(d, v) }
    }

    #[inline(always)]
    unsafe fn diff_sub(d: [S::I16; 2], v: S::U8) -> [S::I16; 2] {
        unsafe { S::sub_u8_i16(d, v) }
    }

    #[inline(always)]
    unsafe fn triple(d: [S::I16; 2]) -> [S::I16; 2] {
        unsafe {
            [
                S::add_i16(S::add_i16(d[0], d[0]), d[0]),
                S::add_i16(S::add_i16(d[1], d[1]), d[1]),
            ]
        }
    }

    #[inline(always)]
    unsafe fn accumulate(acc: [S::I32; 4], d: [S::I16; 2]) -> [S::I32; 4] {
        unsafe { S::add_i16_i32(acc, d) }
    }
}

impl<S: RowSimd> IntSample<S> for u16 {
    const VECTORS: usize = 2;
    type Block = S::U16;
    type Diff = [S::I32; 2];

    #[inline(always)]
    unsafe fn load(p: *const u16) -> S::U16 {
        unsafe { S::load_u16(p) }
    }

    #[inline(always)]
    unsafe fn store(p: *mut u16, v: S::U16) {
        unsafe { S::store_u16(p, v) }
    }

    #[inline(always)]
    unsafe fn narrow(v: [S::I32; 4]) -> S::U16 {
        unsafe { S::narrow_u16([v[0], v[1]]) }
    }

    #[inline(always)]
    unsafe fn to_diff(v: S::U16) -> [S::I32; 2] {
        unsafe { S::widen_u16(v) }
    }

    #[inline(always)]
    unsafe fn diff(a: S::U16, b: S::U16) -> [S::I32; 2] {
        unsafe { S::diff_u16(a, b) }
    }

    #[inline(always)]
    unsafe fn diff_add(d: [S::I32; 2], v: S::U16) -> [S::I32; 2] {
        unsafe { S::add_u16_i32(d, v) }
    }

    #[inline(always)]
    unsafe fn diff_sub(d: [S::I32; 2], v: S::U16) -> [S::I32; 2] {
        unsafe { S::sub_u16_i32(d, v) }
    }

    #[inline(always)]
    unsafe fn triple(d: [S::I32; 2]) -> [S::I32; 2] {
        unsafe {
            [
                S::add_i32(S::add_i32(d[0], d[0]), d[0]),
                S::add_i32(S::add_i32(d[1], d[1]), d[1]),
            ]
        }
    }

    #[inline(always)]
    unsafe fn accumulate(acc: [S::I32; 4], d: [S::I32; 2]) -> [S::I32; 4] {
        unsafe {
            [
                S::add_i32(acc[0], d[0]),
                S::add_i32(acc[1], d[1]),
                acc[2],
                acc[3],
            ]
        }
    }
}

/// A float sample: how a vector of them is read as `f32` and written back.
pub(crate) trait FloatSample<S: RowSimd>: Copy + Default + 'static {
    /// Whether the sample is f16.
    const HALF: bool;

    unsafe fn load(p: *const Self) -> S::F32;
    unsafe fn store(p: *mut Self, v: S::F32);
}

impl<S: RowSimd> FloatSample<S> for f32 {
    const HALF: bool = false;

    #[inline(always)]
    unsafe fn load(p: *const f32) -> S::F32 {
        unsafe { S::load_f32(p) }
    }

    #[inline(always)]
    unsafe fn store(p: *mut f32, v: S::F32) {
        unsafe { S::store_f32(p, v) }
    }
}

#[cfg(feature = "nightly_f16")]
impl<S: RowSimd> FloatSample<S> for f16 {
    const HALF: bool = true;

    #[inline(always)]
    unsafe fn load(p: *const f16) -> S::F32 {
        unsafe { S::load_f16(p) }
    }

    #[inline(always)]
    unsafe fn store(p: *mut f16, v: S::F32) {
        unsafe { S::store_f16(p, v) }
    }
}

/// How an integer sum becomes a sample value.
pub(crate) trait Finish<S: RowSimd>: Copy + 'static {
    fn new(radius: u32) -> Self;
    /// # Safety
    /// As [RowSimd].
    unsafe fn apply(self, sum: S::I32) -> S::I32;
}

/// The reciprocal of a filter's weight, computed the way one of the column
/// loops computes it: the last bit depends on it.
pub(crate) trait Weight: Copy + 'static {
    fn of(radius: u32) -> f32;
}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
/// `1 / radius^2` in `f64`, then rounded.
#[derive(Clone, Copy)]
pub(crate) struct SquareWide;

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
impl Weight for SquareWide {
    fn of(radius: u32) -> f32 {
        (1f64 / (radius as f64 * radius as f64)) as f32
    }
}

/// `1 / radius^2` in `f32`.
#[derive(Clone, Copy)]
pub(crate) struct Square;

impl Weight for Square {
    fn of(radius: u32) -> f32 {
        1f32 / (radius as f32 * radius as f32)
    }
}

/// `1 / radius^3` in `f32`.
#[derive(Clone, Copy)]
pub(crate) struct Cube;

impl Weight for Cube {
    fn of(radius: u32) -> f32 {
        1.0f32 / ((radius as f32) * (radius as f32) * (radius as f32))
    }
}

/// A float multiply by the weight `W`, rounded by the instruction set.
#[derive(Clone, Copy)]
pub(crate) struct Scaled<W> {
    scale: f32,
    weight: PhantomData<W>,
}

impl<S: RowSimd, W: Weight> Finish<S> for Scaled<W> {
    fn new(radius: u32) -> Self {
        Scaled {
            scale: W::of(radius),
            weight: PhantomData,
        }
    }

    #[inline(always)]
    unsafe fn apply(self, sum: S::I32) -> S::I32 {
        unsafe { S::scale_i32(sum, self.scale) }
    }
}

/// Calls `block` with the last, partial block of a row copied out to full
/// blocks, and copies the `rem` elements of the result back. When `src` is
/// `row` itself the block reads what it has just written, as it would in place.
///
/// # Safety
/// `row` and `src` are valid for `rem` elements, `rem` under [WIDEST_BLOCK].
#[inline(always)]
pub(crate) unsafe fn tail_in_place<T: Copy + Default>(
    row: *mut T,
    src: *const T,
    rem: usize,
    block: impl FnOnce(*mut T, *const T),
) {
    unsafe {
        let mut current = [T::default(); WIDEST_BLOCK];
        let mut entering = [T::default(); WIDEST_BLOCK];
        // one pointer for every use of the copy: borrowing the array again
        // would end the pointer the block still reads through
        let current = current.as_mut_ptr();
        std::ptr::copy_nonoverlapping(row, current, rem);
        let entering = if std::ptr::eq(src, row) {
            current.cast_const()
        } else {
            std::ptr::copy_nonoverlapping(src, entering.as_mut_ptr(), rem);
            entering.as_ptr()
        };
        block(current, entering);
        std::ptr::copy_nonoverlapping(current.cast_const(), row, rem);
    }
}

/// Calls `block` with the last, partial block of a row copied out to a full
/// block.
///
/// # Safety
/// `src` is valid for `rem` elements, `rem` under [WIDEST_BLOCK].
#[inline(always)]
pub(crate) unsafe fn tail_read<T: Copy + Default>(
    src: *const T,
    rem: usize,
    block: impl FnOnce(*const T),
) {
    unsafe {
        let mut entering = [T::default(); WIDEST_BLOCK];
        std::ptr::copy_nonoverlapping(src, entering.as_mut_ptr(), rem);
        block(entering.as_ptr());
    }
}
