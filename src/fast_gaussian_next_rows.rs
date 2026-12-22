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
//! The vertical pass of the fast gaussian next, row by row.
//!
//! As [crate::fast_gaussian_rows]: the running difference, derivative and sum
//! of every column of a strip live in arrays, and each image row is read and
//! written once, left to right. Every sample goes through the arithmetic of
//! its column loop, in its order.
//!
//! Each row the pass takes in is used again one, two and three radii later, by
//! which time the image may hold something else there, so the rows are kept as
//! they were read: a ring of `3 * radius + 1` rows.
// without vector instructions only the scalar kernels are built
#![cfg_attr(
    not(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"),
        all(target_arch = "x86_64", feature = "avx")
    )),
    allow(dead_code)
)]
use crate::edge_mode::{EdgeMode, clamp_edge};
use crate::fast_gaussian_rows::{STATE_BUDGET, load4, store4};
use crate::primitives::PrimitiveCast;
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
use crate::row_simd::RowSimdLarge;
use crate::row_simd::{
    Cube, Finish, FloatSample, IntSample, Lines, RowSimd, Weight, row_pitch, tail_in_place,
    tail_read,
};
use crate::stackblur::rows::strip_len_within;
use crate::to_storage::ToStorage;
use crate::unsafe_slice::UnsafeSlice;
use num_traits::Float;
use std::marker::PhantomData;

/// The kept rows a step works with, as slots of the ring.
#[derive(Clone, Copy)]
pub(crate) struct Kept {
    /// the row at the center of the window
    center: usize,
    /// the row one radius ahead of it
    ahead: usize,
    /// the row one radius behind it
    behind: usize,
    /// where the row that enters is kept
    entering: usize,
}

/// One step down a strip.
pub(crate) struct Step<T> {
    /// the row the output goes to; null before the window reaches the image
    row: *mut T,
    /// the row that enters the window, which may be `row` itself
    src: *const T,
    kept: Kept,
}

impl<T> Clone for Step<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Step<T> {}

/// The kept rows of a step, as the rows themselves.
struct Taps<T> {
    center: *const T,
    ahead: *const T,
    behind: *const T,
    entering: *mut T,
}

impl<T> Clone for Taps<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Taps<T> {}

impl<T> Taps<T> {
    /// The rows `kept` names in a ring of rows `width` long.
    #[inline(always)]
    unsafe fn of(ring: *mut T, width: usize, kept: Kept) -> Self {
        unsafe {
            Taps {
                center: ring.add(kept.center * width),
                ahead: ring.add(kept.ahead * width),
                behind: ring.add(kept.behind * width),
                entering: ring.add(kept.entering * width),
            }
        }
    }
}

/// How far a strip has come: which of the kept rows already count.
pub(crate) const ENTER: u8 = 0;
pub(crate) const AHEAD: u8 = 1;
pub(crate) const CENTER: u8 = 2;
pub(crate) const WRITE: u8 = 3;

/// The arithmetic of one vertical pass over a strip of `n` elements.
///
/// # Safety
/// The rows given are valid for `n` elements, `n` at most what the kernel was
/// made for, and the CPU has what the kernel is compiled for.
pub(crate) trait FgnRows<T>: Sized {
    /// Bytes of state held for each element of a strip.
    fn state_per_element(radius: u32) -> usize;

    /// State for strips of up to `n` elements.
    fn new(radius: u32, n: usize) -> Self;

    /// Starts a strip.
    unsafe fn reset(&mut self, n: usize);

    /// Takes in the row of `step` before the window reaches the image: with
    /// nothing else ([ENTER]), with the row ahead ([AHEAD]), or with the
    /// center row too ([CENTER]).
    unsafe fn lead<const PHASE: u8>(&mut self, step: Step<T>, n: usize);

    /// Writes the output over the row of `step`, then takes in its source.
    unsafe fn step(&mut self, step: Step<T>, n: usize);

    /// Two steps, one after the other in every column. A kernel that holds its
    /// state in arrays goes over them once for both.
    unsafe fn step_pair(&mut self, first: Step<T>, second: Step<T>, n: usize) {
        unsafe {
            self.step(first, n);
            self.step(second, n);
        }
    }
}

/// The vertical pass over pixels `start..end` of every row, with the kernel
/// `K`.
pub(crate) fn fgn_vertical_rows<T: Copy, K: FgnRows<T>, const CN: usize>(
    bytes: &UnsafeSlice<T>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) {
    let first = start as usize * CN;
    let last = width.min(end) as usize * CN;
    if last <= first || height == 0 || radius == 0 {
        return;
    }
    let stride = stride as usize;
    let strip = strip_len_within::<T>(last - first, K::state_per_element(radius), 1, STATE_BUDGET);
    let mut kernel = K::new(radius, strip);
    let (r, h) = (radius as i64, height as i64);
    // the row read `k + 2 * radius` steps in sits in slot `k`, modulo the ring
    let ring = 3 * r + 1;
    let slot = |k: i64| (k + r).rem_euclid(ring) as usize;
    let mut x = first;
    while x < last {
        let n = strip.min(last - x);
        let step = |y: i64| {
            // by the edge rule, as the image is when the step is taken
            let src = clamp_edge!(edge_mode, y + ((3 * r) >> 1), 0i64, h);
            Step {
                row: if y >= 0 {
                    bytes.get_ptr(x + y as usize * stride)
                } else {
                    std::ptr::null_mut()
                },
                src: bytes.get_ptr(x + src * stride),
                kept: Kept {
                    center: slot(y),
                    ahead: slot(y + r),
                    behind: slot(y - r),
                    entering: slot(y + 2 * r),
                },
            }
        };
        unsafe {
            kernel.reset(n);
            for y in -3 * r..-2 * r {
                kernel.lead::<ENTER>(step(y), n);
            }
            for y in -2 * r..-r {
                kernel.lead::<AHEAD>(step(y), n);
            }
            for y in -r..0 {
                kernel.lead::<CENTER>(step(y), n);
            }
            let mut y = 0i64;
            while y + 1 < h {
                kernel.step_pair(step(y), step(y + 1), n);
                y += 2;
            }
            if y < h {
                kernel.step(step(y), n);
            }
        }
        x += n;
    }
}

/// Runs `$block` for every block of `$size` elements from `$from` to `$n`; the
/// last, partial one on copies of the rows of `$step`.
macro_rules! for_blocks {
    ($from:expr, $n:expr, $size:expr, $step:expr, |$c:ident, $row:ident, $src:ident| $block:expr) => {{
        let mut $c: usize = $from;
        while $c + $size <= $n {
            let ($row, $src) = ($step.row.wrapping_add($c), $step.src.add($c));
            $block;
            $c += $size;
        }
        if $c < $n {
            if $step.row.is_null() {
                tail_read(
                    $step.src.add($c),
                    $n - $c,
                    #[inline(always)]
                    |$src| {
                        let $row = $step.row;
                        $block
                    },
                );
            } else {
                tail_in_place(
                    $step.row.add($c),
                    $step.src.add($c),
                    $n - $c,
                    #[inline(always)]
                    |$row, $src| $block,
                );
            }
        }
    }};
}

/// The three kept rows a step reads at `c`, combined with the row that enters:
/// `3 * (center - ahead) - behind + entering` once the window is in the image.
#[inline(always)]
unsafe fn change<const PHASE: u8, T: IntSample<S>, S: RowSimd>(
    taps: Taps<T>,
    c: usize,
    entering: T::Block,
) -> T::Diff {
    unsafe {
        if PHASE == ENTER {
            return T::to_diff(entering);
        }
        let ahead = T::load(taps.ahead.add(c));
        if PHASE == AHEAD {
            // entering - 3 * ahead
            return T::diff_sub(T::diff_sub(T::diff(entering, ahead), ahead), ahead);
        }
        let mut change = T::triple(T::diff(T::load(taps.center.add(c)), ahead));
        if PHASE == WRITE {
            change = T::diff_sub(change, T::load(taps.behind.add(c)));
        }
        T::diff_add(change, entering)
    }
}

/// u8 and u16 while 32-bit sums hold.
pub(crate) struct FgnInt<T, S, F> {
    finish: F,
    width: usize,
    sums: Lines<i32>,
    ders: Lines<i32>,
    difs: Lines<i32>,
    ring: Lines<T>,
    simd: PhantomData<S>,
}

/// The state of [FgnInt] at a block, by pointers so that a block borrows
/// nothing.
struct IntAt<T, S, F> {
    finish: F,
    width: usize,
    sums: *mut i32,
    ders: *mut i32,
    difs: *mut i32,
    ring: *mut T,
    simd: PhantomData<S>,
}

impl<T, S, F: Copy> Clone for IntAt<T, S, F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, S, F: Copy> Copy for IntAt<T, S, F> {}

impl<T: IntSample<S>, S: RowSimd, F: Finish<S>> IntAt<T, S, F> {
    const BLOCK: usize = T::VECTORS * S::LANES;

    #[inline(always)]
    unsafe fn four(p: *const i32) -> [S::I32; 4] {
        unsafe { load4::<S>(p, T::VECTORS) }
    }

    #[inline(always)]
    unsafe fn put(p: *mut i32, v: [S::I32; 4]) {
        unsafe { store4::<S>(p, v, T::VECTORS) }
    }

    /// The sums, derivatives and differences of the block at `c`.
    #[inline(always)]
    unsafe fn load(self, c: usize) -> [[S::I32; 4]; 3] {
        unsafe {
            [
                Self::four(self.sums.add(c)),
                Self::four(self.ders.add(c)),
                Self::four(self.difs.add(c)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn save(self, c: usize, state: [[S::I32; 4]; 3]) {
        unsafe {
            Self::put(self.sums.add(c), state[0]);
            Self::put(self.ders.add(c), state[1]);
            Self::put(self.difs.add(c), state[2]);
        }
    }

    /// One step of the block at `c`, its state in `state`.
    #[inline(always)]
    unsafe fn advance<const PHASE: u8>(
        finish: F,
        taps: Taps<T>,
        c: usize,
        state: &mut [[S::I32; 4]; 3],
        row: *mut T,
        src: *const T,
    ) {
        unsafe {
            let [sum, der, dif] = state;
            if PHASE == WRITE {
                T::store(
                    row,
                    T::narrow([
                        finish.apply(sum[0]),
                        finish.apply(sum[1]),
                        finish.apply(sum[2]),
                        finish.apply(sum[3]),
                    ]),
                );
            }
            // after the write: the row that enters may be the one written
            let entering = T::load(src);
            let change = change::<PHASE, T, S>(taps, c, entering);
            T::store(taps.entering.add(c), entering);
            *dif = T::accumulate(*dif, change);
            for k in 0..T::VECTORS {
                der[k] = S::add_i32(der[k], dif[k]);
                sum[k] = S::add_i32(sum[k], der[k]);
            }
        }
    }

    #[inline(always)]
    unsafe fn rows<const PHASE: u8>(self, from: usize, step: Step<T>, n: usize) {
        unsafe {
            let finish = self.finish;
            let taps = Taps::of(self.ring, self.width, step.kept);
            for_blocks!(from, n, Self::BLOCK, step, |c, row, src| {
                let mut state = self.load(c);
                Self::advance::<PHASE>(finish, taps, c, &mut state, row, src);
                self.save(c, state)
            });
        }
    }

    #[inline(always)]
    unsafe fn pair(self, first: Step<T>, second: Step<T>, n: usize) {
        unsafe {
            // everything a block needs by value: the loop stores through
            // pointers, and what stays behind a reference is read again
            let finish = self.finish;
            let at = IntAt { ..self };
            let (row0, src0, row1, src1) = (first.row, first.src, second.row, second.src);
            let taps0 = Taps::of(self.ring, self.width, first.kept);
            let taps1 = Taps::of(self.ring, self.width, second.kept);
            let whole = n - n % Self::BLOCK;
            let mut c = 0usize;
            while c < whole {
                let mut state = at.load(c);
                Self::advance::<WRITE>(finish, taps0, c, &mut state, row0.add(c), src0.add(c));
                Self::advance::<WRITE>(finish, taps1, c, &mut state, row1.add(c), src1.add(c));
                at.save(c, state);
                c += Self::BLOCK;
            }
            if whole < n {
                self.rows::<WRITE>(whole, first, n);
                self.rows::<WRITE>(whole, second, n);
            }
        }
    }
}

impl<T: IntSample<S>, S: RowSimd, F: Finish<S>> FgnInt<T, S, F> {
    fn at(&mut self) -> IntAt<T, S, F> {
        IntAt {
            finish: self.finish,
            width: self.width,
            sums: self.sums.as_mut_ptr(),
            ders: self.ders.as_mut_ptr(),
            difs: self.difs.as_mut_ptr(),
            ring: self.ring.as_mut_ptr(),
            simd: PhantomData,
        }
    }
}

impl<T: IntSample<S>, S: RowSimd, F: Finish<S>> FgnRows<T> for FgnInt<T, S, F> {
    fn state_per_element(radius: u32) -> usize {
        12 + (3 * radius as usize + 1) * size_of::<T>()
    }

    fn new(radius: u32, n: usize) -> Self {
        let width = row_pitch::<T>(n, IntAt::<T, S, F>::BLOCK);
        FgnInt {
            finish: F::new(radius),
            width,
            sums: Lines::staggered(width, 1),
            ders: Lines::staggered(width, 2),
            difs: Lines::staggered(width, 3),
            ring: Lines::zeroed(crate::util::state_len(width, 3 * radius as usize + 1)),
            simd: PhantomData,
        }
    }

    unsafe fn reset(&mut self, _: usize) {
        unsafe {
            std::slice::from_raw_parts_mut(self.sums.as_mut_ptr(), self.width).fill(0);
            std::slice::from_raw_parts_mut(self.ders.as_mut_ptr(), self.width).fill(0);
            std::slice::from_raw_parts_mut(self.difs.as_mut_ptr(), self.width).fill(0);
        }
    }

    unsafe fn lead<const PHASE: u8>(&mut self, step: Step<T>, n: usize) {
        let at = self.at();
        unsafe {
            S::run(
                #[inline(always)]
                || at.rows::<PHASE>(0, step, n),
            )
        }
    }

    unsafe fn step(&mut self, step: Step<T>, n: usize) {
        let at = self.at();
        unsafe {
            S::run(
                #[inline(always)]
                || at.rows::<WRITE>(0, step, n),
            )
        }
    }

    unsafe fn step_pair(&mut self, first: Step<T>, second: Step<T>, n: usize) {
        let at = self.at();
        unsafe {
            S::run(
                #[inline(always)]
                || at.pair(first, second, n),
            )
        }
    }
}

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
/// u16 past the radius where 32-bit sums overflow: the difference is still
/// 32-bit, the derivative and the sum are 64-bit and scaled in `f64`.
pub(crate) struct FgnLarge<S> {
    scale: f64,
    width: usize,
    sums: Lines<i64>,
    ders: Lines<i64>,
    difs: Lines<i32>,
    ring: Lines<u16>,
    simd: PhantomData<S>,
}

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
struct LargeAt<S> {
    scale: f64,
    width: usize,
    sums: *mut i64,
    ders: *mut i64,
    difs: *mut i32,
    ring: *mut u16,
    simd: PhantomData<S>,
}

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
impl<S> Clone for LargeAt<S> {
    fn clone(&self) -> Self {
        *self
    }
}

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
impl<S> Copy for LargeAt<S> {}

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
/// The sums, derivatives and differences of a block of [FgnLarge].
struct LargeState<S: RowSimdLarge> {
    sum: [[S::I64; 2]; 2],
    der: [[S::I64; 2]; 2],
    dif: [S::I32; 2],
}

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
impl<S: RowSimdLarge> LargeAt<S> {
    const BLOCK: usize = 2 * S::LANES;

    #[inline(always)]
    unsafe fn load(self, c: usize) -> LargeState<S> {
        unsafe {
            let (sums, ders, difs) = (self.sums.add(c), self.ders.add(c), self.difs.add(c));
            LargeState {
                sum: [S::load_i64(sums), S::load_i64(sums.add(S::LANES))],
                der: [S::load_i64(ders), S::load_i64(ders.add(S::LANES))],
                dif: [S::load_i32(difs), S::load_i32(difs.add(S::LANES))],
            }
        }
    }

    #[inline(always)]
    unsafe fn save(self, c: usize, state: LargeState<S>) {
        unsafe {
            let (sums, ders, difs) = (self.sums.add(c), self.ders.add(c), self.difs.add(c));
            for k in 0..2 {
                S::store_i64(sums.add(k * S::LANES), state.sum[k]);
                S::store_i64(ders.add(k * S::LANES), state.der[k]);
                S::store_i32(difs.add(k * S::LANES), state.dif[k]);
            }
        }
    }

    #[inline(always)]
    unsafe fn advance<const PHASE: u8>(
        scale: f64,
        taps: Taps<u16>,
        c: usize,
        state: &mut LargeState<S>,
        row: *mut u16,
        src: *const u16,
    ) {
        unsafe {
            if PHASE == WRITE {
                S::store_u16(
                    row,
                    S::narrow_u16([
                        S::scale_i64(state.sum[0], scale),
                        S::scale_i64(state.sum[1], scale),
                    ]),
                );
            }
            // after the write: the row that enters may be the one written
            let entering = S::load_u16(src);
            let change = change::<PHASE, u16, S>(taps, c, entering);
            S::store_u16(taps.entering.add(c), entering);
            for k in 0..2 {
                state.dif[k] = S::add_i32(state.dif[k], change[k]);
                state.der[k] = S::add_i32_i64(state.der[k], state.dif[k]);
                state.sum[k] = S::add_i64(state.sum[k], state.der[k]);
            }
        }
    }

    #[inline(always)]
    unsafe fn rows<const PHASE: u8>(self, from: usize, step: Step<u16>, n: usize) {
        unsafe {
            let scale = self.scale;
            let taps = Taps::of(self.ring, self.width, step.kept);
            for_blocks!(from, n, Self::BLOCK, step, |c, row, src| {
                let mut state = self.load(c);
                Self::advance::<PHASE>(scale, taps, c, &mut state, row, src);
                self.save(c, state)
            });
        }
    }

    #[inline(always)]
    unsafe fn pair(self, first: Step<u16>, second: Step<u16>, n: usize) {
        unsafe {
            let scale = self.scale;
            let at = LargeAt { ..self };
            let (row0, src0, row1, src1) = (first.row, first.src, second.row, second.src);
            let taps0 = Taps::of(self.ring, self.width, first.kept);
            let taps1 = Taps::of(self.ring, self.width, second.kept);
            let whole = n - n % Self::BLOCK;
            let mut c = 0usize;
            while c < whole {
                let mut state = at.load(c);
                Self::advance::<WRITE>(scale, taps0, c, &mut state, row0.add(c), src0.add(c));
                Self::advance::<WRITE>(scale, taps1, c, &mut state, row1.add(c), src1.add(c));
                at.save(c, state);
                c += Self::BLOCK;
            }
            if whole < n {
                self.rows::<WRITE>(whole, first, n);
                self.rows::<WRITE>(whole, second, n);
            }
        }
    }
}

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
impl<S: RowSimdLarge> FgnLarge<S> {
    fn at(&mut self) -> LargeAt<S> {
        LargeAt {
            scale: self.scale,
            width: self.width,
            sums: self.sums.as_mut_ptr(),
            ders: self.ders.as_mut_ptr(),
            difs: self.difs.as_mut_ptr(),
            ring: self.ring.as_mut_ptr(),
            simd: PhantomData,
        }
    }
}

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
impl<S: RowSimdLarge> FgnRows<u16> for FgnLarge<S> {
    fn state_per_element(radius: u32) -> usize {
        20 + (3 * radius as usize + 1) * 2
    }

    fn new(radius: u32, n: usize) -> Self {
        let width = row_pitch::<u16>(n, LargeAt::<S>::BLOCK);
        FgnLarge {
            scale: 1.0f64 / ((radius as f64) * (radius as f64) * (radius as f64)),
            width,
            sums: Lines::staggered(width, 1),
            ders: Lines::staggered(width, 2),
            difs: Lines::staggered(width, 3),
            ring: Lines::zeroed(crate::util::state_len(width, 3 * radius as usize + 1)),
            simd: PhantomData,
        }
    }

    unsafe fn reset(&mut self, _: usize) {
        unsafe {
            std::slice::from_raw_parts_mut(self.sums.as_mut_ptr(), self.width).fill(0);
            std::slice::from_raw_parts_mut(self.ders.as_mut_ptr(), self.width).fill(0);
            std::slice::from_raw_parts_mut(self.difs.as_mut_ptr(), self.width).fill(0);
        }
    }

    unsafe fn lead<const PHASE: u8>(&mut self, step: Step<u16>, n: usize) {
        let at = self.at();
        unsafe {
            S::run(
                #[inline(always)]
                || at.rows::<PHASE>(0, step, n),
            )
        }
    }

    unsafe fn step(&mut self, step: Step<u16>, n: usize) {
        let at = self.at();
        unsafe {
            S::run(
                #[inline(always)]
                || at.rows::<WRITE>(0, step, n),
            )
        }
    }

    unsafe fn step_pair(&mut self, first: Step<u16>, second: Step<u16>, n: usize) {
        let at = self.at();
        unsafe {
            S::run(
                #[inline(always)]
                || at.pair(first, second, n),
            )
        }
    }
}

/// f32 and f16: the running values are f32, the ring keeps the samples as they
/// are. `FUSED` says whether the column loop this stands in for multiplies and
/// adds in one rounding.
pub(crate) struct FgnFloat<T, S, const FUSED: bool> {
    scale: f32,
    width: usize,
    sums: Lines<f32>,
    ders: Lines<f32>,
    difs: Lines<f32>,
    ring: Lines<T>,
    simd: PhantomData<S>,
}

struct FloatAt<T, S, const FUSED: bool> {
    scale: f32,
    width: usize,
    sums: *mut f32,
    ders: *mut f32,
    difs: *mut f32,
    ring: *mut T,
    simd: PhantomData<S>,
}

impl<T, S, const FUSED: bool> Clone for FloatAt<T, S, FUSED> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, S, const FUSED: bool> Copy for FloatAt<T, S, FUSED> {}

impl<T: FloatSample<S>, S: RowSimd, const FUSED: bool> FloatAt<T, S, FUSED> {
    /// The sum, derivative and difference of the vector at `c`.
    #[inline(always)]
    unsafe fn load(self, c: usize) -> [S::F32; 3] {
        unsafe {
            [
                S::load_f32(self.sums.add(c)),
                S::load_f32(self.ders.add(c)),
                S::load_f32(self.difs.add(c)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn save(self, c: usize, state: [S::F32; 3]) {
        unsafe {
            S::store_f32(self.sums.add(c), state[0]);
            S::store_f32(self.ders.add(c), state[1]);
            S::store_f32(self.difs.add(c), state[2]);
        }
    }

    #[inline(always)]
    unsafe fn advance<const PHASE: u8>(
        scale: f32,
        taps: Taps<T>,
        c: usize,
        state: &mut [S::F32; 3],
        row: *mut T,
        src: *const T,
    ) {
        unsafe {
            let [sum, der, dif] = state;
            if PHASE == WRITE {
                T::store(row, S::mul_f32(*sum, S::splat_f32(scale)));
            }
            let mut d = *dif;
            if PHASE == AHEAD {
                let ahead = T::load(taps.ahead.add(c));
                d = if FUSED {
                    S::fma_f32(ahead, S::splat_f32(-3.), d)
                } else {
                    S::sub_f32(d, S::mul_f32(ahead, S::splat_f32(3.)))
                };
            } else if PHASE >= CENTER {
                let t = S::sub_f32(T::load(taps.center.add(c)), T::load(taps.ahead.add(c)));
                if PHASE == WRITE {
                    let behind = T::load(taps.behind.add(c));
                    let change = if FUSED {
                        S::fma_f32(t, S::splat_f32(3.), S::neg_f32(behind))
                    } else {
                        S::sub_f32(S::mul_f32(t, S::splat_f32(3.)), behind)
                    };
                    d = S::add_f32(d, change);
                } else {
                    d = if FUSED {
                        S::fma_f32(t, S::splat_f32(3.), d)
                    } else {
                        S::add_f32(d, S::mul_f32(t, S::splat_f32(3.)))
                    };
                }
            }
            // after the write: the row that enters may be the one written
            let entering = T::load(src);
            // the samples themselves: f16 stays f16
            std::ptr::copy_nonoverlapping(src, taps.entering.add(c), S::LANES);
            *dif = S::add_f32(d, entering);
            *der = S::add_f32(*der, *dif);
            *sum = S::add_f32(*sum, *der);
        }
    }

    #[inline(always)]
    unsafe fn rows<const PHASE: u8>(self, from: usize, step: Step<T>, n: usize) {
        unsafe {
            let scale = self.scale;
            let taps = Taps::of(self.ring, self.width, step.kept);
            for_blocks!(from, n, S::LANES, step, |c, row, src| {
                let mut state = self.load(c);
                Self::advance::<PHASE>(scale, taps, c, &mut state, row, src);
                self.save(c, state)
            });
        }
    }

    #[inline(always)]
    unsafe fn pair(self, first: Step<T>, second: Step<T>, n: usize) {
        unsafe {
            let scale = self.scale;
            let at = FloatAt { ..self };
            let (row0, src0, row1, src1) = (first.row, first.src, second.row, second.src);
            let taps0 = Taps::of(self.ring, self.width, first.kept);
            let taps1 = Taps::of(self.ring, self.width, second.kept);
            let whole = n - n % S::LANES;
            let mut c = 0usize;
            while c < whole {
                let mut state = at.load(c);
                Self::advance::<WRITE>(scale, taps0, c, &mut state, row0.add(c), src0.add(c));
                Self::advance::<WRITE>(scale, taps1, c, &mut state, row1.add(c), src1.add(c));
                at.save(c, state);
                c += S::LANES;
            }
            if whole < n {
                self.rows::<WRITE>(whole, first, n);
                self.rows::<WRITE>(whole, second, n);
            }
        }
    }
}

impl<T: FloatSample<S>, S: RowSimd, const FUSED: bool> FgnFloat<T, S, FUSED> {
    fn at(&mut self) -> FloatAt<T, S, FUSED> {
        FloatAt {
            scale: self.scale,
            width: self.width,
            sums: self.sums.as_mut_ptr(),
            ders: self.ders.as_mut_ptr(),
            difs: self.difs.as_mut_ptr(),
            ring: self.ring.as_mut_ptr(),
            simd: PhantomData,
        }
    }
}

impl<T: FloatSample<S>, S: RowSimd, const FUSED: bool> FgnRows<T> for FgnFloat<T, S, FUSED> {
    fn state_per_element(radius: u32) -> usize {
        12 + (3 * radius as usize + 1) * size_of::<T>()
    }

    fn new(radius: u32, n: usize) -> Self {
        const { assert!((S::FMA || !FUSED) && (S::F16 || !T::HALF)) };
        let width = row_pitch::<T>(n, S::LANES);
        FgnFloat {
            scale: Cube::of(radius),
            width,
            sums: Lines::staggered(width, 1),
            ders: Lines::staggered(width, 2),
            difs: Lines::staggered(width, 3),
            ring: Lines::zeroed(crate::util::state_len(width, 3 * radius as usize + 1)),
            simd: PhantomData,
        }
    }

    unsafe fn reset(&mut self, _: usize) {
        unsafe {
            std::slice::from_raw_parts_mut(self.sums.as_mut_ptr(), self.width).fill(0.);
            std::slice::from_raw_parts_mut(self.ders.as_mut_ptr(), self.width).fill(0.);
            std::slice::from_raw_parts_mut(self.difs.as_mut_ptr(), self.width).fill(0.);
        }
    }

    unsafe fn lead<const PHASE: u8>(&mut self, step: Step<T>, n: usize) {
        let at = self.at();
        unsafe {
            S::run(
                #[inline(always)]
                || at.rows::<PHASE>(0, step, n),
            )
        }
    }

    unsafe fn step(&mut self, step: Step<T>, n: usize) {
        let at = self.at();
        unsafe {
            S::run(
                #[inline(always)]
                || at.rows::<WRITE>(0, step, n),
            )
        }
    }

    unsafe fn step_pair(&mut self, first: Step<T>, second: Step<T>, n: usize) {
        let at = self.at();
        unsafe {
            S::run(
                #[inline(always)]
                || at.pair(first, second, n),
            )
        }
    }
}

/// Any sample without vector instructions: running values in `J`, a sum
/// becomes a sample through the float `M`.
pub(crate) struct FgnScalar<T, J, M> {
    weight: M,
    sums: Vec<J>,
    ders: Vec<J>,
    difs: Vec<J>,
    ring: Vec<T>,
    width: usize,
}

impl<T, J, M> FgnScalar<T, J, M>
where
    T: 'static + Copy + Default + PrimitiveCast<J>,
    J: Copy
        + std::ops::Mul<Output = J>
        + std::ops::Sub<Output = J>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + PrimitiveCast<M>,
    M: Copy + std::ops::Mul<Output = M> + Float + ToStorage<T>,
    i32: PrimitiveCast<J>,
    f64: PrimitiveCast<M>,
{
    /// `row` is null while nothing is written. `src` may be `row`, so both
    /// stay pointers and the order of each element's write and read is kept.
    #[inline(always)]
    unsafe fn rows<const PHASE: u8>(&mut self, step: Step<T>, n: usize) {
        let Step { row, src, kept } = step;
        let width = self.width;
        let threes: J = 3i32.cast_();
        let ring = self.ring.as_mut_ptr();
        let (sums, ders, difs) = (
            &mut self.sums[..n],
            &mut self.ders[..n],
            &mut self.difs[..n],
        );
        for c in 0..n {
            unsafe {
                if PHASE == WRITE {
                    let sum: M = sums[c].cast_();
                    row.add(c).write((sum * self.weight).to_());
                    let center: J = ring.add(kept.center * width + c).read().cast_();
                    let ahead: J = ring.add(kept.ahead * width + c).read().cast_();
                    let behind: J = ring.add(kept.behind * width + c).read().cast_();
                    difs[c] += threes * (center - ahead) - behind;
                } else if PHASE == CENTER {
                    let center: J = ring.add(kept.center * width + c).read().cast_();
                    let ahead: J = ring.add(kept.ahead * width + c).read().cast_();
                    difs[c] += threes * (center - ahead);
                } else if PHASE == AHEAD {
                    let ahead: J = ring.add(kept.ahead * width + c).read().cast_();
                    difs[c] -= threes * ahead;
                }
                let entering = src.add(c).read();
                ring.add(kept.entering * width + c).write(entering);
                difs[c] += entering.cast_();
                ders[c] += difs[c];
                sums[c] += ders[c];
            }
        }
    }
}

impl<T, J, M> FgnRows<T> for FgnScalar<T, J, M>
where
    T: 'static + Copy + Default + PrimitiveCast<J>,
    J: Copy
        + std::ops::Mul<Output = J>
        + std::ops::Sub<Output = J>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + PrimitiveCast<M>,
    M: Copy + std::ops::Mul<Output = M> + Float + ToStorage<T>,
    i32: PrimitiveCast<J>,
    f64: PrimitiveCast<M>,
{
    fn state_per_element(radius: u32) -> usize {
        3 * size_of::<J>() + (3 * radius as usize + 1) * size_of::<T>()
    }

    fn new(radius: u32, n: usize) -> Self {
        let zero: J = 0i32.cast_();
        FgnScalar {
            weight: (1.0f64 / ((radius as f64) * (radius as f64) * (radius as f64))).cast_(),
            sums: vec![zero; n],
            ders: vec![zero; n],
            difs: vec![zero; n],
            ring: vec![T::default(); crate::util::state_len(n, 3 * radius as usize + 1)],
            width: n,
        }
    }

    unsafe fn reset(&mut self, _: usize) {
        let zero: J = 0i32.cast_();
        self.sums.fill(zero);
        self.ders.fill(zero);
        self.difs.fill(zero);
    }

    unsafe fn lead<const PHASE: u8>(&mut self, step: Step<T>, n: usize) {
        unsafe { self.rows::<PHASE>(step, n) }
    }

    unsafe fn step(&mut self, step: Step<T>, n: usize) {
        unsafe { self.rows::<WRITE>(step, n) }
    }

    unsafe fn step_pair(&mut self, first: Step<T>, second: Step<T>, n: usize) {
        let (a, b) = (first.kept, second.kept);
        // The second step keeps its row where the first has its oldest. From
        // radius 2 up no other kept row serves twice, and rows of the image
        // are the same row or lie apart: only then may the rows be borrowed as
        // slices and the two steps be taken together.
        let slots = [
            a.behind, b.behind, a.center, b.center, a.ahead, b.ahead, a.entering,
        ];
        let apart = b.entering == a.behind
            && (0..slots.len()).all(|i| slots[i + 1..].iter().all(|&other| other != slots[i]))
            && [first.src, second.src]
                .iter()
                .all(|&src| !std::ptr::eq(src, first.row) && !std::ptr::eq(src, second.row));
        if !apart {
            unsafe {
                self.step(first, n);
                self.step(second, n);
            }
            return;
        }
        let (width, ring) = (self.width, self.ring.as_mut_ptr());
        // SAFETY: the caller's rows and rows of the ring, `n` of at most
        // `width` elements each; the four written are rows of their own.
        unsafe {
            let kept = |slot: usize| std::slice::from_raw_parts(ring.add(slot * width), n);
            scalar_pair(
                std::slice::from_raw_parts_mut(first.row, n),
                std::slice::from_raw_parts(first.src, n),
                kept(a.center),
                kept(a.ahead),
                std::slice::from_raw_parts_mut(ring.add(a.entering * width), n),
                std::slice::from_raw_parts_mut(second.row, n),
                std::slice::from_raw_parts(second.src, n),
                kept(b.center),
                kept(b.ahead),
                kept(b.behind),
                std::slice::from_raw_parts_mut(ring.add(a.behind * width), n),
                &mut self.sums[..n],
                &mut self.ders[..n],
                &mut self.difs[..n],
                self.weight,
            );
        }
    }
}

/// Two steps of [FgnScalar] over rows that do not overlap: every running
/// value is read and written once for both.
///
/// Each step gives its row, the row it takes in and its kept rows; `oldest`
/// is the row behind the first step, which the second then keeps its own in.
///
/// One argument a row, and not inlined: a reference that is an argument is
/// known to the compiler not to overlap the others, and with that many rows
/// it does not vectorize the loop otherwise.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn scalar_pair<T, J, M>(
    first: &mut [T],
    first_src: &[T],
    first_center: &[T],
    first_ahead: &[T],
    first_kept: &mut [T],
    second: &mut [T],
    second_src: &[T],
    second_center: &[T],
    second_ahead: &[T],
    second_behind: &[T],
    oldest: &mut [T],
    sums: &mut [J],
    ders: &mut [J],
    difs: &mut [J],
    weight: M,
) where
    T: Copy + PrimitiveCast<J>,
    J: Copy
        + std::ops::Mul<Output = J>
        + std::ops::Sub<Output = J>
        + std::ops::AddAssign
        + PrimitiveCast<M>,
    M: Copy + std::ops::Mul<Output = M> + ToStorage<T>,
    i32: PrimitiveCast<J>,
{
    let n = sums.len();
    let (first, first_src, first_kept) = (&mut first[..n], &first_src[..n], &mut first_kept[..n]);
    let (first_center, first_ahead) = (&first_center[..n], &first_ahead[..n]);
    let (second, second_src, oldest) = (&mut second[..n], &second_src[..n], &mut oldest[..n]);
    let (second_center, second_ahead) = (&second_center[..n], &second_ahead[..n]);
    let second_behind = &second_behind[..n];
    let (ders, difs) = (&mut ders[..n], &mut difs[..n]);
    let threes: J = 3i32.cast_();
    for c in 0..n {
        let (mut sum, mut der, mut dif) = (sums[c], ders[c], difs[c]);

        let out: M = sum.cast_();
        first[c] = (out * weight).to_();
        let (center, ahead): (J, J) = (first_center[c].cast_(), first_ahead[c].cast_());
        let behind: J = oldest[c].cast_();
        dif += threes * (center - ahead) - behind;
        let entering = first_src[c];
        first_kept[c] = entering;
        dif += entering.cast_();
        der += dif;
        sum += der;

        let out: M = sum.cast_();
        second[c] = (out * weight).to_();
        let (center, ahead): (J, J) = (second_center[c].cast_(), second_ahead[c].cast_());
        let behind: J = second_behind[c].cast_();
        dif += threes * (center - ahead) - behind;
        let entering = second_src[c];
        oldest[c] = entering;
        dif += entering.cast_();
        der += dif;
        sum += der;

        sums[c] = sum;
        ders[c] = der;
        difs[c] = dif;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fast_gaussian_rows::testing::*;
    #[cfg(feature = "nightly_f16")]
    use core::f16;

    /// A column as the fast gaussian next defines it, on integers: `finish`
    /// makes a sample of a sum.
    fn int_column<T: Copy + Into<i64>>(
        col: &mut [T],
        radius: u32,
        mode: EdgeMode,
        finish: &dyn Fn(i64) -> T,
    ) {
        let (r, h) = (radius as i64, col.len());
        // what was read for row `k`, at `k + r`
        let mut read = vec![0i64; h + 3 * radius as usize];
        let at = |k: i64| (k + r) as usize;
        let (mut dif, mut der, mut sum) = (0i64, 0i64, 0i64);
        for y in -3 * r..h as i64 {
            if y >= 0 {
                col[y as usize] = finish(sum);
                dif += 3 * (read[at(y)] - read[at(y + r)]) - read[at(y - r)];
            } else if y + r >= 0 {
                dif += 3 * (read[at(y)] - read[at(y + r)]);
            } else if y + 2 * r >= 0 {
                dif -= 3 * read[at(y + r)];
            }
            let entering: i64 = col[edge(mode, y + ((3 * r) >> 1), h)].into();
            dif += entering;
            der += dif;
            sum += der;
            read[at(y + 2 * r)] = entering;
        }
    }

    /// The same on floats of type `$a`, the multiply by three and the add
    /// after it rounded together when `fused`.
    macro_rules! float_column {
        ($name:ident, $a:ty) => {
            fn $name<T: Copy>(
                col: &mut [T],
                radius: u32,
                mode: EdgeMode,
                fused: bool,
                load: &dyn Fn(T) -> $a,
                store: &dyn Fn($a) -> T,
            ) {
                let (r, h) = (radius as i64, col.len());
                let mut read = vec![0 as $a; h + 3 * radius as usize];
                let at = |k: i64| (k + r) as usize;
                // a * b + c
                let mul_add = |a: $a, b: $a, c: $a| if fused { a.mul_add(b, c) } else { a * b + c };
                let (mut dif, mut der, mut sum) = (0 as $a, 0 as $a, 0 as $a);
                for y in -3 * r..h as i64 {
                    if y >= 0 {
                        col[y as usize] = store(sum);
                        dif += mul_add(read[at(y)] - read[at(y + r)], 3., -read[at(y - r)]);
                    } else if y + r >= 0 {
                        dif = mul_add(read[at(y)] - read[at(y + r)], 3., dif);
                    } else if y + 2 * r >= 0 {
                        dif = mul_add(read[at(y + r)], -3., dif);
                    }
                    let entering = load(col[edge(mode, y + ((3 * r) >> 1), h)]);
                    dif += entering;
                    der += dif;
                    sum += der;
                    read[at(y + 2 * r)] = entering;
                }
            }
        };
    }
    float_column!(f32_column, f32);
    float_column!(f64_column, f64);

    fn unit(bits: u32) -> f32 {
        (bits >> 8) as f32 / (1u32 << 24) as f32
    }

    /// `sum as f32 * scale`, the product an `f32` as in the kernels.
    fn narrow(sum: i64, scale: f32) -> f64 {
        (sum as f32 * scale) as f64
    }

    /// `1 / radius^3` as the scalar kernels have it.
    fn wide(radius: u32) -> f64 {
        1.0f64 / ((radius as f64) * (radius as f64) * (radius as f64))
    }

    #[test]
    fn scalar_kernels_follow_the_recurrence() {
        check_pass::<u8>(
            "u8 in i32",
            &[1, 2, 9, 64, 149],
            &|v| (v >> 24) as u8,
            pass!(fgn_vertical_rows, u8, FgnScalar<u8, i32, f32>),
            &|col, r, mode| {
                int_column(col, r, mode, &|sum| {
                    half_away(narrow(sum, wide(r) as f32)).clamp(0, 255) as u8
                })
            },
        );
        check_pass::<u8>(
            "u8 in i64",
            &[150, 280],
            &|v| (v >> 24) as u8,
            pass!(fgn_vertical_rows, u8, FgnScalar<u8, i64, f64>),
            &|col, r, mode| {
                int_column(col, r, mode, &|sum| {
                    half_away(sum as f64 * wide(r)).clamp(0, 255) as u8
                })
            },
        );
        check_pass::<u16>(
            "u16 in i32",
            &[1, 3, 31],
            &|v| (v >> 16) as u16,
            pass!(fgn_vertical_rows, u16, FgnScalar<u16, i32, f32>),
            &|col, r, mode| {
                int_column(col, r, mode, &|sum| {
                    half_away(narrow(sum, wide(r) as f32)).clamp(0, 65535) as u16
                })
            },
        );
        check_pass::<u16>(
            "u16 in i64",
            &[32, 152],
            &|v| (v >> 16) as u16,
            pass!(fgn_vertical_rows, u16, FgnScalar<u16, i64, f64>),
            &|col, r, mode| {
                int_column(col, r, mode, &|sum| {
                    half_away(sum as f64 * wide(r)).clamp(0, 65535) as u16
                })
            },
        );
        check_pass::<f32>(
            "f32 in f32",
            &[1, 2, 9, 77, 149],
            &unit,
            pass!(fgn_vertical_rows, f32, FgnScalar<f32, f32, f32>),
            &|col, r, mode| f32_column(col, r, mode, false, &|v| v, &|sum| sum * wide(r) as f32),
        );
        check_pass::<f32>(
            "f32 in f64",
            &[150, 400],
            &unit,
            pass!(fgn_vertical_rows, f32, FgnScalar<f32, f64, f64>),
            &|col, r, mode| {
                f64_column(col, r, mode, false, &|v| v as f64, &|sum| {
                    (sum * wide(r)) as f32
                })
            },
        );
        #[cfg(feature = "nightly_f16")]
        {
            check_pass::<f16>(
                "f16 in f32",
                &[1, 9, 149],
                &|v| unit(v) as f16,
                pass!(fgn_vertical_rows, f16, FgnScalar<f16, f32, f32>),
                &|col, r, mode| {
                    f32_column(col, r, mode, false, &|v| v as f32, &|sum| {
                        (sum * wide(r) as f32) as f16
                    })
                },
            );
            check_pass::<f16>(
                "f16 in f64",
                &[150, 400],
                &|v| unit(v) as f16,
                pass!(fgn_vertical_rows, f16, FgnScalar<f16, f64, f64>),
                &|col, r, mode| {
                    f64_column(col, r, mode, false, &|v| v as f64, &|sum| {
                        (sum * wide(r)) as f16
                    })
                },
            );
        }
    }

    /// The integer kernels of one instruction set with one way of scaling:
    /// `$model` is that scaling of a sum for a radius, before it is clamped.
    #[allow(unused_macros)]
    macro_rules! check_ints {
        ($simd:ty, $finish:ty, $model:expr) => {{
            let model: fn(i64, u32) -> i64 = $model;
            check_pass::<u8>(
                "u8",
                &[1, 2, 9, 64, 149],
                &|v| (v >> 24) as u8,
                pass!(fgn_vertical_rows, u8, FgnInt<u8, $simd, $finish>),
                &|col, r, mode| int_column(col, r, mode, &|sum| model(sum, r).clamp(0, 255) as u8),
            );
            check_pass::<u16>(
                "u16",
                &[1, 3, 17, 31],
                &|v| (v >> 16) as u16,
                pass!(fgn_vertical_rows, u16, FgnInt<u16, $simd, $finish>),
                &|col, r, mode| {
                    int_column(col, r, mode, &|sum| model(sum, r).clamp(0, 65535) as u16)
                },
            );
        }};
    }

    /// The u16 kernel with 64-bit sums: `$model` is the scaled sum for a
    /// radius, before it is clamped.
    #[allow(unused_macros)]
    macro_rules! check_large {
        ($simd:ty, $model:expr) => {{
            let model: fn(i64, u32) -> i64 = $model;
            check_pass::<u16>(
                "u16, 64-bit sums",
                &[1, 32, 60, 152],
                &|v| (v >> 16) as u16,
                pass!(fgn_vertical_rows, u16, FgnLarge<$simd>),
                &|col, r, mode| {
                    int_column(col, r, mode, &|sum| model(sum, r).clamp(0, 65535) as u16)
                },
            )
        }};
    }

    /// `sum * scale` to the nearest integer, half to even, the product not
    /// rounded first. AVX2 has no conversion between 64-bit integers and
    /// doubles, and the one the kernel does by hand keeps the sum as a
    /// subnormal, where the multiply itself rounds to a whole number.
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    fn exact_half_even(sum: i64, scale: f64) -> i64 {
        let bits = scale.to_bits();
        // scale = mantissa / 2^shift
        let shift = (1075 - ((bits >> 52) & 0x7ff) as i32) as u32;
        let mantissa = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
        let product = sum as i128 * mantissa as i128;
        let (whole, rest) = (product >> shift, product & ((1i128 << shift) - 1));
        let half = 1i128 << (shift - 1);
        let up = rest > half || (rest == half && whole & 1 == 1);
        (whole + up as i128) as i64
    }

    #[allow(unused_macros)]
    macro_rules! check_f32 {
        ($simd:ty, $fused:literal) => {
            check_pass::<f32>(
                "f32",
                &[1, 2, 9, 77, 400],
                &unit,
                pass!(fgn_vertical_rows, f32, FgnFloat<f32, $simd, $fused>),
                &|col, r, mode| {
                    f32_column(col, r, mode, $fused, &|v| v, &|sum| sum * Cube::of(r))
                },
            )
        };
    }

    #[cfg(feature = "nightly_f16")]
    #[allow(unused_macros)]
    macro_rules! check_f16 {
        ($simd:ty) => {
            check_pass::<f16>(
                "f16",
                &[1, 2, 9, 77, 400],
                &|v| unit(v) as f16,
                pass!(fgn_vertical_rows, f16, FgnFloat<f16, $simd, false>),
                &|col, r, mode| {
                    f32_column(col, r, mode, false, &|v| v as f32, &|sum| {
                        (sum * Cube::of(r)) as f16
                    })
                },
            )
        };
    }

    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    #[test]
    fn neon_kernels_follow_the_recurrence() {
        use crate::neon::Neon;
        use crate::row_simd::Scaled;
        check_ints!(Neon, Scaled<Cube>, |sum, r| half_away(narrow(
            sum,
            Cube::of(r)
        )));
        #[cfg(feature = "rdm")]
        if std::arch::is_aarch64_feature_detected!("rdm") {
            check_ints!(Neon, crate::neon::Q31<3>, |sum, r| q31(sum, r, 3));
        }
        check_large!(Neon, |sum, r| half_away(sum as f64 * wide(r)));
        check_f32!(Neon, true);
        #[cfg(feature = "nightly_f16")]
        check_f16!(Neon);
    }

    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    #[test]
    fn sse_kernels_follow_the_recurrence() {
        use crate::row_simd::Scaled;
        use crate::sse::{Sse41, Sse41Fma};
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return;
        }
        check_ints!(Sse41, Scaled<Cube>, |sum, r| half_even(narrow(
            sum,
            Cube::of(r)
        )));
        check_f32!(Sse41, false);
        if std::arch::is_x86_feature_detected!("fma") {
            check_f32!(Sse41Fma, true);
        }
        #[cfg(feature = "nightly_f16")]
        if std::arch::is_x86_feature_detected!("f16c") {
            check_f16!(crate::sse::Sse41F16c);
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    #[test]
    fn avx_kernels_follow_the_recurrence() {
        use crate::avx::{Avx2, Avx2Fma};
        use crate::row_simd::Scaled;
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        check_ints!(Avx2, Scaled<Cube>, |sum, r| half_even(narrow(
            sum,
            Cube::of(r)
        )));
        check_large!(Avx2, |sum, r| exact_half_even(sum, wide(r)));
        check_f32!(Avx2, false);
        if std::arch::is_x86_feature_detected!("fma") {
            check_large!(Avx2Fma, |sum, r| exact_half_even(sum, wide(r)));
            check_f32!(Avx2Fma, true);
        }
    }
}
