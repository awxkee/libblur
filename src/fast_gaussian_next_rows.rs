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
use crate::fast_gaussian::FgFinish;
use crate::fast_gaussian_rows::{STATE_BUDGET, load4, store4};
use crate::primitives::PrimitiveCast;
#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
use crate::row_simd::RowSimdLarge;
use crate::row_simd::{
    Finish, FloatSample, IntSample, Lines, RowSimd, row_pitch, tail_in_place, tail_read,
};
use crate::stackblur::rows::strip_len_within;
use crate::unsafe_slice::UnsafeSlice;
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

/// What the sums of a pass start from: half of what the weights add up to
/// where `M` divides by that, which makes its division a rounding to the
/// nearest; nothing where it multiplies.
pub(crate) fn fgn_seed<T, J: 'static + Copy, M: FgFinish<T, J>>(radius: u32) -> J
where
    i32: PrimitiveCast<J>,
{
    if M::ROUNDS {
        // up to 280³ / 2
        ((radius as u64 * radius as u64 * radius as u64 / 2) as i32).cast_()
    } else {
        0i32.cast_()
    }
}

/// How far a strip has come: which of the kept rows already count.
pub(crate) const ENTER: u8 = 0;
pub(crate) const AHEAD: u8 = 1;
pub(crate) const CENTER: u8 = 2;
pub(crate) const WRITE: u8 = 3;

/// State after the first `floor(3r/2)` steps of a clamped line, in units
/// of its first sample. At step 1 the difference starts taking in one
/// sample per step, and r steps later it also starts losing three. Sum
/// these two sequences once, twice and three times for the three weights.
#[derive(Clone, Copy)]
pub(crate) struct ClampedStart {
    pub(crate) steps: usize,
    pub(crate) sum: i32,
    pub(crate) der: i32,
    pub(crate) dif: i32,
}

impl ClampedStart {
    pub(crate) fn new(r: i64, mode: EdgeMode) -> Option<Self> {
        if crate::fast_gaussian::reads_far_side(mode) {
            return None;
        }
        let n = 3 * r / 2;
        let k = n - r;
        let two = |x| x * (x + 1) / 2;
        let three = |x| x * (x + 1) * (x + 2) / 6;
        let sum = three(n) - 3 * three(k);
        // Even the largest coefficient must multiply a 24-bit f32
        // significand exactly in f64. Keep the step-by-step rounding
        // of the original recurrence beyond this bound.
        if sum >= 1 << 29 {
            return None;
        }
        Some(Self {
            steps: n as usize,
            sum: sum as i32,
            der: (two(n) - 3 * two(k)) as i32,
            dif: (n - 3 * k) as i32,
        })
    }

    /// Seed a strip and keep the repeated first row in the initial slots.
    ///
    /// # Safety
    /// The state arrays each hold at least `first.len()` elements and
    /// the ring holds `steps` rows of `pitch >= first.len()` elements.
    /// None of the arrays overlap.
    unsafe fn seed<T, J, D>(
        self,
        first: &[T],
        ring: *mut T,
        pitch: usize,
        state: (*mut J, *mut D, *mut D),
        bias: J,
    ) where
        T: PrimitiveCast<J> + PrimitiveCast<D>,
        J: 'static + Copy + std::ops::Mul<Output = J> + std::ops::AddAssign,
        D: 'static + Copy + std::ops::Mul<Output = D>,
        i32: PrimitiveCast<J> + PrimitiveCast<D>,
    {
        let (sums, ders, difs) = state;
        let (sum, der, dif): (J, D, D) = (self.sum.cast_(), self.der.cast_(), self.dif.cast_());
        unsafe {
            for y in 0..self.steps {
                std::ptr::copy_nonoverlapping(first.as_ptr(), ring.add(y * pitch), first.len());
            }
            for (c, &v) in first.iter().enumerate() {
                let sample: J = v.cast_();
                let mut initial = bias;
                initial += sample * sum;
                sums.add(c).write(initial);
                ders.add(c).write(PrimitiveCast::<D>::cast_(v) * der);
                difs.add(c).write(PrimitiveCast::<D>::cast_(v) * dif);
            }
        }
    }
}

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

    /// Starts a strip with the repeated first row already accumulated.
    unsafe fn start_clamped(&mut self, first: &[T], start: ClampedStart);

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
    // Each step advances one slot. The oldest sample is 3r slots back,
    // i.e. one slot ahead in the ring. All offsets need at most one wrap.
    let ring = 3 * radius as usize + 1;
    let wrap = |i: usize| if i >= ring { i - ring } else { i };
    // A step takes in the row `ahead` rows further down, by the edge rule.
    // Past the bottom the clamping rule makes that the last row, which the
    // last step writes. The other rules make it a row from further up, which
    // the pass has written by then: those rows are copied before a strip's
    // first write, and from `first_past` on a step takes in the row that
    // `steps_in` holds for it.
    let ahead = (3 * r) >> 1;
    let far_side = crate::fast_gaussian::reads_far_side(edge_mode);
    let clamped = ClampedStart::new(r, edge_mode);
    let first_past = (h - ahead).max(0);
    let mut steps_in: Vec<T> = Vec::new();
    let mut x = first;
    while x < last {
        let n = strip.min(last - x);
        if far_side {
            steps_in.clear();
            for y in first_past..h {
                let src = clamp_edge!(edge_mode, y + ahead, 0i64, h);
                // SAFETY: `n` elements of a row of the image inside the
                // columns that are this call's alone.
                steps_in.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(bytes.get_ptr(x + src * stride).cast_const(), n)
                });
            }
        }
        let mut cursor = clamped.map_or(0, |seed| seed.steps);
        let mut step = |y: i64| {
            let entering = cursor;
            cursor = wrap(entering + 1);
            // by the edge rule, as the image was before the pass
            let src = if far_side && y >= first_past {
                steps_in[(y - first_past) as usize * n..][..n].as_ptr()
            } else {
                let src = clamp_edge!(edge_mode, y + ahead, 0i64, h);
                bytes.get_ptr(x + src * stride).cast_const()
            };
            Step {
                row: if y >= 0 {
                    bytes.get_ptr(x + y as usize * stride)
                } else {
                    std::ptr::null_mut()
                },
                src,
                kept: Kept {
                    center: wrap(cursor + radius as usize),
                    ahead: wrap(cursor + 2 * radius as usize),
                    behind: cursor,
                    entering,
                },
            }
        };
        unsafe {
            let next = if let Some(start) = clamped {
                // The entering slots of the lead-in run from 0 to 3r - 1.
                kernel.start_clamped(std::slice::from_raw_parts(bytes.get_ptr(x), n), start);
                -3 * r + start.steps as i64
            } else {
                kernel.reset(n);
                for y in -3 * r..-2 * r {
                    kernel.lead::<ENTER>(step(y), n);
                }
                -2 * r
            };
            for y in next..-r {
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
fn change<const PHASE: u8, T: IntSample<S>, S: RowSimd>(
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

/// u8 and u16 while 32-bit sums hold. The sums start from half of what the
/// weights add up to, and `F` divides by that: see
/// [OverCube](crate::row_simd::OverCube).
pub(crate) struct FgnInt<T, S, F> {
    finish: F,
    /// what the sums start from
    half: i32,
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
    fn save(self, c: usize, state: [[S::I32; 4]; 3]) {
        unsafe {
            Self::put(self.sums.add(c), state[0]);
            Self::put(self.ders.add(c), state[1]);
            Self::put(self.difs.add(c), state[2]);
        }
    }

    /// One step of the block at `c`, its state in `state`.
    #[inline(always)]
    fn advance<const PHASE: u8>(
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
    fn rows<const PHASE: u8>(self, from: usize, step: Step<T>, n: usize) {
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
    fn pair(self, first: Step<T>, second: Step<T>, n: usize) {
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

impl<T: IntSample<S> + PrimitiveCast<i32> + PrimitiveCast<u32>, S: RowSimd, F: Finish<S>> FgnRows<T>
    for FgnInt<T, S, F>
{
    fn state_per_element(radius: u32) -> usize {
        12 + (3 * radius as usize + 1) * size_of::<T>()
    }

    fn new(radius: u32, n: usize) -> Self {
        let width = row_pitch::<T>(n, IntAt::<T, S, F>::BLOCK);
        let (finish, half) = F::with_initial(radius);
        FgnInt {
            finish,
            half,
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
            std::slice::from_raw_parts_mut(self.sums.as_mut_ptr(), self.width).fill(self.half);
            std::slice::from_raw_parts_mut(self.ders.as_mut_ptr(), self.width).fill(0);
            std::slice::from_raw_parts_mut(self.difs.as_mut_ptr(), self.width).fill(0);
        }
    }

    unsafe fn start_clamped(&mut self, first: &[T], start: ClampedStart) {
        let at = self.at();
        // An unsigned sum can already exceed i32::MAX at the first pixel.
        let state = (at.sums.cast::<u32>(), at.ders, at.difs);
        unsafe { start.seed(first, at.ring, at.width, state, self.half as u32) }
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
/// Wide sums for radii that exceed the unsigned 32-bit range. The
/// derivative is the difference of two nonnegative two-box sums, at
/// most MAX * radius² in magnitude. This fits i32 even at the public
/// limits (152 for u16 and 280 for u8).
pub(crate) struct FgnLarge<S, T = u16> {
    scale: f64,
    width: usize,
    sums: Lines<i64>,
    ders: Lines<i32>,
    difs: Lines<i32>,
    ring: Lines<T>,
    simd: PhantomData<S>,
}

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
struct LargeAt<S, T> {
    scale: f64,
    width: usize,
    sums: *mut i64,
    ders: *mut i32,
    difs: *mut i32,
    ring: *mut T,
    simd: PhantomData<S>,
}

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
impl<S, T> Clone for LargeAt<S, T> {
    fn clone(&self) -> Self {
        *self
    }
}

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
impl<S, T> Copy for LargeAt<S, T> {}

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
/// The sums, derivatives and differences of a block of [FgnLarge].
struct LargeState<S: RowSimdLarge> {
    sum: [[S::I64; 2]; 4],
    der: [S::I32; 4],
    dif: [S::I32; 4],
}

#[cfg(any(
    all(target_arch = "aarch64", feature = "neon"),
    all(target_arch = "x86_64", feature = "avx")
))]
impl<S: RowSimdLarge, T: IntSample<S>> LargeAt<S, T> {
    const BLOCK: usize = T::VECTORS * S::LANES;

    #[inline(always)]
    unsafe fn load(self, c: usize) -> LargeState<S> {
        unsafe {
            let (sums, ders, difs) = (self.sums.add(c), self.ders.add(c), self.difs.add(c));
            LargeState {
                sum: std::array::from_fn(|k| S::load_i64(sums.add((k % T::VECTORS) * S::LANES))),
                der: load4::<S>(ders, T::VECTORS),
                dif: load4::<S>(difs, T::VECTORS),
            }
        }
    }

    #[inline(always)]
    fn save(self, c: usize, state: LargeState<S>) {
        unsafe {
            let (sums, ders, difs) = (self.sums.add(c), self.ders.add(c), self.difs.add(c));
            for k in 0..T::VECTORS {
                S::store_i64(sums.add(k * S::LANES), state.sum[k]);
                S::store_i32(ders.add(k * S::LANES), state.der[k]);
                S::store_i32(difs.add(k * S::LANES), state.dif[k]);
            }
        }
    }

    #[inline(always)]
    fn advance<const PHASE: u8>(
        scale: f64,
        taps: Taps<T>,
        c: usize,
        state: &mut LargeState<S>,
        row: *mut T,
        src: *const T,
    ) {
        unsafe {
            if PHASE == WRITE {
                T::store(row, T::narrow(state.sum.map(|sum| S::div_i64(sum, scale))));
            }
            // after the write: the row that enters may be the one written
            let entering = T::load(src);
            let change = change::<PHASE, T, S>(taps, c, entering);
            T::store(taps.entering.add(c), entering);
            state.dif = T::accumulate(state.dif, change);
            for k in 0..T::VECTORS {
                state.der[k] = S::add_i32(state.der[k], state.dif[k]);
                state.sum[k] = S::add_i32_i64(state.sum[k], state.der[k]);
            }
        }
    }

    #[inline(always)]
    fn rows<const PHASE: u8>(self, from: usize, step: Step<T>, n: usize) {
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
    unsafe fn pair(self, first: Step<T>, second: Step<T>, n: usize) {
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
impl<S: RowSimdLarge, T: IntSample<S>> FgnLarge<S, T> {
    fn at(&mut self) -> LargeAt<S, T> {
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
impl<S: RowSimdLarge, T: IntSample<S> + PrimitiveCast<i64> + PrimitiveCast<i32>> FgnRows<T>
    for FgnLarge<S, T>
{
    fn state_per_element(radius: u32) -> usize {
        16 + (3 * radius as usize + 1) * size_of::<T>()
    }

    fn new(radius: u32, n: usize) -> Self {
        let width = row_pitch::<T>(n, LargeAt::<S, T>::BLOCK);
        FgnLarge {
            // a quarter of one over the weights: see `RowSimdLarge::div_i64`
            scale: 0.25f64 / ((radius as f64) * (radius as f64) * (radius as f64)),
            width,
            sums: Lines::staggered(width, 1),
            ders: Lines::staggered(width, 2),
            difs: Lines::staggered(width, 3),
            ring: Lines::zeroed(crate::util::state_len(width, 3 * radius as usize + 1)),
            simd: PhantomData,
        }
    }

    unsafe fn start_clamped(&mut self, first: &[T], start: ClampedStart) {
        let at = self.at();
        let state = (at.sums, at.ders, at.difs);
        unsafe { start.seed(first, at.ring, at.width, state, 0) }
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

/// f32 and f16: the running values are `f64`, the ring keeps the samples as
/// they are.
///
/// What a step adds to the difference is rounded, and the derivative and the
/// sum add the difference up again and again, so the error of every step
/// stays in the sum and grows with the rows gone by, faster than their
/// square. In `f32` that passes the samples themselves within a few hundred
/// rows of a small radius. In `f64` nothing is rounded at all while the
/// samples of a column are within some thirty powers of two of each other,
/// and past that the same growth starts from 2⁻⁵³ of the largest: 2e-7 of it
/// after 32768 rows at radius 2, which is the worst case, and less than a
/// tenth of that at any other radius.
pub(crate) struct FgnFloat<T, S> {
    scale: f64,
    width: usize,
    sums: Lines<f64>,
    ders: Lines<f64>,
    difs: Lines<f64>,
    ring: Lines<T>,
    simd: PhantomData<S>,
}

struct FloatAt<T, S> {
    scale: f64,
    width: usize,
    sums: *mut f64,
    ders: *mut f64,
    difs: *mut f64,
    ring: *mut T,
    simd: PhantomData<S>,
}

impl<T, S> Clone for FloatAt<T, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, S> Copy for FloatAt<T, S> {}

impl<T: FloatSample<S>, S: RowSimd> FloatAt<T, S> {
    /// `f64` values in one of the two vectors a vector of samples widens to.
    const HALF: usize = S::LANES / 2;

    #[inline(always)]
    unsafe fn two(p: *const f64) -> [S::F64; 2] {
        unsafe { [S::load_f64(p), S::load_f64(p.add(Self::HALF))] }
    }

    #[inline(always)]
    unsafe fn put(p: *mut f64, v: [S::F64; 2]) {
        unsafe {
            S::store_f64(p, v[0]);
            S::store_f64(p.add(Self::HALF), v[1]);
        }
    }

    /// The sum, derivative and difference of the vector at `c`.
    #[inline(always)]
    unsafe fn load(self, c: usize) -> [[S::F64; 2]; 3] {
        unsafe {
            [
                Self::two(self.sums.add(c)),
                Self::two(self.ders.add(c)),
                Self::two(self.difs.add(c)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn save(self, c: usize, state: [[S::F64; 2]; 3]) {
        unsafe {
            Self::put(self.sums.add(c), state[0]);
            Self::put(self.ders.add(c), state[1]);
            Self::put(self.difs.add(c), state[2]);
        }
    }

    #[inline(always)]
    unsafe fn advance<const PHASE: u8>(
        scale: f64,
        taps: Taps<T>,
        c: usize,
        state: &mut [[S::F64; 2]; 3],
        row: *mut T,
        src: *const T,
    ) {
        unsafe {
            let [sum, der, dif] = state;
            if PHASE == WRITE {
                let scale = S::splat_f64(scale);
                T::store(
                    row,
                    S::narrow_f64([S::mul_f64(sum[0], scale), S::mul_f64(sum[1], scale)]),
                );
            }
            // after the write: the row that enters may be the one written
            let mut change = S::widen_f32(T::load(src));
            // the samples themselves: f16 stays f16
            std::ptr::copy_nonoverlapping(src, taps.entering.add(c), S::LANES);
            // everything a step brings, added up before it joins the running
            // difference: its terms are samples
            let three = S::splat_f64(3.);
            if PHASE == AHEAD {
                let ahead = S::widen_f32(T::load(taps.ahead.add(c)));
                for k in 0..2 {
                    change[k] = S::sub_f64(change[k], S::mul_f64(ahead[k], three));
                }
            } else if PHASE >= CENTER {
                let center = S::widen_f32(T::load(taps.center.add(c)));
                let ahead = S::widen_f32(T::load(taps.ahead.add(c)));
                for k in 0..2 {
                    let t = S::mul_f64(S::sub_f64(center[k], ahead[k]), three);
                    change[k] = S::add_f64(change[k], t);
                }
                if PHASE == WRITE {
                    let behind = S::widen_f32(T::load(taps.behind.add(c)));
                    for k in 0..2 {
                        change[k] = S::sub_f64(change[k], behind[k]);
                    }
                }
            }
            for k in 0..2 {
                dif[k] = S::add_f64(dif[k], change[k]);
                der[k] = S::add_f64(der[k], dif[k]);
                sum[k] = S::add_f64(sum[k], der[k]);
            }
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

impl<T: FloatSample<S>, S: RowSimd> FgnFloat<T, S> {
    fn at(&mut self) -> FloatAt<T, S> {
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

impl<T: FloatSample<S> + PrimitiveCast<f64>, S: RowSimd> FgnRows<T> for FgnFloat<T, S> {
    fn state_per_element(radius: u32) -> usize {
        24 + (3 * radius as usize + 1) * size_of::<T>()
    }

    fn new(radius: u32, n: usize) -> Self {
        const { assert!(S::F16 || !T::HALF) };
        let width = row_pitch::<T>(n, S::LANES);
        FgnFloat {
            scale: 1f64 / (radius as f64 * radius as f64 * radius as f64),
            width,
            sums: Lines::staggered(width, 1),
            ders: Lines::staggered(width, 2),
            difs: Lines::staggered(width, 3),
            ring: Lines::zeroed(crate::util::state_len(width, 3 * radius as usize + 1)),
            simd: PhantomData,
        }
    }

    unsafe fn start_clamped(&mut self, first: &[T], start: ClampedStart) {
        let at = self.at();
        let state = (at.sums, at.ders, at.difs);
        unsafe { start.seed(first, at.ring, at.width, state, 0.) }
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

/// The horizontal pass over float samples, with `f64` running values as
/// [FgnFloat] has them and for the same reason.
///
/// A vector holds a pixel of each of a few rows, or one sample of each of
/// `S::LANES` rows of a plane, and `G` vectors go side by side: a pixel
/// waits for the one before it in its row, and rows do not wait for each
/// other. Only for a CPU with the instructions of `S`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fgn_horizontal_float<T, S, const CN: usize, const G: usize>(
    bytes: &UnsafeSlice<T>,
    stride: u32,
    width: u32,
    height: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) where
    T: FloatSample<S>,
    S: RowSimd,
{
    const { assert!(S::F16 || !T::HALF) };
    const { assert!(CN >= 1 && CN <= 4 && S::LANES <= 8 && G >= 1 && G <= 2) };
    let end = height.min(end);
    if start >= end || width == 0 {
        return;
    }
    // SAFETY: the rows `start..end` are this call's alone, and the caller
    // has checked the CPU
    unsafe {
        S::run(
            #[inline(always)]
            || float_rows::<T, S, CN, G>(bytes, stride, width, radius, start, end, edge_mode),
        )
    }
}

/// # Safety
/// Rows `start..end` of `width` pixels are in `bytes` and nothing else reads
/// or writes them meanwhile; as [RowSimd].
#[inline(always)]
fn float_rows<T, S, const CN: usize, const G: usize>(
    bytes: &UnsafeSlice<T>,
    stride: u32,
    width: u32,
    radius: u32,
    start: u32,
    end: u32,
    edge_mode: EdgeMode,
) where
    T: FloatSample<S>,
    S: RowSimd,
{
    // three channels take four lanes
    let lanes = if CN == 3 { 4 } else { CN };
    let rows_in_vector = S::LANES / lanes;
    let half = S::LANES / 2;
    // Pair RGB rows to use just three widened vectors. For each pair,
    // group 0 carries [R0, G0, B0, B1] and group 1 packs [R1, G1] into
    // its low half. Its high half contributes no output or ring stores.
    let paired = CN == 3 && G == 2;
    let (r, w) = (radius as i64, width as i64);
    let row_len = width as usize * CN;
    // what entered the window, as `f64`, until three radii later
    let ring = (3 * radius as usize + 1).next_power_of_two();
    let mask = ring as i64 - 1;
    let clamped = ClampedStart::new(r, edge_mode);
    let place = S::LANES * G;
    let mut kept = vec![0f64; crate::util::state_len(ring, place)];
    let kept = kept.as_mut_ptr();
    let cube = radius as f64 * radius as f64 * radius as f64;
    unsafe {
        let scale = S::splat_f64(1f64 / cube);
        let three = S::splat_f64(3.);
        let zero = S::splat_f64(0.);
        let mut y = start as usize;
        while y < end as usize {
            // Past the last row the last one again: it is blurred in more
            // than one lane, to the same values.
            let rows: [*mut T; 16] = std::array::from_fn(|k| {
                bytes.get_ptr((y + k).min(end as usize - 1) * stride as usize)
            });
            let mut sums = [[zero; 2]; G];
            let (mut ders, mut difs) = (sums, sums);
            // One step of the group at `x`, the pixel that enters at sample
            // `next` of its row.
            macro_rules! step {
                ($x:expr, $next:expr) => {{
                    let x: i64 = $x;
                    if x >= 0 {
                        for g in 0..G {
                            let mut samples = [T::default(); 8];
                            let sum =
                                [S::mul_f64(sums[g][0], scale), S::mul_f64(sums[g][1], scale)];
                            T::store(samples.as_mut_ptr(), S::narrow_f64(sum));
                            for j in 0..rows_in_vector {
                                let at = x as usize * CN;
                                if paired && g == 0 {
                                    std::ptr::copy_nonoverlapping(
                                        samples.as_ptr().add(j * 4),
                                        rows[2 * j].add(at),
                                        3,
                                    );
                                    rows[2 * j + 1].add(at + 2).write(samples[j * 4 + 3]);
                                } else if paired {
                                    std::ptr::copy_nonoverlapping(
                                        samples.as_ptr().add(j * 2),
                                        rows[2 * j + 1].add(at),
                                        2,
                                    );
                                } else {
                                    std::ptr::copy_nonoverlapping(
                                        samples.as_ptr().add(j * lanes),
                                        rows[g * rows_in_vector + j].add(at),
                                        CN,
                                    );
                                }
                            }
                        }
                    }
                    let next: usize = $next;
                    // Unpaired RGB can read the next sample as a spare
                    // lane, except at the end of a row.
                    let wide = next + lanes <= row_len;
                    let center = kept.add((x & mask) as usize * place);
                    let ahead = kept.add(((x + r) & mask) as usize * place);
                    let behind = kept.add(((x - r) & mask) as usize * place);
                    let entering = kept.add(((x + 2 * r) & mask) as usize * place);
                    for g in 0..G {
                        let mut samples = [T::default(); 8];
                        for j in 0..rows_in_vector {
                            let to = samples.as_mut_ptr();
                            if paired && g == 0 {
                                std::ptr::copy_nonoverlapping(
                                    rows[2 * j].add(next),
                                    to.add(j * 4),
                                    3,
                                );
                                to.add(j * 4 + 3)
                                    .write(rows[2 * j + 1].add(next + 2).read());
                            } else if paired {
                                std::ptr::copy_nonoverlapping(
                                    rows[2 * j + 1].add(next),
                                    to.add(j * 2),
                                    2,
                                );
                            } else {
                                let from = rows[g * rows_in_vector + j].add(next);
                                let to = to.add(j * lanes);
                                if wide {
                                    std::ptr::copy_nonoverlapping(from, to, lanes);
                                } else {
                                    std::ptr::copy_nonoverlapping(from, to, CN);
                                }
                            }
                        }
                        // widened before anything is done with them: what a
                        // step brings is then exact
                        let pixel = S::widen_f32(T::load(samples.as_ptr()));
                        let at = g * S::LANES;
                        let mut change = pixel;
                        if x >= -2 * r {
                            let ahead = [
                                S::load_f64(ahead.add(at)),
                                S::load_f64(ahead.add(at + half)),
                            ];
                            if x >= -r {
                                let center = [
                                    S::load_f64(center.add(at)),
                                    S::load_f64(center.add(at + half)),
                                ];
                                for k in 0..2 {
                                    let t = S::mul_f64(S::sub_f64(center[k], ahead[k]), three);
                                    change[k] = S::add_f64(change[k], t);
                                }
                                if x >= 0 {
                                    change[0] = S::sub_f64(change[0], S::load_f64(behind.add(at)));
                                    change[1] =
                                        S::sub_f64(change[1], S::load_f64(behind.add(at + half)));
                                }
                            } else {
                                for k in 0..2 {
                                    change[k] = S::sub_f64(change[k], S::mul_f64(ahead[k], three));
                                }
                            }
                        }
                        S::store_f64(entering.add(at), pixel[0]);
                        if !paired || g == 0 {
                            S::store_f64(entering.add(at + half), pixel[1]);
                        }
                        for k in 0..2 {
                            difs[g][k] = S::add_f64(difs[g][k], change[k]);
                            ders[g][k] = S::add_f64(ders[g][k], difs[g][k]);
                            sums[g][k] = S::add_f64(sums[g][k], ders[g][k]);
                        }
                    }
                }};
            }
            // The pixel that enters is by the edge rule, as the row is when
            // it is taken in: at the row's end that may be a pixel this pass
            // has written. Only the steps before the row and the last ones
            // of it ask the rule; in a loop with the others, what the rule
            // computes would be computed at every step.
            let ahead = 3 * r / 2;
            let plain = (w - ahead).max(0);
            let mut first = -3 * r;
            if let Some(start) = clamped {
                // The first step puts the first sample in all three
                // accumulators, and in slot -r of the ring.
                step!(-3 * r, 0);
                let sum = S::splat_f64(start.sum as f64);
                let der = S::splat_f64(start.der as f64);
                let dif = S::splat_f64(start.dif as f64);
                for g in 0..G {
                    for k in 0..2 {
                        let v = sums[g][k];
                        sums[g][k] = S::mul_f64(v, sum);
                        ders[g][k] = S::mul_f64(v, der);
                        difs[g][k] = S::mul_f64(v, dif);
                    }
                }
                let src = kept.add((-r & mask) as usize * place);
                for i in 1..start.steps as i64 {
                    std::ptr::copy_nonoverlapping(
                        src,
                        kept.add(((i - r) & mask) as usize * place),
                        place,
                    );
                }
                first += start.steps as i64;
            }
            for x in first..0 {
                step!(x, clamp_edge!(edge_mode, x + ahead, 0, w) * CN);
            }
            for x in 0..plain {
                step!(x, (x + ahead) as usize * CN);
            }
            for x in plain..w {
                step!(x, clamp_edge!(edge_mode, x + ahead, 0, w) * CN);
            }
            y += rows_in_vector * G;
        }
    }
}

/// Any sample without vector instructions: running values in `J`, a sum
/// becomes a sample as `M` has it, see [FgFinish].
pub(crate) struct FgnScalar<T, J, M> {
    weight: M,
    /// what the sums start from
    seed: J,
    sums: Vec<J>,
    ders: Vec<J>,
    difs: Vec<J>,
    ring: Vec<T>,
    width: usize,
}

impl<T, J, M> FgnScalar<T, J, M>
where
    T: 'static + Copy + Default + PrimitiveCast<J>,
    J: 'static
        + Copy
        + std::ops::Mul<Output = J>
        + std::ops::Sub<Output = J>
        + std::ops::AddAssign
        + std::ops::SubAssign,
    M: FgFinish<T, J>,
    i32: PrimitiveCast<J>,
{
    /// `row` is null while nothing is written. `src` may be `row`, so both
    /// stay pointers and the order of each element's write and read is kept.
    #[inline(always)]
    fn rows<const PHASE: u8>(&mut self, step: Step<T>, n: usize) {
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
                    row.add(c).write(self.weight.apply(sums[c]));
                }
                // after the write: the row that enters may be the one written
                let entering = src.add(c).read();
                // Everything a step brings, added up in the order the vector
                // kernels have, before it joins the running difference: for
                // floats the order is part of the result.
                let mut change: J = entering.cast_();
                if PHASE >= CENTER {
                    let center: J = ring.add(kept.center * width + c).read().cast_();
                    let ahead: J = ring.add(kept.ahead * width + c).read().cast_();
                    change += threes * (center - ahead);
                    if PHASE == WRITE {
                        let behind: J = ring.add(kept.behind * width + c).read().cast_();
                        change -= behind;
                    }
                } else if PHASE == AHEAD {
                    let ahead: J = ring.add(kept.ahead * width + c).read().cast_();
                    change -= threes * ahead;
                }
                ring.add(kept.entering * width + c).write(entering);
                difs[c] += change;
                ders[c] += difs[c];
                sums[c] += ders[c];
            }
        }
    }
}

impl<T, J, M> FgnRows<T> for FgnScalar<T, J, M>
where
    T: 'static + Copy + Default + PrimitiveCast<J>,
    J: 'static
        + Copy
        + std::ops::Mul<Output = J>
        + std::ops::Sub<Output = J>
        + std::ops::AddAssign
        + std::ops::SubAssign,
    M: FgFinish<T, J>,
    i32: PrimitiveCast<J>,
{
    fn state_per_element(radius: u32) -> usize {
        3 * size_of::<J>() + (3 * radius as usize + 1) * size_of::<T>()
    }

    fn new(radius: u32, n: usize) -> Self {
        let zero: J = 0i32.cast_();
        let weights = radius as u64 * radius as u64 * radius as u64;
        FgnScalar {
            weight: M::over(weights),
            seed: fgn_seed::<T, J, M>(radius),
            sums: vec![zero; n],
            ders: vec![zero; n],
            difs: vec![zero; n],
            ring: vec![T::default(); crate::util::state_len(n, 3 * radius as usize + 1)],
            width: n,
        }
    }

    unsafe fn reset(&mut self, _: usize) {
        let zero: J = 0i32.cast_();
        self.sums.fill(self.seed);
        self.ders.fill(zero);
        self.difs.fill(zero);
    }

    unsafe fn start_clamped(&mut self, first: &[T], start: ClampedStart) {
        unsafe {
            start.seed(
                first,
                self.ring.as_mut_ptr(),
                self.width,
                (
                    self.sums.as_mut_ptr(),
                    self.ders.as_mut_ptr(),
                    self.difs.as_mut_ptr(),
                ),
                self.seed,
            );
        }
    }

    unsafe fn lead<const PHASE: u8>(&mut self, step: Step<T>, n: usize) {
        self.rows::<PHASE>(step, n)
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
    J: 'static + Copy + std::ops::Mul<Output = J> + std::ops::Sub<Output = J> + std::ops::AddAssign,
    M: FgFinish<T, J>,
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

        first[c] = weight.apply(sum);
        let (center, ahead): (J, J) = (first_center[c].cast_(), first_ahead[c].cast_());
        let behind: J = oldest[c].cast_();
        dif += threes * (center - ahead) - behind;
        let entering = first_src[c];
        first_kept[c] = entering;
        dif += entering.cast_();
        der += dif;
        sum += der;

        second[c] = weight.apply(sum);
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
    use crate::reciprocal::{Reciprocal, WideReciprocal};
    #[cfg(feature = "nightly_f16")]
    use core::f16;

    #[test]
    fn clamped_start_matches_repeated_first_sample() {
        for r in 1..=1023 {
            let start = ClampedStart::new(r, EdgeMode::Clamp).unwrap();
            let (mut dif, mut der, mut sum) = (0i32, 0i32, 0i32);
            for step in 0..3 * r / 2 {
                dif += if step < r { 1 } else { -2 };
                der += dif;
                sum += der;
            }
            assert_eq!(start.steps, (3 * r / 2) as usize);
            assert_eq!(
                (start.dif, start.der, start.sum),
                (dif, der, sum),
                "radius {r}"
            );
        }
        assert!(ClampedStart::new(1024, EdgeMode::Clamp).is_none());
        assert!(ClampedStart::new(65535, EdgeMode::Constant).is_none());
        for mode in [EdgeMode::Wrap, EdgeMode::Reflect, EdgeMode::Reflect101] {
            assert!(ClampedStart::new(77, mode).is_none());
        }
    }

    /// A column as the fast gaussian next defines it, on integers: `finish`
    /// makes a sample of a sum, which starts from half of the weights' sum.
    fn int_column<T: Copy + Into<i64>>(
        col: &mut [T],
        radius: u32,
        mode: EdgeMode,
        finish: &dyn Fn(i64) -> T,
    ) {
        let (r, h) = (radius as i64, col.len());
        // the column before the pass: every row by the edge rule is one of it
        let before = col.to_vec();
        // what was read for row `k`, at `k + r`
        let mut read = vec![0i64; h + 3 * radius as usize];
        let at = |k: i64| (k + r) as usize;
        let (mut dif, mut der, mut sum) = (0i64, 0i64, (r * r * r) >> 1);
        for y in -3 * r..h as i64 {
            if y >= 0 {
                col[y as usize] = finish(sum);
                dif += 3 * (read[at(y)] - read[at(y + r)]) - read[at(y - r)];
            } else if y + r >= 0 {
                dif += 3 * (read[at(y)] - read[at(y + r)]);
            } else if y + 2 * r >= 0 {
                dif -= 3 * read[at(y + r)];
            }
            let entering: i64 = before[edge(mode, y + ((3 * r) >> 1), h)].into();
            dif += entering;
            der += dif;
            sum += der;
            read[at(y + 2 * r)] = entering;
        }
    }

    /// The same on floats, the running values `f64` and what a step brings
    /// added up in the order every kernel has: `load` reads a sample, `store`
    /// makes one of a sum.
    fn float_column<T: Copy>(
        col: &mut [T],
        radius: u32,
        mode: EdgeMode,
        load: &dyn Fn(T) -> f64,
        store: &dyn Fn(f64) -> T,
    ) {
        let (r, h) = (radius as i64, col.len());
        let before = col.to_vec();
        let mut read = vec![0f64; h + 3 * radius as usize];
        let at = |k: i64| (k + r) as usize;
        let scale = 1f64 / (radius as f64 * radius as f64 * radius as f64);
        let (mut dif, mut der, mut sum) = (0f64, 0f64, 0f64);
        for y in -3 * r..h as i64 {
            let entering = load(before[edge(mode, y + ((3 * r) >> 1), h)]);
            let mut change = entering;
            if y >= 0 {
                col[y as usize] = store(sum * scale);
                change = (change + (read[at(y)] - read[at(y + r)]) * 3.) - read[at(y - r)];
            } else if y + r >= 0 {
                change += (read[at(y)] - read[at(y + r)]) * 3.;
            } else if y + 2 * r >= 0 {
                change -= read[at(y + r)] * 3.;
            }
            dif += change;
            der += dif;
            sum += der;
            read[at(y + 2 * r)] = entering;
        }
    }

    fn unit(bits: u32) -> f32 {
        (bits >> 8) as f32 / (1u32 << 24) as f32
    }

    /// A float with every bit of its mantissa in use and a magnitude between
    /// 2⁻¹² and 1: what a step brings is then rounded, as it is for the
    /// samples of an image.
    fn ragged(bits: u32) -> f32 {
        let mantissa = 1. + (bits >> 9) as f32 / (1u32 << 23) as f32;
        mantissa * 0.5f32.powi(1 + (bits & 0xff) as i32 % 12)
    }

    /// A sum that started from half of `radius³`, over `radius³` and rounded
    /// down: the nearest sample, a half going up.
    fn exact(sum: i64, radius: u32) -> i64 {
        sum / (radius as i64 * radius as i64 * radius as i64)
    }

    #[test]
    fn scalar_kernels_follow_the_recurrence() {
        check_pass::<u8>(
            "u8 in i32",
            &[2, 3, 9, 64, 149, 203],
            &|v| (v >> 24) as u8,
            pass!(fgn_vertical_rows, u8, FgnScalar<u8, i32, Reciprocal>),
            &|col, r, mode| int_column(col, r, mode, &|sum| exact(sum, r) as u8),
        );
        check_pass::<u8>(
            "u8 in i64",
            &[150, 280],
            &|v| (v >> 24) as u8,
            pass!(fgn_vertical_rows, u8, FgnScalar<u8, i64, WideReciprocal>),
            &|col, r, mode| int_column(col, r, mode, &|sum| exact(sum, r) as u8),
        );
        check_pass::<u16>(
            "u16 in i32",
            &[2, 3, 17, 31, 32],
            &|v| (v >> 16) as u16,
            pass!(fgn_vertical_rows, u16, FgnScalar<u16, i32, Reciprocal>),
            &|col, r, mode| int_column(col, r, mode, &|sum| exact(sum, r) as u16),
        );
        check_pass::<u16>(
            "u16 in i64",
            &[32, 77, 152],
            &|v| (v >> 16) as u16,
            pass!(fgn_vertical_rows, u16, FgnScalar<u16, i64, WideReciprocal>),
            &|col, r, mode| int_column(col, r, mode, &|sum| exact(sum, r) as u16),
        );
        for (name, sample) in [
            ("f32", &unit as &dyn Fn(u32) -> f32),
            ("f32, ragged", &ragged),
        ] {
            check_pass::<f32>(
                name,
                &[2, 9, 77, 150, 400],
                sample,
                pass!(fgn_vertical_rows, f32, FgnScalar<f32, f64, f64>),
                &|col, r, mode| float_column(col, r, mode, &|v| v as f64, &|v| v as f32),
            );
        }
        #[cfg(feature = "nightly_f16")]
        check_pass::<f16>(
            "f16",
            &[2, 9, 150, 400],
            &|v| unit(v) as f16,
            pass!(fgn_vertical_rows, f16, FgnScalar<f16, f64, f64>),
            &|col, r, mode| float_column(col, r, mode, &|v| v as f64, &|v| v as f16),
        );
    }

    /// The integer kernels of one instruction set, each with every form of
    /// the division that the set has at the radius, and the u16 kernel with
    /// 64-bit sums where there is one.
    #[allow(unused_macros)]
    macro_rules! check_ints {
        ($simd:ty) => {{
            use crate::reciprocal::{FULL, SHORT, SHORT_UNSHIFTED};
            use crate::row_simd::OverCube;
            macro_rules! with_form {
                ($name:literal, $t:ty, $max:literal, $form:ident, $radii:expr, $shift:literal) => {
                    for radius in $radii {
                        let by = OverCube::<$max, $form>::divider(radius);
                        if <$simd as RowSimd>::divides_by(&by, $form) {
                            check_pass::<$t>(
                                concat!($name, ", ", stringify!($form)),
                                &[radius],
                                &|v| (v >> $shift) as $t,
                                pass!(
                                    fgn_vertical_rows,
                                    $t,
                                    FgnInt<$t, $simd, OverCube<$max, $form>>
                                ),
                                &|col, r, mode| {
                                    int_column(col, r, mode, &|sum| exact(sum, r) as $t)
                                },
                            );
                        }
                    }
                };
            }
            let radii8 = [2, 3, 5, 9, 27, 28, 64, 101, 128, 149, 203];
            let radii16 = [2, 3, 4, 5, 9, 17, 30, 31, 32];
            with_form!("u8", u8, 255, FULL, radii8, 24);
            with_form!("u8", u8, 255, SHORT, radii8, 24);
            with_form!("u8", u8, 255, SHORT_UNSHIFTED, radii8, 24);
            with_form!("u16", u16, 65535, FULL, radii16, 16);
            with_form!("u16", u16, 65535, SHORT, radii16, 16);
            with_form!("u16", u16, 65535, SHORT_UNSHIFTED, radii16, 16);
        }};
    }

    /// The kernels with 64-bit sums.
    #[allow(unused_macros)]
    macro_rules! check_large {
        ($simd:ty) => {{
            check_pass::<u8>(
                "u8, 64-bit sums",
                &[257, 279, 280],
                &|v| (v >> 24) as u8,
                pass!(fgn_vertical_rows, u8, FgnLarge<$simd, u8>),
                &|col, r, mode| int_column(col, r, mode, &|sum| exact(sum, r) as u8),
            );
            check_pass::<u16>(
                "u16, 64-bit sums",
                &[32, 33, 60, 77, 151, 152],
                &|v| (v >> 16) as u16,
                pass!(fgn_vertical_rows, u16, FgnLarge<$simd>),
                &|col, r, mode| int_column(col, r, mode, &|sum| exact(sum, r) as u16),
            )
        }};
    }

    #[allow(unused_macros)]
    macro_rules! check_f32 {
        ($simd:ty) => {
            for (name, sample) in [("f32", &unit as &dyn Fn(u32) -> f32), ("f32, ragged", &ragged)]
            {
                check_pass::<f32>(
                    name,
                    &[2, 9, 77, 400],
                    sample,
                    pass!(fgn_vertical_rows, f32, FgnFloat<f32, $simd>),
                    &|col, r, mode| float_column(col, r, mode, &|v| v as f64, &|v| v as f32),
                );
            }
        };
    }

    /// A vector of f16 is made of the sums as `f32`: a sum is rounded twice.
    #[cfg(feature = "nightly_f16")]
    #[allow(unused_macros)]
    macro_rules! check_f16 {
        ($simd:ty) => {
            check_pass::<f16>(
                "f16",
                &[2, 9, 77, 400],
                &|v| unit(v) as f16,
                pass!(fgn_vertical_rows, f16, FgnFloat<f16, $simd>),
                &|col, r, mode| float_column(col, r, mode, &|v| v as f64, &|v| v as f32 as f16),
            )
        };
    }

    /// The horizontal float pass of `$simd` with `$g` vectors side by side,
    /// against the column model on every channel of every row: rows of every
    /// count that leaves some lanes of a vector without a row of their own,
    /// widths around the window, and a part of the rows only.
    #[allow(unused_macros)]
    macro_rules! check_float_rows {
        ($t:ty, $simd:ty, $g:literal, $sample:expr, $store:expr) => {{
            let mut seed = 0x9E37_79B9_7F4A_7C15u64;
            let mut noise = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 32) as u32
            };
            for radius in [2u32, 3, 9, 77, 400] {
                for (width, height) in [(1usize, 1usize), (2, 3), (5, 7), (37, 9), (300, 17), (41, 33)] {
                    for cn in [1usize, 3, 4] {
                        let stride = width * cn + 3;
                        let image: Vec<$t> =
                            (0..stride * height).map(|_| $sample(noise())).collect();
                        // the rules that read nothing from the far side:
                        // for the others the end of a row is blurred again
                        for mode in [EdgeMode::Clamp, EdgeMode::Constant] {
                            for (start, end) in [(0, height), (height / 3, height - height / 4)] {
                                let mut blurred = image.clone();
                                let bytes = UnsafeSlice::new(&mut blurred);
                                let (s, w, h) = (stride as u32, width as u32, height as u32);
                                let (from, to) = (start as u32, end as u32);
                                match cn {
                                    1 => fgn_horizontal_float::<$t, $simd, 1, $g>(
                                        &bytes, s, w, h, radius, from, to, mode,
                                    ),
                                    3 => fgn_horizontal_float::<$t, $simd, 3, $g>(
                                        &bytes, s, w, h, radius, from, to, mode,
                                    ),
                                    _ => fgn_horizontal_float::<$t, $simd, 4, $g>(
                                        &bytes, s, w, h, radius, from, to, mode,
                                    ),
                                }
                                let mut expected = image.clone();
                                for y in start..end {
                                    for c in 0..cn {
                                        let mut line: Vec<$t> = (0..width)
                                            .map(|x| image[y * stride + x * cn + c])
                                            .collect();
                                        float_column(&mut line, radius, mode, &|v| v as f64, $store);
                                        for (x, v) in line.iter().enumerate() {
                                            expected[y * stride + x * cn + c] = *v;
                                        }
                                    }
                                }
                                if let Some(i) = (0..expected.len())
                                    .find(|&i| blurred[i].to_bits() != expected[i].to_bits())
                                {
                                    panic!(
                                        "radius {radius}, {width}x{height}, {cn} channels, \
                                         {mode:?}, rows {start}..{end}: element {} of row {} is \
                                         {:?}, not {:?}",
                                        i % stride,
                                        i / stride,
                                        blurred[i],
                                        expected[i]
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }};
    }

    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    #[test]
    fn neon_kernels_follow_the_recurrence() {
        use crate::neon::Neon;
        check_ints!(Neon);
        check_large!(Neon);
        check_f32!(Neon);
        check_float_rows!(f32, Neon, 1, unit, &|v| v as f32);
        check_float_rows!(f32, Neon, 2, ragged, &|v| v as f32);
        #[cfg(feature = "nightly_f16")]
        {
            check_f16!(Neon);
            check_float_rows!(f16, Neon, 2, |v| unit(v) as f16, &|v| v as f32 as f16);
        }
    }

    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    #[test]
    fn sse_kernels_follow_the_recurrence() {
        use crate::sse::Sse41;
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return;
        }
        check_ints!(Sse41);
        check_f32!(Sse41);
        check_float_rows!(f32, Sse41, 1, unit, &|v| v as f32);
        check_float_rows!(f32, Sse41, 2, ragged, &|v| v as f32);
        #[cfg(feature = "nightly_f16")]
        if std::arch::is_x86_feature_detected!("f16c") {
            use crate::sse::Sse41F16c;
            check_f16!(Sse41F16c);
            check_float_rows!(f16, Sse41F16c, 2, |v| unit(v) as f16, &|v| v as f32 as f16);
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    #[test]
    fn avx_kernels_follow_the_recurrence() {
        use crate::avx::{Avx2, Avx2Fma};
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        check_ints!(Avx2);
        check_large!(Avx2);
        check_f32!(Avx2);
        check_float_rows!(f32, Avx2, 1, ragged, &|v| v as f32);
        check_float_rows!(f32, Avx2, 2, unit, &|v| v as f32);
        if std::arch::is_x86_feature_detected!("fma") {
            check_large!(Avx2Fma);
        }
    }
}
