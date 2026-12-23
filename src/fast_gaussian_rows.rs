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
//! The vertical pass of the fast gaussian and the horizontal edge handling
//! shared by both fast gaussian filters.
//!
//! The column loops walk one column down the whole image: a new cache line on
//! every step, each line fetched again for every column. Here the running
//! difference and sum of every column of a strip live in arrays, and each
//! image row is read and written once, left to right. Columns never mix, so
//! every sample goes through the arithmetic of its column loop, in its order.
//!
//! Writing row `y` needs rows `y - radius`, `y` and `y + radius`. The last two
//! are still in the image; the first has been overwritten, so the rows a strip
//! overwrites are kept for `radius` steps. Wrap and reflection also keep
//! original rows needed when the entering sample crosses the bottom edge.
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
use crate::fast_gaussian::{FgFinish, InitialValue};
use crate::primitives::PrimitiveCast;
use crate::row_simd::{
    Finish, FloatSample, IntSample, Lines, RowSimd, Square, Weight, row_pitch, tail_in_place,
    tail_read,
};
use crate::stackblur::rows::strip_len_within;
use crate::unsafe_slice::UnsafeSlice;
use std::marker::PhantomData;

/// The samples that enter a group of rows once a horizontal pass reaches
/// the right edge. Copy just these samples before the first write, so the
/// pass can keep going without blurring the end of each row a second time.
pub(crate) struct HorizontalTail<const CN: usize> {
    mode: EdgeMode,
    width: i64,
    ahead: i64,
    first: i64,
    indices: Vec<usize>,
    saved: Vec<[u8; CN]>,
}

/// One pixel from each of `R` rows at a time, either in the image or in the
/// copy of the original samples made by [HorizontalTail::rows].
pub(crate) struct HorizontalRows<'a, const CN: usize, const R: usize> {
    row: *const u8,
    stride: usize,
    tail: &'a HorizontalTail<CN>,
}

impl<const CN: usize> HorizontalTail<CN> {
    pub(crate) fn new(width: u32, ahead: u32, mode: EdgeMode, rows: usize) -> Self {
        let (width, ahead) = (width as i64, ahead as i64);
        // Include the last in-bounds pixel. A wide RGB load must stop one
        // pixel early, and a wide store must not overwrite an entering byte.
        let first = if ahead >= 2 {
            (width - ahead - 1).max(0)
        } else {
            0
        };
        let indices: Vec<usize> = if crate::fast_gaussian::reads_far_side(mode) {
            (first..width)
                .map(|x| clamp_edge!(mode, x + ahead, 0i64, width) * CN)
                .collect()
        } else {
            Vec::new()
        };
        let saved = vec![[0; CN]; rows * indices.len()];
        Self {
            mode,
            width,
            ahead,
            first,
            indices,
            saved,
        }
    }

    /// # Safety
    /// The pass owns `R` rows of `width` pixels starting at row `y`.
    /// The returned pointers are valid while this group is being processed.
    pub(crate) unsafe fn rows<const R: usize>(
        &mut self,
        bytes: &UnsafeSlice<u8>,
        stride: u32,
        y: u32,
    ) -> HorizontalRows<'_, CN, R> {
        let stride = stride as usize;
        let row = bytes.get_ptr(y as usize * stride).cast_const();
        let pitch = self.indices.len();
        if pitch != 0 {
            for (k, out) in self.saved[..R * pitch].chunks_exact_mut(pitch).enumerate() {
                let src = unsafe { row.add(k * stride) };
                for (px, &i) in out.iter_mut().zip(&self.indices) {
                    // Every index is a complete pixel chosen by clamp_edge.
                    *px = unsafe { src.add(i).cast::<[u8; CN]>().read() };
                }
            }
        }
        HorizontalRows {
            row,
            stride,
            tail: self,
        }
    }
}

impl<const CN: usize, const R: usize> HorizontalRows<'_, CN, R> {
    /// The first step without a full, wide read inside the row.
    #[inline(always)]
    pub(crate) fn first_tail(&self) -> i64 {
        self.tail.first
    }

    #[inline(always)]
    fn pixel(&self, p: usize) -> [*const u8; R] {
        std::array::from_fn(|k| self.row.wrapping_add(k * self.stride + p * CN))
    }

    /// The entering pixel at step x in the interior.
    #[inline(always)]
    pub(crate) fn interior(&self, x: i64) -> [*const u8; R] {
        self.pixel((x + self.tail.ahead) as usize)
    }

    /// The entering pixel at step x, and whether it permits a wide RGB load.
    #[inline(always)]
    pub(crate) fn edge(&self, x: i64) -> ([*const u8; R], bool) {
        let tail = self.tail;
        if x < tail.first {
            let p = clamp_edge!(tail.mode, x + tail.ahead, 0i64, tail.width);
            (self.pixel(p), p + 1 < tail.width as usize)
        } else if tail.indices.is_empty() {
            // Clamped. The last pixel is written last.
            (self.pixel(tail.width as usize - 1), false)
        } else {
            let index = (x - tail.first) as usize;
            let rows = std::array::from_fn(|k| {
                tail.saved
                    .as_ptr()
                    .wrapping_add(k * tail.indices.len() + index)
                    .cast()
            });
            (rows, false)
        }
    }
}

/// The arithmetic of one vertical pass over a strip of `n` elements.
///
/// # Safety
/// The rows given are valid for `n` elements, `n` at most what the kernel was
/// made for, and the CPU has what the kernel is compiled for.
pub(crate) trait FgRows<T>: Sized {
    /// Bytes of state held for each element of a strip.
    fn state_per_element(radius: u32) -> usize;

    /// State for strips of up to `n` elements.
    fn new(radius: u32, n: usize) -> Self;

    /// Starts a strip.
    unsafe fn reset(&mut self, n: usize);

    /// Takes in `src`, a row above the image by the edge rule, and keeps it in
    /// `slot`.
    unsafe fn lead(&mut self, src: *const T, slot: usize, n: usize);

    /// The clamped top edge repeats the same input in every slot.
    unsafe fn lead_clamped(&mut self, first: *const T, radius: usize, n: usize) {
        for slot in 0..radius {
            unsafe { self.lead(first, slot, n) }
        }
    }

    /// Takes in `src` while the row kept in `slot` passes the center of the
    /// window.
    unsafe fn lead_out(&mut self, src: *const T, slot: usize, n: usize);

    /// Writes the output over `row`, keeps what was there in `slot` in place of
    /// the row that leaves the window, then takes in `src`, which may be
    /// `row` itself.
    unsafe fn step(&mut self, row: *mut T, src: *const T, slot: usize, n: usize);

    /// Two steps, one after the other in every column. A kernel that holds its
    /// state in arrays goes over them once for both.
    unsafe fn step_pair(
        &mut self,
        rows: [*mut T; 2],
        srcs: [*const T; 2],
        slots: [usize; 2],
        n: usize,
    ) {
        unsafe {
            self.step(rows[0], srcs[0], slots[0], n);
            self.step(rows[1], srcs[1], slots[1], n);
        }
    }
}

/// State a strip may hold before it is narrowed: every thread of a pass has
/// its own, and together they should stay in the cache. The unit tests have
/// little, so that an image need not be wide to take more than one strip.
pub(crate) const STATE_BUDGET: usize = if cfg!(test) { 1 << 14 } else { 1 << 20 };

/// The vertical pass over pixels `start..end` of every row, with the kernel
/// `K`.
pub(crate) fn fg_vertical_rows<T: Copy, K: FgRows<T>, const CN: usize>(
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
    // A row past the bottom edge is the last row for the clamping rule, which
    // is written last. For the other rules it is a row the pass has written by
    // the time it is read, so those are read from a copy taken before the
    // strip's first write: from `first_past` on, a step takes in the row
    // `steps_in` holds for it.
    let reads_far_side = !matches!(edge_mode, EdgeMode::Clamp | EdgeMode::Constant);
    let first_past = (h - r).max(0);
    let mut steps_in: Vec<T> = Vec::new();
    let mut x = first;
    while x < last {
        let n = strip.min(last - x);
        // row `y` by the edge rule, as the image is at this moment
        let row = |y: i64| bytes.get_ptr(x + clamp_edge!(edge_mode, y, 0i64, h) * stride);
        if reads_far_side {
            steps_in.clear();
            for y in first_past..h {
                // SAFETY: `n` elements of a row of the image, in the columns
                // that are this call's alone to write.
                steps_in.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(row(y + r).cast_const(), n)
                });
            }
        }
        // the row that step `y` takes in
        let entering = |y: i64| -> *const T {
            if reads_far_side && y >= first_past {
                steps_in[(y - first_past) as usize * n..][..n].as_ptr()
            } else {
                row(y + r)
            }
        };
        unsafe {
            kernel.reset(n);
            if reads_far_side {
                for y in -r..0 {
                    kernel.lead(row(y), (y + r) as usize, n);
                }
            } else {
                kernel.lead_clamped(row(0), radius as usize, n);
            }
            for y in 0..r {
                kernel.lead_out(row(y), y as usize, n);
            }
            let at = |y: i64| bytes.get_ptr(x + y as usize * stride);
            let slot = |y: i64| (y % r) as usize;
            let mut y = 0i64;
            while y + 1 < h {
                kernel.step_pair(
                    [at(y), at(y + 1)],
                    [entering(y), entering(y + 1)],
                    [slot(y), slot(y + 1)],
                    n,
                );
                y += 2;
            }
            if y < h {
                kernel.step(at(y), entering(y), slot(y), n);
            }
        }
        x += n;
    }
}

#[inline(always)]
pub(crate) unsafe fn load4<S: RowSimd>(p: *const i32, vectors: usize) -> [S::I32; 4] {
    unsafe {
        // by index: an iterator here is left as a call on x86, where only
        // what is inlined into the caller has its instruction set
        let mut v = [S::load_i32(p); 4];
        let mut k = 1;
        while k < vectors {
            v[k] = S::load_i32(p.add(k * S::LANES));
            k += 1;
        }
        v
    }
}

#[inline(always)]
pub(crate) unsafe fn store4<S: RowSimd>(p: *mut i32, v: [S::I32; 4], vectors: usize) {
    unsafe {
        let mut k = 0;
        while k < vectors {
            S::store_i32(p.add(k * S::LANES), v[k]);
            k += 1;
        }
    }
}

/// The loops of a kernel over a strip, from its three block functions:
/// `lead_block::<OUT>(self, c, src)`, `load(self, c)`, `save(self, c, state)`
/// and `step_in(self, c, &mut state, kept, row, src)`, `self` being the
/// kernel's pointers by value. The last, partial block works on copies of the
/// rows.
macro_rules! strip_loops {
    ($t:ty, $block:expr) => {
        #[inline(always)]
        unsafe fn lead_rows<const OUT: bool>(self, src: *const $t, slot: usize, n: usize) {
            unsafe {
                let kept = self.kept.add(slot * self.width);
                let mut c = 0usize;
                while c + $block <= n {
                    self.lead_block::<OUT>(c, kept, src.add(c));
                    c += $block;
                }
                if c < n {
                    tail_read(
                        src.add(c),
                        n - c,
                        #[inline(always)]
                        |src| self.lead_block::<OUT>(c, kept, src),
                    );
                }
            }
        }

        #[inline(always)]
        unsafe fn step_rows(
            self,
            from: usize,
            row: *mut $t,
            src: *const $t,
            slot: usize,
            n: usize,
        ) {
            unsafe {
                let kept = self.kept.add(slot * self.width);
                let mut c = from;
                while c + $block <= n {
                    let mut state = self.load(c);
                    self.step_in(c, &mut state, kept, row.add(c), src.add(c));
                    self.save(c, state);
                    c += $block;
                }
                if c < n {
                    tail_in_place(
                        row.add(c),
                        src.add(c),
                        n - c,
                        #[inline(always)]
                        |row, src| {
                            let mut state = self.load(c);
                            self.step_in(c, &mut state, kept, row, src);
                            self.save(c, state)
                        },
                    );
                }
            }
        }

        #[inline(always)]
        unsafe fn pair_rows(
            self,
            rows: [*mut $t; 2],
            srcs: [*const $t; 2],
            slots: [usize; 2],
            n: usize,
        ) {
            unsafe {
                // everything a block needs by value: the loop stores through
                // pointers, and what stays behind a reference is read again
                let at = Self { ..self };
                let (row0, row1, src0, src1) = (rows[0], rows[1], srcs[0], srcs[1]);
                let kept0 = self.kept.add(slots[0] * self.width);
                let kept1 = self.kept.add(slots[1] * self.width);
                let whole = n - n % $block;
                let mut c = 0usize;
                while c < whole {
                    let mut state = at.load(c);
                    at.step_in(c, &mut state, kept0, row0.add(c), src0.add(c));
                    at.step_in(c, &mut state, kept1, row1.add(c), src1.add(c));
                    at.save(c, state);
                    c += $block;
                }
                if whole < n {
                    self.step_rows(whole, row0, src0, slots[0], n);
                    self.step_rows(whole, row1, src1, slots[1], n);
                }
            }
        }
    };
}

/// The trait methods of a kernel made with [strip_loops], run with the
/// kernel's instruction set.
macro_rules! strip_steps {
    ($t:ty) => {
        unsafe fn lead(&mut self, src: *const $t, slot: usize, n: usize) {
            let at = self.at();
            unsafe {
                S::run(
                    #[inline(always)]
                    || at.lead_rows::<false>(src, slot, n),
                )
            }
        }

        unsafe fn lead_out(&mut self, src: *const $t, slot: usize, n: usize) {
            let at = self.at();
            unsafe {
                S::run(
                    #[inline(always)]
                    || at.lead_rows::<true>(src, slot, n),
                )
            }
        }

        unsafe fn step(&mut self, row: *mut $t, src: *const $t, slot: usize, n: usize) {
            let at = self.at();
            unsafe {
                S::run(
                    #[inline(always)]
                    || at.step_rows(0, row, src, slot, n),
                )
            }
        }

        unsafe fn step_pair(
            &mut self,
            rows: [*mut $t; 2],
            srcs: [*const $t; 2],
            slots: [usize; 2],
            n: usize,
        ) {
            let at = self.at();
            unsafe {
                S::run(
                    #[inline(always)]
                    || at.pair_rows(rows, srcs, slots, n),
                )
            }
        }
    };
}

/// After r copies of the first row, each difference is r times its sample
/// and each sum has gained (1 + ... + r) times that sample. Scale the state
/// after one step so the SIMD kernel chooses the lane order, even in a tail.
/// At side 256 a u16 stack sum uses all 32 bits, just like the SIMD loop.
macro_rules! clamped_int_lead {
    ($t:ty, $diff:ty) => {
        unsafe fn lead_clamped(&mut self, first: *const $t, radius: usize, n: usize) {
            unsafe {
                self.lead(first, 0, n);
                let weight = (radius * (radius + 1) / 2) as i32;
                for sum in std::slice::from_raw_parts_mut(self.sums.as_mut_ptr(), self.width) {
                    *sum = self
                        .initial
                        .wrapping_add((*sum - self.initial).wrapping_mul(weight));
                }
                for d in std::slice::from_raw_parts_mut(self.difs.as_mut_ptr(), self.width) {
                    *d *= radius as $diff;
                }
                let kept = self.kept.as_mut_ptr();
                for slot in 1..radius {
                    std::ptr::copy_nonoverlapping(kept, kept.add(slot * self.width), n);
                }
            }
        }
    };
}

/// u8 up to a radius of 128, a vector of bytes at a time. The difference is at
/// most `255 * radius`, so it is 16-bit and only the sum is 32-bit.
pub(crate) struct FgU8Narrow<S, F> {
    finish: F,
    initial: i32,
    /// elements of a row of state: the strip, up to a whole block
    width: usize,
    sums: Lines<i32>,
    difs: Lines<i16>,
    kept: Lines<u8>,
    simd: PhantomData<S>,
}

/// The largest radius [FgU8Narrow] holds.
pub(crate) const FG_NARROW_RADIUS: u32 = 128;

/// The state of [FgU8Narrow], by pointers so that a block borrows nothing.
struct NarrowAt<S, F> {
    finish: F,
    width: usize,
    sums: *mut i32,
    difs: *mut i16,
    kept: *mut u8,
    simd: PhantomData<S>,
}

impl<S, F: Copy> Clone for NarrowAt<S, F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S, F: Copy> Copy for NarrowAt<S, F> {}

impl<S: RowSimd, F: Finish<S>> NarrowAt<S, F> {
    const BLOCK: usize = 4 * S::LANES;

    #[inline(always)]
    unsafe fn load(self, c: usize) -> ([S::I32; 4], [S::I16; 2]) {
        unsafe {
            let difs = self.difs.add(c);
            (
                load4::<S>(self.sums.add(c), 4),
                [S::load_i16(difs), S::load_i16(difs.add(2 * S::LANES))],
            )
        }
    }

    #[inline(always)]
    unsafe fn save(self, c: usize, state: ([S::I32; 4], [S::I16; 2])) {
        unsafe {
            let difs = self.difs.add(c);
            store4::<S>(self.sums.add(c), state.0, 4);
            S::store_i16(difs, state.1[0]);
            S::store_i16(difs.add(2 * S::LANES), state.1[1]);
        }
    }

    #[inline(always)]
    unsafe fn lead_block<const OUT: bool>(self, c: usize, kept: *mut u8, src: *const u8) {
        unsafe {
            let (mut sum, mut dif) = self.load(c);
            let entering = S::load_u8(src);
            if OUT {
                dif = S::sub_2u8_i16(dif, S::load_u8(kept.add(c)));
            } else {
                S::store_u8(kept.add(c), entering);
            }
            dif = S::add_u8_i16(dif, entering);
            sum = S::add_i16_i32(sum, dif);
            self.save(c, (sum, dif));
        }
    }

    #[inline(always)]
    unsafe fn step_in(
        self,
        c: usize,
        state: &mut ([S::I32; 4], [S::I16; 2]),
        kept: *mut u8,
        row: *mut u8,
        src: *const u8,
    ) {
        unsafe {
            let (sum, dif) = state;
            let finish = self.finish;
            let current = S::load_u8(row);
            S::store_u8(
                row,
                S::narrow_u8([
                    finish.apply(sum[0]),
                    finish.apply(sum[1]),
                    finish.apply(sum[2]),
                    finish.apply(sum[3]),
                ]),
            );
            let kept = kept.add(c);
            let mut d = S::add_u8_i16(*dif, S::load_u8(kept));
            d = S::sub_2u8_i16(d, current);
            S::store_u8(kept, current);
            // after the write: the row that enters may be this one
            d = S::add_u8_i16(d, S::load_u8(src));
            *dif = d;
            *sum = S::add_i16_i32(*sum, d);
        }
    }
}

impl<S: RowSimd, F: Finish<S>> NarrowAt<S, F> {
    strip_loops!(u8, Self::BLOCK);
}

impl<S: RowSimd, F: Finish<S>> FgU8Narrow<S, F> {
    fn at(&mut self) -> NarrowAt<S, F> {
        NarrowAt {
            finish: self.finish,
            width: self.width,
            sums: self.sums.as_mut_ptr(),
            difs: self.difs.as_mut_ptr(),
            kept: self.kept.as_mut_ptr(),
            simd: PhantomData,
        }
    }
}

impl<S: RowSimd, F: Finish<S>> FgRows<u8> for FgU8Narrow<S, F> {
    fn state_per_element(radius: u32) -> usize {
        6 + radius as usize
    }

    fn new(radius: u32, n: usize) -> Self {
        debug_assert!(radius <= FG_NARROW_RADIUS);
        let width = row_pitch::<u8>(n, NarrowAt::<S, F>::BLOCK);
        let (finish, initial) = F::with_initial(radius);
        FgU8Narrow {
            finish,
            initial,
            width,
            sums: Lines::staggered(width, 1),
            difs: Lines::staggered(width, 2),
            kept: Lines::zeroed(crate::util::state_len(width, radius as usize)),
            simd: PhantomData,
        }
    }

    unsafe fn reset(&mut self, _: usize) {
        unsafe {
            std::slice::from_raw_parts_mut(self.sums.as_mut_ptr(), self.width).fill(self.initial);
            std::slice::from_raw_parts_mut(self.difs.as_mut_ptr(), self.width).fill(0);
        }
    }

    clamped_int_lead!(u8, i16);
    strip_steps!(u8);
}

/// u8 past a radius of 128 and u16: the difference and the sum both 32-bit.
/// For u16 at radii 182 through 255, the sum may use all 32 bits. SIMD
/// additions wrap and the finish interprets the sum as unsigned.
pub(crate) struct FgInt<T, S, F> {
    finish: F,
    initial: i32,
    width: usize,
    sums: Lines<i32>,
    difs: Lines<i32>,
    kept: Lines<T>,
    simd: PhantomData<S>,
}

struct IntAt<T, S, F> {
    finish: F,
    width: usize,
    sums: *mut i32,
    difs: *mut i32,
    kept: *mut T,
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
    unsafe fn load(self, c: usize) -> [[S::I32; 4]; 2] {
        unsafe {
            [
                load4::<S>(self.sums.add(c), T::VECTORS),
                load4::<S>(self.difs.add(c), T::VECTORS),
            ]
        }
    }

    #[inline(always)]
    unsafe fn save(self, c: usize, state: [[S::I32; 4]; 2]) {
        unsafe {
            store4::<S>(self.sums.add(c), state[0], T::VECTORS);
            store4::<S>(self.difs.add(c), state[1], T::VECTORS);
        }
    }

    /// `dif += change; sum += dif`
    #[inline(always)]
    unsafe fn take_in(state: &mut [[S::I32; 4]; 2], change: T::Diff) {
        unsafe {
            let [sum, dif] = state;
            *dif = T::accumulate(*dif, change);
            for k in 0..T::VECTORS {
                sum[k] = S::add_i32(sum[k], dif[k]);
            }
        }
    }

    #[inline(always)]
    unsafe fn lead_block<const OUT: bool>(self, c: usize, kept: *mut T, src: *const T) {
        unsafe {
            let mut state = self.load(c);
            let entering = T::load(src);
            let change = if OUT {
                // entering - 2 * center
                let center = T::load(kept.add(c));
                T::diff_sub(T::diff(entering, center), center)
            } else {
                T::store(kept.add(c), entering);
                T::to_diff(entering)
            };
            Self::take_in(&mut state, change);
            self.save(c, state);
        }
    }

    #[inline(always)]
    unsafe fn step_in(
        self,
        c: usize,
        state: &mut [[S::I32; 4]; 2],
        kept: *mut T,
        row: *mut T,
        src: *const T,
    ) {
        unsafe {
            let finish = self.finish;
            let sum = state[0];
            let current = T::load(row);
            T::store(
                row,
                T::narrow([
                    finish.apply(sum[0]),
                    finish.apply(sum[1]),
                    finish.apply(sum[2]),
                    finish.apply(sum[3]),
                ]),
            );
            let kept = kept.add(c);
            // leaving - 2 * center + entering
            let change = T::diff_sub(T::diff(T::load(kept), current), current);
            T::store(kept, current);
            // after the write: the row that enters may be this one
            Self::take_in(state, T::diff_add(change, T::load(src)));
        }
    }

    strip_loops!(T, Self::BLOCK);
}

impl<T: IntSample<S>, S: RowSimd, F: Finish<S>> FgInt<T, S, F> {
    fn at(&mut self) -> IntAt<T, S, F> {
        IntAt {
            finish: self.finish,
            width: self.width,
            sums: self.sums.as_mut_ptr(),
            difs: self.difs.as_mut_ptr(),
            kept: self.kept.as_mut_ptr(),
            simd: PhantomData,
        }
    }
}

impl<T: IntSample<S>, S: RowSimd, F: Finish<S>> FgRows<T> for FgInt<T, S, F> {
    fn state_per_element(radius: u32) -> usize {
        8 + radius as usize * size_of::<T>()
    }

    fn new(radius: u32, n: usize) -> Self {
        let width = row_pitch::<T>(n, IntAt::<T, S, F>::BLOCK);
        let (finish, initial) = F::with_initial(radius);
        FgInt {
            finish,
            initial,
            width,
            sums: Lines::staggered(width, 1),
            difs: Lines::staggered(width, 2),
            kept: Lines::zeroed(crate::util::state_len(width, radius as usize)),
            simd: PhantomData,
        }
    }

    unsafe fn reset(&mut self, _: usize) {
        unsafe {
            std::slice::from_raw_parts_mut(self.sums.as_mut_ptr(), self.width).fill(self.initial);
            std::slice::from_raw_parts_mut(self.difs.as_mut_ptr(), self.width).fill(0);
        }
    }

    clamped_int_lead!(T, i32);
    strip_steps!(T);
}

/// f32 and f16: the difference and the sum are f32, the kept rows stay as the
/// samples are. `FUSED` says whether the column loop this stands in for
/// multiplies and adds in one rounding.
pub(crate) struct FgFloat<T, S, const FUSED: bool> {
    scale: f32,
    width: usize,
    sums: Lines<f32>,
    difs: Lines<f32>,
    kept: Lines<T>,
    simd: PhantomData<S>,
}

struct FloatAt<T, S, const FUSED: bool> {
    scale: f32,
    width: usize,
    sums: *mut f32,
    difs: *mut f32,
    kept: *mut T,
    simd: PhantomData<S>,
}

impl<T, S, const FUSED: bool> Clone for FloatAt<T, S, FUSED> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, S, const FUSED: bool> Copy for FloatAt<T, S, FUSED> {}

impl<T: FloatSample<S>, S: RowSimd, const FUSED: bool> FloatAt<T, S, FUSED> {
    /// `acc - 2 * v`
    #[inline(always)]
    unsafe fn less_twice(acc: S::F32, v: S::F32) -> S::F32 {
        unsafe {
            if FUSED {
                S::fma_f32(v, S::splat_f32(-2.), acc)
            } else {
                S::sub_f32(acc, S::mul_f32(v, S::splat_f32(2.)))
            }
        }
    }

    #[inline(always)]
    unsafe fn load(self, c: usize) -> [S::F32; 2] {
        unsafe { [S::load_f32(self.sums.add(c)), S::load_f32(self.difs.add(c))] }
    }

    #[inline(always)]
    unsafe fn save(self, c: usize, state: [S::F32; 2]) {
        unsafe {
            S::store_f32(self.sums.add(c), state[0]);
            S::store_f32(self.difs.add(c), state[1]);
        }
    }

    #[inline(always)]
    unsafe fn lead_block<const OUT: bool>(self, c: usize, kept: *mut T, src: *const T) {
        unsafe {
            let [sum, mut d] = self.load(c);
            let entering = T::load(src);
            if OUT {
                d = Self::less_twice(d, T::load(kept.add(c)));
            } else {
                // the samples themselves: f16 stays f16
                std::ptr::copy_nonoverlapping(src, kept.add(c), S::LANES);
            }
            d = S::add_f32(d, entering);
            self.save(c, [S::add_f32(sum, d), d]);
        }
    }

    #[inline(always)]
    unsafe fn step_in(
        self,
        c: usize,
        state: &mut [S::F32; 2],
        kept: *mut T,
        row: *mut T,
        src: *const T,
    ) {
        unsafe {
            let [sum, dif] = state;
            let kept = kept.add(c);
            let current = T::load(row);
            let leaving = T::load(kept);
            std::ptr::copy_nonoverlapping(row.cast_const(), kept, S::LANES);
            T::store(row, S::mul_f32(*sum, S::splat_f32(self.scale)));
            let mut d = S::add_f32(*dif, Self::less_twice(leaving, current));
            // after the write: the row that enters may be this one
            d = S::add_f32(d, T::load(src));
            *dif = d;
            *sum = S::add_f32(*sum, d);
        }
    }

    strip_loops!(T, S::LANES);
}

impl<T: FloatSample<S>, S: RowSimd, const FUSED: bool> FgFloat<T, S, FUSED> {
    fn at(&mut self) -> FloatAt<T, S, FUSED> {
        FloatAt {
            scale: self.scale,
            width: self.width,
            sums: self.sums.as_mut_ptr(),
            difs: self.difs.as_mut_ptr(),
            kept: self.kept.as_mut_ptr(),
            simd: PhantomData,
        }
    }
}

impl<T: FloatSample<S>, S: RowSimd, const FUSED: bool> FgRows<T> for FgFloat<T, S, FUSED> {
    fn state_per_element(radius: u32) -> usize {
        8 + radius as usize * size_of::<T>()
    }

    fn new(radius: u32, n: usize) -> Self {
        const { assert!((S::FMA || !FUSED) && (S::F16 || !T::HALF)) };
        let width = row_pitch::<T>(n, S::LANES);
        FgFloat {
            scale: Square::of(radius),
            width,
            sums: Lines::staggered(width, 1),
            difs: Lines::staggered(width, 2),
            kept: Lines::zeroed(crate::util::state_len(width, radius as usize)),
            simd: PhantomData,
        }
    }

    unsafe fn reset(&mut self, _: usize) {
        unsafe {
            std::slice::from_raw_parts_mut(self.sums.as_mut_ptr(), self.width).fill(0.);
            std::slice::from_raw_parts_mut(self.difs.as_mut_ptr(), self.width).fill(0.);
        }
    }

    strip_steps!(T);
}

/// Any sample without vector instructions: sums in `J`, a sum becomes a sample
/// as `M` has it, see [FgFinish].
pub(crate) struct FgScalar<T, J, M> {
    weight: M,
    initial: J,
    sums: Vec<J>,
    difs: Vec<J>,
    kept: Vec<T>,
    width: usize,
}

impl<T, J, M> FgRows<T> for FgScalar<T, J, M>
where
    T: 'static + Copy + Default + PrimitiveCast<J> + InitialValue,
    J: Copy
        + std::ops::Mul<Output = J>
        + std::ops::Sub<Output = J>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + 'static,
    M: FgFinish<T, J>,
    i32: PrimitiveCast<J>,
    i64: PrimitiveCast<J>,
{
    fn state_per_element(radius: u32) -> usize {
        2 * size_of::<J>() + radius as usize * size_of::<T>()
    }

    fn new(radius: u32, n: usize) -> Self {
        let zero: J = 0i32.cast_();
        FgScalar {
            weight: M::over(radius as u64 * radius as u64),
            initial: T::get_initial(radius as usize).cast_(),
            sums: vec![zero; n],
            difs: vec![zero; n],
            kept: vec![T::default(); crate::util::state_len(n, radius as usize)],
            width: n,
        }
    }

    unsafe fn reset(&mut self, _: usize) {
        self.sums.fill(self.initial);
        self.difs.fill(0i32.cast_());
    }

    unsafe fn lead(&mut self, src: *const T, slot: usize, n: usize) {
        let src = unsafe { std::slice::from_raw_parts(src, n) };
        let kept = &mut self.kept[slot * self.width..][..n];
        let (sums, difs) = (&mut self.sums[..n], &mut self.difs[..n]);
        kept.copy_from_slice(src);
        for c in 0..n {
            difs[c] += src[c].cast_();
            sums[c] += difs[c];
        }
    }

    unsafe fn lead_out(&mut self, src: *const T, slot: usize, n: usize) {
        let src = unsafe { std::slice::from_raw_parts(src, n) };
        let kept = &self.kept[slot * self.width..][..n];
        let (sums, difs) = (&mut self.sums[..n], &mut self.difs[..n]);
        let twos: J = 2i32.cast_();
        for c in 0..n {
            difs[c] -= twos * kept[c].cast_();
            difs[c] += src[c].cast_();
            sums[c] += difs[c];
        }
    }

    unsafe fn step(&mut self, row: *mut T, src: *const T, slot: usize, n: usize) {
        let kept = &mut self.kept[slot * self.width..][..n];
        let (sums, difs) = (&mut self.sums[..n], &mut self.difs[..n]);
        let twos: J = 2i32.cast_();
        // `src` may be `row`, so both stay pointers and the order of each
        // element's write and read is kept
        for c in 0..n {
            unsafe {
                let current = row.add(c).read();
                row.add(c).write(self.weight.apply(sums[c]));
                let leaving: J = kept[c].cast_();
                difs[c] += leaving - twos * current.cast_();
                kept[c] = current;
                difs[c] += src.add(c).read().cast_();
                sums[c] += difs[c];
            }
        }
    }

    unsafe fn step_pair(
        &mut self,
        rows: [*mut T; 2],
        srcs: [*const T; 2],
        slots: [usize; 2],
        n: usize,
    ) {
        // Rows of the image are the same row or lie apart, and so do the kept
        // rows of two slots. Only when every row written is a row of its own
        // may they be borrowed as slices and the two steps be taken together.
        let apart = slots[0] != slots[1]
            && srcs
                .iter()
                .all(|&src| !std::ptr::eq(src, rows[0]) && !std::ptr::eq(src, rows[1]));
        if !apart {
            unsafe {
                self.step(rows[0], srcs[0], slots[0], n);
                self.step(rows[1], srcs[1], slots[1], n);
            }
            return;
        }
        let width = self.width;
        let (low, high) = (slots[0].min(slots[1]), slots[0].max(slots[1]));
        let (below, from_high) = self.kept.split_at_mut(high * width);
        let (kept_low, kept_high) = (&mut below[low * width..][..n], &mut from_high[..n]);
        let (first_kept, second_kept) = if slots[0] < slots[1] {
            (kept_low, kept_high)
        } else {
            (kept_high, kept_low)
        };
        // SAFETY: the caller's rows, two of them written and none of them one
        // of the others, but for the two read ones, which may be one row.
        let (first, second, first_src, second_src) = unsafe {
            (
                std::slice::from_raw_parts_mut(rows[0], n),
                std::slice::from_raw_parts_mut(rows[1], n),
                std::slice::from_raw_parts(srcs[0], n),
                std::slice::from_raw_parts(srcs[1], n),
            )
        };
        scalar_pair(
            (first, first_src, first_kept),
            (second, second_src, second_kept),
            &mut self.sums[..n],
            &mut self.difs[..n],
            self.weight,
        );
    }
}

/// Two steps of [FgScalar] over rows that do not overlap: every sum and
/// difference is read and written once for both, which is most of what a step
/// costs. Each of the two steps gives its row, the row it takes in and the
/// kept row it replaces.
fn scalar_pair<T, J, M>(
    (first, first_src, first_kept): (&mut [T], &[T], &mut [T]),
    (second, second_src, second_kept): (&mut [T], &[T], &mut [T]),
    sums: &mut [J],
    difs: &mut [J],
    weight: M,
) where
    T: Copy + PrimitiveCast<J>,
    J: Copy + std::ops::Mul<Output = J> + std::ops::Sub<Output = J> + std::ops::AddAssign + 'static,
    M: FgFinish<T, J>,
    i32: PrimitiveCast<J>,
{
    let n = sums.len();
    let (first, second) = (&mut first[..n], &mut second[..n]);
    let (first_src, second_src) = (&first_src[..n], &second_src[..n]);
    let (first_kept, second_kept) = (&mut first_kept[..n], &mut second_kept[..n]);
    let difs = &mut difs[..n];
    let twos: J = 2i32.cast_();
    for c in 0..n {
        let (mut sum, mut dif) = (sums[c], difs[c]);

        let current = first[c];
        first[c] = weight.apply(sum);
        let leaving: J = first_kept[c].cast_();
        dif += leaving - twos * current.cast_();
        first_kept[c] = current;
        dif += first_src[c].cast_();
        sum += dif;

        let current = second[c];
        second[c] = weight.apply(sum);
        let leaving: J = second_kept[c].cast_();
        dif += leaving - twos * current.cast_();
        second_kept[c] = current;
        dif += second_src[c].cast_();
        sum += dif;

        sums[c] = sum;
        difs[c] = dif;
    }
}

/// What the kernel tests of both fast gaussians share: images to run a pass
/// over, and the check of every column against a model of it.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use std::fmt::Debug;

    pub(crate) const MODES: [EdgeMode; 5] = [
        EdgeMode::Clamp,
        EdgeMode::Wrap,
        EdgeMode::Reflect,
        EdgeMode::Reflect101,
        EdgeMode::Constant,
    ];

    /// Row `y` of `height` by the edge rule.
    pub(crate) fn edge(mode: EdgeMode, y: i64, height: usize) -> usize {
        clamp_edge!(mode, y, 0i64, height as i64)
    }

    /// A vertical pass with the channel count chosen at run time.
    pub(crate) type Pass<'a, T> =
        &'a dyn Fn(usize, &UnsafeSlice<T>, u32, u32, u32, u32, u32, u32, EdgeMode);

    /// A [Pass] from a driver and its kernel.
    macro_rules! pass {
        ($driver:ident, $t:ty, $kernel:ty) => {
            &|cn, bytes, stride, width, height, radius, start, end, mode| match cn {
                1 => $driver::<$t, $kernel, 1>(
                    bytes, stride, width, height, radius, start, end, mode,
                ),
                3 => $driver::<$t, $kernel, 3>(
                    bytes, stride, width, height, radius, start, end, mode,
                ),
                _ => $driver::<$t, $kernel, 4>(
                    bytes, stride, width, height, radius, start, end, mode,
                ),
            }
        };
    }
    pub(crate) use pass;

    /// Blurs the same samples as one row with the horizontal pass and as one
    /// column with the vertical pass of `$provider`, in each of `$modes`, and
    /// expects the same result: a line is blurred by the same arithmetic
    /// either way. `$sample` makes a sample of 32 random bits, `$more` is
    /// what the provider's vertical pass is asked for besides the radius.
    macro_rules! check_row_equals_column {
        ($t:ty, $provider:ident, $radii:expr, $sample:expr, $modes:expr $(, $more:expr)*) => {{
            let mut seed = 0x2545_F491_4F6C_DD1Du64;
            let mut noise = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 32) as u32
            };
            macro_rules! both {
                ($cn:literal, $row:expr, $column:expr, $len:expr, $radius:expr, $mode:expr) => {{
                    let across = <$t as $provider<$t>>::get_horizontal::<$cn>($radius).kernel;
                    across(
                        &UnsafeSlice::new($row),
                        $len * $cn,
                        $len,
                        1,
                        $radius,
                        0,
                        1,
                        $mode,
                    );
                    let down = <$t as $provider<$t>>::get_vertical::<$cn>($radius $(, $more)*);
                    down(
                        &UnsafeSlice::new($column),
                        $cn,
                        1,
                        $len,
                        $radius,
                        0,
                        1,
                        $mode,
                    );
                }};
            }
            for &radius in $radii {
                for cn in [1usize, 3, 4] {
                    for len in [1u32, 2, 37, 1300] {
                        let samples: Vec<$t> =
                            (0..len as usize * cn).map(|_| $sample(noise())).collect();
                        for mode in $modes {
                            let (mut row, mut column) = (samples.clone(), samples.clone());
                            match cn {
                                1 => both!(1, &mut row, &mut column, len, radius, mode),
                                3 => both!(3, &mut row, &mut column, len, radius, mode),
                                _ => both!(4, &mut row, &mut column, len, radius, mode),
                            }
                            if let Some(i) = (0..row.len()).find(|&i| row[i] != column[i]) {
                                panic!(
                                    "radius {radius}, {len} pixels of {cn} channels, {mode:?}: \
                                     element {i} is {:?} across and {:?} down",
                                    row[i], column[i]
                                );
                            }
                        }
                    }
                }
            }
        }};
    }
    pub(crate) use check_row_equals_column;

    /// Runs `pass` over images of noise and of the steps that drive the sums
    /// furthest, in every edge mode, and compares each column with `column`,
    /// which blurs one column in place. What the pass was not given must come
    /// back as it was.
    pub(crate) fn check_pass<T: Copy + PartialEq + Debug>(
        name: &str,
        radii: &[u32],
        sample: &dyn Fn(u32) -> T,
        pass: Pass<T>,
        column: &dyn Fn(&mut [T], u32, EdgeMode),
    ) {
        let (low, high) = (sample(0), sample(u32::MAX));
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut noise = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };
        let widest = radii.iter().copied().max().unwrap();
        // Every size with every number of channels, pattern, edge mode and
        // range is minutes of work without optimizations: a radius takes
        // each 13th of them, starting where the one before it stopped.
        let mut turn = radii.iter().sum::<u32>() as usize;
        for &radius in radii {
            let r = radius as usize;
            let mut sizes = vec![(1usize, 1usize), (2, 3), (7, 5), (19, 2 * r + 5), (33, 70)];
            if radius == widest && radius >= 50 {
                // two strips of four channels: with the state the tests have,
                // a strip is as short as one gets
                let shortest = crate::stackblur::rows::SHORTEST_STRIP / size_of::<T>();
                assert!(STATE_BUDGET / radius as usize <= shortest);
                sizes.push((2 * shortest / 4 + 52, 4));
            }
            for (width, height) in sizes {
                for cn in [1usize, 3, 4] {
                    for pattern in 0..4 {
                        if width > 100 && (cn != 4 || pattern != 0) {
                            continue;
                        }
                        let stride = width * cn + 3;
                        let image: Vec<T> = (0..stride * height)
                            .map(|i| {
                                let (y, x) = (i / stride, i % stride);
                                match pattern {
                                    0 => sample(noise()),
                                    1 => high,
                                    // rows of one value, then of the other
                                    2 if (y / r.max(1) + x) % 2 == 0 => high,
                                    3 if y % 2 == 0 => high,
                                    _ => low,
                                }
                            })
                            .collect();
                        for mode in MODES {
                            let ranges = [(0, width), (width / 3, width - width / 4)];
                            for (part, (start, end)) in ranges.into_iter().enumerate() {
                                turn += 1;
                                // all of the wide image by one rule, a part
                                // of it by another
                                let taken = match (width > 100, mode) {
                                    (true, EdgeMode::Clamp) => part == 0,
                                    (true, EdgeMode::Wrap) => part == 1,
                                    (true, _) => false,
                                    (false, _) => turn % 13 == 0,
                                };
                                if !taken {
                                    continue;
                                }
                                let case = format!(
                                    "{name}: radius {radius}, {width}x{height}, {cn} channels, \
                                     pattern {pattern}, {mode:?}, pixels {start}..{end}"
                                );
                                let mut blurred = image.clone();
                                pass(
                                    cn,
                                    &UnsafeSlice::new(&mut blurred),
                                    stride as u32,
                                    width as u32,
                                    height as u32,
                                    radius,
                                    start as u32,
                                    end as u32,
                                    mode,
                                );
                                for x in 0..stride {
                                    // of the wide image, both ends, where the
                                    // strips meet and each 53rd element
                                    // between those
                                    if width > 100
                                        && x >= 256
                                        && x + 256 < stride
                                        && x.abs_diff(width * cn / 2) > 128
                                        && x % 53 != 0
                                    {
                                        continue;
                                    }
                                    let mut expected: Vec<T> =
                                        (0..height).map(|y| image[y * stride + x]).collect();
                                    if (start * cn..end * cn).contains(&x) {
                                        column(&mut expected, radius, mode);
                                    }
                                    for (y, expected) in expected.iter().enumerate() {
                                        assert_eq!(
                                            blurred[y * stride + x],
                                            *expected,
                                            "{case}: element {x} of row {y}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// A column as the fast gaussian defines it, on integers: `finish` makes a
    /// sample of a sum, which starts from half of the weights' sum.
    pub(crate) fn int_column<T: Copy + Into<i64>>(
        col: &mut [T],
        radius: u32,
        mode: EdgeMode,
        finish: &dyn Fn(i64) -> T,
    ) {
        let (r, h) = (radius as i64, col.len());
        // the column before the pass: every row by the edge rule is one of it
        let before = col.to_vec();
        // what was read for row `k`, at `k + r`
        let mut read = vec![0i64; h + 2 * radius as usize];
        let (mut dif, mut sum) = (0i64, (r * r) >> 1);
        for y in -2 * r..h as i64 {
            if y >= 0 {
                col[y as usize] = finish(sum);
                dif += read[y as usize] - 2 * read[(y + r) as usize];
            } else if y + r >= 0 {
                dif -= 2 * read[(y + r) as usize];
            }
            let entering: i64 = before[edge(mode, y + r, h)].into();
            dif += entering;
            sum += dif;
            read[(y + 2 * r) as usize] = entering;
        }
    }

    /// A column as the fast gaussian defines it, on floats of type `$a`:
    /// `load` reads a sample, `store` makes one of a sum.
    macro_rules! float_column {
        ($name:ident, $a:ty) => {
            pub(crate) fn $name<T: Copy>(
                col: &mut [T],
                radius: u32,
                mode: EdgeMode,
                load: &dyn Fn(T) -> $a,
                store: &dyn Fn($a) -> T,
            ) {
                let (r, h) = (radius as i64, col.len());
                let before = col.to_vec();
                let mut read = vec![0 as $a; h + 2 * radius as usize];
                let (mut dif, mut sum) = (0 as $a, 0 as $a);
                for y in -2 * r..h as i64 {
                    if y >= 0 {
                        col[y as usize] = store(sum);
                        dif += read[y as usize] - 2. * read[(y + r) as usize];
                    } else if y + r >= 0 {
                        dif -= 2. * read[(y + r) as usize];
                    }
                    let entering = load(before[edge(mode, y + r, h)]);
                    dif += entering;
                    sum += dif;
                    read[(y + 2 * r) as usize] = entering;
                }
            }
        };
    }
    float_column!(f32_column, f32);
    float_column!(f64_column, f64);
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;
    use crate::reciprocal::{Reciprocal, WideReciprocal};
    #[cfg(feature = "nightly_f16")]
    use core::f16;

    fn unit(bits: u32) -> f32 {
        (bits >> 8) as f32 / (1u32 << 24) as f32
    }

    /// A sum that started from half of `radius²`, over `radius²` and rounded
    /// down: the nearest sample, a half going up.
    fn exact(sum: i64, radius: u32) -> i64 {
        sum / (radius as i64 * radius as i64)
    }

    /// `1 / radius^2` as the scalar kernels have it.
    fn wide(radius: u32) -> f64 {
        1f64 / (radius as f64 * radius as f64)
    }

    #[test]
    fn scalar_kernels_follow_the_recurrence() {
        check_pass::<u8>(
            "u8 in i32",
            &[2, 9, 64, 179, 180, 255, 319],
            &|v| (v >> 24) as u8,
            pass!(fg_vertical_rows, u8, FgScalar<u8, i32, Reciprocal>),
            &|col, r, mode| int_column(col, r, mode, &|sum| exact(sum, r) as u8),
        );
        check_pass::<u16>(
            "u16 in i32",
            &[2, 3, 77, 179, 180, 181],
            &|v| (v >> 16) as u16,
            pass!(fg_vertical_rows, u16, FgScalar<u16, i32, Reciprocal>),
            &|col, r, mode| int_column(col, r, mode, &|sum| exact(sum, r) as u16),
        );
        check_pass::<u16>(
            "u16 in i64",
            &[182, 255],
            &|v| (v >> 16) as u16,
            pass!(fg_vertical_rows, u16, FgScalar<u16, i64, WideReciprocal>),
            &|col, r, mode| int_column(col, r, mode, &|sum| exact(sum, r) as u16),
        );
        check_pass::<f32>(
            "f32 in f32",
            &[1, 2, 9, 77, 179],
            &unit,
            pass!(fg_vertical_rows, f32, FgScalar<f32, f32, f32>),
            &|col, r, mode| f32_column(col, r, mode, &|v| v, &|sum| sum * wide(r) as f32),
        );
        check_pass::<f32>(
            "f32 in f64",
            &[180, 400],
            &unit,
            pass!(fg_vertical_rows, f32, FgScalar<f32, f64, f64>),
            &|col, r, mode| f64_column(col, r, mode, &|v| v as f64, &|sum| (sum * wide(r)) as f32),
        );
        #[cfg(feature = "nightly_f16")]
        {
            check_pass::<f16>(
                "f16 in f32",
                &[1, 9, 179],
                &|v| unit(v) as f16,
                pass!(fg_vertical_rows, f16, FgScalar<f16, f32, f32>),
                &|col, r, mode| {
                    f32_column(col, r, mode, &|v| v as f32, &|sum| {
                        (sum * wide(r) as f32) as f16
                    })
                },
            );
            check_pass::<f16>(
                "f16 in f64",
                &[180, 400],
                &|v| unit(v) as f16,
                pass!(fg_vertical_rows, f16, FgScalar<f16, f64, f64>),
                &|col, r, mode| {
                    f64_column(col, r, mode, &|v| v as f64, &|sum| (sum * wide(r)) as f16)
                },
            );
        }
    }

    /// The integer kernels of one instruction set, each with every form of
    /// the division that the set has at the radius.
    #[allow(unused_macros)]
    macro_rules! check_ints {
        ($simd:ty, $unsigned:ident) => {{
            use crate::reciprocal::$unsigned as U32_FORM;
            use crate::reciprocal::{FULL, SHORT, SHORT_UNSHIFTED, SumDivider};
            use crate::row_simd::OverSquare;
            macro_rules! with_form {
                ($name:literal, $t:ty, $max:literal, $kernel:ident, $form:ident, $radii:expr, $shift:literal) => {
                    for radius in $radii {
                        let by = SumDivider::for_window(radius * radius, $max);
                        if <$simd as RowSimd>::divides_by(&by, $form) {
                            check_pass::<$t>(
                                concat!($name, ", ", stringify!($form)),
                                &[radius],
                                &|v| (v >> $shift) as $t,
                                pass!(fg_vertical_rows, $t, $kernel<$simd, OverSquare<$max, $form>>),
                                &|col, r, mode| {
                                    int_column(col, r, mode, &|sum| exact(sum, r) as $t)
                                },
                            );
                        }
                    }
                };
            }
            type Wide8<S, F> = FgInt<u8, S, F>;
            type Wide16<S, F> = FgInt<u16, S, F>;
            check_pass::<u16>(
                "u16 in u32",
                &[182, 221, 255],
                &|v| (v >> 16) as u16,
                pass!(fg_vertical_rows, u16, Wide16<$simd, OverSquare<65535, U32_FORM>>),
                &|col, r, mode| int_column(col, r, mode, &|sum| exact(sum, r) as u16),
            );
            for form in [FULL, SHORT, SHORT_UNSHIFTED] {
                let narrow = [2, 8, 9, 53, 54, 64, 127, FG_NARROW_RADIUS];
                let wide = [2, 9, 129, 147, 148, 179, 180, 255, 319];
                let wide16 = [2, 3, 9, 10, 77, 127, 128, 178, 179, 180, 181];
                match form {
                    FULL => {
                        with_form!("u8, 16-bit differences", u8, 255, FgU8Narrow, FULL, narrow, 24);
                        with_form!("u8", u8, 255, Wide8, FULL, wide, 24);
                        with_form!("u16", u16, 65535, Wide16, FULL, wide16, 16);
                    }
                    SHORT => {
                        with_form!("u8, 16-bit differences", u8, 255, FgU8Narrow, SHORT, narrow, 24);
                        with_form!("u8", u8, 255, Wide8, SHORT, wide, 24);
                        with_form!("u16", u16, 65535, Wide16, SHORT, wide16, 16);
                    }
                    _ => {
                        with_form!(
                            "u8, 16-bit differences",
                            u8,
                            255,
                            FgU8Narrow,
                            SHORT_UNSHIFTED,
                            narrow,
                            24
                        );
                        with_form!("u8", u8, 255, Wide8, SHORT_UNSHIFTED, wide, 24);
                        with_form!("u16", u16, 65535, Wide16, SHORT_UNSHIFTED, wide16, 16);
                    }
                }
            }
        }};
    }

    #[allow(unused_macros)]
    macro_rules! check_f32 {
        ($simd:ty, $fused:literal) => {
            check_pass::<f32>(
                "f32",
                &[1, 2, 9, 77, 400],
                &unit,
                pass!(fg_vertical_rows, f32, FgFloat<f32, $simd, $fused>),
                &|col, r, mode| f32_column(col, r, mode, &|v| v, &|sum| sum * Square::of(r)),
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
                pass!(fg_vertical_rows, f16, FgFloat<f16, $simd, false>),
                &|col, r, mode| {
                    f32_column(col, r, mode, &|v| v as f32, &|sum| (sum * Square::of(r)) as f16)
                },
            )
        };
    }

    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    #[test]
    fn neon_kernels_follow_the_recurrence() {
        use crate::neon::Neon;
        check_ints!(Neon, UNSIGNED);
        check_f32!(Neon, true);
        #[cfg(feature = "nightly_f16")]
        check_f16!(Neon);
    }

    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    #[test]
    fn sse_kernels_follow_the_recurrence() {
        use crate::sse::{Sse41, Sse41Fma};
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return;
        }
        check_ints!(Sse41, FULL);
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
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        check_ints!(Avx2, FULL);
        check_f32!(Avx2, false);
        if std::arch::is_x86_feature_detected!("fma") {
            check_f32!(Avx2Fma, true);
        }
    }
}
