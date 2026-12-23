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
//! Stack blur for 16-bit samples with sums wider than 32 bits.
use crate::reciprocal::WideReciprocal;
use crate::unsafe_slice::UnsafeSlice;

#[inline(always)]
fn finish(sum: i64, multiplier: WideReciprocal) -> u16 {
    multiplier.divide(sum) as u16
}

/// Blur n parallel lines, one pixel of each line forming a contiguous run.
/// Each step changes the running difference by leaving + entering - 2*center.
/// Only samples behind the center need storage. Repeated edge samples enter
/// the initial sum with their combined weight, even on very short lines.
///
/// # Safety
/// The caller has exclusive access to all len runs of n samples. Successive
/// runs begin step elements apart and do not overlap.
#[inline(always)]
fn strip<const MAX: usize>(
    pixels: &UnsafeSlice<u16>,
    start: usize,
    step: usize,
    len: usize,
    n: usize,
    side: usize,
    history: &mut [u16],
    multiplier: WideReciprocal,
) {
    // For side <= 2001 a difference is at most 2001 * 65535,
    // and a sum is at most 2001² * 65535.
    let mut first = [0u16; MAX];
    let mut sums = [0i64; MAX];
    let mut diffs = [0i32; MAX];
    let (first, sums, diffs) = (&mut first[..n], &mut sums[..n], &mut diffs[..n]);
    let at = |i: usize| pixels.get_ptr(start + i * step);
    let last = len - 1;
    let right = side.saturating_sub(last);
    let triangle = |n: usize| (n * (n + 1) / 2) as i64;
    unsafe {
        first.copy_from_slice(std::slice::from_raw_parts(at(0), n));
        let edge = std::slice::from_raw_parts(at(last), n);
        for c in 0..n {
            sums[c] = first[c] as i64 * triangle(side) + edge[c] as i64 * triangle(right);
            diffs[c] = edge[c] as i32 * right as i32 - first[c] as i32 * (side as i32 - 1);
        }
        for i in 1..side.min(last) {
            let src = std::slice::from_raw_parts(at(i), n);
            for c in 0..n {
                sums[c] += src[c] as i64 * (side - i) as i64;
                diffs[c] += src[c] as i32;
            }
        }
        let mut offset = 0;
        for i in 0..last {
            let src = std::slice::from_raw_parts(at((i + side).min(last)), n);
            let dst = std::slice::from_raw_parts_mut(at(i), n);
            let slot = &mut history[offset..][..n];
            // Seed the outgoing slot just before its first use. On lines
            // shorter than the window a single temporary slot suffices.
            if i < side {
                slot.copy_from_slice(first);
            }
            for c in 0..n {
                let leaving = slot[c];
                let center = dst[c];
                slot[c] = center;
                dst[c] = finish(sums[c], multiplier);
                diffs[c] += src[c] as i32 + leaving as i32 - 2 * center as i32;
                sums[c] += diffs[c] as i64;
            }
            offset += n;
            if offset == history.len() {
                offset = 0;
            }
        }
        let dst = std::slice::from_raw_parts_mut(at(last), n);
        for c in 0..n {
            dst[c] = finish(sums[c], multiplier);
        }
    }
}

pub(super) fn horizontal<const CN: usize>(
    pixels: &UnsafeSlice<u16>,
    stride: usize,
    width: usize,
    radius: u32,
    from: usize,
    to: usize,
) {
    if width < 2 || from == to {
        return;
    }
    let side = radius as usize + 1;
    let multiplier = WideReciprocal::new((side * side) as u64);
    let slots = if width <= side + 1 { 1 } else { side };
    let mut history = vec![0; slots * CN];
    for y in from..to {
        // SAFETY: the worker owns whole rows from..to.
        strip::<CN>(
            pixels,
            y * stride,
            CN,
            width,
            CN,
            side,
            &mut history,
            multiplier,
        )
    }
}

pub(super) fn vertical(
    pixels: &UnsafeSlice<u16>,
    stride: usize,
    height: usize,
    radius: u32,
    from: usize,
    to: usize,
) {
    if height < 2 || from == to {
        return;
    }
    const STRIP: usize = 1024;
    let side = radius as usize + 1;
    let multiplier = WideReciprocal::new((side * side) as u64);
    let slots = if height <= side + 1 { 1 } else { side };
    let mut history = vec![0; slots * STRIP.min(to - from)];
    for x in (from..to).step_by(STRIP) {
        let n = STRIP.min(to - x);
        // SAFETY: the worker owns elements from..to of every row.
        strip::<STRIP>(
            pixels,
            x,
            stride,
            height,
            n,
            side,
            &mut history[..slots * n],
            multiplier,
        )
    }
}
