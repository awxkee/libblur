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
//! Normalize the integer weighted sums used in both Stack Blur passes.
use crate::reciprocal::{SumDivider, U16_SIGNED_RADIUS};

/// The divider of the sums of 16-bit samples that a stack of `radius` holds:
/// the weights add up to `(radius + 1)²`.
pub(crate) fn stack_divider(radius: u32) -> (SumDivider, i32) {
    let side = radius + 1;
    let div = side * side;
    if (U16_SIGNED_RADIUS..255).contains(&radius) {
        // Keep the correction for a reciprocal rounded down, but drop
        // the Gaussian half-divisor because stack blur truncates.
        let (by, initial) = SumDivider::for_square(side, 65535);
        return (by, initial - (div / 2) as i32);
    }
    // At radius 255 the divisor is 65536, so the multiplier is exact
    // even for values above i32::MAX.
    let top = (65535 * div as u64).min(i32::MAX as u64) as u32;
    (SumDivider::new(div, top), 0)
}
