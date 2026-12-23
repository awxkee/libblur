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
use crate::reciprocal::{Reciprocal, WideReciprocal};

/// How a window's sum becomes a sample.
///
/// An integer sum is divided exactly and rounded down, so a flat image stays
/// flat.
pub(crate) trait StackSum: Copy {
    /// What stands for one over the weights' sum, `(radius + 1)²`.
    type Scale: Copy;

    fn scale(radius: u32) -> Self::Scale;
    /// `self` over the weights' sum. An integer sum must not be negative.
    fn normalized(self, scale: Self::Scale) -> Self;
}

impl StackSum for i32 {
    type Scale = Reciprocal;

    #[inline(always)]
    fn scale(radius: u32) -> Reciprocal {
        Reciprocal::new((radius + 1) * (radius + 1))
    }

    #[inline(always)]
    fn normalized(self, scale: Reciprocal) -> i32 {
        scale.divide(self)
    }
}

/// The 16-bit samples at radii the 32-bit sums do not reach.
impl StackSum for i64 {
    type Scale = WideReciprocal;

    #[inline(always)]
    fn scale(radius: u32) -> WideReciprocal {
        WideReciprocal::new((radius as u64 + 1) * (radius as u64 + 1))
    }

    #[inline(always)]
    fn normalized(self, scale: WideReciprocal) -> i64 {
        scale.divide(self)
    }
}

impl StackSum for f32 {
    type Scale = f32;

    #[inline(always)]
    fn scale(radius: u32) -> f32 {
        let side = radius as f32 + 1.;
        1. / (side * side)
    }

    #[inline(always)]
    fn normalized(self, scale: f32) -> f32 {
        self * scale
    }
}
