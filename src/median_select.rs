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
//! Median selection networks shared by the SIMD 5x5 and 7x7 median kernels.
//!
//! Each is Batcher's odd-even merge sort with every operation the median output does not depend
//! on removed. The `sorted_columns` variants expect every window column already sorted, which
//! lets a kernel sort each column once per row and share it between the windows it belongs to. `x i j` is a compare-exchange (min to `i`, max to `j`), `l i j` keeps only the
//! min in `i`, `h i j` keeps only the max in `j`.

macro_rules! median_select_ops {
    (@ x $s:ident $v:ident $i:literal $j:literal) => {
        let (a, b) = ($v[$i], $v[$j]);
        $v[$i] = $s::min(a, b);
        $v[$j] = $s::max(a, b);
    };
    (@ l $s:ident $v:ident $i:literal $j:literal) => {
        $v[$i] = $s::min($v[$i], $v[$j]);
    };
    (@ h $s:ident $v:ident $i:literal $j:literal) => {
        $v[$j] = $s::max($v[$i], $v[$j]);
    };
    ($s:ident, $v:ident; $($op:ident $i:literal $j:literal),* $(,)?) => {
        $( $crate::median_select::median_select_ops!(@ $op $s $v $i $j); )*
    };
}

/// Median of 25: leaves it in `$v[12]`. 89 compare-exchanges and 24 single
/// min/max, 202 operations in total.
#[allow(unused_macros)]
macro_rules! median_select_25 {
    ($s:ident, $v:ident) => {
        $crate::median_select::median_select_ops!(
            $s, $v;
             x 0 1, x 2 3, x 0 2, x 1 3, x 1 2, x 4 5, x 6 7, x 4 6, x 5 7, x 5 6, x 0 4, x 2 6,
             x 2 4, x 1 5, x 3 7, x 3 5, x 1 2, x 3 4, x 5 6, x 8 9, x 10 11, x 8 10, x 9 11, x 9 10,
             x 12 13, x 14 15, x 12 14, x 13 15, x 13 14, x 8 12, x 10 14, x 10 12, x 9 13, x 11 15,
             x 11 13, x 9 10, x 11 12, x 13 14, x 0 8, x 4 12, x 4 8, x 2 10, x 6 14, x 6 10, x 2 4,
             x 6 8, x 10 12, x 1 9, x 5 13, x 5 9, x 3 11, l 7 15, x 7 11, x 3 5, x 7 9, x 11 13,
             x 1 2, x 3 4, x 5 6, x 7 8, x 9 10, x 11 12, l 13 14, x 16 17, x 18 19, x 16 18,
             x 17 19, x 17 18, x 20 21, x 22 23, x 20 22, x 21 23, x 21 22, x 16 20, x 18 22,
             x 18 20, x 17 21, x 19 23, x 19 21, x 17 18, x 19 20, x 21 22, x 16 24, x 20 24,
             x 18 20, x 22 24, x 19 21, x 17 18, x 19 20, x 21 22, x 23 24, h 0 16, l 8 24, h 8 16,
             h 4 20, l 12 20, l 12 16, h 2 18, l 10 18, l 6 22, h 6 10, h 10 12, h 1 17, h 9 17,
             h 5 21, l 13 21, l 13 17, h 3 19, l 11 19, l 7 23, h 7 11, l 11 13, h 11 12,
        );
    };
}

/// Median of 49: leaves it in `$v[24]`. 271 compare-exchanges and 48 single
/// min/max, 590 operations in total.
#[allow(unused_macros)]
macro_rules! median_select_49 {
    ($s:ident, $v:ident) => {
        $crate::median_select::median_select_ops!(
            $s, $v;
             x 0 1, x 2 3, x 0 2, x 1 3, x 1 2, x 4 5, x 6 7, x 4 6, x 5 7, x 5 6, x 0 4, x 2 6,
             x 2 4, x 1 5, x 3 7, x 3 5, x 1 2, x 3 4, x 5 6, x 8 9, x 10 11, x 8 10, x 9 11, x 9 10,
             x 12 13, x 14 15, x 12 14, x 13 15, x 13 14, x 8 12, x 10 14, x 10 12, x 9 13, x 11 15,
             x 11 13, x 9 10, x 11 12, x 13 14, x 0 8, x 4 12, x 4 8, x 2 10, x 6 14, x 6 10, x 2 4,
             x 6 8, x 10 12, x 1 9, x 5 13, x 5 9, x 3 11, x 7 15, x 7 11, x 3 5, x 7 9, x 11 13,
             x 1 2, x 3 4, x 5 6, x 7 8, x 9 10, x 11 12, x 13 14, x 16 17, x 18 19, x 16 18,
             x 17 19, x 17 18, x 20 21, x 22 23, x 20 22, x 21 23, x 21 22, x 16 20, x 18 22,
             x 18 20, x 17 21, x 19 23, x 19 21, x 17 18, x 19 20, x 21 22, x 24 25, x 26 27,
             x 24 26, x 25 27, x 25 26, x 28 29, x 30 31, x 28 30, x 29 31, x 29 30, x 24 28,
             x 26 30, x 26 28, x 25 29, x 27 31, x 27 29, x 25 26, x 27 28, x 29 30, x 16 24,
             x 20 28, x 20 24, x 18 26, x 22 30, x 22 26, x 18 20, x 22 24, x 26 28, x 17 25,
             x 21 29, x 21 25, x 19 27, x 23 31, x 23 27, x 19 21, x 23 25, x 27 29, x 17 18,
             x 19 20, x 21 22, x 23 24, x 25 26, x 27 28, x 29 30, x 0 16, x 8 24, x 8 16, x 4 20,
             x 12 28, x 12 20, x 4 8, x 12 16, x 20 24, x 2 18, x 10 26, x 10 18, x 6 22, l 14 30,
             x 14 22, x 6 10, x 14 18, x 22 26, x 2 4, x 6 8, x 10 12, x 14 16, x 18 20, x 22 24,
             x 26 28, x 1 17, x 9 25, x 9 17, x 5 21, x 13 29, x 13 21, x 5 9, x 13 17, x 21 25,
             x 3 19, x 11 27, x 11 19, x 7 23, l 15 31, x 15 23, x 7 11, x 15 19, x 23 27, x 3 5,
             x 7 9, x 11 13, x 15 17, x 19 21, x 23 25, l 27 29, x 1 2, x 3 4, x 5 6, x 7 8, x 9 10,
             x 11 12, x 13 14, x 15 16, x 17 18, x 19 20, x 21 22, x 23 24, x 25 26, l 27 28,
             x 32 33, x 34 35, x 32 34, x 33 35, x 33 34, x 36 37, x 38 39, x 36 38, x 37 39,
             x 37 38, x 32 36, x 34 38, x 34 36, x 33 37, x 35 39, x 35 37, x 33 34, x 35 36,
             x 37 38, x 40 41, x 42 43, x 40 42, x 41 43, x 41 42, x 44 45, x 46 47, x 44 46,
             x 45 47, x 45 46, x 40 44, x 42 46, x 42 44, x 41 45, x 43 47, x 43 45, x 41 42,
             x 43 44, x 45 46, x 32 40, x 36 44, x 36 40, x 34 42, x 38 46, x 38 42, x 34 36,
             x 38 40, x 42 44, x 33 41, x 37 45, x 37 41, x 35 43, x 39 47, x 39 43, x 35 37,
             x 39 41, x 43 45, x 33 34, x 35 36, x 37 38, x 39 40, x 41 42, x 43 44, x 45 46,
             x 32 48, x 40 48, x 36 40, x 44 48, x 38 42, x 34 36, x 38 40, x 42 44, x 46 48,
             x 37 41, x 39 43, x 35 37, x 39 41, x 43 45, x 33 34, x 35 36, x 37 38, x 39 40,
             x 41 42, x 43 44, x 45 46, x 47 48, h 0 32, l 16 48, h 16 32, h 8 40, l 24 40, l 24 32,
             h 4 36, l 20 36, l 12 44, h 12 20, h 20 24, h 2 34, h 18 34, h 10 42, l 26 42, l 26 34,
             h 6 38, l 22 38, l 14 46, h 14 22, l 22 26, h 22 24, h 1 33, h 17 33, h 9 41, l 25 41,
             l 25 33, h 5 37, l 21 37, l 13 45, h 13 21, h 21 25, h 3 35, h 19 35, h 11 43, l 27 43,
             l 27 35, h 7 39, l 23 39, l 15 47, h 15 23, l 23 27, l 23 25, h 23 24,
        );
    };
}

/// Sorts 5 values ascending (9 compare-exchanges).
#[allow(unused_macros)]
macro_rules! median_sort_5 {
    ($s:ident, $v:ident) => {
        $crate::median_select::median_select_ops!(
            $s, $v;
            x 0 3, x 1 4, x 0 2, x 1 3, x 0 1, x 2 4, x 1 2, x 3 4, x 2 3,
        );
    };
}

/// Median of 25 values given as 5 ascending columns of 5: `$v[5 * c + r]` is the `r`-th
/// smallest of column `c`. Evaluates to the median. 50 compare-exchanges and 24
/// single min/max, 124 operations in total.
#[allow(unused_macros)]
macro_rules! median_select_25_sorted_columns {
    ($s:ident, $v:ident) => {{
        $crate::median_select::median_select_ops!(
            $s, $v;
            x 0 5, x 4 9, x 4 5, x 2 7, x 2 4, x 7 5, x 1 6, x 3 8, x 3 6, x 1 2, x 3 4, x 6 7,
            x 8 5, x 15 20, x 19 24, x 19 20, x 17 22, x 17 19, x 22 20, x 16 21, x 18 23,
            x 18 21, x 16 17, x 18 19, x 21 22, x 23 20, x 10 15, x 20 15, x 14 19, x 14 20,
            x 19 15, x 12 17, x 22 17, x 12 14, x 22 20, x 17 19, x 11 16, x 24 16, x 21 24,
            x 13 18, x 23 18, x 13 21, x 23 24, x 18 16, x 11 12, x 13 14, x 21 22, x 23 20,
            x 24 17, x 18 19, l 16 15, h 0 10, l 5 20, h 5 10, h 4 14, l 19 14, l 19 10,
            h 2 12, l 17 12, l 7 22, h 7 17, h 17 19, h 1 11, l 9 24, h 9 11, h 6 21, l 16 21,
            l 16 11, h 3 13, l 18 13, l 8 23, h 8 18, l 18 16, h 18 19,
        );
        $v[19]
    }};
}

/// Sorts 7 values ascending (16 compare-exchanges).
#[allow(unused_macros)]
macro_rules! median_sort_7 {
    ($s:ident, $v:ident) => {
        $crate::median_select::median_select_ops!(
            $s, $v;
            x 0 6, x 2 3, x 4 5, x 0 2, x 1 4, x 3 6, x 0 1, x 2 5, x 3 4, x 1 2, x 4 6, x 2 3,
            x 4 5, x 1 2, x 3 4, x 5 6,
        );
    };
}

/// Median of 49 values given as 7 ascending columns of 7: `$v[7 * c + r]` is the `r`-th
/// smallest of column `c`. Evaluates to the median. 157 compare-exchanges and 48
/// single min/max, 362 operations in total.
#[allow(unused_macros)]
macro_rules! median_select_49_sorted_columns {
    ($s:ident, $v:ident) => {{
        $crate::median_select::median_select_ops!(
            $s, $v;
            x 7 14, x 11 18, x 11 14, x 9 16, x 13 20, x 13 16, x 9 11, x 13 14, x 16 18,
            x 8 15, x 12 19, x 12 15, x 10 17, x 10 12, x 17 15, x 8 9, x 10 11, x 12 13,
            x 17 14, x 15 16, x 19 18, x 0 7, x 14 7, x 4 11, x 18 11, x 4 14, x 18 7, x 2 9,
            x 16 9, x 6 13, x 6 16, x 13 9, x 2 4, x 6 14, x 16 18, x 13 7, x 9 11, x 1 8,
            x 15 8, x 5 12, x 20 12, x 5 15, x 20 8, x 3 10, x 19 10, x 17 19, x 3 5, x 17 15,
            x 19 20, x 10 8, x 1 2, x 3 4, x 5 6, x 17 14, x 15 16, x 19 18, x 20 13, x 10 7,
            x 8 9, x 12 11, x 21 28, x 25 32, x 25 28, x 23 30, x 27 34, x 27 30, x 23 25,
            x 27 28, x 30 32, x 22 29, x 26 33, x 26 29, x 24 31, x 24 26, x 31 29, x 22 23,
            x 24 25, x 26 27, x 31 28, x 29 30, x 33 32, x 35 42, x 39 46, x 39 42, x 37 44,
            x 41 48, x 41 44, x 37 39, x 41 42, x 44 46, x 36 43, x 40 47, x 40 43, x 38 45,
            x 38 40, x 45 43, x 36 37, x 38 39, x 40 41, x 45 42, x 43 44, x 47 46, x 21 35,
            x 28 42, x 28 35, x 25 39, x 32 46, x 32 39, x 25 28, x 32 35, x 39 42, x 23 37,
            x 30 44, x 30 37, x 27 41, x 27 30, x 41 37, x 23 25, x 27 28, x 30 32, x 41 35,
            x 37 39, x 44 42, x 22 36, x 29 43, x 29 36, x 26 40, x 34 48, x 34 40, x 26 29,
            x 34 36, x 40 43, x 24 38, x 33 47, x 33 38, x 31 45, x 31 33, x 45 38, x 24 26,
            x 31 29, x 33 34, x 45 36, x 38 40, x 47 43, x 22 23, x 24 25, x 26 27, x 31 28,
            x 29 30, x 33 32, x 34 41, x 45 35, x 36 37, x 38 39, x 40 44, x 47 42, x 43 46,
            h 0 21, l 7 35, h 7 21, h 14 28, l 42 28, l 42 21, h 4 25, l 11 39, l 11 25,
            l 18 32, h 18 11, h 11 42, h 2 23, l 9 37, h 9 23, h 16 30, l 46 30, l 46 23,
            h 6 27, l 44 27, l 13 41, h 13 44, l 44 46, h 44 42, h 1 22, l 8 36, h 8 22,
            h 15 29, l 43 29, l 43 22, h 5 26, l 40 26, l 20 34, h 20 40, h 40 43, h 3 24,
            l 12 38, h 12 24, h 19 33, l 48 33, l 48 24, h 17 31, l 47 31, l 10 45, h 10 47,
            l 47 48, l 47 43, h 47 42,
        );
        $v[42]
    }};
}

pub(crate) use median_select_ops;
#[allow(unused_imports)]
pub(crate) use {
    median_select_25, median_select_25_sorted_columns, median_select_49,
    median_select_49_sorted_columns, median_sort_5, median_sort_7,
};
