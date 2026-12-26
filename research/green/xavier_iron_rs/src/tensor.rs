//! Zero-dependency tensor, AVX2+FMA SIMD GEMM, exact f64 linear algebra,
//! deterministic RNG, and `X12B` binary dataset loader for Xavier Iron.

#![allow(dead_code)]

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub fn simd_name() -> &'static str {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        return "AVX2+FMA";
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "fma")
    ))]
    {
        return "AVX2";
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        "Scalar"
    }
}

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 + Xoshiro256** RNG
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
    has_spare: bool,
    spare: f64,
}

#[inline]
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut st = seed;
        let s = [
            splitmix64(&mut st),
            splitmix64(&mut st),
            splitmix64(&mut st),
            splitmix64(&mut st),
        ];
        Self {
            s,
            has_spare: false,
            spare: 0.0,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn uniform01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn uniform_idx(&mut self, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % n
    }

    #[inline]
    pub fn normal01(&mut self) -> f64 {
        if self.has_spare {
            self.has_spare = false;
            return self.spare;
        }
        let u1 = self.uniform01().max(1e-12);
        let u2 = self.uniform01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare = r * theta.sin();
        self.has_spare = true;
        r * theta.cos()
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.uniform_idx(i + 1);
            slice.swap(i, j);
        }
    }
}

// ---------------------------------------------------------------------------
// Dense row-major matrices (f32 and f64)
// ---------------------------------------------------------------------------
#[derive(Clone, Debug, Default)]
pub struct MatF {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl MatF {
    pub fn new(rows: usize, cols: usize, val: f32) -> Self {
        Self {
            rows,
            cols,
            data: vec![val; rows * cols],
        }
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::new(rows, cols, 0.0)
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f32) {
        self.data[r * self.cols + c] = v;
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f32] {
        let s = r * self.cols;
        &self.data[s..s + self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        let s = r * self.cols;
        &mut self.data[s..s + self.cols]
    }

    pub fn select_rows(&self, idx: &[usize]) -> Self {
        let mut out = Self::zeros(idx.len(), self.cols);
        for (i, &src) in idx.iter().enumerate() {
            out.row_mut(i).copy_from_slice(self.row(src));
        }
        out
    }

    pub fn slice_rows(&self, start: usize, end: usize) -> Self {
        let e = end.min(self.rows);
        let s = start.min(e);
        let mut out = Self::zeros(e - s, self.cols);
        out.data
            .copy_from_slice(&self.data[s * self.cols..e * self.cols]);
        out
    }

    pub fn to_mat_d(&self) -> MatD {
        MatD {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|&v| v as f64).collect(),
        }
    }

    pub fn serialize<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&(self.rows as u32).to_le_bytes())?;
        w.write_all(&(self.cols as u32).to_le_bytes())?;
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(self.data.as_ptr() as *const u8, self.data.len() * 4)
        };
        w.write_all(bytes)
    }

    pub fn deserialize<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let rows = u32::from_le_bytes(b4) as usize;
        r.read_exact(&mut b4)?;
        let cols = u32::from_le_bytes(b4) as usize;
        let mut data = vec![0f32; rows * cols];
        let bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, data.len() * 4)
        };
        r.read_exact(bytes)?;
        Ok(Self { rows, cols, data })
    }
}

#[derive(Clone, Debug, Default)]
pub struct MatD {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl MatD {
    pub fn new(rows: usize, cols: usize, val: f64) -> Self {
        Self {
            rows,
            cols,
            data: vec![val; rows * cols],
        }
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::new(rows, cols, 0.0)
    }

    pub fn eye(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i, 1.0);
        }
        m
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f64) {
        self.data[r * self.cols + c] = v;
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        let s = r * self.cols;
        &self.data[s..s + self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f64] {
        let s = r * self.cols;
        &mut self.data[s..s + self.cols]
    }

    pub fn to_mat_f(&self) -> MatF {
        MatF {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|&v| v as f32).collect(),
        }
    }

    pub fn serialize<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&(self.rows as u32).to_le_bytes())?;
        w.write_all(&(self.cols as u32).to_le_bytes())?;
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(self.data.as_ptr() as *const u8, self.data.len() * 8)
        };
        w.write_all(bytes)
    }

    pub fn deserialize<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let rows = u32::from_le_bytes(b4) as usize;
        r.read_exact(&mut b4)?;
        let cols = u32::from_le_bytes(b4) as usize;
        let mut data = vec![0f64; rows * cols];
        let bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, data.len() * 8)
        };
        r.read_exact(bytes)?;
        Ok(Self { rows, cols, data })
    }
}

// ---------------------------------------------------------------------------
// AVX2+FMA helpers
// ---------------------------------------------------------------------------
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
pub unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sum2, sum2);
    let sum1 = _mm_add_ss(sum2, shuf2);
    _mm_cvtss_f32(sum1)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
pub unsafe fn fmadd_ps(a: __m256, b: __m256, c: __m256) -> __m256 {
    #[cfg(target_feature = "fma")]
    {
        _mm256_fmadd_ps(a, b, c)
    }
    #[cfg(not(target_feature = "fma"))]
    {
        _mm256_add_ps(_mm256_mul_ps(a, b), c)
    }
}

/// Fast vectorized exp(x) using degree-5 range-reduced polynomial (Cephes-style).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
pub unsafe fn fast_exp256_ps(x: __m256) -> __m256 {
    let lo = _mm256_set1_ps(-87.3);
    let hi = _mm256_set1_ps(88.3);
    let x = _mm256_max_ps(_mm256_min_ps(x, hi), lo);

    let log2e = _mm256_set1_ps(1.44269504088896341);
    let t = _mm256_mul_ps(x, log2e);
    let kf = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let ln2 = _mm256_set1_ps(0.6931471805599453);
    let r = fmadd_ps(_mm256_mul_ps(kf, _mm256_set1_ps(-1.0)), ln2, x);

    // Degree-5 Taylor polynomial for exp(r) on [-ln2/2, ln2/2]
    let c5 = _mm256_set1_ps(1.0 / 120.0);
    let c4 = _mm256_set1_ps(1.0 / 24.0);
    let c3 = _mm256_set1_ps(1.0 / 6.0);
    let c2 = _mm256_set1_ps(0.5);
    let c1 = _mm256_set1_ps(1.0);

    let mut p = fmadd_ps(c5, r, c4);
    p = fmadd_ps(p, r, c3);
    p = fmadd_ps(p, r, c2);
    p = fmadd_ps(p, r, c1);
    p = fmadd_ps(p, r, c1);

    let ki = _mm256_cvtps_epi32(kf);
    let emm0 = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    let pow2k = _mm256_castsi256_ps(emm0);
    _mm256_mul_ps(p, pow2k)
}

#[inline]
pub fn dot_f(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        while i + 16 <= n {
            acc0 = fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
            acc1 = fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 8)),
                _mm256_loadu_ps(bp.add(i + 8)),
                acc1,
            );
            i += 16;
        }
        while i + 8 <= n {
            acc0 = fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
            i += 8;
        }
        let mut s = hsum256_ps(_mm256_add_ps(acc0, acc1));
        while i < n {
            s += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        s
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let mut s = 0.0f32;
        for i in 0..n {
            s += a[i] * b[i];
        }
        s
    }
}

#[inline]
pub fn axpy_f(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        let va = _mm256_set1_ps(alpha);
        let mut i = 0;
        let xp = x.as_ptr();
        let yp = y.as_mut_ptr();
        while i + 8 <= n {
            let vy = _mm256_loadu_ps(yp.add(i));
            let vx = _mm256_loadu_ps(xp.add(i));
            _mm256_storeu_ps(yp.add(i), fmadd_ps(va, vx, vy));
            i += 8;
        }
        while i < n {
            *yp.add(i) += alpha * *xp.add(i);
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for i in 0..n {
            y[i] += alpha * x[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Register-tiled AVX2+FMA GEMMs (f32)
// ---------------------------------------------------------------------------
/// C[M, N] = A[M, K] * B[K, N] (+= if accumulate)
pub fn gemm_nn_f(a: &MatF, b: &MatF, c: &mut MatF, accumulate: bool) {
    let (m, k, n) = (a.rows, a.cols, b.cols);
    debug_assert_eq!(b.rows, k);
    if c.rows != m || c.cols != n {
        *c = MatF::zeros(m, n);
    } else if !accumulate {
        c.data.fill(0.0);
    }
    if m == 0 || k == 0 || n == 0 {
        return;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        let ap = a.data.as_ptr();
        let bp = b.data.as_ptr();
        let cp = c.data.as_mut_ptr();

        let mut i = 0;
        while i + 4 <= m {
            let mut j = 0;
            while j + 16 <= n {
                let mut c00 = _mm256_loadu_ps(cp.add((i) * n + j));
                let mut c01 = _mm256_loadu_ps(cp.add((i) * n + j + 8));
                let mut c10 = _mm256_loadu_ps(cp.add((i + 1) * n + j));
                let mut c11 = _mm256_loadu_ps(cp.add((i + 1) * n + j + 8));
                let mut c20 = _mm256_loadu_ps(cp.add((i + 2) * n + j));
                let mut c21 = _mm256_loadu_ps(cp.add((i + 2) * n + j + 8));
                let mut c30 = _mm256_loadu_ps(cp.add((i + 3) * n + j));
                let mut c31 = _mm256_loadu_ps(cp.add((i + 3) * n + j + 8));
                for p in 0..k {
                    let b0 = _mm256_loadu_ps(bp.add(p * n + j));
                    let b1 = _mm256_loadu_ps(bp.add(p * n + j + 8));
                    let a0 = _mm256_set1_ps(*ap.add((i) * k + p));
                    let a1 = _mm256_set1_ps(*ap.add((i + 1) * k + p));
                    let a2 = _mm256_set1_ps(*ap.add((i + 2) * k + p));
                    let a3 = _mm256_set1_ps(*ap.add((i + 3) * k + p));
                    c00 = fmadd_ps(a0, b0, c00);
                    c01 = fmadd_ps(a0, b1, c01);
                    c10 = fmadd_ps(a1, b0, c10);
                    c11 = fmadd_ps(a1, b1, c11);
                    c20 = fmadd_ps(a2, b0, c20);
                    c21 = fmadd_ps(a2, b1, c21);
                    c30 = fmadd_ps(a3, b0, c30);
                    c31 = fmadd_ps(a3, b1, c31);
                }
                _mm256_storeu_ps(cp.add((i) * n + j), c00);
                _mm256_storeu_ps(cp.add((i) * n + j + 8), c01);
                _mm256_storeu_ps(cp.add((i + 1) * n + j), c10);
                _mm256_storeu_ps(cp.add((i + 1) * n + j + 8), c11);
                _mm256_storeu_ps(cp.add((i + 2) * n + j), c20);
                _mm256_storeu_ps(cp.add((i + 2) * n + j + 8), c21);
                _mm256_storeu_ps(cp.add((i + 3) * n + j), c30);
                _mm256_storeu_ps(cp.add((i + 3) * n + j + 8), c31);
                j += 16;
            }
            for ri in i..i + 4 {
                let mut jj = j;
                while jj + 8 <= n {
                    let mut acc = _mm256_loadu_ps(cp.add(ri * n + jj));
                    for p in 0..k {
                        acc = fmadd_ps(
                            _mm256_set1_ps(*ap.add(ri * k + p)),
                            _mm256_loadu_ps(bp.add(p * n + jj)),
                            acc,
                        );
                    }
                    _mm256_storeu_ps(cp.add(ri * n + jj), acc);
                    jj += 8;
                }
                while jj < n {
                    let mut acc = *cp.add(ri * n + jj);
                    for p in 0..k {
                        acc += *ap.add(ri * k + p) * *bp.add(p * n + jj);
                    }
                    *cp.add(ri * n + jj) = acc;
                    jj += 1;
                }
            }
            i += 4;
        }
        for ri in i..m {
            let mut jj = 0;
            while jj + 8 <= n {
                let mut acc = _mm256_loadu_ps(cp.add(ri * n + jj));
                for p in 0..k {
                    acc = fmadd_ps(
                        _mm256_set1_ps(*ap.add(ri * k + p)),
                        _mm256_loadu_ps(bp.add(p * n + jj)),
                        acc,
                    );
                }
                _mm256_storeu_ps(cp.add(ri * n + jj), acc);
                jj += 8;
            }
            while jj < n {
                let mut acc = *cp.add(ri * n + jj);
                for p in 0..k {
                    acc += *ap.add(ri * k + p) * *bp.add(p * n + jj);
                }
                *cp.add(ri * n + jj) = acc;
                jj += 1;
            }
        }
        return;
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for i in 0..m {
        for p in 0..k {
            let aip = a.get(i, p);
            for j in 0..n {
                c.data[i * n + j] += aip * b.get(p, j);
            }
        }
    }
}

/// C[M, N] = A[M, K] * B[N, K]^T (+ bias[N])
pub fn gemm_nt_bias_slice(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    for i in 0..m {
        let ai = &a[i * k..(i + 1) * k];
        let ci = &mut c[i * n..(i + 1) * n];
        for j in 0..n {
            let bj = &b[j * k..(j + 1) * k];
            let mut s = dot_f(ai, bj);
            if let Some(bv) = bias {
                s += bv[j];
            }
            ci[j] = s;
        }
    }
}

/// Transpose helper `B[N, K] -> Bt[K, N]` for fast AVX2 NN micro-kernel inference.
pub fn transpose_f(src: &MatF) -> MatF {
    let mut dst = MatF::zeros(src.cols, src.rows);
    for r in 0..src.rows {
        for c in 0..src.cols {
            dst.data[c * src.rows + r] = src.data[r * src.cols + c];
        }
    }
    dst
}

/// C[M, N] = A[K, M]^T * B[K, N] (+= if accumulate)
pub fn gemm_tn_f(a: &MatF, b: &MatF, c: &mut MatF, accumulate: bool) {
    let (k, m, n) = (a.rows, a.cols, b.cols);
    debug_assert_eq!(b.rows, k);
    if c.rows != m || c.cols != n {
        *c = MatF::zeros(m, n);
    } else if !accumulate {
        c.data.fill(0.0);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        let ap = a.data.as_ptr();
        let bp = b.data.as_ptr();
        let cp = c.data.as_mut_ptr();
        for p in 0..k {
            let a_row = ap.add(p * m);
            let b_row = bp.add(p * n);
            for i in 0..m {
                let va = _mm256_set1_ps(*a_row.add(i));
                let a_val = *a_row.add(i);
                let c_row = cp.add(i * n);
                let mut j = 0usize;
                while j + 16 <= n {
                    let vb0 = _mm256_loadu_ps(b_row.add(j));
                    let vc0 = _mm256_loadu_ps(c_row.add(j));
                    _mm256_storeu_ps(c_row.add(j), fmadd_ps(va, vb0, vc0));
                    let vb1 = _mm256_loadu_ps(b_row.add(j + 8));
                    let vc1 = _mm256_loadu_ps(c_row.add(j + 8));
                    _mm256_storeu_ps(c_row.add(j + 8), fmadd_ps(va, vb1, vc1));
                    j += 16;
                }
                while j + 8 <= n {
                    let vb = _mm256_loadu_ps(b_row.add(j));
                    let vc = _mm256_loadu_ps(c_row.add(j));
                    _mm256_storeu_ps(c_row.add(j), fmadd_ps(va, vb, vc));
                    j += 8;
                }
                while j < n {
                    *c_row.add(j) += a_val * *b_row.add(j);
                    j += 1;
                }
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for p in 0..k {
        let bp = b.row(p);
        for i in 0..m {
            let a_val = a.data[p * m + i];
            axpy_f(a_val, bp, c.row_mut(i));
        }
    }
}

/// 4x2 register-tiled AVX2+FMA: C[M, N] = A[M, K] * B[N, K]^T (+= if accumulate, + bias if Some)
pub fn gemm_nt_f_bias(
    a: &MatF,
    b: &MatF,
    c: &mut MatF,
    bias: Option<&[f32]>,
    accumulate: bool,
) {
    let (m, k, n) = (a.rows, a.cols, b.rows);
    debug_assert_eq!(b.cols, k);
    if c.rows != m || c.cols != n {
        *c = MatF::zeros(m, n);
    } else if !accumulate {
        // Every element is overwritten when not accumulating
    }
    if m == 0 || n == 0 {
        return;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        let ap = a.data.as_ptr();
        let bp = b.data.as_ptr();
        let cp = c.data.as_mut_ptr();
        let has_b = bias.is_some();
        let bvp = bias.map(|bv| bv.as_ptr()).unwrap_or(std::ptr::null());

        let mut i = 0usize;
        while i + 4 <= m {
            let a0 = ap.add(i * k);
            let a1 = ap.add((i + 1) * k);
            let a2 = ap.add((i + 2) * k);
            let a3 = ap.add((i + 3) * k);
            let c0 = cp.add(i * n);
            let c1 = cp.add((i + 1) * n);
            let c2 = cp.add((i + 2) * n);
            let c3 = cp.add((i + 3) * n);
            let mut j = 0usize;
            while j + 2 <= n {
                let b0 = bp.add(j * k);
                let b1 = bp.add((j + 1) * k);
                let mut v00 = _mm256_setzero_ps();
                let mut v01 = _mm256_setzero_ps();
                let mut v10 = _mm256_setzero_ps();
                let mut v11 = _mm256_setzero_ps();
                let mut v20 = _mm256_setzero_ps();
                let mut v21 = _mm256_setzero_ps();
                let mut v30 = _mm256_setzero_ps();
                let mut v31 = _mm256_setzero_ps();
                let mut p = 0usize;
                while p + 8 <= k {
                    let vb0 = _mm256_loadu_ps(b0.add(p));
                    let vb1 = _mm256_loadu_ps(b1.add(p));
                    let va0 = _mm256_loadu_ps(a0.add(p));
                    let va1 = _mm256_loadu_ps(a1.add(p));
                    let va2 = _mm256_loadu_ps(a2.add(p));
                    let va3 = _mm256_loadu_ps(a3.add(p));
                    v00 = fmadd_ps(va0, vb0, v00);
                    v01 = fmadd_ps(va0, vb1, v01);
                    v10 = fmadd_ps(va1, vb0, v10);
                    v11 = fmadd_ps(va1, vb1, v11);
                    v20 = fmadd_ps(va2, vb0, v20);
                    v21 = fmadd_ps(va2, vb1, v21);
                    v30 = fmadd_ps(va3, vb0, v30);
                    v31 = fmadd_ps(va3, vb1, v31);
                    p += 8;
                }
                let mut s00 = hsum256_ps(v00);
                let mut s01 = hsum256_ps(v01);
                let mut s10 = hsum256_ps(v10);
                let mut s11 = hsum256_ps(v11);
                let mut s20 = hsum256_ps(v20);
                let mut s21 = hsum256_ps(v21);
                let mut s30 = hsum256_ps(v30);
                let mut s31 = hsum256_ps(v31);
                while p < k {
                    let vb0 = *b0.add(p);
                    let vb1 = *b1.add(p);
                    let va0 = *a0.add(p);
                    let va1 = *a1.add(p);
                    let va2 = *a2.add(p);
                    let va3 = *a3.add(p);
                    s00 += va0 * vb0;
                    s01 += va0 * vb1;
                    s10 += va1 * vb0;
                    s11 += va1 * vb1;
                    s20 += va2 * vb0;
                    s21 += va2 * vb1;
                    s30 += va3 * vb0;
                    s31 += va3 * vb1;
                    p += 1;
                }
                if has_b {
                    let bj0 = *bvp.add(j);
                    let bj1 = *bvp.add(j + 1);
                    s00 += bj0; s01 += bj1;
                    s10 += bj0; s11 += bj1;
                    s20 += bj0; s21 += bj1;
                    s30 += bj0; s31 += bj1;
                }
                if accumulate {
                    *c0.add(j) += s00; *c0.add(j + 1) += s01;
                    *c1.add(j) += s10; *c1.add(j + 1) += s11;
                    *c2.add(j) += s20; *c2.add(j + 1) += s21;
                    *c3.add(j) += s30; *c3.add(j + 1) += s31;
                } else {
                    *c0.add(j) = s00; *c0.add(j + 1) = s01;
                    *c1.add(j) = s10; *c1.add(j + 1) = s11;
                    *c2.add(j) = s20; *c2.add(j + 1) = s21;
                    *c3.add(j) = s30; *c3.add(j + 1) = s31;
                }
                j += 2;
            }
            while j < n {
                let b0 = bp.add(j * k);
                let bj = if has_b { *bvp.add(j) } else { 0.0 };
                let (mut s0, mut s1, mut s2, mut s3) = (bj, bj, bj, bj);
                for p in 0..k {
                    let bv = *b0.add(p);
                    s0 += *a0.add(p) * bv;
                    s1 += *a1.add(p) * bv;
                    s2 += *a2.add(p) * bv;
                    s3 += *a3.add(p) * bv;
                }
                if accumulate {
                    *c0.add(j) += s0; *c1.add(j) += s1; *c2.add(j) += s2; *c3.add(j) += s3;
                } else {
                    *c0.add(j) = s0; *c1.add(j) = s1; *c2.add(j) = s2; *c3.add(j) = s3;
                }
                j += 1;
            }
            i += 4;
        }
        while i < m {
            let ai = &a.data[i * k..(i + 1) * k];
            let ci = &mut c.data[i * n..(i + 1) * n];
            for j in 0..n {
                let mut d = dot_f(ai, &b.data[j * k..(j + 1) * k]);
                if has_b {
                    d += *bvp.add(j);
                }
                if accumulate {
                    ci[j] += d;
                } else {
                    ci[j] = d;
                }
            }
            i += 1;
        }
        return;
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for i in 0..m {
        let ai = a.row(i);
        let ci = c.row_mut(i);
        for j in 0..n {
            let mut d = dot_f(ai, b.row(j));
            if let Some(bv) = bias {
                d += bv[j];
            }
            if accumulate {
                ci[j] += d;
            } else {
                ci[j] = d;
            }
        }
    }
}

/// C[M, N] = A[M, K] * B[N, K]^T (+= if accumulate)
pub fn gemm_nt_f(a: &MatF, b: &MatF, c: &mut MatF, accumulate: bool) {
    gemm_nt_f_bias(a, b, c, None, accumulate);
}

/// Fast AVX2 SiLU in-place: x * sigmoid(x)
pub fn silu_inplace_f(x: &mut [f32]) {
    let n = x.len();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        let one = _mm256_set1_ps(1.0);
        let neg1 = _mm256_set1_ps(-1.0);
        let mut i = 0;
        let p = x.as_mut_ptr();
        while i + 8 <= n {
            let v = _mm256_loadu_ps(p.add(i));
            let em = fast_exp256_ps(_mm256_mul_ps(v, neg1));
            let sig = _mm256_div_ps(one, _mm256_add_ps(one, em));
            _mm256_storeu_ps(p.add(i), _mm256_mul_ps(v, sig));
            i += 8;
        }
        while i < n {
            let v = *p.add(i);
            let s = 1.0 / (1.0 + (-v).exp());
            *p.add(i) = v * s;
            i += 1;
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for v in x.iter_mut() {
        let s = 1.0 / (1.0 + (-*v).exp());
        *v *= s;
    }
}

#[inline]
pub fn sigmoid_f(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn silu_f(x: f32) -> f32 {
    x * sigmoid_f(x)
}

#[inline]
pub fn silu_bwd_f(x: f32, dy: f32) -> f32 {
    let s = sigmoid_f(x);
    dy * s * (1.0 + x * (1.0 - s))
}

/// Fast vectorized AVX2+FMA SiLU backward in-place: `dy[i] *= sig(z[i]) * (1 + z[i] * (1 - sig(z[i])))`
pub fn silu_bwd_inplace_f(z: &[f32], dy: &mut [f32]) {
    let n = z.len();
    debug_assert_eq!(dy.len(), n);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        let one = _mm256_set1_ps(1.0);
        let neg1 = _mm256_set1_ps(-1.0);
        let zp = z.as_ptr();
        let dyp = dy.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let vz = _mm256_loadu_ps(zp.add(i));
            let vdy = _mm256_loadu_ps(dyp.add(i));
            let em = fast_exp256_ps(_mm256_mul_ps(vz, neg1));
            let sig = _mm256_div_ps(one, _mm256_add_ps(one, em));
            let onemsig = _mm256_sub_ps(one, sig);
            let inner = fmadd_ps(vz, onemsig, one);
            let grad = _mm256_mul_ps(vdy, _mm256_mul_ps(sig, inner));
            _mm256_storeu_ps(dyp.add(i), grad);
            i += 8;
        }
        while i < n {
            let zv = *zp.add(i);
            let s = sigmoid_f(zv);
            *dyp.add(i) *= s * (1.0 + zv * (1.0 - s));
            i += 1;
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for i in 0..n {
        dy[i] = silu_bwd_f(z[i], dy[i]);
    }
}

// ---------------------------------------------------------------------------
// Exact f64 Linear Algebra (QR, Jacobi eigh, Thin SVD, Cholesky)
// ---------------------------------------------------------------------------
pub fn matmul_nn_d(a: &MatD, b: &MatD) -> MatD {
    let (m, k, n) = (a.rows, a.cols, b.cols);
    debug_assert_eq!(b.rows, k);
    let mut c = MatD::zeros(m, n);
    for i in 0..m {
        for p in 0..k {
            let aip = a.data[i * k + p];
            let bp = &b.data[p * n..(p + 1) * n];
            let ci = &mut c.data[i * n..(i + 1) * n];
            for j in 0..n {
                ci[j] += aip * bp[j];
            }
        }
    }
    c
}

pub fn matmul_tn_d(a: &MatD, b: &MatD) -> MatD {
    let (k, m, n) = (a.rows, a.cols, b.cols);
    debug_assert_eq!(b.rows, k);
    let mut c = MatD::zeros(m, n);
    for p in 0..k {
        let ap = &a.data[p * m..(p + 1) * m];
        let bp = &b.data[p * n..(p + 1) * n];
        for i in 0..m {
            let api = ap[i];
            let ci = &mut c.data[i * n..(i + 1) * n];
            for j in 0..n {
                ci[j] += api * bp[j];
            }
        }
    }
    c
}

pub fn matmul_nt_d(a: &MatD, b: &MatD) -> MatD {
    let (m, k, n) = (a.rows, a.cols, b.rows);
    debug_assert_eq!(b.cols, k);
    let mut c = MatD::zeros(m, n);
    for i in 0..m {
        let ai = &a.data[i * k..(i + 1) * k];
        for j in 0..n {
            let bj = &b.data[j * k..(j + 1) * k];
            let mut s = 0.0;
            for p in 0..k {
                s += ai[p] * bj[p];
            }
            c.data[i * n + j] = s;
        }
    }
    c
}

/// Reduced Modified Gram-Schmidt QR with double re-orthogonalization.
pub fn qr_reduced(a: &MatD) -> (MatD, MatD) {
    let (m, n) = (a.rows, a.cols);
    let k = m.min(n);
    let mut q = MatD::zeros(m, k);
    let mut r = MatD::zeros(k, n);
    let mut v = vec![0.0f64; m];

    for j in 0..k {
        for i in 0..m {
            v[i] = a.get(i, j);
        }
        // Two passes of MGS for machine-precision orthogonality
        for _pass in 0..2 {
            for p in 0..j {
                let mut dot = 0.0;
                for i in 0..m {
                    dot += q.get(i, p) * v[i];
                }
                r.set(p, j, r.get(p, j) + dot);
                for i in 0..m {
                    v[i] -= dot * q.get(i, p);
                }
            }
        }
        let mut norm = 0.0;
        for i in 0..m {
            norm += v[i] * v[i];
        }
        norm = norm.sqrt();
        r.set(j, j, norm);
        if norm > 1e-14 {
            let inv = 1.0 / norm;
            for i in 0..m {
                q.set(i, j, v[i] * inv);
            }
        }
    }
    for j in k..n {
        for p in 0..k {
            let mut dot = 0.0;
            for i in 0..m {
                dot += q.get(i, p) * a.get(i, j);
            }
            r.set(p, j, dot);
        }
    }
    (q, r)
}

/// Cyclic Jacobi eigendecomposition for symmetric `n x n` matrix.
/// Returns `(eigenvalues_ascending, eigenvectors_columns)`.
pub fn eigh_sym(s_in: &MatD) -> (Vec<f64>, MatD) {
    let n = s_in.rows;
    debug_assert_eq!(s_in.cols, n);
    let mut a = s_in.clone();
    // Symmetrize
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (a.get(i, j) + a.get(j, i));
            a.set(i, j, avg);
            a.set(j, i, avg);
        }
    }
    let mut v = MatD::eye(n);

    for _sweep in 0..80 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a.get(p, q).abs());
            }
        }
        if max_off < 1e-15 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a.get(p, q);
                if apq.abs() < 1e-16 {
                    continue;
                }
                let app = a.get(p, p);
                let aqq = a.get(q, q);
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a.set(p, p, app - t * apq);
                a.set(q, q, aqq + t * apq);
                a.set(p, q, 0.0);
                a.set(q, p, 0.0);

                for k in 0..n {
                    if k != p && k != q {
                        let akp = a.get(k, p);
                        let akq = a.get(k, q);
                        let np = c * akp - s * akq;
                        let nq = s * akp + c * akq;
                        a.set(k, p, np);
                        a.set(p, k, np);
                        a.set(k, q, nq);
                        a.set(q, k, nq);
                    }
                }
                for k in 0..n {
                    let vkp = v.get(k, p);
                    let vkq = v.get(k, q);
                    v.set(k, p, c * vkp - s * vkq);
                    v.set(k, q, s * vkp + c * vkq);
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a.get(i, i)
            .partial_cmp(&a.get(j, j))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut evals = vec![0.0f64; n];
    let mut evecs = MatD::zeros(n, n);
    for (col, &src) in order.iter().enumerate() {
        evals[col] = a.get(src, src);
        for row in 0..n {
            evecs.set(row, col, v.get(row, src));
        }
    }
    (evals, evecs)
}

pub struct ThinSvd {
    pub u: MatD,   // [m, k]
    pub s: Vec<f64>, // [k] descending
    pub v: MatD,   // [n, k]
}

/// Thin SVD via Gram eigendecomposition (exact for well-conditioned small/medium matrices).
pub fn svd_thin(m_mat: &MatD) -> ThinSvd {
    let (m, n) = (m_mat.rows, m_mat.cols);
    let k = m.min(n);
    if m >= n {
        let g = matmul_tn_d(m_mat, m_mat);
        let (evals, evecs) = eigh_sym(&g);
        let mut s = vec![0.0f64; k];
        let mut v = MatD::zeros(n, k);
        let mut u = MatD::zeros(m, k);
        for j in 0..k {
            let idx = n - 1 - j;
            let sv = evals[idx].max(0.0).sqrt();
            s[j] = sv;
            for r in 0..n {
                v.set(r, j, evecs.get(r, idx));
            }
            if sv > 1e-12 {
                let inv = 1.0 / sv;
                for i in 0..m {
                    let mut sum = 0.0;
                    for r in 0..n {
                        sum += m_mat.get(i, r) * v.get(r, j);
                    }
                    u.set(i, j, sum * inv);
                }
            }
        }
        // Re-orthogonalize U columns for degenerate singular values
        for j in 0..k {
            if s[j] <= 1e-12 {
                continue;
            }
            for p in 0..j {
                let mut dot = 0.0;
                for i in 0..m {
                    dot += u.get(i, p) * u.get(i, j);
                }
                for i in 0..m {
                    u.set(i, j, u.get(i, j) - dot * u.get(i, p));
                }
            }
            let mut nrm = 0.0;
            for i in 0..m {
                let val = u.get(i, j);
                nrm += val * val;
            }
            nrm = nrm.sqrt();
            if nrm > 1e-12 {
                for i in 0..m {
                    u.set(i, j, u.get(i, j) / nrm);
                }
            }
        }
        ThinSvd { u, s, v }
    } else {
        let g = matmul_nt_d(m_mat, m_mat);
        let (evals, evecs) = eigh_sym(&g);
        let mut s = vec![0.0f64; k];
        let mut u = MatD::zeros(m, k);
        let mut v = MatD::zeros(n, k);
        for j in 0..k {
            let idx = m - 1 - j;
            let sv = evals[idx].max(0.0).sqrt();
            s[j] = sv;
            for i in 0..m {
                u.set(i, j, evecs.get(i, idx));
            }
            if sv > 1e-12 {
                let inv = 1.0 / sv;
                for r in 0..n {
                    let mut sum = 0.0;
                    for i in 0..m {
                        sum += m_mat.get(i, r) * u.get(i, j);
                    }
                    v.set(r, j, sum * inv);
                }
            }
        }
        ThinSvd { u, s, v }
    }
}

pub struct CholeskyResult {
    pub ok: bool,
    pub l: MatD,
    pub inv: MatD,
    pub logdet: f64,
}

pub fn cholesky_inv_logdet(a: &MatD) -> CholeskyResult {
    let n = a.rows;
    let mut l = MatD::zeros(n, n);
    let mut logdet = 0.0;
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a.get(i, j);
            for k in 0..j {
                sum -= l.get(i, k) * l.get(j, k);
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return CholeskyResult {
                        ok: false,
                        l,
                        inv: MatD::zeros(n, n),
                        logdet: f64::NAN,
                    };
                }
                let diag = sum.sqrt();
                l.set(i, j, diag);
                logdet += 2.0 * diag.ln();
            } else {
                l.set(i, j, sum / l.get(j, j));
            }
        }
    }
    let mut inv = MatD::zeros(n, n);
    let mut y = vec![0.0f64; n];
    let mut x = vec![0.0f64; n];
    for col in 0..n {
        // Solve L y = e_col
        for i in 0..n {
            let mut sum = if i == col { 1.0 } else { 0.0 };
            for k in 0..i {
                sum -= l.get(i, k) * y[k];
            }
            y[i] = sum / l.get(i, i);
        }
        // Solve L^T x = y
        for i in (0..n).rev() {
            let mut sum = y[i];
            for k in (i + 1)..n {
                sum -= l.get(k, i) * x[k];
            }
            x[i] = sum / l.get(i, i);
        }
        for i in 0..n {
            inv.set(i, col, x[i]);
        }
    }
    CholeskyResult {
        ok: true,
        l,
        inv,
        logdet,
    }
}

// ---------------------------------------------------------------------------
// Shared `X12B` v1 binary dataset loader (bit-identical vs C++20 & PyTorch)
// ---------------------------------------------------------------------------
#[derive(Default)]
pub struct X12Dataset {
    pub f32_map: HashMap<String, MatF>,
    pub i64_map: HashMap<String, Vec<i64>>,
    pub f64_map: HashMap<String, MatD>,
}

impl X12Dataset {
    pub fn get_f(&self, name: &str) -> &MatF {
        self.f32_map
            .get(name)
            .unwrap_or_else(|| panic!("missing f32 tensor: {name}"))
    }
    pub fn get_i(&self, name: &str) -> &Vec<i64> {
        self.i64_map
            .get(name)
            .unwrap_or_else(|| panic!("missing i64 tensor: {name}"))
    }
    pub fn get_d(&self, name: &str) -> &MatD {
        self.f64_map
            .get(name)
            .unwrap_or_else(|| panic!("missing f64 tensor: {name}"))
    }
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

pub fn load_x12bin(path: impl AsRef<Path>) -> io::Result<X12Dataset> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    if &magic != b"X12B" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad X12B magic"));
    }
    let _ver = read_u32(&mut f)?;
    let count = read_u32(&mut f)? as usize;
    let mut ds = X12Dataset::default();
    for _ in 0..count {
        let nlen = read_u32(&mut f)? as usize;
        let mut nbuf = vec![0u8; nlen];
        f.read_exact(&mut nbuf)?;
        let name = String::from_utf8(nbuf)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad tensor name"))?;
        let dtype = read_u32(&mut f)?;
        let rows = read_u32(&mut f)? as usize;
        let cols = read_u32(&mut f)? as usize;
        let elems = rows * cols;
        match dtype {
            0 => {
                let mut data = vec![0f32; elems];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, elems * 4)
                };
                f.read_exact(bytes)?;
                ds.f32_map.insert(name, MatF { rows, cols, data });
            }
            1 => {
                let mut data = vec![0i64; elems];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, elems * 8)
                };
                f.read_exact(bytes)?;
                ds.i64_map.insert(name, data);
            }
            2 => {
                let mut data = vec![0f64; elems];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, elems * 8)
                };
                f.read_exact(bytes)?;
                ds.f64_map.insert(name, MatD { rows, cols, data });
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unknown X12B dtype",
                ));
            }
        }
    }
    Ok(ds)
}
