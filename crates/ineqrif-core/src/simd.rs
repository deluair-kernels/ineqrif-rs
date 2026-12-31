//! Companion ARM64 + NEON hot-loop kernels with exact portable Rust fallbacks.

#[cfg(has_neon_asm)]
unsafe extern "C" {
    fn ineqrif_neon_weighted_dot(w: *const f64, x: *const f64, y: *const f64, n: usize) -> f64;
    fn ineqrif_neon_weighted_moments(y: *const f64, w: *const f64, n: usize, out_3: *mut f64);
    fn ineqrif_neon_weighted_rank_stats(
        x: *const f64,
        y: *const f64,
        w: *const f64,
        n: usize,
        out_6: *mut f64,
    );
    fn ineqrif_neon_gini_core(
        y_sorted: *const f64,
        w_sorted: *const f64,
        n: usize,
        out_3: *mut f64,
    );
}

/// Returns true when the compiled binary links the native ARM64+NEON assembly kernels.
#[inline]
pub const fn has_neon_asm() -> bool {
    cfg!(has_neon_asm)
}

/// Weighted dot product: sum_i w[i] * x[i] * y[i].
#[inline]
pub fn weighted_dot(w: &[f64], x: &[f64], y: &[f64]) -> f64 {
    let n = w.len().min(x.len()).min(y.len());
    #[cfg(has_neon_asm)]
    {
        // SAFETY: pointers are valid for `n` elements of `f64`.
        unsafe { ineqrif_neon_weighted_dot(w.as_ptr(), x.as_ptr(), y.as_ptr(), n) }
    }
    #[cfg(not(has_neon_asm))]
    {
        weighted_dot_scalar(&w[..n], &x[..n], &y[..n])
    }
}

/// Portable 4-way unrolled scalar reference for weighted dot product.
#[inline]
pub fn weighted_dot_scalar(w: &[f64], x: &[f64], y: &[f64]) -> f64 {
    let n = w.len().min(x.len()).min(y.len());
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut i = 0;
    while i + 4 <= n {
        s0 += w[i] * x[i] * y[i];
        s1 += w[i + 1] * x[i + 1] * y[i + 1];
        s2 += w[i + 2] * x[i + 2] * y[i + 2];
        s3 += w[i + 3] * x[i + 3] * y[i + 3];
        i += 4;
    }
    let mut total = (s0 + s1) + (s2 + s3);
    while i < n {
        total += w[i] * x[i] * y[i];
        i += 1;
    }
    total
}

/// Computes `(sum_w, sum_wy, sum_wyy)` in a single streaming pass.
#[inline]
pub fn weighted_moments(y: &[f64], w: &[f64]) -> [f64; 3] {
    let n = y.len().min(w.len());
    #[cfg(has_neon_asm)]
    {
        let mut out = [0.0f64; 3];
        // SAFETY: pointers valid for `n` and `out` has 3 elements.
        unsafe { ineqrif_neon_weighted_moments(y.as_ptr(), w.as_ptr(), n, out.as_mut_ptr()) };
        out
    }
    #[cfg(not(has_neon_asm))]
    {
        weighted_moments_scalar(&y[..n], &w[..n])
    }
}

/// Portable scalar reference for `(sum_w, sum_wy, sum_wyy)`.
#[inline]
pub fn weighted_moments_scalar(y: &[f64], w: &[f64]) -> [f64; 3] {
    let n = y.len().min(w.len());
    let mut sw = 0.0;
    let mut swy = 0.0;
    let mut swyy = 0.0;
    for i in 0..n {
        let wi = w[i];
        let yi = y[i];
        let wy = wi * yi;
        sw += wi;
        swy += wy;
        swyy += wy * yi;
    }
    [sw, swy, swyy]
}

/// Computes `[sum_w, sum_wx, sum_wy, sum_wxx, sum_wxy, sum_wyy]` in one pass.
#[inline]
pub fn weighted_rank_stats(x: &[f64], y: &[f64], w: &[f64]) -> [f64; 6] {
    let n = x.len().min(y.len()).min(w.len());
    #[cfg(has_neon_asm)]
    {
        let mut out = [0.0f64; 6];
        // SAFETY: pointers valid for `n` and `out` has 6 elements.
        unsafe {
            ineqrif_neon_weighted_rank_stats(x.as_ptr(), y.as_ptr(), w.as_ptr(), n, out.as_mut_ptr())
        };
        out
    }
    #[cfg(not(has_neon_asm))]
    {
        weighted_rank_stats_scalar(&x[..n], &y[..n], &w[..n])
    }
}

/// Portable scalar reference for bivariate weighted moments.
#[inline]
pub fn weighted_rank_stats_scalar(x: &[f64], y: &[f64], w: &[f64]) -> [f64; 6] {
    let n = x.len().min(y.len()).min(w.len());
    let mut sw = 0.0;
    let mut swx = 0.0;
    let mut swy = 0.0;
    let mut swxx = 0.0;
    let mut swxy = 0.0;
    let mut swyy = 0.0;
    for i in 0..n {
        let wi = w[i];
        let xi = x[i];
        let yi = y[i];
        let wx = wi * xi;
        let wy = wi * yi;
        sw += wi;
        swx += wx;
        swy += wy;
        swxx += wx * xi;
        swxy += wx * yi;
        swyy += wy * yi;
    }
    [sw, swx, swy, swxx, swxy, swyy]
}

/// Fused single-pass scan over pre-sorted `(y_sorted, w_sorted)`:
/// returns `[W, sum_wy, sum_wy_mid_cumw]`.
#[inline]
pub fn gini_core_sorted(y_sorted: &[f64], w_sorted: &[f64]) -> [f64; 3] {
    let n = y_sorted.len().min(w_sorted.len());
    #[cfg(has_neon_asm)]
    {
        let mut out = [0.0f64; 3];
        // SAFETY: pointers valid for `n` and `out` has 3 elements.
        unsafe {
            ineqrif_neon_gini_core(y_sorted.as_ptr(), w_sorted.as_ptr(), n, out.as_mut_ptr())
        };
        out
    }
    #[cfg(not(has_neon_asm))]
    {
        gini_core_sorted_scalar(&y_sorted[..n], &w_sorted[..n])
    }
}

/// Portable scalar reference for `gini_core_sorted`.
#[inline]
pub fn gini_core_sorted_scalar(y_sorted: &[f64], w_sorted: &[f64]) -> [f64; 3] {
    let n = y_sorted.len().min(w_sorted.len());
    let mut cum_w = 0.0;
    let mut sum_wy = 0.0;
    let mut sum_wy_mid = 0.0;
    for i in 0..n {
        let wi = w_sorted[i];
        let yi = y_sorted[i];
        let wy = wi * yi;
        let mid = cum_w + 0.5 * wi;
        cum_w += wi;
        sum_wy += wy;
        sum_wy_mid += wy * mid;
    }
    [cum_w, sum_wy, sum_wy_mid]
}
