//! Cache-friendly dense linear algebra, rank-revealing pivoted Cholesky / pseudoinverse,
//! weighted least squares (WLS) with Classical, HC0, HC1, HC2, HC3, Cluster CR1,
//! Cluster Jackknife CR3 (MNW 2023), and Newey-West HAC covariance estimators,
//! plus damped IRLS weighted logistic regression.

use crate::simd::weighted_dot;
use std::collections::HashMap;

/// Column-major dense matrix `n x p` stored as `Vec<Vec<f64>>` (one contiguous slice per column),
/// enabling zero-stride NEON vectorization across observations.
#[derive(Clone, Debug)]
pub struct ColMatrix {
    pub nrows: usize,
    pub cols: Vec<Vec<f64>>,
}

impl ColMatrix {
    pub fn from_cols(cols: Vec<Vec<f64>>) -> Self {
        let nrows = cols.first().map_or(0, |c| c.len());
        for c in &cols {
            assert_eq!(c.len(), nrows, "all columns must have identical length");
        }
        Self { nrows, cols }
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.cols.len()
    }

    /// Prepends a constant intercept column of 1.0s.
    pub fn with_intercept(&self) -> Self {
        let mut cols = Vec::with_capacity(self.cols.len() + 1);
        cols.push(vec![1.0; self.nrows]);
        cols.extend(self.cols.iter().cloned());
        Self {
            nrows: self.nrows,
            cols,
        }
    }

    /// Subsets rows by indices.
    pub fn subset_rows(&self, idx: &[usize]) -> Self {
        let cols = self
            .cols
            .iter()
            .map(|c| idx.iter().map(|&i| c[i]).collect())
            .collect();
        Self {
            nrows: idx.len(),
            cols,
        }
    }
}

/// Solves symmetric positive-definite `A x = b` via Cholesky `L L'`, falling back to
/// partial-pivoted Gaussian elimination if `A` is indefinite or slightly ill-conditioned.
/// `a` is row-major `k x k`.
pub fn solve_linear(a: &[f64], b: &[f64], k: usize) -> Result<Vec<f64>, String> {
    if k == 0 {
        return Ok(Vec::new());
    }
    if let Some(x) = cholesky_solve(a, b, k) {
        return Ok(x);
    }
    gauss_solve(a, b, k)
}

/// Inverts a `k x k` matrix (symmetric SPD fast path via Cholesky, else Gauss-Jordan with pivoting).
pub fn invert_matrix(a: &[f64], k: usize) -> Result<Vec<f64>, String> {
    if k == 0 {
        return Ok(Vec::new());
    }
    if let Some(l) = cholesky_factor(a, k) {
        return Ok(invert_from_cholesky(&l, k));
    }
    gauss_invert(a, k)
}

fn invert_from_cholesky(l: &[f64], k: usize) -> Vec<f64> {
    let mut linv = vec![0.0; k * k];
    for i in 0..k {
        linv[i * k + i] = 1.0 / l[i * k + i];
        for j in 0..i {
            let mut sum = 0.0;
            for m in j..i {
                sum += l[i * k + m] * linv[m * k + j];
            }
            linv[i * k + j] = -sum / l[i * k + i];
        }
    }
    let mut inv = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = 0.0;
            for m in i..k {
                sum += linv[m * k + i] * linv[m * k + j];
            }
            inv[i * k + j] = sum;
            inv[j * k + i] = sum;
        }
    }
    inv
}

/// Standard unpivoted Cholesky factorization `A = L L'` for symmetric positive-definite `A`.
pub fn cholesky_factor(a: &[f64], k: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = a[i * k + j];
            for m in 0..j {
                sum -= l[i * k + m] * l[j * k + m];
            }
            if i == j {
                if sum <= 1e-13 * a[i * k + i].abs().max(1.0) {
                    return None;
                }
                l[i * k + j] = sum.sqrt();
            } else {
                l[i * k + j] = sum / l[j * k + j];
            }
        }
    }
    Some(l)
}

/// Rank-revealing column-pivoted Cholesky generalized inverse for symmetric positive
/// semi-definite Gram matrices `A = X' W X`.
///
/// Automatically detects collinear columns (diagonal pivot <= `tol * max_diag`),
/// drops them (setting their corresponding rows/cols in the inverse to `0.0`), and
/// returns `(g_inv, rank, dropped_cols)` matching Stata `regress` / R `lm` collinearity
/// omission semantics.
pub fn symmetric_pivoted_pinv(a: &[f64], k: usize, tol: f64) -> (Vec<f64>, usize, Vec<usize>) {
    if k == 0 {
        return (Vec::new(), 0, Vec::new());
    }
    // Fast path: full-rank SPD matrix.
    if let Some(l) = cholesky_factor(a, k) {
        return (invert_from_cholesky(&l, k), k, Vec::new());
    }

    // Column-pivoted Cholesky on PSD matrix A.
    let mut perm: Vec<usize> = (0..k).collect();
    let mut diag: Vec<f64> = (0..k).map(|i| a[i * k + i]).collect();
    let max_diag = diag.iter().copied().fold(0.0f64, f64::max);
    if max_diag <= 1e-30 {
        return (vec![0.0; k * k], 0, (0..k).collect());
    }
    let thresh = tol * max_diag;

    let mut l = vec![0.0; k * k];
    let mut rank = 0usize;

    for r in 0..k {
        // Select largest remaining Schur-complement diagonal.
        let mut best = r;
        let mut best_val = diag[r];
        for i in (r + 1)..k {
            if diag[i] > best_val {
                best_val = diag[i];
                best = i;
            }
        }
        if best_val <= thresh {
            break;
        }
        if best != r {
            perm.swap(r, best);
            diag.swap(r, best);
            for m in 0..r {
                l.swap(r * k + m, best * k + m);
            }
        }
        let l_rr = best_val.sqrt();
        l[r * k + r] = l_rr;
        let pr = perm[r];
        for i in (r + 1)..k {
            let pi = perm[i];
            let mut sum = a[pi * k + pr];
            for m in 0..r {
                sum -= l[i * k + m] * l[r * k + m];
            }
            let val = sum / l_rr;
            l[i * k + r] = val;
            diag[i] -= val * val;
        }
        rank += 1;
    }

    if rank == 0 {
        return (vec![0.0; k * k], 0, (0..k).collect());
    }

    // Invert top-left rank x rank lower triangular block L_r.
    let mut l_r = vec![0.0; rank * rank];
    for i in 0..rank {
        for j in 0..=i {
            l_r[i * rank + j] = l[i * k + j];
        }
    }
    let inv_r = invert_from_cholesky(&l_r, rank);

    // Scatter back into full k x k matrix in original column coordinates.
    let mut inv_full = vec![0.0; k * k];
    for i in 0..rank {
        let oi = perm[i];
        for j in 0..rank {
            let oj = perm[j];
            inv_full[oi * k + oj] = inv_r[i * rank + j];
        }
    }
    let mut dropped: Vec<usize> = perm[rank..].to_vec();
    dropped.sort_unstable();
    (inv_full, rank, dropped)
}

fn cholesky_solve(a: &[f64], b: &[f64], k: usize) -> Option<Vec<f64>> {
    let l = cholesky_factor(a, k)?;
    let mut y = vec![0.0; k];
    for i in 0..k {
        let mut sum = b[i];
        for m in 0..i {
            sum -= l[i * k + m] * y[m];
        }
        y[i] = sum / l[i * k + i];
    }
    let mut x = vec![0.0; k];
    for i in (0..k).rev() {
        let mut sum = y[i];
        for m in (i + 1)..k {
            sum -= l[m * k + i] * x[m];
        }
        x[i] = sum / l[i * k + i];
    }
    Some(x)
}

fn gauss_solve(a: &[f64], b: &[f64], k: usize) -> Result<Vec<f64>, String> {
    let mut m = vec![0.0; k * (k + 1)];
    for i in 0..k {
        for j in 0..k {
            m[i * (k + 1) + j] = a[i * k + j];
        }
        m[i * (k + 1) + k] = b[i];
    }
    for col in 0..k {
        let mut pivot = col;
        let mut max_v = m[col * (k + 1) + col].abs();
        for r in (col + 1)..k {
            let v = m[r * (k + 1) + col].abs();
            if v > max_v {
                max_v = v;
                pivot = r;
            }
        }
        if max_v < 1e-13 {
            return Err(format!("singular matrix at pivot column {col}"));
        }
        if pivot != col {
            for j in col..=k {
                m.swap(col * (k + 1) + j, pivot * (k + 1) + j);
            }
        }
        let diag = m[col * (k + 1) + col];
        for r in (col + 1)..k {
            let f = m[r * (k + 1) + col] / diag;
            for j in (col + 1)..=k {
                m[r * (k + 1) + j] -= f * m[col * (k + 1) + j];
            }
        }
    }
    let mut x = vec![0.0; k];
    for i in (0..k).rev() {
        let mut sum = m[i * (k + 1) + k];
        for j in (i + 1)..k {
            sum -= m[i * (k + 1) + j] * x[j];
        }
        x[i] = sum / m[i * (k + 1) + i];
    }
    Ok(x)
}

fn gauss_invert(a: &[f64], k: usize) -> Result<Vec<f64>, String> {
    let mut m = vec![0.0; k * 2 * k];
    for i in 0..k {
        for j in 0..k {
            m[i * 2 * k + j] = a[i * k + j];
        }
        m[i * 2 * k + k + i] = 1.0;
    }
    for col in 0..k {
        let mut pivot = col;
        let mut max_v = m[col * 2 * k + col].abs();
        for r in (col + 1)..k {
            let v = m[r * 2 * k + col].abs();
            if v > max_v {
                max_v = v;
                pivot = r;
            }
        }
        if max_v < 1e-13 {
            return Err(format!("singular matrix during inversion at column {col}"));
        }
        if pivot != col {
            for j in 0..(2 * k) {
                m.swap(col * 2 * k + j, pivot * 2 * k + j);
            }
        }
        let inv_diag = 1.0 / m[col * 2 * k + col];
        for j in 0..(2 * k) {
            m[col * 2 * k + j] *= inv_diag;
        }
        for r in 0..k {
            if r == col {
                continue;
            }
            let f = m[r * 2 * k + col];
            if f != 0.0 {
                for j in 0..(2 * k) {
                    m[r * 2 * k + j] -= f * m[col * 2 * k + j];
                }
            }
        }
    }
    let mut inv = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            inv[i * k + j] = m[i * 2 * k + k + j];
        }
    }
    Ok(inv)
}

/// Matrix product `A (m x k) * B (k x n)` in row-major order.
pub fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for t in 0..k {
            let ait = a[i * k + t];
            let b_row = &b[t * n..(t + 1) * n];
            let o_row = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                o_row[j] += ait * b_row[j];
            }
        }
    }
    out
}

/// Sandwich product `B * M * B` where `B` and `M` are symmetric `k x k`.
pub fn sandwich(bread: &[f64], meat: &[f64], k: usize) -> Vec<f64> {
    let bm = matmul(bread, meat, k, k, k);
    matmul(&bm, bread, k, k, k)
}

/// Variance-covariance estimator type for WLS, Oaxaca-Blinder, RIF, mobility, and binscatter.
#[derive(Clone, Debug)]
pub enum VcovType<'a> {
    /// Classical homoskedastic WLS: `s^2 * (X'WX)^{-1}` (`aweight` convention matching Stata).
    Classical,
    /// White (1980) HC0: `(X'WX)^{-1} (X' W^2 diag(e^2) X) (X'WX)^{-1}`.
    Hc0,
    /// Heteroskedasticity-robust HC1 (Stata `vce(robust)`): `(n / df_resid) * HC0`.
    Hc1,
    /// MacKinnon-White (1985) HC2 leverage-adjusted: `w_i^2 e_i^2 / (1 - h_ii)`.
    Hc2,
    /// MacKinnon-White (1985) HC3 jackknife leverage-adjusted: `w_i^2 e_i^2 / (1 - h_ii)^2`.
    Hc3,
    /// Cluster-robust CR1 (Liang-Zeger / Stata `vce(cluster)`):
    /// `(G / (G - 1)) * ((n - 1) / df_resid) * B (sum_g s_g s_g') B`.
    Cluster(&'a [u64]),
    /// MacKinnon-Nielsen-Webb (2023) CV3 / CR3 exact leave-one-cluster-out jackknife:
    /// `((G - 1) / G) * sum_g (beta_{(-g)} - beta) (beta_{(-g)} - beta)'`.
    ClusterCr3(&'a [u64]),
    /// Newey-West (1987) Bartlett-kernel HAC. When `max_lag == 0`, uses automatic
    /// Newey-West plug-in bandwidth `floor(4 * (n / 100)^(2/9))`.
    Hac { max_lag: usize },
}

/// Output of a Weighted Least Squares regression.
#[derive(Clone, Debug)]
pub struct WlsResult {
    pub beta: Vec<f64>,
    pub se: Vec<f64>,
    pub vcov: Vec<f64>,
    pub xtx_inv: Vec<f64>,
    pub residuals: Vec<f64>,
    pub r_squared: f64,
    pub n_obs: usize,
    pub rank: usize,
    pub dropped_cols: Vec<usize>,
    pub df_resid: usize,
    pub n_clusters: Option<usize>,
}

/// Helper returning sensible worker thread count (capped at 8 to avoid contention).
#[inline]
pub fn default_threads(n: usize, min_per_thread: usize) -> usize {
    if n < min_per_thread * 2 {
        return 1;
    }
    let avail = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(8);
    let max_useful = (n / min_per_thread).max(1);
    avail.min(max_useful)
}

fn weighted_gram_range(
    cols: &[Vec<f64>],
    y: Option<&[f64]>,
    w: &[f64],
    start: usize,
    end: usize,
) -> (Vec<f64>, Vec<f64>) {
    const TILE: usize = 1024;
    let p = cols.len();
    let mut xtx = vec![0.0; p * p];
    let mut xty = if y.is_some() { vec![0.0; p] } else { Vec::new() };

    let mut pos = start;
    while pos < end {
        let hi = (pos + TILE).min(end);
        let wt = &w[pos..hi];
        if let Some(yv) = y {
            let yt = &yv[pos..hi];
            for j in 0..p {
                xty[j] += weighted_dot(wt, &cols[j][pos..hi], yt);
            }
        }
        for j in 0..p {
            let cj = &cols[j][pos..hi];
            for k in j..p {
                xtx[j * p + k] += weighted_dot(wt, cj, &cols[k][pos..hi]);
            }
        }
        pos = hi;
    }
    (xtx, xty)
}

/// Cache-tiled symmetric weighted Gram matrix `X' diag(w) X` (and optional RHS `X' diag(w) y`)
/// using L1-resident row tiles (`TILE = 1024`) paired with ARM64+NEON `weighted_dot`,
/// automatically parallelized across row chunks via `std::thread::scope` for large `n`.
pub fn weighted_gram_tiled(x: &ColMatrix, y: Option<&[f64]>, w: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = x.nrows;
    let p = x.ncols();
    let threads = if p >= 2 {
        default_threads(n, 32_768)
    } else {
        1
    };

    let (mut xtx, xty) = if threads <= 1 {
        weighted_gram_range(&x.cols, y, w, 0, n)
    } else {
        let chunk = (n + threads - 1) / threads;
        let partials: Vec<(Vec<f64>, Vec<f64>)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for t in 0..threads {
                let lo = t * chunk;
                let hi = ((t + 1) * chunk).min(n);
                if lo >= hi {
                    continue;
                }
                let cols_ref = &x.cols;
                handles.push(s.spawn(move || weighted_gram_range(cols_ref, y, w, lo, hi)));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut xtx_tot = vec![0.0; p * p];
        let mut xty_tot = if y.is_some() { vec![0.0; p] } else { Vec::new() };
        for (px, py) in partials {
            for idx in 0..xtx_tot.len() {
                xtx_tot[idx] += px[idx];
            }
            for idx in 0..xty_tot.len() {
                xty_tot[idx] += py[idx];
            }
        }
        (xtx_tot, xty_tot)
    };

    for j in 0..p {
        for k in (j + 1)..p {
            xtx[k * p + j] = xtx[j * p + k];
        }
    }
    (xtx, xty)
}

/// Computes leverage diagonals `h_ii = w_i * x_i' (X'WX)^{-1} x_i` for HC2/HC3.
fn compute_hat_diagonals(x: &ColMatrix, w: &[f64], xtx_inv: &[f64]) -> Vec<f64> {
    let n = x.nrows;
    let p = x.ncols();
    let mut h = vec![0.0; n];
    for i in 0..n {
        let mut quad = 0.0;
        for j in 0..p {
            let xij = x.cols[j][i];
            if xij == 0.0 {
                continue;
            }
            let row = &xtx_inv[j * p..(j + 1) * p];
            let mut s = row[j] * xij;
            for k in (j + 1)..p {
                s += 2.0 * row[k] * x.cols[k][i];
            }
            quad += xij * s;
        }
        h[i] = (w[i] * quad).clamp(0.0, 1.0 - 1e-6);
    }
    h
}

/// Fits weighted least squares `min_b sum_i w_i (y_i - x_i' b)^2` with automatic rank-deficiency
/// detection via pivoted Cholesky and full Classical / HC0–HC3 / CR1 / CR3 / HAC inference.
/// `extra_df_absorbed` accounts for absorbed HDFE degrees of freedom (0 for standard WLS).
pub fn wls_fit(
    x: &ColMatrix,
    y: &[f64],
    w: &[f64],
    vcov_type: VcovType<'_>,
    extra_df_absorbed: usize,
) -> Result<WlsResult, String> {
    let n = x.nrows;
    let p = x.ncols();
    assert_eq!(y.len(), n);
    assert_eq!(w.len(), n);
    if n == 0 {
        return Err("empty design matrix in wls_fit".into());
    }

    // Build Gram matrix X' W X and RHS X' W y using L1-tiled ARM64+NEON weighted_dot.
    let (xtx, xty) = weighted_gram_tiled(x, Some(y), w);

    // Rank-revealing symmetric pivoted Cholesky (handles exact collinearity cleanly).
    let (xtx_inv, rank, dropped_cols) = symmetric_pivoted_pinv(&xtx, p, 1e-11);
    if rank == 0 {
        return Err("all covariates are zero or collinear (rank = 0)".into());
    }
    if n <= rank + extra_df_absorbed {
        return Err(format!(
            "insufficient observations (n={n}) for rank={rank} + absorbed_df={extra_df_absorbed}"
        ));
    }

    let mut beta = vec![0.0; p];
    for j in 0..p {
        let mut s = 0.0;
        let row = &xtx_inv[j * p..(j + 1) * p];
        for k in 0..p {
            s += row[k] * xty[k];
        }
        beta[j] = s;
    }

    // Compute residuals and R^2.
    let mut resid = y.to_vec();
    for j in 0..p {
        let bj = beta[j];
        if bj == 0.0 {
            continue;
        }
        let cj = &x.cols[j];
        for i in 0..n {
            resid[i] -= bj * cj[i];
        }
    }

    let mut sw = 0.0;
    let mut swy = 0.0;
    let mut rss = 0.0;
    for i in 0..n {
        let wi = w[i];
        sw += wi;
        swy += wi * y[i];
        rss += wi * resid[i] * resid[i];
    }
    let y_bar = swy / sw;
    let mut tss = 0.0;
    for i in 0..n {
        let d = y[i] - y_bar;
        tss += w[i] * d * d;
    }
    let r_squared = if tss > 0.0 { 1.0 - rss / tss } else { 0.0 };

    let df_total = rank + extra_df_absorbed;
    let df_resid = n.saturating_sub(df_total).max(1);

    let (vcov, n_clusters) = match vcov_type {
        VcovType::Classical => {
            // Stata aweight homoskedastic WLS: s^2 = (n / sw) * rss / df_resid, V = s^2 * (sw/n) * (X'WX)^{-1} = (rss / df_resid) * (X'WX)^{-1}
            // Wait: under aweight normalization w_tilde = w * (n / sum w),
            // V_classical = (sum w_tilde e^2 / df_resid) * (X' diag(w_tilde) X)^{-1}
            //             = (rss / df_resid) * (X' W X)^{-1}. Exact!
            let s2 = rss / (df_resid as f64);
            let v: Vec<f64> = xtx_inv.iter().map(|&val| val * s2).collect();
            (v, None)
        }
        VcovType::Hc0 | VcovType::Hc1 => {
            let mut w2e2 = vec![0.0; n];
            for i in 0..n {
                let we = w[i] * resid[i];
                w2e2[i] = we * we;
            }
            let (meat, _) = weighted_gram_tiled(x, None, &w2e2);
            let scale = if matches!(vcov_type, VcovType::Hc1) {
                (n as f64) / (df_resid as f64)
            } else {
                1.0
            };
            let mut v = sandwich(&xtx_inv, &meat, p);
            for val in &mut v {
                *val *= scale;
            }
            (v, None)
        }
        VcovType::Hc2 | VcovType::Hc3 => {
            let h = compute_hat_diagonals(x, w, &xtx_inv);
            let mut w2e2 = vec![0.0; n];
            let is_hc3 = matches!(vcov_type, VcovType::Hc3);
            for i in 0..n {
                let we = w[i] * resid[i];
                let denom = (1.0 - h[i]).max(1e-6);
                w2e2[i] = if is_hc3 {
                    (we * we) / (denom * denom)
                } else {
                    (we * we) / denom
                };
            }
            let (meat, _) = weighted_gram_tiled(x, None, &w2e2);
            (sandwich(&xtx_inv, &meat, p), None)
        }
        VcovType::Cluster(clusters) => {
            assert_eq!(clusters.len(), n);
            let mut cl_map: HashMap<u64, usize> = HashMap::new();
            let mut cl_idx = Vec::with_capacity(n);
            for &c in clusters {
                let next_id = cl_map.len();
                let id = *cl_map.entry(c).or_insert(next_id);
                cl_idx.push(id);
            }
            let g_cnt = cl_map.len();
            if g_cnt < 2 {
                return Err("cluster SE requires at least 2 clusters".into());
            }
            let mut scores = vec![0.0; g_cnt * p];
            for i in 0..n {
                let g = cl_idx[i];
                let we = w[i] * resid[i];
                let row = &mut scores[g * p..(g + 1) * p];
                for j in 0..p {
                    row[j] += we * x.cols[j][i];
                }
            }
            let mut meat = vec![0.0; p * p];
            for g in 0..g_cnt {
                let row = &scores[g * p..(g + 1) * p];
                for j in 0..p {
                    let sj = row[j];
                    for k in j..p {
                        meat[j * p + k] += sj * row[k];
                    }
                }
            }
            for j in 0..p {
                for k in (j + 1)..p {
                    meat[k * p + j] = meat[j * p + k];
                }
            }
            let scale = (g_cnt as f64 / (g_cnt - 1) as f64)
                * ((n - 1) as f64 / df_resid as f64);
            let mut v = sandwich(&xtx_inv, &meat, p);
            for val in &mut v {
                *val *= scale;
            }
            (v, Some(g_cnt))
        }
        VcovType::ClusterCr3(clusters) => {
            // MacKinnon-Nielsen-Webb (2023) CV3 / CR3 cluster jackknife:
            // Accumulate per-cluster Gram G_g and RHS r_g in O(N p^2), then solve
            // (G - G_g) beta_{(-g)} = (r - r_g) for each cluster g.
            assert_eq!(clusters.len(), n);
            let mut cl_map: HashMap<u64, usize> = HashMap::new();
            let mut cl_idx = Vec::with_capacity(n);
            for &c in clusters {
                let next_id = cl_map.len();
                let id = *cl_map.entry(c).or_insert(next_id);
                cl_idx.push(id);
            }
            let g_cnt = cl_map.len();
            if g_cnt < 2 {
                return Err("cluster CR3 SE requires at least 2 clusters".into());
            }
            let mut g_grams = vec![0.0; g_cnt * p * p];
            let mut g_rhs = vec![0.0; g_cnt * p];
            for i in 0..n {
                let g = cl_idx[i];
                let wi = w[i];
                let wyi = wi * y[i];
                let gm = &mut g_grams[g * p * p..(g + 1) * p * p];
                let gr = &mut g_rhs[g * p..(g + 1) * p];
                for j in 0..p {
                    let xij = x.cols[j][i];
                    gr[j] += wyi * xij;
                    let wxij = wi * xij;
                    for k in j..p {
                        gm[j * p + k] += wxij * x.cols[k][i];
                    }
                }
            }
            let mut v = vec![0.0; p * p];
            let mut a_loo = vec![0.0; p * p];
            let mut b_loo = vec![0.0; p];
            let mut delta = vec![0.0; p];
            let mut valid_g = 0usize;

            for g in 0..g_cnt {
                let gm = &g_grams[g * p * p..(g + 1) * p * p];
                let gr = &g_rhs[g * p..(g + 1) * p];
                for j in 0..p {
                    b_loo[j] = xty[j] - gr[j];
                    for k in j..p {
                        let val = xtx[j * p + k] - gm[j * p + k];
                        a_loo[j * p + k] = val;
                        a_loo[k * p + j] = val;
                    }
                }
                let (inv_loo, r_loo, _) = symmetric_pivoted_pinv(&a_loo, p, 1e-11);
                if r_loo == 0 {
                    continue;
                }
                valid_g += 1;
                for j in 0..p {
                    let mut bj = 0.0;
                    let row = &inv_loo[j * p..(j + 1) * p];
                    for k in 0..p {
                        bj += row[k] * b_loo[k];
                    }
                    delta[j] = bj - beta[j];
                }
                for j in 0..p {
                    for k in j..p {
                        v[j * p + k] += delta[j] * delta[k];
                    }
                }
            }
            let scale = if valid_g > 1 {
                ((valid_g - 1) as f64) / (valid_g as f64)
            } else {
                0.0
            };
            for j in 0..p {
                for k in j..p {
                    let val = v[j * p + k] * scale;
                    v[j * p + k] = val;
                    v[k * p + j] = val;
                }
            }
            (v, Some(g_cnt))
        }
        VcovType::Hac { max_lag } => {
            let lag = if max_lag == 0 {
                ((4.0 * ((n as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize).min(n.saturating_sub(1))
            } else {
                max_lag.min(n.saturating_sub(1))
            };
            // Precompute scores s[i * p + j] = w[i] * resid[i] * x[i, j].
            let mut scores = vec![0.0; n * p];
            for i in 0..n {
                let we = w[i] * resid[i];
                let row = &mut scores[i * p..(i + 1) * p];
                for j in 0..p {
                    row[j] = we * x.cols[j][i];
                }
            }
            let mut meat = vec![0.0; p * p];
            // Lag 0
            for i in 0..n {
                let s0 = &scores[i * p..(i + 1) * p];
                for j in 0..p {
                    for k in j..p {
                        meat[j * p + k] += s0[j] * s0[k];
                    }
                }
            }
            // Bartlett kernel lags 1..=lag
            for l in 1..=lag {
                let wt = 1.0 - (l as f64) / ((lag + 1) as f64);
                for i in l..n {
                    let si = &scores[i * p..(i + 1) * p];
                    let sl = &scores[(i - l) * p..(i - l + 1) * p];
                    for j in 0..p {
                        for k in j..p {
                            meat[j * p + k] += wt * (si[j] * sl[k] + sl[j] * si[k]);
                        }
                    }
                }
            }
            for j in 0..p {
                for k in (j + 1)..p {
                    meat[k * p + j] = meat[j * p + k];
                }
            }
            let scale = (n as f64) / (df_resid as f64);
            let mut v = sandwich(&xtx_inv, &meat, p);
            for val in &mut v {
                *val *= scale;
            }
            (v, None)
        }
    };

    let se: Vec<f64> = (0..p).map(|j| vcov[j * p + j].max(0.0).sqrt()).collect();

    Ok(WlsResult {
        beta,
        se,
        vcov,
        xtx_inv,
        residuals: resid,
        r_squared,
        n_obs: n,
        rank,
        dropped_cols,
        df_resid,
        n_clusters,
    })
}

/// Fits weighted logistic regression `P(y=1 | x) = 1 / (1 + exp(-x' b))` via damped
/// Newton-Raphson / IRLS with rank-deficiency safeguard. Returns `(beta, predicted_probs)`.
pub fn weighted_logit_fit(
    x: &ColMatrix,
    y01: &[f64],
    w: &[f64],
    max_iter: usize,
    tol: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = x.nrows;
    let p = x.ncols();
    assert_eq!(y01.len(), n);
    assert_eq!(w.len(), n);

    let mut beta = vec![0.0; p];
    let mut sw = 0.0;
    let mut swy = 0.0;
    for i in 0..n {
        sw += w[i];
        swy += w[i] * y01[i];
    }
    let p_bar = (swy / sw).clamp(1e-6, 1.0 - 1e-6);
    let col0_is_ones = x.cols[0].iter().all(|&v| (v - 1.0).abs() < 1e-12);
    if col0_is_ones {
        beta[0] = (p_bar / (1.0 - p_bar)).ln();
    }

    let mut eta = vec![0.0; n];
    let mut prob = vec![p_bar; n];
    let mut irls_w = vec![0.0; n];
    let mut grad_w = vec![0.0; n];

    for _iter in 0..max_iter {
        eta.fill(0.0);
        for j in 0..p {
            let bj = beta[j];
            if bj == 0.0 {
                continue;
            }
            let cj = &x.cols[j];
            for i in 0..n {
                eta[i] += bj * cj[i];
            }
        }
        for i in 0..n {
            let e = eta[i].clamp(-35.0, 35.0);
            let pi = 1.0 / (1.0 + (-e).exp());
            prob[i] = pi;
            irls_w[i] = w[i] * (pi * (1.0 - pi)).max(1e-10);
            grad_w[i] = w[i] * (y01[i] - pi);
        }

        let (mut hess, _) = weighted_gram_tiled(x, None, &irls_w);
        let mut grad = vec![0.0; p];
        for j in 0..p {
            let cj = &x.cols[j];
            let mut gj = 0.0;
            for i in 0..n {
                gj += grad_w[i] * cj[i];
            }
            grad[j] = gj;
            hess[j * p + j] += 1e-10;
        }

        let step = match solve_linear(&hess, &grad, p) {
            Ok(s) => s,
            Err(_) => {
                let (hinv, _, _) = symmetric_pivoted_pinv(&hess, p, 1e-11);
                let mut s = vec![0.0; p];
                for j in 0..p {
                    for k in 0..p {
                        s[j] += hinv[j * p + k] * grad[k];
                    }
                }
                s
            }
        };
        let mut max_step = 0.0f64;
        let norm_step: f64 = step.iter().map(|s| s * s).sum::<f64>().sqrt();
        let damp = if norm_step > 10.0 { 10.0 / norm_step } else { 1.0 };
        for j in 0..p {
            let ds = damp * step[j];
            beta[j] += ds;
            max_step = max_step.max(ds.abs());
        }
        if max_step < tol {
            break;
        }
    }

    eta.fill(0.0);
    for j in 0..p {
        let bj = beta[j];
        let cj = &x.cols[j];
        for i in 0..n {
            eta[i] += bj * cj[i];
        }
    }
    for i in 0..n {
        let e = eta[i].clamp(-35.0, 35.0);
        prob[i] = 1.0 / (1.0 + (-e).exp());
    }

    Ok((beta, prob))
}
