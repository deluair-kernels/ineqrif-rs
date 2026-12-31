//! Cache-friendly dense linear algebra, weighted least squares (WLS) with HC1 and
//! cluster-robust (CR1) sandwich covariance, and weighted logistic regression (IRLS).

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
        // Invert lower-triangular L, then compute L^{-T} L^{-1}.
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
        return Ok(inv);
    }
    gauss_invert(a, k)
}

pub fn cholesky_factor(a: &[f64], k: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = a[i * k + j];
            for m in 0..j {
                sum -= l[i * k + m] * l[j * k + m];
            }
            if i == j {
                if sum <= 1e-14 * a[i * k + i].abs().max(1.0) {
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

/// Variance-covariance estimator type for WLS and RIF regressions.
#[derive(Clone, Debug)]
pub enum VcovType<'a> {
    /// Heteroskedasticity-robust HC1: `(n / (n - df)) * (X'WX)^{-1} (X' W^2 diag(e^2) X) (X'WX)^{-1}`.
    Hc1,
    /// Cluster-robust CR1 (Liang-Zeger / Stata `vce(cluster)`):
    /// `(G / (G - 1)) * ((n - 1) / (n - df)) * (X'WX)^{-1} (sum_g s_g s_g') (X'WX)^{-1}`.
    Cluster(&'a [u64]),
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
    pub df_resid: usize,
    pub n_clusters: Option<usize>,
}

/// Cache-tiled symmetric weighted Gram matrix `X' diag(w) X` (and optional RHS `X' diag(w) y`)
/// using L1-resident row tiles (`TILE = 1024`, ~8 KB/col) paired with ARM64+NEON `weighted_dot`.
pub fn weighted_gram_tiled(x: &ColMatrix, y: Option<&[f64]>, w: &[f64]) -> (Vec<f64>, Vec<f64>) {
    const TILE: usize = 1024;
    let n = x.nrows;
    let p = x.ncols();
    let mut xtx = vec![0.0; p * p];
    let mut xty = if y.is_some() { vec![0.0; p] } else { Vec::new() };

    let mut start = 0;
    while start < n {
        let end = (start + TILE).min(n);
        let wt = &w[start..end];
        if let Some(yv) = y {
            let yt = &yv[start..end];
            for j in 0..p {
                xty[j] += weighted_dot(wt, &x.cols[j][start..end], yt);
            }
        }
        for j in 0..p {
            let cj = &x.cols[j][start..end];
            for k in j..p {
                xtx[j * p + k] += weighted_dot(wt, cj, &x.cols[k][start..end]);
            }
        }
        start = end;
    }
    for j in 0..p {
        for k in (j + 1)..p {
            xtx[k * p + j] = xtx[j * p + k];
        }
    }
    (xtx, xty)
}

/// Fits weighted least squares `min_b sum_i w_i (y_i - x_i' b)^2` with HC1 or CR1 cluster SEs.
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
    if n <= p + extra_df_absorbed {
        return Err(format!(
            "insufficient observations (n={n}) for p={p} + absorbed_df={extra_df_absorbed}"
        ));
    }

    // Build Gram matrix X' W X and RHS X' W y using L1-tiled ARM64+NEON weighted_dot.
    let (xtx, xty) = weighted_gram_tiled(x, Some(y), w);

    let xtx_inv = invert_matrix(&xtx, p)?;
    let mut beta = vec![0.0; p];
    for j in 0..p {
        let mut s = 0.0;
        for k in 0..p {
            s += xtx_inv[j * p + k] * xty[k];
        }
        beta[j] = s;
    }

    // Compute residuals and R^2.
    let mut resid = y.to_vec();
    for j in 0..p {
        let bj = beta[j];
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

    let df_total = p + extra_df_absorbed;
    let df_resid = n.saturating_sub(df_total).max(1);

    // Meat matrix for HC1 or Cluster CR1.
    let (meat, scale, n_clusters) = match vcov_type {
        VcovType::Hc1 => {
            // w2e2[i] = (w_i * resid_i)^2
            let mut w2e2 = vec![0.0; n];
            for i in 0..n {
                let we = w[i] * resid[i];
                w2e2[i] = we * we;
            }
            let (m, _) = weighted_gram_tiled(x, None, &w2e2);
            (m, (n as f64) / (df_resid as f64), None)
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
            let mut m = vec![0.0; p * p];
            for g in 0..g_cnt {
                let row = &scores[g * p..(g + 1) * p];
                for j in 0..p {
                    let sj = row[j];
                    for k in j..p {
                        m[j * p + k] += sj * row[k];
                    }
                }
            }
            for j in 0..p {
                for k in (j + 1)..p {
                    m[k * p + j] = m[j * p + k];
                }
            }
            let scale = (g_cnt as f64 / (g_cnt - 1) as f64)
                * ((n - 1) as f64 / df_resid as f64);
            (m, scale, Some(g_cnt))
        }
    };

    let mut vcov = sandwich(&xtx_inv, &meat, p);
    for v in &mut vcov {
        *v *= scale;
    }
    let se: Vec<f64> = (0..p).map(|j| vcov[j * p + j].max(0.0).sqrt()).collect();

    Ok(WlsResult {
        beta,
        se,
        vcov,
        xtx_inv,
        residuals: resid,
        r_squared,
        n_obs: n,
        df_resid,
        n_clusters,
    })
}

/// Fits weighted logistic regression `P(y=1 | x) = 1 / (1 + exp(-x' b))` via damped
/// Newton-Raphson / IRLS. Returns `(beta, predicted_probs)`.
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
    // Initialize intercept (assumed col 0 if constant 1) to log-odds of weighted mean.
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
    let mut hess = vec![0.0; p * p];
    let mut grad = vec![0.0; p];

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

        for j in 0..p {
            let cj = &x.cols[j];
            // grad[j] = sum_i grad_w[i] * cj[i]
            let mut gj = 0.0;
            for i in 0..n {
                gj += grad_w[i] * cj[i];
            }
            grad[j] = gj;
            for k in j..p {
                let h = weighted_dot(&irls_w, cj, &x.cols[k]);
                hess[j * p + k] = h;
                hess[k * p + j] = h;
            }
        }
        // Tiny Tikhonov safeguard against quasi-complete separation.
        for j in 0..p {
            hess[j * p + j] += 1e-10;
        }

        let step = solve_linear(&hess, &grad, p)?;
        let mut max_step = 0.0f64;
        // Clamp huge Newton jumps to preserve numerical stability.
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

    // Final probabilities.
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
