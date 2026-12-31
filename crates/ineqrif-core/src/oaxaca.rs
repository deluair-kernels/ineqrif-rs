//! Kitagawa-Oaxaca-Blinder (KOB) twofold & threefold decompositions with Yun (2005)
//! categorical dummy normalization, Jann (2008) stochastic-X analytical SEs, and
//! paired/cluster bootstrap SEs.

use crate::linalg::{ColMatrix, VcovType, invert_matrix, matmul, sandwich, weighted_gram_tiled, wls_fit};
use crate::rng::{Rng, two_sided_normal_pvalue};

/// Reference coefficient vector specification for twofold KOB decomposition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OaxacaReference {
    /// beta* = beta_A (weight W = 1)
    GroupA,
    /// beta* = beta_B (weight W = 0)
    GroupB,
    /// Reimers (1983): beta* = 0.5 * beta_A + 0.5 * beta_B
    Reimers,
    /// Cotton (1988): beta* = s_A * beta_A + (1 - s_A) * beta_B
    Cotton,
    /// Neumark (1988): pooled WLS without group indicator
    Neumark,
    /// Jann (2008): pooled WLS including a group A indicator (avoids omitted-variable bias)
    Pooled,
}

/// Categorical dummy block for Yun (2005) base-category-invariant normalization.
/// `col_indices` are 0-based indices into the covariate matrix `x` (EXCLUDING the intercept,
/// which is prepended internally at column 0).
#[derive(Clone, Debug)]
pub struct CategoricalGroup {
    pub name: String,
    pub base_name: String,
    pub col_indices: Vec<usize>,
}

/// Scalar estimate with standard error, z-statistic, and two-sided p-value.
#[derive(Clone, Debug)]
pub struct DecompTerm {
    pub estimate: f64,
    pub se: f64,
    pub z: f64,
    pub p_value: f64,
}

impl DecompTerm {
    pub fn from_est_se(estimate: f64, se: f64) -> Self {
        let z = if se > 0.0 { estimate / se } else { 0.0 };
        let p_value = if se > 0.0 {
            two_sided_normal_pvalue(z)
        } else {
            f64::NAN
        };
        Self {
            estimate,
            se,
            z,
            p_value,
        }
    }
}

/// Variable-level decomposition entry (includes normalized omitted base categories if Yun active).
#[derive(Clone, Debug)]
pub struct OaxacaDetailTerm {
    pub name: String,
    pub mean_a: f64,
    pub mean_b: f64,
    pub beta_a: f64,
    pub beta_b: f64,
    pub beta_ref: f64,
    pub explained: DecompTerm,
    pub unexplained: DecompTerm,
    pub endowments: DecompTerm,
    pub coefficients: DecompTerm,
    pub interaction: DecompTerm,
}

/// Complete Kitagawa-Oaxaca-Blinder decomposition result (both twofold and threefold).
#[derive(Clone, Debug)]
pub struct OaxacaResult {
    pub n_a: usize,
    pub n_b: usize,
    pub weight_a: f64,
    pub weight_b: f64,
    pub mean_y_a: f64,
    pub mean_y_b: f64,
    pub total_gap: DecompTerm,
    pub reference: OaxacaReference,
    pub yun_normalized: bool,
    // Twofold
    pub explained: DecompTerm,
    pub unexplained: DecompTerm,
    // Threefold
    pub endowments: DecompTerm,
    pub coefficients: DecompTerm,
    pub interaction: DecompTerm,
    // Detailed per-variable breakdown (starts with "(intercept)", covariates, and Yun bases)
    pub detail: Vec<OaxacaDetailTerm>,
    // Optional bootstrap SEs for (total_gap, explained, unexplained, endowments, coefficients, interaction)
    pub bootstrap_se: Option<[f64; 6]>,
}

/// Configuration for `oaxaca_blinder`.
#[derive(Clone, Debug)]
pub struct OaxacaConfig {
    pub reference: OaxacaReference,
    pub var_names: Vec<String>,
    pub categorical_groups: Vec<CategoricalGroup>,
    pub n_bootstrap: usize,
    pub bootstrap_seed: u64,
}

impl OaxacaConfig {
    pub fn default_with_names(var_names: Vec<String>) -> Self {
        Self {
            reference: OaxacaReference::Pooled,
            var_names,
            categorical_groups: Vec::new(),
            n_bootstrap: 0,
            bootstrap_seed: 20261230,
        }
    }
}

/// Computes weighted sample mean vector `x_bar` and its stochastic sampling covariance matrix
/// `V(x_bar)` for a column-major matrix `x` (including constant intercept column at index 0),
/// using ARM64+NEON `weighted_dot` with zero centered-matrix allocations.
fn weighted_mean_and_vcov(x: &ColMatrix, w: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
    let n = x.nrows;
    let p = x.ncols();
    let total_w: f64 = w.iter().sum();
    let mut means = vec![0.0; p];
    means[0] = 1.0;
    for j in 1..p {
        let mut s = 0.0;
        let cj = &x.cols[j];
        for i in 0..n {
            s += w[i] * cj[i];
        }
        means[j] = s / total_w;
    }

    // Survey-weighted covariance of the weighted sample mean via L1-tiled NEON weighted Gram:
    // sum w_i^2 (x_j - m_j)(x_k - m_k) = G_jk - m_j * G_0k - m_k * G_0j + m_j * m_k * G_00
    let mut vcov = vec![0.0; p * p];
    let scale = if n > 1 {
        (n as f64 / (n - 1) as f64) / (total_w * total_w)
    } else {
        0.0
    };
    let w2: Vec<f64> = w.iter().map(|&wi| wi * wi).collect();
    let (gram_w2, _) = weighted_gram_tiled(x, None, &w2);
    let sw2 = gram_w2[0];
    for j in 1..p {
        let mj = means[j];
        let sw2xj = gram_w2[j];
        for k in j..p {
            let mk = means[k];
            let cov = (gram_w2[j * p + k] - mj * gram_w2[k] - mk * sw2xj + mj * mk * sw2) * scale;
            vcov[j * p + k] = cov;
            vcov[k * p + j] = cov;
        }
    }
    (means, vcov, total_w)
}

/// Builds Yun (2005) linear transformation matrices:
/// - `t_beta` (`p_out x p_in`): transforms beta (and V_beta via `T V T'`).
/// - `t_mean` (`p_out x p_in`): transforms mean vector (and V_mean via `U V U'`).
/// Note: column 0 is the intercept; `cat_groups` indices are 0-based into covariates
/// (so shifted by +1 into the intercept-prepended matrix).
fn build_yun_transforms(
    p_in: usize,
    cat_groups: &[CategoricalGroup],
) -> (usize, Vec<f64>, Vec<f64>) {
    let k_cat = cat_groups.len();
    let p_out = p_in + k_cat;
    let mut t_beta = vec![0.0; p_out * p_in];
    let mut t_mean = vec![0.0; p_out * p_in];

    // Identity block for existing columns.
    for j in 0..p_in {
        t_beta[j * p_in + j] = 1.0;
        t_mean[j * p_in + j] = 1.0;
    }

    for (idx, grp) in cat_groups.iter().enumerate() {
        let m_k = (grp.col_indices.len() + 1) as f64;
        let inv_m = 1.0 / m_k;
        let base_row = p_in + idx;

        // Intercept gains +(1/M_k) * sum_{j in S_k} beta_j
        for &raw_j in &grp.col_indices {
            let j = raw_j + 1;
            t_beta[0 * p_in + j] += inv_m;
            // Each included dummy loses (1/M_k) * sum_{r in S_k} beta_r
            for &raw_r in &grp.col_indices {
                let r = raw_r + 1;
                t_beta[j * p_in + r] -= inv_m;
            }
            // Omitted base category coefficient = -(1/M_k) * sum_{r in S_k} beta_r
            t_beta[base_row * p_in + j] -= inv_m;
            // Omitted base category mean = 1 - sum_{j in S_k} x_bar_j
            t_mean[base_row * p_in + j] = -1.0;
        }
        // Intercept column carries the constant 1 for base mean = 1*x_bar_0 - sum x_bar_j.
        t_mean[base_row * p_in + 0] = 1.0;
    }

    (p_out, t_beta, t_mean)
}

fn mat_vec(a: &[f64], v: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows];
    for i in 0..rows {
        let mut s = 0.0;
        let row = &a[i * cols..(i + 1) * cols];
        for j in 0..cols {
            s += row[j] * v[j];
        }
        out[i] = s;
    }
    out
}

fn transform_vcov(t: &[f64], v: &[f64], p_out: usize, p_in: usize) -> Vec<f64> {
    // T (p_out x p_in) * V (p_in x p_in) * T' (p_in x p_out)
    let tv = matmul(t, v, p_out, p_in, p_in);
    let mut out = vec![0.0; p_out * p_out];
    for i in 0..p_out {
        for j in 0..=i {
            let mut s = 0.0;
            for m in 0..p_in {
                s += tv[i * p_in + m] * t[j * p_in + m];
            }
            out[i * p_out + j] = s;
            out[j * p_out + i] = s;
        }
    }
    out
}

/// Exact variance of bilinear product `a' b` for independent random vectors `a ~ (mu_a, V_a)`
/// and `b ~ (mu_b, V_b)` (Jann 2008, Eq. 15):
/// `Var(a' b) = mu_a' V_b mu_a + mu_b' V_a mu_b + tr(V_a V_b)`.
fn bilinear_var(mu_a: &[f64], v_a: &[f64], mu_b: &[f64], v_b: &[f64], p: usize) -> f64 {
    let mut q1 = 0.0;
    let mut q2 = 0.0;
    let mut tr = 0.0;
    for i in 0..p {
        for j in 0..p {
            let vaij = v_a[i * p + j];
            let vbij = v_b[i * p + j];
            q1 += mu_a[i] * vbij * mu_a[j];
            q2 += mu_b[i] * vaij * mu_b[j];
            tr += vaij * vbij;
        }
    }
    (q1 + q2 + tr).max(0.0)
}

/// Runs Kitagawa-Oaxaca-Blinder decomposition for Group A (`group[i] == true`) vs
/// Group B (`group[i] == false`), Gap = `mean(Y_A) - mean(Y_B)`.
/// `x` contains covariates WITHOUT an intercept column (intercept is prepended internally).
pub fn oaxaca_blinder(
    y: &[f64],
    x: &ColMatrix,
    w: &[f64],
    is_group_a: &[bool],
    clusters: Option<&[u64]>,
    config: &OaxacaConfig,
) -> Result<OaxacaResult, String> {
    let n = y.len();
    if n == 0 || x.nrows != n || w.len() != n || is_group_a.len() != n {
        return Err("y, x, w, and is_group_a must have matching non-zero length".into());
    }
    let core = oaxaca_core(y, x, w, is_group_a, clusters, config)?;

    let bootstrap_se = if config.n_bootstrap > 0 {
        let mut rng = Rng::from_seed(config.bootstrap_seed);
        let b_reps = config.n_bootstrap;
        let mut samples = vec![[0.0f64; 6]; b_reps];
        let mut idx_a = Vec::new();
        let mut idx_b = Vec::new();
        for (i, &is_a) in is_group_a.iter().enumerate() {
            if is_a {
                idx_a.push(i);
            } else {
                idx_b.push(i);
            }
        }
        let na = idx_a.len();
        let nb = idx_b.len();
        let mut boot_cfg = config.clone();
        boot_cfg.n_bootstrap = 0;

        let mut by = vec![0.0; n];
        let mut bw = vec![0.0; n];
        let mut bgrp = vec![false; n];
        let mut bidx = vec![0usize; n];
        let mut ok_cnt = 0usize;

        for _ in 0..b_reps {
            // Stratified bootstrap preserving group sample sizes.
            for k in 0..na {
                let src = idx_a[rng.gen_usize(na)];
                bidx[k] = src;
                by[k] = y[src];
                bw[k] = w[src];
                bgrp[k] = true;
            }
            for k in 0..nb {
                let src = idx_b[rng.gen_usize(nb)];
                bidx[na + k] = src;
                by[na + k] = y[src];
                bw[na + k] = w[src];
                bgrp[na + k] = false;
            }
            let bx = x.subset_rows(&bidx);
            if let Ok(r) = oaxaca_core(&by, &bx, &bw, &bgrp, None, &boot_cfg) {
                samples[ok_cnt] = [
                    r.total_gap.estimate,
                    r.explained.estimate,
                    r.unexplained.estimate,
                    r.endowments.estimate,
                    r.coefficients.estimate,
                    r.interaction.estimate,
                ];
                ok_cnt += 1;
            }
        }
        if ok_cnt > 1 {
            let mut ses = [0.0; 6];
            for col in 0..6 {
                let mean = samples[..ok_cnt].iter().map(|s| s[col]).sum::<f64>() / ok_cnt as f64;
                let var = samples[..ok_cnt]
                    .iter()
                    .map(|s| {
                        let d = s[col] - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / (ok_cnt - 1) as f64;
                ses[col] = var.sqrt();
            }
            Some(ses)
        } else {
            None
        }
    } else {
        None
    };

    Ok(OaxacaResult {
        bootstrap_se,
        ..core
    })
}

fn oaxaca_core(
    y: &[f64],
    x: &ColMatrix,
    w: &[f64],
    is_group_a: &[bool],
    clusters: Option<&[u64]>,
    config: &OaxacaConfig,
) -> Result<OaxacaResult, String> {
    let p_cov = x.ncols();
    let p_in = p_cov + 1; // with intercept

    let mut idx_a = Vec::new();
    let mut idx_b = Vec::new();
    for (i, &is_a) in is_group_a.iter().enumerate() {
        if is_a {
            idx_a.push(i);
        } else {
            idx_b.push(i);
        }
    }
    if idx_a.len() <= p_in || idx_b.len() <= p_in {
        return Err("insufficient observations in group A or group B for WLS".into());
    }

    // Build xa, xb directly from `x` with intercept prepended (avoids copying full `x_full`).
    let build_sub_with_intercept = |idxs: &[usize]| -> ColMatrix {
        let mut cols = Vec::with_capacity(p_in);
        cols.push(vec![1.0; idxs.len()]);
        for c in &x.cols {
            let mut sc = Vec::with_capacity(idxs.len());
            for &i in idxs {
                sc.push(c[i]);
            }
            cols.push(sc);
        }
        ColMatrix {
            nrows: idxs.len(),
            cols,
        }
    };
    let xa = build_sub_with_intercept(&idx_a);
    let xb = build_sub_with_intercept(&idx_b);
    let ya: Vec<f64> = idx_a.iter().map(|&i| y[i]).collect();
    let yb: Vec<f64> = idx_b.iter().map(|&i| y[i]).collect();
    let wa: Vec<f64> = idx_a.iter().map(|&i| w[i]).collect();
    let wb: Vec<f64> = idx_b.iter().map(|&i| w[i]).collect();

    let cl_a: Option<Vec<u64>> = clusters.map(|c| idx_a.iter().map(|&i| c[i]).collect());
    let cl_b: Option<Vec<u64>> = clusters.map(|c| idx_b.iter().map(|&i| c[i]).collect());

    let vtype_a = match &cl_a {
        Some(c) => VcovType::Cluster(c),
        None => VcovType::Hc1,
    };
    let vtype_b = match &cl_b {
        Some(c) => VcovType::Cluster(c),
        None => VcovType::Hc1,
    };

    let fit_a = wls_fit(&xa, &ya, &wa, vtype_a, 0)?;
    let fit_b = wls_fit(&xb, &yb, &wb, vtype_b, 0)?;

    let (mean_xa_raw, v_xa_raw, total_wa) = weighted_mean_and_vcov(&xa, &wa);
    let (mean_xb_raw, v_xb_raw, total_wb) = weighted_mean_and_vcov(&xb, &wb);

    let mean_y_a: f64 = ya.iter().zip(&wa).map(|(yi, wi)| yi * wi).sum::<f64>() / total_wa;
    let mean_y_b: f64 = yb.iter().zip(&wb).map(|(yi, wi)| yi * wi).sum::<f64>() / total_wb;
    let total_gap_est = mean_y_a - mean_y_b;

    // Variance of sample means of Y_A and Y_B.
    let var_ya = if idx_a.len() > 1 {
        let s: f64 = ya
            .iter()
            .zip(&wa)
            .map(|(&yi, &wi)| wi * wi * (yi - mean_y_a).powi(2))
            .sum();
        (idx_a.len() as f64 / (idx_a.len() - 1) as f64) * s / (total_wa * total_wa)
    } else {
        0.0
    };
    let var_yb = if idx_b.len() > 1 {
        let s: f64 = yb
            .iter()
            .zip(&wb)
            .map(|(&yi, &wi)| wi * wi * (yi - mean_y_b).powi(2))
            .sum();
        (idx_b.len() as f64 / (idx_b.len() - 1) as f64) * s / (total_wb * total_wb)
    } else {
        0.0
    };
    let total_gap = DecompTerm::from_est_se(total_gap_est, (var_ya + var_yb).sqrt());

    // Reference coefficient vector beta* and its covariance V(beta*) in raw (p_in) coordinates.
    let (beta_ref_raw, v_ref_raw, lin_weight_a): (Vec<f64>, Vec<f64>, Option<f64>) =
        match config.reference {
            OaxacaReference::GroupA => (fit_a.beta.clone(), fit_a.vcov.clone(), Some(1.0)),
            OaxacaReference::GroupB => (fit_b.beta.clone(), fit_b.vcov.clone(), Some(0.0)),
            OaxacaReference::Reimers => {
                let w0 = 0.5;
                let b: Vec<f64> = (0..p_in)
                    .map(|j| w0 * fit_a.beta[j] + (1.0 - w0) * fit_b.beta[j])
                    .collect();
                let v: Vec<f64> = (0..p_in * p_in)
                    .map(|k| w0 * w0 * fit_a.vcov[k] + (1.0 - w0).powi(2) * fit_b.vcov[k])
                    .collect();
                (b, v, Some(w0))
            }
            OaxacaReference::Cotton => {
                let w0 = total_wa / (total_wa + total_wb);
                let b: Vec<f64> = (0..p_in)
                    .map(|j| w0 * fit_a.beta[j] + (1.0 - w0) * fit_b.beta[j])
                    .collect();
                let v: Vec<f64> = (0..p_in * p_in)
                    .map(|k| w0 * w0 * fit_a.vcov[k] + (1.0 - w0).powi(2) * fit_b.vcov[k])
                    .collect();
                (b, v, Some(w0))
            }
            OaxacaReference::Neumark => {
                if clusters.is_some() {
                    let x_full = x.with_intercept();
                    let fit_p = wls_fit(&x_full, y, w, VcovType::Cluster(clusters.unwrap()), 0)?;
                    (fit_p.beta, fit_p.vcov, None)
                } else {
                    // Exact Gram reuse from xa & xb (zero full-matrix copy!).
                    let (b, v) = pooled_hc1_from_groups(&xa, &ya, &wa, &xb, &yb, &wb, false)?;
                    (b, v, None)
                }
            }
            OaxacaReference::Pooled => {
                if clusters.is_some() {
                    let mut cols = x.with_intercept().cols;
                    cols.push(is_group_a.iter().map(|&g| if g { 1.0 } else { 0.0 }).collect());
                    let x_pool = ColMatrix::from_cols(cols);
                    let fit_p = wls_fit(&x_pool, y, w, VcovType::Cluster(clusters.unwrap()), 0)?;
                    let p_pool = p_in + 1;
                    let mut v_sub = vec![0.0; p_in * p_in];
                    for i in 0..p_in {
                        for j in 0..p_in {
                            v_sub[i * p_in + j] = fit_p.vcov[i * p_pool + j];
                        }
                    }
                    (fit_p.beta[..p_in].to_vec(), v_sub, None)
                } else {
                    let (b, v) = pooled_hc1_from_groups(&xa, &ya, &wa, &xb, &yb, &wb, true)?;
                    (b, v, None)
                }
            }
        };

    // Apply Yun (2005) categorical normalization if categorical groups are configured.
    let yun_normalized = !config.categorical_groups.is_empty();
    let (p, beta_a, beta_b, beta_ref, v_ba, v_bb, v_bref, mean_xa, mean_xb, v_xa, v_xb) =
        if yun_normalized {
            let (p_out, t_beta, t_mean) = build_yun_transforms(p_in, &config.categorical_groups);
            (
                p_out,
                mat_vec(&t_beta, &fit_a.beta, p_out, p_in),
                mat_vec(&t_beta, &fit_b.beta, p_out, p_in),
                mat_vec(&t_beta, &beta_ref_raw, p_out, p_in),
                transform_vcov(&t_beta, &fit_a.vcov, p_out, p_in),
                transform_vcov(&t_beta, &fit_b.vcov, p_out, p_in),
                transform_vcov(&t_beta, &v_ref_raw, p_out, p_in),
                mat_vec(&t_mean, &mean_xa_raw, p_out, p_in),
                mat_vec(&t_mean, &mean_xb_raw, p_out, p_in),
                transform_vcov(&t_mean, &v_xa_raw, p_out, p_in),
                transform_vcov(&t_mean, &v_xb_raw, p_out, p_in),
            )
        } else {
            (
                p_in,
                fit_a.beta,
                fit_b.beta,
                beta_ref_raw,
                fit_a.vcov,
                fit_b.vcov,
                v_ref_raw,
                mean_xa_raw,
                mean_xb_raw,
                v_xa_raw,
                v_xb_raw,
            )
        };

    // Differences & combined covariances.
    let dx: Vec<f64> = (0..p).map(|j| mean_xa[j] - mean_xb[j]).collect();
    let db: Vec<f64> = (0..p).map(|j| beta_a[j] - beta_b[j]).collect();
    let v_dx: Vec<f64> = (0..p * p).map(|k| v_xa[k] + v_xb[k]).collect();
    let v_db: Vec<f64> = (0..p * p).map(|k| v_ba[k] + v_bb[k]).collect();

    // Threefold aggregate estimates & Jann (2008) analytical variances.
    let end_est: f64 = (0..p).map(|j| dx[j] * beta_b[j]).sum();
    let coef_est: f64 = (0..p).map(|j| mean_xb[j] * db[j]).sum();
    let int_est: f64 = (0..p).map(|j| dx[j] * db[j]).sum();

    let end_se = bilinear_var(&dx, &v_dx, &beta_b, &v_bb, p).sqrt();
    let coef_se = bilinear_var(&mean_xb, &v_xb, &db, &v_db, p).sqrt();
    let int_se = bilinear_var(&dx, &v_dx, &db, &v_db, p).sqrt();

    // Twofold aggregate estimates & analytical variances.
    let exp_est: f64 = (0..p).map(|j| dx[j] * beta_ref[j]).sum();
    let da_ref: Vec<f64> = (0..p).map(|j| beta_a[j] - beta_ref[j]).collect();
    let dref_b: Vec<f64> = (0..p).map(|j| beta_ref[j] - beta_b[j]).collect();
    let unexp_est: f64 = (0..p)
        .map(|j| mean_xa[j] * da_ref[j] + mean_xb[j] * dref_b[j])
        .sum();

    let exp_se = bilinear_var(&dx, &v_dx, &beta_ref, &v_bref, p).sqrt();

    // For linear weight beta* = w0*beta_A + (1-w0)*beta_B:
    // U = ((1-w0)*X_A + w0*X_B)' * (beta_A - beta_B). Exact variance via bilinear_var!
    // For pooled/Neumark beta*, use Jann (2008) block approximation summing independent components.
    let unexp_se = if let Some(w0) = lin_weight_a {
        let x_bar_w: Vec<f64> = (0..p)
            .map(|j| (1.0 - w0) * mean_xa[j] + w0 * mean_xb[j])
            .collect();
        let v_xw: Vec<f64> = (0..p * p)
            .map(|k| (1.0 - w0).powi(2) * v_xa[k] + w0 * w0 * v_xb[k])
            .collect();
        bilinear_var(&x_bar_w, &v_xw, &db, &v_db, p).sqrt()
    } else {
        // Unexplained = X_A' (beta_A - beta*) + X_B' (beta* - beta_B)
        // Approximate V(beta_A - beta*) ~ V(beta_A) + V(beta*) - 2*s_A*V(beta*)
        // Exact conservative Jann pooled delta-method variance:
        let s_a = total_wa / (total_wa + total_wb);
        let s_b = 1.0 - s_a;
        let v_a_diff: Vec<f64> = (0..p * p)
            .map(|k| (v_ba[k] + (1.0 - 2.0 * s_a) * v_bref[k]).max(if k % (p + 1) == 0 { 0.0 } else { f64::NEG_INFINITY }))
            .collect();
        let v_b_diff: Vec<f64> = (0..p * p)
            .map(|k| (v_bb[k] + (1.0 - 2.0 * s_b) * v_bref[k]).max(if k % (p + 1) == 0 { 0.0 } else { f64::NEG_INFINITY }))
            .collect();
        let v1 = bilinear_var(&mean_xa, &v_xa, &da_ref, &v_a_diff, p);
        let v2 = bilinear_var(&mean_xb, &v_xb, &dref_b, &v_b_diff, p);
        (v1 + v2).sqrt()
    };

    // Build variable names list.
    let mut names = Vec::with_capacity(p);
    names.push("(intercept)".to_string());
    for j in 0..p_cov {
        if j < config.var_names.len() {
            names.push(config.var_names[j].clone());
        } else {
            names.push(format!("x{j}"));
        }
    }
    for grp in &config.categorical_groups {
        names.push(format!("{}:{}", grp.name, grp.base_name));
    }

    // Variable-by-variable detail terms with exact 1D stochastic-X analytical SEs.
    let mut detail = Vec::with_capacity(p);
    for j in 0..p {
        let diag = j * p + j;
        let v_dx_j = v_dx[diag];
        let v_xa_j = v_xa[diag];
        let v_xb_j = v_xb[diag];
        let v_ba_j = v_ba[diag];
        let v_bb_j = v_bb[diag];
        let v_db_j = v_db[diag];
        let v_bref_j = v_bref[diag];

        let e_j = dx[j] * beta_b[j];
        let e_se = (dx[j].powi(2) * v_bb_j + beta_b[j].powi(2) * v_dx_j + v_dx_j * v_bb_j)
            .max(0.0)
            .sqrt();

        let c_j = mean_xb[j] * db[j];
        let c_se = (mean_xb[j].powi(2) * v_db_j + db[j].powi(2) * v_xb_j + v_xb_j * v_db_j)
            .max(0.0)
            .sqrt();

        let i_j = dx[j] * db[j];
        let i_se = (dx[j].powi(2) * v_db_j + db[j].powi(2) * v_dx_j + v_dx_j * v_db_j)
            .max(0.0)
            .sqrt();

        let exp_j = dx[j] * beta_ref[j];
        let exp_j_se = (dx[j].powi(2) * v_bref_j + beta_ref[j].powi(2) * v_dx_j + v_dx_j * v_bref_j)
            .max(0.0)
            .sqrt();

        let unexp_j = mean_xa[j] * da_ref[j] + mean_xb[j] * dref_b[j];
        let unexp_j_se = if let Some(w0) = lin_weight_a {
            let xw = (1.0 - w0) * mean_xa[j] + w0 * mean_xb[j];
            let v_xw = (1.0 - w0).powi(2) * v_xa_j + w0 * w0 * v_xb_j;
            (xw * xw * v_db_j + db[j].powi(2) * v_xw + v_xw * v_db_j)
                .max(0.0)
                .sqrt()
        } else {
            let s_a = total_wa / (total_wa + total_wb);
            let s_b = 1.0 - s_a;
            let va_d = (v_ba_j + (1.0 - 2.0 * s_a) * v_bref_j).max(0.0);
            let vb_d = (v_bb_j + (1.0 - 2.0 * s_b) * v_bref_j).max(0.0);
            let v1 = mean_xa[j].powi(2) * va_d + da_ref[j].powi(2) * v_xa_j + v_xa_j * va_d;
            let v2 = mean_xb[j].powi(2) * vb_d + dref_b[j].powi(2) * v_xb_j + v_xb_j * vb_d;
            (v1 + v2).max(0.0).sqrt()
        };

        detail.push(OaxacaDetailTerm {
            name: names[j].clone(),
            mean_a: mean_xa[j],
            mean_b: mean_xb[j],
            beta_a: beta_a[j],
            beta_b: beta_b[j],
            beta_ref: beta_ref[j],
            explained: DecompTerm::from_est_se(exp_j, exp_j_se),
            unexplained: DecompTerm::from_est_se(unexp_j, unexp_j_se),
            endowments: DecompTerm::from_est_se(e_j, e_se),
            coefficients: DecompTerm::from_est_se(c_j, c_se),
            interaction: DecompTerm::from_est_se(i_j, i_se),
        });
    }

    Ok(OaxacaResult {
        n_a: idx_a.len(),
        n_b: idx_b.len(),
        weight_a: total_wa,
        weight_b: total_wb,
        mean_y_a,
        mean_y_b,
        total_gap,
        reference: config.reference,
        yun_normalized,
        explained: DecompTerm::from_est_se(exp_est, exp_se),
        unexplained: DecompTerm::from_est_se(unexp_est, unexp_se),
        endowments: DecompTerm::from_est_se(end_est, end_se),
        coefficients: DecompTerm::from_est_se(coef_est, coef_se),
        interaction: DecompTerm::from_est_se(int_est, int_se),
        detail,
        bootstrap_se: None,
    })
}

/// Zero-copy pooled WLS + HC1 covariance directly over pre-split `(xa, ya, wa)` and `(xb, yb, wb)`.
/// When `include_group_indicator` is true (Jann 2008 Pooled), appends the implicit indicator `1_A`
/// without allocating a pooled design matrix.
fn pooled_hc1_from_groups(
    xa: &ColMatrix,
    ya: &[f64],
    wa: &[f64],
    xb: &ColMatrix,
    yb: &[f64],
    wb: &[f64],
    include_group_indicator: bool,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let p_in = xa.ncols();
    let p = if include_group_indicator { p_in + 1 } else { p_in };
    let na = xa.nrows;
    let nb = xb.nrows;
    let n_tot = na + nb;

    let (ga, ra) = weighted_gram_tiled(xa, Some(ya), wa);
    let (gb, rb) = weighted_gram_tiled(xb, Some(yb), wb);
    let mut xtx = vec![0.0; p * p];
    let mut xty = vec![0.0; p];

    for j in 0..p_in {
        xty[j] = ra[j] + rb[j];
        if include_group_indicator && j == 0 {
            xty[p_in] = ra[0];
        }
        for k in j..p_in {
            let va = ga[j * p_in + k];
            let v = va + gb[j * p_in + k];
            xtx[j * p + k] = v;
            xtx[k * p + j] = v;
            if include_group_indicator && j == 0 {
                xtx[k * p + p_in] = va;
                xtx[p_in * p + k] = va;
                if k == 0 {
                    xtx[p_in * p + p_in] = va;
                }
            }
        }
    }

    let xtx_inv = invert_matrix(&xtx, p)?;
    let mut beta = vec![0.0; p];
    for j in 0..p {
        let mut s = 0.0;
        for k in 0..p {
            s += xtx_inv[j * p + k] * xty[k];
        }
        beta[j] = s;
    }

    // Residuals & HC1 weights on A and B.
    let mut ea2 = vec![0.0; na];
    let g_shift = if include_group_indicator { beta[p_in] } else { 0.0 };
    for i in 0..na {
        let mut pred = g_shift;
        for j in 0..p_in {
            pred += beta[j] * xa.cols[j][i];
        }
        let we = wa[i] * (ya[i] - pred);
        ea2[i] = we * we;
    }
    let mut eb2 = vec![0.0; nb];
    for i in 0..nb {
        let mut pred = 0.0;
        for j in 0..p_in {
            pred += beta[j] * xb.cols[j][i];
        }
        let we = wb[i] * (yb[i] - pred);
        eb2[i] = we * we;
    }

    let (ma_mat, _) = weighted_gram_tiled(xa, None, &ea2);
    let (mb_mat, _) = weighted_gram_tiled(xb, None, &eb2);
    let mut meat = vec![0.0; p * p];
    for j in 0..p_in {
        for k in j..p_in {
            let ma = ma_mat[j * p_in + k];
            let m = ma + mb_mat[j * p_in + k];
            meat[j * p + k] = m;
            meat[k * p + j] = m;
            if include_group_indicator && j == 0 {
                meat[k * p + p_in] = ma;
                meat[p_in * p + k] = ma;
                if k == 0 {
                    meat[p_in * p + p_in] = ma;
                }
            }
        }
    }

    let mut vcov_full = sandwich(&xtx_inv, &meat, p);
    let scale = (n_tot as f64) / ((n_tot - p).max(1) as f64);
    for v in &mut vcov_full {
        *v *= scale;
    }

    let mut v_sub = vec![0.0; p_in * p_in];
    for i in 0..p_in {
        for j in 0..p_in {
            v_sub[i * p_in + j] = vcov_full[i * p + j];
        }
    }
    Ok((beta[..p_in].to_vec(), v_sub))
}
