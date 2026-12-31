//! Kitagawa-Oaxaca-Blinder (KOB) twofold & threefold decompositions with Yun (2005)
//! categorical dummy normalization, exact Jann (2008) / `suest` stochastic-X analytical SEs
//! (including cross-equation covariance for Pooled/Neumark references), full HC0–HC3 / CR1 / CR3
//! inference, zero-copy Gram reuse, and parallelized group & bootstrap execution.

use crate::linalg::{
    ColMatrix, VcovType, WlsResult, default_threads, matmul, sandwich, symmetric_pivoted_pinv,
    weighted_gram_tiled, wls_fit,
};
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

/// Variance-covariance mode for Oaxaca-Blinder WLS regressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OaxacaVcov {
    Classical,
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    ClusterCr1,
    ClusterCr3,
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
    pub vcov: OaxacaVcov,
}

impl OaxacaConfig {
    pub fn default_with_names(var_names: Vec<String>) -> Self {
        Self {
            reference: OaxacaReference::Pooled,
            var_names,
            categorical_groups: Vec::new(),
            n_bootstrap: 0,
            bootstrap_seed: 20261230,
            vcov: OaxacaVcov::Hc1,
        }
    }
}

/// Computes weighted sample mean vector `x_bar` and its stochastic sampling covariance matrix
/// `V(x_bar)` for a column-major matrix `x` (including constant intercept column at index 0),
/// using L1-tiled NEON `weighted_gram_tiled` with zero centered-matrix allocations.
fn weighted_mean_and_vcov(x: &ColMatrix, w: &[f64], gram_w: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
    let n = x.nrows;
    let p = x.ncols();
    // Column 0 is all 1.0s, so gram_w[0 * p + j] == sum_i w_i x_{ij} and gram_w[0] == total_w!
    let total_w = gram_w[0];
    let mut means = vec![0.0; p];
    means[0] = 1.0;
    for j in 1..p {
        means[j] = gram_w[j] / total_w;
    }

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
fn build_yun_transforms(
    p_in: usize,
    cat_groups: &[CategoricalGroup],
) -> (usize, Vec<f64>, Vec<f64>) {
    let k_cat = cat_groups.len();
    let p_out = p_in + k_cat;
    let mut t_beta = vec![0.0; p_out * p_in];
    let mut t_mean = vec![0.0; p_out * p_in];

    for j in 0..p_in {
        t_beta[j * p_in + j] = 1.0;
        t_mean[j * p_in + j] = 1.0;
    }

    for (idx, grp) in cat_groups.iter().enumerate() {
        let m_k = (grp.col_indices.len() + 1) as f64;
        let inv_m = 1.0 / m_k;
        let base_row = p_in + idx;

        for &raw_j in &grp.col_indices {
            let j = raw_j + 1;
            t_beta[0 * p_in + j] += inv_m;
            for &raw_r in &grp.col_indices {
                let r = raw_r + 1;
                t_beta[j * p_in + r] -= inv_m;
            }
            t_beta[base_row * p_in + j] -= inv_m;
            t_mean[base_row * p_in + j] = -1.0;
        }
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

/// Transform general (potentially asymmetric) covariance `Cov(a, b)` via `T Cov(a, b) T'`.
fn transform_cross_cov(t: &[f64], c: &[f64], p_out: usize, p_in: usize) -> Vec<f64> {
    let tc = matmul(t, c, p_out, p_in, p_in);
    let mut out = vec![0.0; p_out * p_out];
    for i in 0..p_out {
        for j in 0..p_out {
            let mut s = 0.0;
            for m in 0..p_in {
                s += tc[i * p_in + m] * t[j * p_in + m];
            }
            out[i * p_out + j] = s;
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
        let b_reps = config.n_bootstrap;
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

        let n_threads = default_threads(b_reps * n, 32_768).min(b_reps);
        let run_rep = |rep: usize| -> Option<[f64; 6]> {
            let seed = config
                .bootstrap_seed
                .wrapping_add((rep as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut rng = Rng::from_seed(seed);
            let mut by = vec![0.0; n];
            let mut bw = vec![0.0; n];
            let mut bgrp = vec![false; n];
            let mut bidx = vec![0usize; n];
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
            oaxaca_core(&by, &bx, &bw, &bgrp, None, &boot_cfg).ok().map(|r| {
                [
                    r.total_gap.estimate,
                    r.explained.estimate,
                    r.unexplained.estimate,
                    r.endowments.estimate,
                    r.coefficients.estimate,
                    r.interaction.estimate,
                ]
            })
        };

        let samples: Vec<[f64; 6]> = if n_threads <= 1 {
            (0..b_reps).filter_map(run_rep).collect()
        } else {
            let chunk = (b_reps + n_threads - 1) / n_threads;
            let parts: Vec<Vec<[f64; 6]>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for t in 0..n_threads {
                    let lo = t * chunk;
                    let hi = ((t + 1) * chunk).min(b_reps);
                    if lo >= hi {
                        continue;
                    }
                    let f = &run_rep;
                    handles.push(s.spawn(move || (lo..hi).filter_map(f).collect::<Vec<_>>()));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            parts.into_iter().flatten().collect()
        };

        let ok_cnt = samples.len();
        if ok_cnt > 1 {
            let mut ses = [0.0; 6];
            for col in 0..6 {
                let mean = samples.iter().map(|s| s[col]).sum::<f64>() / ok_cnt as f64;
                let var = samples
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

fn make_vcov<'a>(kind: OaxacaVcov, cl: Option<&'a [u64]>) -> VcovType<'a> {
    if let Some(c) = cl {
        return match kind {
            OaxacaVcov::ClusterCr3 => VcovType::ClusterCr3(c),
            _ => VcovType::Cluster(c),
        };
    }
    match kind {
        OaxacaVcov::Classical => VcovType::Classical,
        OaxacaVcov::Hc0 => VcovType::Hc0,
        OaxacaVcov::Hc1 | OaxacaVcov::ClusterCr1 | OaxacaVcov::ClusterCr3 => VcovType::Hc1,
        OaxacaVcov::Hc2 => VcovType::Hc2,
        OaxacaVcov::Hc3 => VcovType::Hc3,
    }
}

struct GroupFitBundle {
    x_mat: ColMatrix,
    y_vec: Vec<f64>,
    w_vec: Vec<f64>,
    gram: Vec<f64>,
    rhs: Vec<f64>,
    fit: WlsResult,
    mean_x: Vec<f64>,
    v_x: Vec<f64>,
    total_w: f64,
    mean_y: f64,
    var_y: f64,
}

fn fit_group_bundle(
    y: &[f64],
    x: &ColMatrix,
    w: &[f64],
    idxs: &[usize],
    clusters: Option<&[u64]>,
    vcov_kind: OaxacaVcov,
) -> Result<GroupFitBundle, String> {
    let p_in = x.ncols() + 1;
    let m = idxs.len();
    let mut cols = Vec::with_capacity(p_in);
    cols.push(vec![1.0; m]);
    for c in &x.cols {
        let mut sc = Vec::with_capacity(m);
        for &i in idxs {
            sc.push(c[i]);
        }
        cols.push(sc);
    }
    let x_mat = ColMatrix { nrows: m, cols };
    let y_vec: Vec<f64> = idxs.iter().map(|&i| y[i]).collect();
    let w_vec: Vec<f64> = idxs.iter().map(|&i| w[i]).collect();
    let cl_sub: Option<Vec<u64>> = clusters.map(|c| idxs.iter().map(|&i| c[i]).collect());

    let (gram, rhs) = weighted_gram_tiled(&x_mat, Some(&y_vec), &w_vec);
    let fit = wls_fit(&x_mat, &y_vec, &w_vec, make_vcov(vcov_kind, cl_sub.as_deref()), 0)?;
    let (mean_x, v_x, total_w) = weighted_mean_and_vcov(&x_mat, &w_vec, &gram);
    let mean_y = rhs[0] / total_w;
    let var_y = if m > 1 {
        let s: f64 = y_vec
            .iter()
            .zip(&w_vec)
            .map(|(&yi, &wi)| wi * wi * (yi - mean_y).powi(2))
            .sum();
        (m as f64 / (m - 1) as f64) * s / (total_w * total_w)
    } else {
        0.0
    };

    Ok(GroupFitBundle {
        x_mat,
        y_vec,
        w_vec,
        gram,
        rhs,
        fit,
        mean_x,
        v_x,
        total_w,
        mean_y,
        var_y,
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
    let p_in = p_cov + 1;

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

    // Fit Group A and Group B simultaneously via std::thread::scope for large samples!
    let (ga, gb) = if y.len() >= 16_384 {
        std::thread::scope(|s| {
            let ha = s.spawn(|| fit_group_bundle(y, x, w, &idx_a, clusters, config.vcov));
            let hb = s.spawn(|| fit_group_bundle(y, x, w, &idx_b, clusters, config.vcov));
            let ra = ha.join().unwrap()?;
            let rb = hb.join().unwrap()?;
            Ok::<_, String>((ra, rb))
        })?
    } else {
        (
            fit_group_bundle(y, x, w, &idx_a, clusters, config.vcov)?,
            fit_group_bundle(y, x, w, &idx_b, clusters, config.vcov)?,
        )
    };

    let total_gap_est = ga.mean_y - gb.mean_y;
    let total_gap = DecompTerm::from_est_se(total_gap_est, (ga.var_y + gb.var_y).sqrt());

    // Reference coefficient vector beta*, V(beta*), and exact cross-covariances
    // Cov(beta_A, beta*) and Cov(beta_B, beta*) for Jann (2008) / suest exact unexplained SE!
    let (beta_ref_raw, v_ref_raw, cov_a_ref_raw, cov_b_ref_raw, lin_weight_a): (
        Vec<f64>,
        Vec<f64>,
        Option<Vec<f64>>,
        Option<Vec<f64>>,
        Option<f64>,
    ) = match config.reference {
        OaxacaReference::GroupA => (ga.fit.beta.clone(), ga.fit.vcov.clone(), None, None, Some(1.0)),
        OaxacaReference::GroupB => (gb.fit.beta.clone(), gb.fit.vcov.clone(), None, None, Some(0.0)),
        OaxacaReference::Reimers => {
            let w0 = 0.5;
            let b: Vec<f64> = (0..p_in)
                .map(|j| w0 * ga.fit.beta[j] + (1.0 - w0) * gb.fit.beta[j])
                .collect();
            let v: Vec<f64> = (0..p_in * p_in)
                .map(|k| w0 * w0 * ga.fit.vcov[k] + (1.0 - w0).powi(2) * gb.fit.vcov[k])
                .collect();
            (b, v, None, None, Some(w0))
        }
        OaxacaReference::Cotton => {
            let w0 = ga.total_w / (ga.total_w + gb.total_w);
            let b: Vec<f64> = (0..p_in)
                .map(|j| w0 * ga.fit.beta[j] + (1.0 - w0) * gb.fit.beta[j])
                .collect();
            let v: Vec<f64> = (0..p_in * p_in)
                .map(|k| w0 * w0 * ga.fit.vcov[k] + (1.0 - w0).powi(2) * gb.fit.vcov[k])
                .collect();
            (b, v, None, None, Some(w0))
        }
        OaxacaReference::Neumark | OaxacaReference::Pooled => {
            let inc_grp = matches!(config.reference, OaxacaReference::Pooled);
            if clusters.is_some() || matches!(config.vcov, OaxacaVcov::Hc2 | OaxacaVcov::Hc3 | OaxacaVcov::Classical) {
                let mut cols = x.with_intercept().cols;
                if inc_grp {
                    cols.push(is_group_a.iter().map(|&g| if g { 1.0 } else { 0.0 }).collect());
                }
                let x_pool = ColMatrix::from_cols(cols);
                let fit_p = wls_fit(&x_pool, y, w, make_vcov(config.vcov, clusters), 0)?;
                let p_pool = x_pool.ncols();
                let mut v_sub = vec![0.0; p_in * p_in];
                for i in 0..p_in {
                    for j in 0..p_in {
                        v_sub[i * p_in + j] = fit_p.vcov[i * p_pool + j];
                    }
                }
                (fit_p.beta[..p_in].to_vec(), v_sub, None, None, None)
            } else {
                // Zero-copy Gram reuse from Group A & Group B + exact suest cross-equation covariances!
                let (b, v, cov_ar, cov_br) = pooled_hc_from_bundles(
                    &ga,
                    &gb,
                    inc_grp,
                    !matches!(config.vcov, OaxacaVcov::Hc0),
                )?;
                (b, v, Some(cov_ar), Some(cov_br), None)
            }
        }
    };

    // Apply Yun (2005) categorical normalization if configured.
    let yun_normalized = !config.categorical_groups.is_empty();
    let (
        p,
        beta_a,
        beta_b,
        beta_ref,
        v_ba,
        v_bb,
        v_bref,
        cov_a_ref,
        cov_b_ref,
        mean_xa,
        mean_xb,
        v_xa,
        v_xb,
    ) = if yun_normalized {
        let (p_out, t_beta, t_mean) = build_yun_transforms(p_in, &config.categorical_groups);
        (
            p_out,
            mat_vec(&t_beta, &ga.fit.beta, p_out, p_in),
            mat_vec(&t_beta, &gb.fit.beta, p_out, p_in),
            mat_vec(&t_beta, &beta_ref_raw, p_out, p_in),
            transform_vcov(&t_beta, &ga.fit.vcov, p_out, p_in),
            transform_vcov(&t_beta, &gb.fit.vcov, p_out, p_in),
            transform_vcov(&t_beta, &v_ref_raw, p_out, p_in),
            cov_a_ref_raw
                .as_ref()
                .map(|c| transform_cross_cov(&t_beta, c, p_out, p_in)),
            cov_b_ref_raw
                .as_ref()
                .map(|c| transform_cross_cov(&t_beta, c, p_out, p_in)),
            mat_vec(&t_mean, &ga.mean_x, p_out, p_in),
            mat_vec(&t_mean, &gb.mean_x, p_out, p_in),
            transform_vcov(&t_mean, &ga.v_x, p_out, p_in),
            transform_vcov(&t_mean, &gb.v_x, p_out, p_in),
        )
    } else {
        (
            p_in,
            ga.fit.beta,
            gb.fit.beta,
            beta_ref_raw,
            ga.fit.vcov,
            gb.fit.vcov,
            v_ref_raw,
            cov_a_ref_raw,
            cov_b_ref_raw,
            ga.mean_x,
            gb.mean_x,
            ga.v_x,
            gb.v_x,
        )
    };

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

    let (v_a_diff, v_b_diff, cov_ab_diff) = if let (Some(car), Some(cbr)) = (&cov_a_ref, &cov_b_ref) {
        // Exact suest covariances:
        // V(beta_A - beta*) = V_A + V* - Cov(A,*) - Cov(A,*)'
        // V(beta* - beta_B) = V* + V_B - Cov(B,*) - Cov(B,*)'
        // Cov(beta_A - beta*, beta* - beta_B) = Cov(A,*) + Cov(B,*)' - V*
        let mut vad = vec![0.0; p * p];
        let mut vbd = vec![0.0; p * p];
        let mut cab = vec![0.0; p * p];
        for i in 0..p {
            for j in 0..p {
                let ij = i * p + j;
                let ji = j * p + i;
                vad[ij] = v_ba[ij] + v_bref[ij] - car[ij] - car[ji];
                vbd[ij] = v_bb[ij] + v_bref[ij] - cbr[ij] - cbr[ji];
                cab[ij] = car[ij] + cbr[ji] - v_bref[ij];
            }
        }
        (vad, vbd, Some(cab))
    } else {
        let s_a = ga.total_w / (ga.total_w + gb.total_w);
        let s_b = 1.0 - s_a;
        let vad: Vec<f64> = (0..p * p)
            .map(|k| v_ba[k] + (1.0 - 2.0 * s_a) * v_bref[k])
            .collect();
        let vbd: Vec<f64> = (0..p * p)
            .map(|k| v_bb[k] + (1.0 - 2.0 * s_b) * v_bref[k])
            .collect();
        (vad, vbd, None)
    };

    let unexp_se = if let Some(w0) = lin_weight_a {
        let x_bar_w: Vec<f64> = (0..p)
            .map(|j| (1.0 - w0) * mean_xa[j] + w0 * mean_xb[j])
            .collect();
        let v_xw: Vec<f64> = (0..p * p)
            .map(|k| (1.0 - w0).powi(2) * v_xa[k] + w0 * w0 * v_xb[k])
            .collect();
        bilinear_var(&x_bar_w, &v_xw, &db, &v_db, p).sqrt()
    } else {
        let v1 = bilinear_var(&mean_xa, &v_xa, &da_ref, &v_a_diff, p);
        let v2 = bilinear_var(&mean_xb, &v_xb, &dref_b, &v_b_diff, p);
        let cross = if let Some(cab) = &cov_ab_diff {
            let mut c = 0.0;
            for i in 0..p {
                for j in 0..p {
                    c += mean_xa[i] * cab[i * p + j] * mean_xb[j];
                }
            }
            2.0 * c
        } else {
            0.0
        };
        (v1 + v2 + cross).max(0.0).sqrt()
    };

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

    let mut detail = Vec::with_capacity(p);
    for j in 0..p {
        let diag = j * p + j;
        let v_dx_j = v_dx[diag];
        let v_xa_j = v_xa[diag];
        let v_xb_j = v_xb[diag];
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
            let va_d = v_a_diff[diag].max(0.0);
            let vb_d = v_b_diff[diag].max(0.0);
            let v1 = mean_xa[j].powi(2) * va_d + da_ref[j].powi(2) * v_xa_j + v_xa_j * va_d;
            let v2 = mean_xb[j].powi(2) * vb_d + dref_b[j].powi(2) * v_xb_j + v_xb_j * vb_d;
            let cross = cov_ab_diff
                .as_ref()
                .map_or(0.0, |cab| 2.0 * mean_xa[j] * mean_xb[j] * cab[diag]);
            (v1 + v2 + cross).max(0.0).sqrt()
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
        weight_a: ga.total_w,
        weight_b: gb.total_w,
        mean_y_a: ga.mean_y,
        mean_y_b: gb.mean_y,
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

/// Zero-copy pooled WLS + HC0/HC1 covariance + exact `suest` cross-equation covariances
/// `Cov(beta_A, beta*)` and `Cov(beta_B, beta*)` directly reusing `ga.gram` and `gb.gram`!
#[allow(clippy::type_complexity)]
fn pooled_hc_from_bundles(
    ga: &GroupFitBundle,
    gb: &GroupFitBundle,
    include_group_indicator: bool,
    hc1_adjust: bool,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let p_in = ga.x_mat.ncols();
    let p = if include_group_indicator { p_in + 1 } else { p_in };
    let na = ga.x_mat.nrows;
    let nb = gb.x_mat.nrows;
    let n_tot = na + nb;

    let mut xtx = vec![0.0; p * p];
    let mut xty = vec![0.0; p];

    for j in 0..p_in {
        xty[j] = ga.rhs[j] + gb.rhs[j];
        if include_group_indicator && j == 0 {
            xty[p_in] = ga.rhs[0];
        }
        for k in j..p_in {
            let va = ga.gram[j * p_in + k];
            let v = va + gb.gram[j * p_in + k];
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

    let (xtx_inv, rank, _) = symmetric_pivoted_pinv(&xtx, p, 1e-11);
    if rank == 0 {
        return Err("pooled Oaxaca Gram matrix is rank 0".into());
    }
    let mut beta = vec![0.0; p];
    for j in 0..p {
        let mut s = 0.0;
        for k in 0..p {
            s += xtx_inv[j * p + k] * xty[k];
        }
        beta[j] = s;
    }

    let g_shift = if include_group_indicator { beta[p_in] } else { 0.0 };

    // Compute pooled residuals & HC meats + cross-equation meats (w^2 * e_A * e_P) in parallel on A & B.
    let compute_group_meats = |bnd: &GroupFitBundle, shift: f64| -> (Vec<f64>, Vec<f64>) {
        let m = bnd.x_mat.nrows;
        let mut ep2 = vec![0.0; m];
        let mut e_cross = vec![0.0; m];
        for i in 0..m {
            let mut pred = shift;
            for j in 0..p_in {
                pred += beta[j] * bnd.x_mat.cols[j][i];
            }
            let w_ep = bnd.w_vec[i] * (bnd.y_vec[i] - pred);
            let w_eg = bnd.w_vec[i] * bnd.fit.residuals[i];
            ep2[i] = w_ep * w_ep;
            e_cross[i] = w_eg * w_ep;
        }
        let (m_p, _) = weighted_gram_tiled(&bnd.x_mat, None, &ep2);
        let (m_c, _) = weighted_gram_tiled(&bnd.x_mat, None, &e_cross);
        (m_p, m_c)
    };

    let ((ma_mat, ca_mat), (mb_mat, cb_mat)) = if n_tot >= 16_384 {
        std::thread::scope(|s| {
            let ha = s.spawn(|| compute_group_meats(ga, g_shift));
            let hb = s.spawn(|| compute_group_meats(gb, 0.0));
            (ha.join().unwrap(), hb.join().unwrap())
        })
    } else {
        (compute_group_meats(ga, g_shift), compute_group_meats(gb, 0.0))
    };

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

    let scale_p = if hc1_adjust {
        (n_tot as f64) / (n_tot.saturating_sub(rank).max(1) as f64)
    } else {
        1.0
    };
    let mut vcov_full = sandwich(&xtx_inv, &meat, p);
    for v in &mut vcov_full {
        *v *= scale_p;
    }

    let mut v_sub = vec![0.0; p_in * p_in];
    for i in 0..p_in {
        for j in 0..p_in {
            v_sub[i * p_in + j] = vcov_full[i * p + j];
        }
    }

    // Exact cross-equation covariance:
    // Cov(beta_A, beta*) = sqrt(scale_A * scale_P) * (X_A' W_A X_A)^{-1} * M_{A,P} * (X_P' W X_P)^{-1}_{*, 0..p_in}
    // where M_{A,P} is p_in x p (column p_in equals column 0 of ca_mat for Group A, and 0 for Group B).
    let mut inv_p_cols = vec![0.0; p * p_in];
    for i in 0..p {
        for j in 0..p_in {
            inv_p_cols[i * p_in + j] = xtx_inv[i * p + j];
        }
    }

    let mut m_ap = vec![0.0; p_in * p];
    let mut m_bp = vec![0.0; p_in * p];
    for i in 0..p_in {
        for j in 0..p_in {
            m_ap[i * p + j] = ca_mat[i * p_in + j];
            m_bp[i * p + j] = cb_mat[i * p_in + j];
        }
        if include_group_indicator {
            m_ap[i * p + p_in] = ca_mat[i * p_in + 0];
            // Group B has 1_A == 0 so column p_in of m_bp is identically 0.
        }
    }

    let scale_a = if hc1_adjust {
        (na as f64) / (ga.fit.df_resid as f64)
    } else {
        1.0
    };
    let scale_b = if hc1_adjust {
        (nb as f64) / (gb.fit.df_resid as f64)
    } else {
        1.0
    };
    let sc_ap = (scale_a * scale_p).sqrt();
    let sc_bp = (scale_b * scale_p).sqrt();

    let tmp_a = matmul(&ga.fit.xtx_inv, &m_ap, p_in, p_in, p);
    let mut cov_a_ref = matmul(&tmp_a, &inv_p_cols, p_in, p, p_in);
    for v in &mut cov_a_ref {
        *v *= sc_ap;
    }

    let tmp_b = matmul(&gb.fit.xtx_inv, &m_bp, p_in, p_in, p);
    let mut cov_b_ref = matmul(&tmp_b, &inv_p_cols, p_in, p, p_in);
    for v in &mut cov_b_ref {
        *v *= sc_bp;
    }

    Ok((beta[..p_in].to_vec(), v_sub, cov_a_ref, cov_b_ref))
}
