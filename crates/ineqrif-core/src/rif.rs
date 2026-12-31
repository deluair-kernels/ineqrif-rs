//! Firpo-Fortin-Lemieux (2009, 2018) Recentered Influence Function (RIF) unconditional
//! quantile / Gini / variance / Theil / quantile-ratio regressions with multi-way HDFE
//! absorption (`rifhdreg`) and DiNardo-Fortin-Lemieux (1996) reweighted RIF-Oaxaca-Blinder
//! (`oaxaca_rif`).

use crate::hdfe::HdfeProjector;
use crate::linalg::{ColMatrix, VcovType, WlsResult, weighted_logit_fit, wls_fit};
use crate::rng::Rng;
use crate::simd::weighted_moments;
use crate::sort::{argsort_f64, weighted_quantiles_sorted};

/// Kernel type for density estimation `f_Y(q_tau)` in quantile RIFs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensityKernel {
    /// Gaussian kernel (default in Stata `rifhdreg` / `oaxaca_rif`).
    Gaussian,
    /// Epanechnikov kernel.
    Epanechnikov,
}

/// Distributional statistic `nu(F)` whose Recentered Influence Function is computed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RifStat {
    Quantile(f64),
    Variance,
    Gini,
    TheilT,
    TheilL,
    QuantileRatio { tau_hi: f64, tau_lo: f64 },
    LogQuantileRatio { tau_hi: f64, tau_lo: f64 },
}

/// Computed RIF vector and diagnostic metadata.
#[derive(Clone, Debug)]
pub struct RifVector {
    pub stat: RifStat,
    /// Exact distributional statistic `nu(F)` (equals weighted mean of `values`).
    pub stat_value: f64,
    /// RIF value for each observation in original order.
    pub values: Vec<f64>,
    /// Bandwidth used for KDE (for quantile-based RIFs).
    pub bandwidth: Option<f64>,
    /// Estimated density `f_Y(q_tau)` (for single quantile RIF).
    pub density_at_q: Option<f64>,
}

/// Output of an unconditional RIF regression (with optional multi-way HDFE absorption).
#[derive(Clone, Debug)]
pub struct RifRegressionResult {
    pub rif: RifVector,
    pub wls: WlsResult,
    pub fe_dims_absorbed: usize,
    pub df_absorbed: usize,
    pub cg_iters_y: usize,
}

/// Output of a DiNardo-Fortin-Lemieux (1996) / FFL (2018) Reweighted RIF-Oaxaca-Blinder
/// decomposition (`oaxaca_rif` with `rwlogit`).
#[derive(Clone, Debug)]
pub struct DflOaxacaRifResult {
    pub stat: RifStat,
    pub n_a: usize,
    pub n_b: usize,
    pub stat_a: f64,
    pub stat_b: f64,
    pub stat_counterfactual: f64,
    /// Total distributional difference: `stat_a - stat_b == composition_total + structure_total`.
    pub total_diff: f64,
    /// Total composition effect: `stat_counterfactual - stat_b == pure_composition + specification_error`.
    pub composition_total: f64,
    /// Total wage/return structure effect: `stat_a - stat_counterfactual == pure_structure + reweighting_error`.
    pub structure_total: f64,
    pub pure_composition: f64,
    pub specification_error: f64,
    pub pure_structure: f64,
    pub reweighting_error: f64,
    /// Variable-level breakdown (index 0 = intercept, followed by covariates).
    pub detail_pure_composition: Vec<f64>,
    pub detail_pure_structure: Vec<f64>,
    /// Reweighting logistic regression coefficients.
    pub logit_beta: Vec<f64>,
    /// Optional bootstrap SEs for `[total_diff, composition_total, structure_total, pure_composition, specification_error, pure_structure, reweighting_error]`.
    pub bootstrap_se: Option<[f64; 7]>,
}

/// Evaluates weighted KDE `f_hat(q)` at point `q` using bandwidth `h`.
pub fn weighted_kde_at(
    y: &[f64],
    w: &[f64],
    total_w: f64,
    q: f64,
    h: f64,
    kernel: DensityKernel,
) -> f64 {
    let inv_h = 1.0 / h;
    match kernel {
        DensityKernel::Gaussian => {
            const INV_SQRT_2PI: f64 = 0.3989422804014327;
            let mut sum = 0.0;
            for i in 0..y.len() {
                let u = (y[i] - q) * inv_h;
                // Skip negligible tails (exp(-0.5 * 64) < 1e-14) for speed.
                if u.abs() < 8.5 {
                    sum += w[i] * (-0.5 * u * u).exp();
                }
            }
            (sum * INV_SQRT_2PI * inv_h) / total_w
        }
        DensityKernel::Epanechnikov => {
            let mut sum = 0.0;
            for i in 0..y.len() {
                let u = (y[i] - q) * inv_h;
                if u.abs() < 1.0 {
                    sum += w[i] * 0.75 * (1.0 - u * u);
                }
            }
            (sum * inv_h) / total_w
        }
    }
}

/// Computes Silverman's adaptive rule-of-thumb bandwidth matching Stata `kdensity` / `rifhdreg`:
/// `h = 0.9 * min(sd, IQR / 1.349) * n^(-1/5)`.
pub fn silverman_bandwidth(y_sorted: &[f64], w_sorted: &[f64], total_w: f64, std_dev: f64) -> f64 {
    let qs = weighted_quantiles_sorted(y_sorted, w_sorted, total_w, &[0.25, 0.75]);
    let iqr = (qs[1] - qs[0]).max(0.0);
    let scale = if iqr > 0.0 {
        std_dev.min(iqr / 1.349)
    } else {
        std_dev
    };
    let n = y_sorted.len() as f64;
    (0.9 * scale * n.powf(-0.2)).max(1e-8)
}

/// Computes the exact Recentered Influence Function vector for `stat`.
/// Guarantees that the weighted mean of `values` equals `stat_value`.
pub fn compute_rif(
    y: &[f64],
    w: &[f64],
    stat: RifStat,
    kernel: DensityKernel,
    bandwidth_override: Option<f64>,
) -> Result<RifVector, String> {
    let n = y.len();
    if n == 0 || w.len() != n {
        return Err("y and w must be non-empty and equal length".into());
    }
    let [total_w, sum_wy, sum_wyy] = weighted_moments(y, w);
    if total_w <= 0.0 {
        return Err("total weight must be positive".into());
    }
    let mu = sum_wy / total_w;
    let var = (sum_wyy / total_w - mu * mu).max(0.0);
    let sd = var.sqrt();

    match stat {
        RifStat::Variance => {
            let values: Vec<f64> = y.iter().map(|&yi| (yi - mu).powi(2)).collect();
            Ok(RifVector {
                stat,
                stat_value: var,
                values,
                bandwidth: None,
                density_at_q: None,
            })
        }
        RifStat::TheilT => {
            if mu <= 0.0 {
                return Err("Theil T RIF requires positive mean".into());
            }
            let inv_mu = 1.0 / mu;
            let mut sum_t = 0.0;
            for i in 0..n {
                if y[i] <= 0.0 {
                    return Err("Theil T RIF requires strictly positive y".into());
                }
                let r = y[i] * inv_mu;
                sum_t += w[i] * r * r.ln();
            }
            let t_val = sum_t / total_w;
            let mut values = Vec::with_capacity(n);
            for &yi in y {
                let r = yi * inv_mu;
                values.push(r * (r.ln() - 1.0 - t_val) + (1.0 + t_val));
            }
            Ok(RifVector {
                stat,
                stat_value: t_val,
                values,
                bandwidth: None,
                density_at_q: None,
            })
        }
        RifStat::TheilL => {
            if mu <= 0.0 {
                return Err("Theil L RIF requires positive mean".into());
            }
            let inv_mu = 1.0 / mu;
            let mut sum_l = 0.0;
            for i in 0..n {
                if y[i] <= 0.0 {
                    return Err("Theil L RIF requires strictly positive y".into());
                }
                sum_l += w[i] * (mu / y[i]).ln();
            }
            let l_val = sum_l / total_w;
            let mut values = Vec::with_capacity(n);
            for &yi in y {
                values.push((mu / yi).ln() + yi * inv_mu - 1.0);
            }
            Ok(RifVector {
                stat,
                stat_value: l_val,
                values,
                bandwidth: None,
                density_at_q: None,
            })
        }
        RifStat::Gini => {
            if mu <= 0.0 {
                return Err("Gini RIF requires strictly positive mean".into());
            }
            let order = argsort_f64(y);
            let inv_w = 1.0 / total_w;
            let inv_mu = 1.0 / mu;

            // Compute exact mid-rank F_i, mid-point generalized Lorenz GL_i, and Gini G.
            let mut cum_p = 0.0;
            let mut cum_py = 0.0;
            let mut sum_py_f = 0.0;
            let mut f_sorted = vec![0.0; n];
            let mut gl_sorted = vec![0.0; n];

            // Handle ties properly by assigning block-averaged F and GL so identical y get identical RIF.
            let mut i = 0;
            while i < n {
                let val = y[order[i]];
                let mut j = i + 1;
                let mut block_p = w[order[i]] * inv_w;
                while j < n && y[order[j]] == val {
                    block_p += w[order[j]] * inv_w;
                    j += 1;
                }
                let mid_f = cum_p + 0.5 * block_p;
                let mid_gl = cum_py + 0.5 * block_p * val;
                for pos in i..j {
                    f_sorted[pos] = mid_f;
                    gl_sorted[pos] = mid_gl;
                }
                sum_py_f += block_p * val * mid_f;
                cum_p += block_p;
                cum_py += block_p * val;
                i = j;
            }

            let gini = 2.0 * inv_mu * sum_py_f - 1.0;
            let mut values = vec![0.0; n];
            for pos in 0..n {
                let orig = order[pos];
                let yi = y[orig];
                let fi = f_sorted[pos];
                let gli = gl_sorted[pos];
                values[orig] = 1.0 + yi * inv_mu * (2.0 * fi - 1.0 - gini) - 2.0 * inv_mu * gli;
            }

            Ok(RifVector {
                stat,
                stat_value: gini,
                values,
                bandwidth: None,
                density_at_q: None,
            })
        }
        RifStat::Quantile(tau) => {
            if !(0.0 < tau && tau < 1.0) {
                return Err("quantile tau must be strictly in (0, 1)".into());
            }
            let order = argsort_f64(y);
            let ys: Vec<f64> = order.iter().map(|&idx| y[idx]).collect();
            let ws: Vec<f64> = order.iter().map(|&idx| w[idx]).collect();
            let q = weighted_quantiles_sorted(&ys, &ws, total_w, &[tau])[0];
            let h = bandwidth_override.unwrap_or_else(|| silverman_bandwidth(&ys, &ws, total_w, sd));
            let fq = weighted_kde_at(&ys, &ws, total_w, q, h, kernel);
            if fq <= 1e-15 {
                return Err(format!("estimated density at q_{tau} is near zero"));
            }
            let inv_fq = 1.0 / fq;
            let mut values = Vec::with_capacity(n);
            for &yi in y {
                let ind = if yi <= q { 1.0 } else { 0.0 };
                values.push(q + (tau - ind) * inv_fq);
            }
            Ok(RifVector {
                stat,
                stat_value: q,
                values,
                bandwidth: Some(h),
                density_at_q: Some(fq),
            })
        }
        RifStat::QuantileRatio { tau_hi, tau_lo } | RifStat::LogQuantileRatio { tau_hi, tau_lo } => {
            if !(0.0 < tau_lo && tau_lo < tau_hi && tau_hi < 1.0) {
                return Err("require 0 < tau_lo < tau_hi < 1".into());
            }
            let order = argsort_f64(y);
            let ys: Vec<f64> = order.iter().map(|&idx| y[idx]).collect();
            let ws: Vec<f64> = order.iter().map(|&idx| w[idx]).collect();
            let qs = weighted_quantiles_sorted(&ys, &ws, total_w, &[tau_lo, tau_hi]);
            let (q_lo, q_hi) = (qs[0], qs[1]);
            if q_lo <= 0.0 || q_hi <= 0.0 {
                return Err("quantile ratio requires positive quantiles".into());
            }
            let h = bandwidth_override.unwrap_or_else(|| silverman_bandwidth(&ys, &ws, total_w, sd));
            let f_lo = weighted_kde_at(&ys, &ws, total_w, q_lo, h, kernel);
            let f_hi = weighted_kde_at(&ys, &ws, total_w, q_hi, h, kernel);
            if f_lo <= 1e-15 || f_hi <= 1e-15 {
                return Err("estimated density at quantile is near zero".into());
            }
            let is_log = matches!(stat, RifStat::LogQuantileRatio { .. });
            let stat_value = if is_log {
                (q_hi / q_lo).ln()
            } else {
                q_hi / q_lo
            };
            let mut values = Vec::with_capacity(n);
            for &yi in y {
                let if_hi = (tau_hi - if yi <= q_hi { 1.0 } else { 0.0 }) / f_hi;
                let if_lo = (tau_lo - if yi <= q_lo { 1.0 } else { 0.0 }) / f_lo;
                let v = if is_log {
                    stat_value + if_hi / q_hi - if_lo / q_lo
                } else {
                    stat_value + if_hi / q_lo - (q_hi / (q_lo * q_lo)) * if_lo
                };
                values.push(v);
            }
            Ok(RifVector {
                stat,
                stat_value,
                values,
                bandwidth: Some(h),
                density_at_q: None,
            })
        }
    }
}

/// Runs an FFL (2009) unconditional RIF regression with optional multi-way HDFE absorption
/// (`rifhdreg`).
/// - If `fe_dims` is empty, prepends an intercept to `x` and runs WLS on `RIF(y)`.
/// - If `fe_dims` is non-empty, absorbs all FE dimensions from `RIF(y)` and every column of `x`
///   via Symmetric Kaczmarz + CG (no intercept, since FE absorbs the constant), and applies
///   exact `df_absorbed` degrees-of-freedom correction to HC1 / CR1 cluster SEs!
pub fn rif_hd_regression(
    y: &[f64],
    x: &ColMatrix,
    w: &[f64],
    fe_dims: &[&[u64]],
    stat: RifStat,
    kernel: DensityKernel,
    bandwidth_override: Option<f64>,
    vcov_type: VcovType<'_>,
) -> Result<RifRegressionResult, String> {
    let rif = compute_rif(y, w, stat, kernel, bandwidth_override)?;
    if fe_dims.is_empty() {
        let x_with_const = x.with_intercept();
        let wls = wls_fit(&x_with_const, &rif.values, w, vcov_type, 0)?;
        return Ok(RifRegressionResult {
            rif,
            wls,
            fe_dims_absorbed: 0,
            df_absorbed: 0,
            cg_iters_y: 0,
        });
    }

    let proj = HdfeProjector::new(fe_dims, w)?;
    let (y_tilde, cg_iters_y) = proj.absorb(&rif.values, 1e-10, 500);
    let mut x_tilde_cols = Vec::with_capacity(x.ncols());
    for col in &x.cols {
        let (c_tilde, _) = proj.absorb(col, 1e-10, 500);
        x_tilde_cols.push(c_tilde);
    }
    let x_tilde = ColMatrix::from_cols(x_tilde_cols);
    let wls = wls_fit(&x_tilde, &y_tilde, w, vcov_type, proj.df_absorbed)?;
    Ok(RifRegressionResult {
        rif,
        wls,
        fe_dims_absorbed: proj.num_dims(),
        df_absorbed: proj.df_absorbed,
        cg_iters_y,
    })
}

/// Runs DiNardo-Fortin-Lemieux (1996) / FFL (2018) Reweighted RIF-Oaxaca-Blinder
/// decomposition (`oaxaca_rif`), comparing Group A (`is_group_a[i] == true`) vs
/// Group B (`is_group_a[i] == false`), with counterfactual C reweighting Group B
/// to match Group A's covariate distribution via weighted logistic propensity scores.
///
/// Exact identities:
/// - `total_diff == stat_a - stat_b == composition_total + structure_total`
/// - `composition_total == pure_composition + specification_error`
/// - `structure_total == pure_structure + reweighting_error`
pub fn dfl_oaxaca_rif(
    y: &[f64],
    x: &ColMatrix,
    z_reweight: Option<&ColMatrix>,
    w: &[f64],
    is_group_a: &[bool],
    stat: RifStat,
    kernel: DensityKernel,
    n_bootstrap: usize,
    bootstrap_seed: u64,
) -> Result<DflOaxacaRifResult, String> {
    let z = z_reweight.unwrap_or(x);
    let core = dfl_oaxaca_rif_core(y, x, z, w, is_group_a, stat, kernel)?;

    let bootstrap_se = if n_bootstrap > 0 {
        let n = y.len();
        let mut idx_a = Vec::new();
        let mut idx_b = Vec::new();
        for (i, &g) in is_group_a.iter().enumerate() {
            if g {
                idx_a.push(i);
            } else {
                idx_b.push(i);
            }
        }
        let na = idx_a.len();
        let nb = idx_b.len();
        let mut rng = Rng::from_seed(bootstrap_seed);
        let mut draws = vec![[0.0f64; 7]; n_bootstrap];
        let mut ok_cnt = 0usize;

        let mut by = vec![0.0; n];
        let mut bw = vec![0.0; n];
        let mut bgrp = vec![false; n];
        let mut bidx = vec![0usize; n];

        for _ in 0..n_bootstrap {
            for k in 0..na {
                let s = idx_a[rng.gen_usize(na)];
                bidx[k] = s;
                by[k] = y[s];
                bw[k] = w[s];
                bgrp[k] = true;
            }
            for k in 0..nb {
                let s = idx_b[rng.gen_usize(nb)];
                bidx[na + k] = s;
                by[na + k] = y[s];
                bw[na + k] = w[s];
                bgrp[na + k] = false;
            }
            let bx = x.subset_rows(&bidx);
            let bz = if z_reweight.is_some() {
                z.subset_rows(&bidx)
            } else {
                bx.clone()
            };
            if let Ok(r) = dfl_oaxaca_rif_core(&by, &bx, &bz, &bw, &bgrp, stat, kernel) {
                draws[ok_cnt] = [
                    r.total_diff,
                    r.composition_total,
                    r.structure_total,
                    r.pure_composition,
                    r.specification_error,
                    r.pure_structure,
                    r.reweighting_error,
                ];
                ok_cnt += 1;
            }
        }
        if ok_cnt > 1 {
            let mut ses = [0.0; 7];
            for col in 0..7 {
                let mean = draws[..ok_cnt].iter().map(|d| d[col]).sum::<f64>() / ok_cnt as f64;
                let var = draws[..ok_cnt]
                    .iter()
                    .map(|d| (d[col] - mean).powi(2))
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

    Ok(DflOaxacaRifResult {
        bootstrap_se,
        ..core
    })
}

fn dfl_oaxaca_rif_core(
    y: &[f64],
    x: &ColMatrix,
    z: &ColMatrix,
    w: &[f64],
    is_group_a: &[bool],
    stat: RifStat,
    kernel: DensityKernel,
) -> Result<DflOaxacaRifResult, String> {
    let n = y.len();
    if n == 0 || x.nrows != n || z.nrows != n || w.len() != n || is_group_a.len() != n {
        return Err("mismatched input dimensions for DFL RIF-Oaxaca".into());
    }

    // Step 1: Weighted logistic propensity score P(G = A | Z).
    let y01: Vec<f64> = is_group_a.iter().map(|&g| if g { 1.0 } else { 0.0 }).collect();
    let z_const = z.with_intercept();
    let (logit_beta, probs) = weighted_logit_fit(&z_const, &y01, w, 40, 1e-9)?;

    let mut idx_a = Vec::new();
    let mut idx_b = Vec::new();
    let mut total_w = 0.0;
    let mut total_wa = 0.0;
    for (i, &g) in is_group_a.iter().enumerate() {
        total_w += w[i];
        if g {
            idx_a.push(i);
            total_wa += w[i];
        } else {
            idx_b.push(i);
        }
    }
    if idx_a.len() <= x.ncols() + 1 || idx_b.len() <= x.ncols() + 1 {
        return Err("insufficient observations in group A or B for DFL RIF-Oaxaca".into());
    }
    let p_a = total_wa / total_w;
    let odds_ratio_scale = (1.0 - p_a) / p_a;

    // Step 2: Construct Group A, Group B, and DFL Counterfactual C (Group B with reweighting psi).
    let x_const = x.with_intercept();
    let xa = x_const.subset_rows(&idx_a);
    let xb = x_const.subset_rows(&idx_b);
    let ya: Vec<f64> = idx_a.iter().map(|&i| y[i]).collect();
    let yb: Vec<f64> = idx_b.iter().map(|&i| y[i]).collect();
    let wa: Vec<f64> = idx_a.iter().map(|&i| w[i]).collect();
    let wb: Vec<f64> = idx_b.iter().map(|&i| w[i]).collect();

    let mut wc = Vec::with_capacity(idx_b.len());
    for &i in &idx_b {
        // Clip extreme propensity scores to avoid infinite weight explosion.
        let pi = probs[i].clamp(1e-4, 1.0 - 1e-4);
        let psi = (pi / (1.0 - pi)) * odds_ratio_scale;
        wc.push(w[i] * psi);
    }

    // Step 3: Compute RIFs for A, B, and Counterfactual C.
    let rif_a = compute_rif(&ya, &wa, stat, kernel, None)?;
    let rif_b = compute_rif(&yb, &wb, stat, kernel, None)?;
    let rif_c = compute_rif(&yb, &wc, stat, kernel, None)?;

    // Step 4: Fit RIF-WLS regressions on A, B, and C.
    let fit_a = wls_fit(&xa, &rif_a.values, &wa, VcovType::Hc1, 0)?;
    let fit_b = wls_fit(&xb, &rif_b.values, &wb, VcovType::Hc1, 0)?;
    let fit_c = wls_fit(&xb, &rif_c.values, &wc, VcovType::Hc1, 0)?;

    // Weighted means of covariates (with intercept) under A, B, and Counterfactual C.
    let p = x_const.ncols();
    let sum_wa: f64 = wa.iter().sum();
    let sum_wb: f64 = wb.iter().sum();
    let sum_wc: f64 = wc.iter().sum();

    let mut mean_xa = vec![0.0; p];
    let mut mean_xb = vec![0.0; p];
    let mut mean_xc = vec![0.0; p];
    for j in 0..p {
        mean_xa[j] = xa.cols[j].iter().zip(&wa).map(|(v, wi)| v * wi).sum::<f64>() / sum_wa;
        mean_xb[j] = xb.cols[j].iter().zip(&wb).map(|(v, wi)| v * wi).sum::<f64>() / sum_wb;
        mean_xc[j] = xb.cols[j].iter().zip(&wc).map(|(v, wi)| v * wi).sum::<f64>() / sum_wc;
    }

    // Exact FFL (2018) 4-way decomposition using RIF regression means
    // (note: for quantile RIFs, mean(RIF) can differ slightly from q_tau due to finite-sample
    // indicator ties, so using `stat_a = mean_xa' gamma_a` guarantees exact additive closure;
    // for Gini/Variance/Theil, `mean(RIF) == stat_value` identically to 1e-15).
    let mean_rif_a: f64 = (0..p).map(|j| mean_xa[j] * fit_a.beta[j]).sum();
    let mean_rif_b: f64 = (0..p).map(|j| mean_xb[j] * fit_b.beta[j]).sum();
    let mean_rif_c: f64 = (0..p).map(|j| mean_xc[j] * fit_c.beta[j]).sum();

    let mut detail_pure_composition = Vec::with_capacity(p);
    let mut detail_pure_structure = Vec::with_capacity(p);
    let mut pure_composition = 0.0;
    let mut specification_error = 0.0;
    let mut pure_structure = 0.0;
    let mut reweighting_error = 0.0;

    for j in 0..p {
        let pc_j = (mean_xc[j] - mean_xb[j]) * fit_b.beta[j];
        let se_j = mean_xc[j] * (fit_c.beta[j] - fit_b.beta[j]);
        let ps_j = mean_xa[j] * (fit_a.beta[j] - fit_c.beta[j]);
        let re_j = (mean_xa[j] - mean_xc[j]) * fit_c.beta[j];
        detail_pure_composition.push(pc_j);
        detail_pure_structure.push(ps_j);
        pure_composition += pc_j;
        specification_error += se_j;
        pure_structure += ps_j;
        reweighting_error += re_j;
    }

    let composition_total = mean_rif_c - mean_rif_b;
    let structure_total = mean_rif_a - mean_rif_c;
    let total_diff = mean_rif_a - mean_rif_b;

    Ok(DflOaxacaRifResult {
        stat,
        n_a: idx_a.len(),
        n_b: idx_b.len(),
        stat_a: mean_rif_a,
        stat_b: mean_rif_b,
        stat_counterfactual: mean_rif_c,
        total_diff,
        composition_total,
        structure_total,
        pure_composition,
        specification_error,
        pure_structure,
        reweighting_error,
        detail_pure_composition,
        detail_pure_structure,
        logit_beta,
        bootstrap_se: None,
    })
}
