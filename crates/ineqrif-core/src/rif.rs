//! Firpo-Fortin-Lemieux (2009, 2018) Recentered Influence Function (RIF) unconditional
//! quantile / Gini / variance / Theil / Atkinson / Palma / top-share / IQR / quantile-ratio
//! regressions with multi-way HDFE absorption (`rifhdreg`), batch multi-quantile HDFE sharing
//! a single X projection, and DiNardo-Fortin-Lemieux (1996) reweighted RIF-Oaxaca-Blinder
//! (`oaxaca_rif`).

use crate::hdfe::HdfeProjector;
use crate::inequality::lorenz_ordinates_sorted;
use crate::linalg::{ColMatrix, VcovType, WlsResult, default_threads, weighted_logit_fit, wls_fit};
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
    Mean,
    Quantile(f64),
    Variance,
    Gini,
    TheilT,
    TheilL,
    Atkinson(f64),
    Palma,
    /// Income share held by the top `top_fraction` (e.g. `0.10` for Top 10%, `0.01` for Top 1%).
    TopShare(f64),
    InterquantileRange { tau_hi: f64, tau_lo: f64 },
    QuantileRatio { tau_hi: f64, tau_lo: f64 },
    LogQuantileRatio { tau_hi: f64, tau_lo: f64 },
}

/// Computed RIF vector and diagnostic metadata.
#[derive(Clone, Debug)]
pub struct RifVector {
    pub stat: RifStat,
    /// Exact distributional statistic `nu(F)` (equals weighted mean of `values` for smooth stats).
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
    pub n_singletons_dropped: usize,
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
/// Guarantees that the weighted mean of `values` equals `stat_value` for smooth statistics.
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
        RifStat::Mean => Ok(RifVector {
            stat,
            stat_value: mu,
            values: y.to_vec(),
            bandwidth: None,
            density_at_q: None,
        }),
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
        RifStat::Atkinson(eps) => {
            if eps <= 0.0 {
                return Err("Atkinson RIF requires epsilon > 0".into());
            }
            if mu <= 0.0 {
                return Err("Atkinson RIF requires positive mean".into());
            }
            let inv_mu = 1.0 / mu;
            if (eps - 1.0).abs() < 1e-12 {
                let mut sum_l = 0.0;
                for i in 0..n {
                    if y[i] <= 0.0 {
                        return Err("Atkinson RIF requires strictly positive y".into());
                    }
                    sum_l += w[i] * (mu / y[i]).ln();
                }
                let tl = sum_l / total_w;
                let a1 = 1.0 - (-tl).exp();
                let mut values = Vec::with_capacity(n);
                for &yi in y {
                    let if_tl = (mu / yi).ln() + yi * inv_mu - 1.0 - tl;
                    values.push(a1 + (1.0 - a1) * if_tl);
                }
                Ok(RifVector {
                    stat,
                    stat_value: a1,
                    values,
                    bandwidth: None,
                    density_at_q: None,
                })
            } else {
                let p = 1.0 - eps;
                let mut sum_rp = 0.0;
                for i in 0..n {
                    if y[i] <= 0.0 {
                        return Err("Atkinson RIF requires strictly positive y".into());
                    }
                    sum_rp += w[i] * (y[i] * inv_mu).powf(p);
                }
                let mp = sum_rp / total_w;
                let a_eps = 1.0 - mp.powf(1.0 / p);
                let mut values = Vec::with_capacity(n);
                for &yi in y {
                    let r = yi * inv_mu;
                    let if_a = (1.0 - a_eps) * ((r - 1.0) - (r.powf(p) / mp - 1.0) / p);
                    values.push(a_eps + if_a);
                }
                Ok(RifVector {
                    stat,
                    stat_value: a_eps,
                    values,
                    bandwidth: None,
                    density_at_q: None,
                })
            }
        }
        RifStat::Gini => {
            if mu <= 0.0 {
                return Err("Gini RIF requires strictly positive mean".into());
            }
            let order = argsort_f64(y);
            let inv_w = 1.0 / total_w;
            let inv_mu = 1.0 / mu;

            let mut cum_p = 0.0;
            let mut cum_py = 0.0;
            let mut sum_py_f = 0.0;
            let mut f_sorted = vec![0.0; n];
            let mut gl_sorted = vec![0.0; n];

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
        RifStat::TopShare(top_frac) => {
            if !(0.0 < top_frac && top_frac < 1.0) {
                return Err("TopShare fraction must be strictly in (0, 1)".into());
            }
            if mu <= 0.0 {
                return Err("TopShare RIF requires positive mean".into());
            }
            let tau = 1.0 - top_frac;
            let order = argsort_f64(y);
            let ys: Vec<f64> = order.iter().map(|&idx| y[idx]).collect();
            let ws: Vec<f64> = order.iter().map(|&idx| w[idx]).collect();
            let q = weighted_quantiles_sorted(&ys, &ws, total_w, &[tau])[0];
            let l_tau = lorenz_ordinates_sorted(&ys, &ws, total_w, sum_wy, &[tau])[0];
            let top_share = 1.0 - l_tau;
            let inv_mu = 1.0 / mu;
            let mut values = Vec::with_capacity(n);
            for &yi in y {
                let ind = if yi <= q { 1.0 } else { 0.0 };
                let if_l = inv_mu * ((yi - q) * ind + tau * q - yi * l_tau);
                values.push(top_share - if_l);
            }
            Ok(RifVector {
                stat,
                stat_value: top_share,
                values,
                bandwidth: None,
                density_at_q: None,
            })
        }
        RifStat::Palma => {
            if mu <= 0.0 {
                return Err("Palma RIF requires positive mean".into());
            }
            let order = argsort_f64(y);
            let ys: Vec<f64> = order.iter().map(|&idx| y[idx]).collect();
            let ws: Vec<f64> = order.iter().map(|&idx| w[idx]).collect();
            let qs = weighted_quantiles_sorted(&ys, &ws, total_w, &[0.40, 0.90]);
            let ls = lorenz_ordinates_sorted(&ys, &ws, total_w, sum_wy, &[0.40, 0.90]);
            let (q40, q90) = (qs[0], qs[1]);
            let (l40, l90) = (ls[0], ls[1]);
            if l40 <= 1e-12 {
                return Err("Palma RIF undefined when bottom 40% share is <= 0".into());
            }
            let palma = (1.0 - l90) / l40;
            let inv_mu = 1.0 / mu;
            let mut values = Vec::with_capacity(n);
            for &yi in y {
                let ind40 = if yi <= q40 { 1.0 } else { 0.0 };
                let ind90 = if yi <= q90 { 1.0 } else { 0.0 };
                let if_l40 = inv_mu * ((yi - q40) * ind40 + 0.40 * q40 - yi * l40);
                let if_l90 = inv_mu * ((yi - q90) * ind90 + 0.90 * q90 - yi * l90);
                let if_palma = -if_l90 / l40 - palma * if_l40 / l40;
                values.push(palma + if_palma);
            }
            Ok(RifVector {
                stat,
                stat_value: palma,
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
        RifStat::InterquantileRange { tau_hi, tau_lo } => {
            if !(0.0 < tau_lo && tau_lo < tau_hi && tau_hi < 1.0) {
                return Err("require 0 < tau_lo < tau_hi < 1".into());
            }
            let order = argsort_f64(y);
            let ys: Vec<f64> = order.iter().map(|&idx| y[idx]).collect();
            let ws: Vec<f64> = order.iter().map(|&idx| w[idx]).collect();
            let qs = weighted_quantiles_sorted(&ys, &ws, total_w, &[tau_lo, tau_hi]);
            let (q_lo, q_hi) = (qs[0], qs[1]);
            let h = bandwidth_override.unwrap_or_else(|| silverman_bandwidth(&ys, &ws, total_w, sd));
            let f_lo = weighted_kde_at(&ys, &ws, total_w, q_lo, h, kernel);
            let f_hi = weighted_kde_at(&ys, &ws, total_w, q_hi, h, kernel);
            if f_lo <= 1e-15 || f_hi <= 1e-15 {
                return Err("estimated density at quantile is near zero".into());
            }
            let iqr = q_hi - q_lo;
            let mut values = Vec::with_capacity(n);
            for &yi in y {
                let if_hi = (tau_hi - if yi <= q_hi { 1.0 } else { 0.0 }) / f_hi;
                let if_lo = (tau_lo - if yi <= q_lo { 1.0 } else { 0.0 }) / f_lo;
                values.push(iqr + if_hi - if_lo);
            }
            Ok(RifVector {
                stat,
                stat_value: iqr,
                values,
                bandwidth: Some(h),
                density_at_q: None,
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
/// (`rifhdreg`). Absorbs `RIF(y)` and all columns of `x` in parallel via `std::thread::scope`.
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
    rif_hd_regression_with_options(
        y,
        x,
        w,
        fe_dims,
        stat,
        kernel,
        bandwidth_override,
        vcov_type,
        false,
    )
}

/// Runs an FFL (2009) unconditional RIF regression with optional iterative singleton pruning
/// (`drop_singletons = true` matches `reghdfe` / `fixest` default behavior on unbalanced panels).
#[allow(clippy::too_many_arguments)]
pub fn rif_hd_regression_with_options(
    y: &[f64],
    x: &ColMatrix,
    w: &[f64],
    fe_dims: &[&[u64]],
    stat: RifStat,
    kernel: DensityKernel,
    bandwidth_override: Option<f64>,
    vcov_type: VcovType<'_>,
    drop_singletons: bool,
) -> Result<RifRegressionResult, String> {
    if fe_dims.is_empty() {
        let rif = compute_rif(y, w, stat, kernel, bandwidth_override)?;
        let x_with_const = x.with_intercept();
        let wls = wls_fit(&x_with_const, &rif.values, w, vcov_type, 0)?;
        return Ok(RifRegressionResult {
            rif,
            wls,
            fe_dims_absorbed: 0,
            df_absorbed: 0,
            n_singletons_dropped: 0,
            cg_iters_y: 0,
        });
    }

    let proj = HdfeProjector::new_with_options(fe_dims, w, drop_singletons)?;
    let dropped = proj.n_singletons_dropped;

    let cl_buf: Option<Vec<u64>> = if dropped > 0 {
        match vcov_type {
            VcovType::Cluster(c) | VcovType::ClusterCr3(c) => {
                Some(proj.kept_indices.iter().map(|&i| c[i]).collect())
            }
            _ => None,
        }
    } else {
        None
    };
    let (y_use, x_use, w_use);
    let vcov_use = if dropped > 0 {
        let idx = &proj.kept_indices;
        y_use = idx.iter().map(|&i| y[i]).collect::<Vec<f64>>();
        w_use = idx.iter().map(|&i| w[i]).collect::<Vec<f64>>();
        x_use = x.subset_rows(idx);
        match vcov_type {
            VcovType::Cluster(_) => VcovType::Cluster(cl_buf.as_deref().unwrap()),
            VcovType::ClusterCr3(_) => VcovType::ClusterCr3(cl_buf.as_deref().unwrap()),
            other => other,
        }
    } else {
        y_use = Vec::new();
        w_use = Vec::new();
        x_use = ColMatrix {
            nrows: 0,
            cols: Vec::new(),
        };
        vcov_type
    };

    let y_sl: &[f64] = if dropped > 0 { &y_use } else { y };
    let w_sl: &[f64] = if dropped > 0 { &w_use } else { w };
    let x_ref: &ColMatrix = if dropped > 0 { &x_use } else { x };

    let rif = compute_rif(y_sl, w_sl, stat, kernel, bandwidth_override)?;

    let mut batch: Vec<&[f64]> = Vec::with_capacity(x_ref.ncols() + 1);
    batch.push(&rif.values);
    for col in &x_ref.cols {
        batch.push(col.as_slice());
    }
    let mut absorbed = proj.absorb_batch(&batch, 1e-10, 500);
    let (y_tilde, cg_iters_y) = absorbed.remove(0);
    let x_tilde_cols: Vec<Vec<f64>> = absorbed.into_iter().map(|(c, _)| c).collect();
    let x_tilde = ColMatrix::from_cols(x_tilde_cols);
    let df_eff = match vcov_use {
        VcovType::Cluster(cl) => proj.df_absorbed_for_cluster(cl),
        _ => proj.df_absorbed,
    };
    let wls = wls_fit(&x_tilde, &y_tilde, w_sl, vcov_use, df_eff)?;
    Ok(RifRegressionResult {
        rif,
        wls,
        fe_dims_absorbed: proj.num_dims(),
        df_absorbed: proj.df_absorbed,
        n_singletons_dropped: dropped,
        cg_iters_y,
    })
}

/// Multi-statistic RIF-HDFE batch estimator: builds `HdfeProjector` and absorbs `X` ONCE,
/// then computes RIFs, absorbs each `RIF_s`, and runs WLS across all `stats` in parallel!
/// Dramatically faster than repeated `rifhdreg` calls across deciles (q10..q90 + Gini).
#[allow(clippy::too_many_arguments)]
pub fn rif_hd_regression_multi(
    y: &[f64],
    x: &ColMatrix,
    w: &[f64],
    fe_dims: &[&[u64]],
    stats: &[RifStat],
    kernel: DensityKernel,
    bandwidth_override: Option<f64>,
    vcov_type: VcovType<'_>,
    drop_singletons: bool,
) -> Result<Vec<RifRegressionResult>, String> {
    if stats.is_empty() {
        return Ok(Vec::new());
    }
    if fe_dims.is_empty() {
        let x_const = x.with_intercept();
        let mut results = Vec::with_capacity(stats.len());
        for &st in stats {
            let rif = compute_rif(y, w, st, kernel, bandwidth_override)?;
            let wls = wls_fit(&x_const, &rif.values, w, vcov_type.clone(), 0)?;
            results.push(RifRegressionResult {
                rif,
                wls,
                fe_dims_absorbed: 0,
                df_absorbed: 0,
                n_singletons_dropped: 0,
                cg_iters_y: 0,
            });
        }
        return Ok(results);
    }

    let proj = HdfeProjector::new_with_options(fe_dims, w, drop_singletons)?;
    let dropped = proj.n_singletons_dropped;
    let cl_buf: Option<Vec<u64>> = if dropped > 0 {
        match vcov_type {
            VcovType::Cluster(c) | VcovType::ClusterCr3(c) => {
                Some(proj.kept_indices.iter().map(|&i| c[i]).collect())
            }
            _ => None,
        }
    } else {
        None
    };
    let (y_use, x_use, w_use);
    let vcov_use = if dropped > 0 {
        let idx = &proj.kept_indices;
        y_use = idx.iter().map(|&i| y[i]).collect::<Vec<f64>>();
        w_use = idx.iter().map(|&i| w[i]).collect::<Vec<f64>>();
        x_use = x.subset_rows(idx);
        match vcov_type {
            VcovType::Cluster(_) => VcovType::Cluster(cl_buf.as_deref().unwrap()),
            VcovType::ClusterCr3(_) => VcovType::ClusterCr3(cl_buf.as_deref().unwrap()),
            other => other,
        }
    } else {
        y_use = Vec::new();
        w_use = Vec::new();
        x_use = ColMatrix {
            nrows: 0,
            cols: Vec::new(),
        };
        vcov_type
    };
    let y_sl: &[f64] = if dropped > 0 { &y_use } else { y };
    let w_sl: &[f64] = if dropped > 0 { &w_use } else { w };
    let x_ref: &ColMatrix = if dropped > 0 { &x_use } else { x };

    // Absorb X ONCE across all statistics.
    let x_slices: Vec<&[f64]> = x_ref.cols.iter().map(|c| c.as_slice()).collect();
    let x_tilde_cols: Vec<Vec<f64>> = proj
        .absorb_batch(&x_slices, 1e-10, 500)
        .into_iter()
        .map(|(c, _)| c)
        .collect();
    let x_tilde = ColMatrix::from_cols(x_tilde_cols);

    // Compute RIFs for each stat, absorb all RIFs in parallel, then fit WLS.
    let rifs: Result<Vec<RifVector>, String> = stats
        .iter()
        .map(|&st| compute_rif(y_sl, w_sl, st, kernel, bandwidth_override))
        .collect();
    let rifs = rifs?;
    let rif_slices: Vec<&[f64]> = rifs.iter().map(|r| r.values.as_slice()).collect();
    let absorbed_rifs = proj.absorb_batch(&rif_slices, 1e-10, 500);

    let df_eff = match vcov_use {
        VcovType::Cluster(cl) => proj.df_absorbed_for_cluster(cl),
        _ => proj.df_absorbed,
    };
    let mut out = Vec::with_capacity(stats.len());
    for (rif, (y_tilde, cg_iters_y)) in rifs.into_iter().zip(absorbed_rifs.into_iter()) {
        let wls = wls_fit(&x_tilde, &y_tilde, w_sl, vcov_use.clone(), df_eff)?;
        out.push(RifRegressionResult {
            rif,
            wls,
            fe_dims_absorbed: proj.num_dims(),
            df_absorbed: proj.df_absorbed,
            n_singletons_dropped: dropped,
            cg_iters_y,
        });
    }
    Ok(out)
}

/// Runs DiNardo-Fortin-Lemieux (1996) / FFL (2018) Reweighted RIF-Oaxaca-Blinder
/// decomposition (`oaxaca_rif`), comparing Group A (`is_group_a[i] == true`) vs
/// Group B (`is_group_a[i] == false`), with counterfactual C reweighting Group B
/// to match Group A's covariate distribution via weighted logistic propensity scores.
#[allow(clippy::too_many_arguments)]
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
        let n_threads = default_threads(n_bootstrap * n, 16_384).min(n_bootstrap);
        let has_z = z_reweight.is_some();

        let run_rep = |rep: usize| -> Option<[f64; 7]> {
            let seed = bootstrap_seed.wrapping_add((rep as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut rng = Rng::from_seed(seed);
            let mut by = vec![0.0; n];
            let mut bw = vec![0.0; n];
            let mut bgrp = vec![false; n];
            let mut bidx = vec![0usize; n];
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
            let bz = if has_z {
                z.subset_rows(&bidx)
            } else {
                bx.clone()
            };
            dfl_oaxaca_rif_core(&by, &bx, &bz, &bw, &bgrp, stat, kernel)
                .ok()
                .map(|r| {
                    [
                        r.total_diff,
                        r.composition_total,
                        r.structure_total,
                        r.pure_composition,
                        r.specification_error,
                        r.pure_structure,
                        r.reweighting_error,
                    ]
                })
        };

        let draws: Vec<[f64; 7]> = if n_threads <= 1 {
            (0..n_bootstrap).filter_map(run_rep).collect()
        } else {
            let chunk = (n_bootstrap + n_threads - 1) / n_threads;
            let parts: Vec<Vec<[f64; 7]>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for t in 0..n_threads {
                    let lo = t * chunk;
                    let hi = ((t + 1) * chunk).min(n_bootstrap);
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

        let ok_cnt = draws.len();
        if ok_cnt > 1 {
            let mut ses = [0.0; 7];
            for col in 0..7 {
                let mean = draws.iter().map(|d| d[col]).sum::<f64>() / ok_cnt as f64;
                let var = draws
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
        let pi = probs[i].clamp(1e-4, 1.0 - 1e-4);
        let psi = (pi / (1.0 - pi)) * odds_ratio_scale;
        wc.push(w[i] * psi);
    }

    // Step 3 & 4: Compute RIFs & fit RIF-WLS regressions on A, B, and C concurrently!
    let (fit_a, fit_b, fit_c) = if n >= 16_384 {
        std::thread::scope(|s| {
            let ha = s.spawn(|| -> Result<WlsResult, String> {
                let rif = compute_rif(&ya, &wa, stat, kernel, None)?;
                wls_fit(&xa, &rif.values, &wa, VcovType::Hc1, 0)
            });
            let hb = s.spawn(|| -> Result<WlsResult, String> {
                let rif = compute_rif(&yb, &wb, stat, kernel, None)?;
                wls_fit(&xb, &rif.values, &wb, VcovType::Hc1, 0)
            });
            let hc = s.spawn(|| -> Result<WlsResult, String> {
                let rif = compute_rif(&yb, &wc, stat, kernel, None)?;
                wls_fit(&xb, &rif.values, &wc, VcovType::Hc1, 0)
            });
            let ra = ha.join().unwrap()?;
            let rb = hb.join().unwrap()?;
            let rc = hc.join().unwrap()?;
            Ok::<_, String>((ra, rb, rc))
        })?
    } else {
        let rif_a = compute_rif(&ya, &wa, stat, kernel, None)?;
        let rif_b = compute_rif(&yb, &wb, stat, kernel, None)?;
        let rif_c = compute_rif(&yb, &wc, stat, kernel, None)?;
        (
            wls_fit(&xa, &rif_a.values, &wa, VcovType::Hc1, 0)?,
            wls_fit(&xb, &rif_b.values, &wb, VcovType::Hc1, 0)?,
            wls_fit(&xb, &rif_c.values, &wc, VcovType::Hc1, 0)?,
        )
    };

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
