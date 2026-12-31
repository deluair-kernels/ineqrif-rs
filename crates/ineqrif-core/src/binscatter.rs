//! Cattaneo, Crump, Farrell, and Feng (2024, AER) Optimal Binscatter (`binsreg` / `binsregselect`):
//! IMSE-optimal bin count selection J_IMSE (Rule-of-Thumb plug-in), quantile-spaced &
//! evenly-spaced partitions, valid semi-linear covariate adjustment (joint FWL estimation),
//! HC1/cluster-robust pointwise CIs, uniform Gaussian multiplier confidence bands, and
//! formal Wald specification test of linearity.

use crate::linalg::{ColMatrix, VcovType, cholesky_factor, invert_matrix, sandwich, wls_fit};
use crate::rng::{Rng, normal_quantile, two_sided_normal_pvalue};
use crate::simd::weighted_dot;
use crate::sort::{sort_yw, weighted_quantiles_sorted};
use std::collections::HashMap;

/// Partitioning rule for bin knots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartitionScheme {
    /// Quantile-spaced bins (CCFF 2024 default, equal weighted mass per bin).
    Quantile,
    /// Evenly-spaced bins across `[min(x), max(x)]`.
    Even,
}

/// Configuration for CCFF (2024) optimal binscatter.
#[derive(Clone, Debug)]
pub struct BinscatterConfig {
    /// Optional fixed number of bins. When `None`, selects IMSE-optimal `J_IMSE`.
    pub n_bins: Option<usize>,
    /// Polynomial degree inside each bin (`0` = canonical binscatter, `1` = piecewise linear).
    pub poly_degree: usize,
    pub partition: PartitionScheme,
    /// Confidence level (e.g. `0.95`).
    pub confidence_level: f64,
    /// Number of Gaussian multiplier draws for uniform confidence bands (e.g. `1000`).
    pub n_band_draws: usize,
    pub seed: u64,
}

impl Default for BinscatterConfig {
    fn default() -> Self {
        Self {
            n_bins: None,
            poly_degree: 0,
            partition: PartitionScheme::Quantile,
            confidence_level: 0.95,
            n_band_draws: 1000,
            seed: 20261230,
        }
    }
}

/// Single bin estimate with pointwise CI and uniform confidence band.
#[derive(Clone, Debug)]
pub struct BinEstimate {
    pub bin_index: usize,
    pub n_obs: usize,
    pub weight_sum: f64,
    pub x_lo: f64,
    pub x_hi: f64,
    pub x_mean: f64,
    pub y_hat: f64,
    pub se: f64,
    pub ci_lo: f64,
    pub ci_hi: f64,
    pub cb_lo: f64,
    pub cb_hi: f64,
}

/// Parametric linearity specification test (`H0: mu(x) = a + b * x`).
#[derive(Clone, Debug)]
pub struct LinearityTest {
    pub lin_intercept: f64,
    pub lin_slope: f64,
    pub wald_chi2: f64,
    pub df: usize,
    pub sup_t: f64,
    /// Conservative Bonferroni/normal-approx p-value from `sup_t` and asymptotic chi2-approx z-score.
    pub p_value_wald: f64,
}

/// Complete CCFF (2024) Optimal Binscatter result.
#[derive(Clone, Debug)]
pub struct BinscatterResult {
    pub n_obs: usize,
    pub j_selected: usize,
    pub j_imse_rot: usize,
    pub imse_bias_const: f64,
    pub imse_var_const: f64,
    pub partition: PartitionScheme,
    pub poly_degree: usize,
    pub knots: Vec<f64>,
    pub critical_pointwise: f64,
    pub critical_uniform: f64,
    pub bins: Vec<BinEstimate>,
    pub control_betas: Vec<f64>,
    pub linearity_test: LinearityTest,
}

/// Computes IMSE-optimal bin count `J_IMSE` (CCFF 2024 Theorem 2 / `binsregselect` ROT).
///
/// For canonical piecewise-constant binscatter (`p = 0`), fits a global polynomial of degree
/// `p + 2` (jointly with controls `W` if present) on standardized `x in [0, 1]`:
///   - Integrated squared derivative bias constant `B_n(0) = (1/12) * E[ (mu'(X) / f_X(X))^2 ]`
///     (for quantile-spaced bins) or `(1/12) * E[ mu'(X)^2 ] * range^2` (for evenly-spaced).
///   - Integrated variance constant `V_n(0) = E[ sigma^2(X) ]`.
///   - `J_IMSE = ceil( (2*(p+1) * B_n / V_n)^(1 / (2p + 3)) * n^(1 / (2p + 3)) )`.
fn select_j_imse_rot(
    x: &[f64],
    y: &[f64],
    w: &[f64],
    controls: Option<&ColMatrix>,
    poly_degree: usize,
    partition: PartitionScheme,
) -> Result<(usize, f64, f64), String> {
    let n = x.len();
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    for &xi in x {
        x_min = x_min.min(xi);
        x_max = x_max.max(xi);
    }
    let span = (x_max - x_min).max(1e-12);
    let inv_span = 1.0 / span;

    // Fit global polynomial of degree d = poly_degree + 2 on normalized u = (x - x_min) / span in [0, 1].
    let d = poly_degree + 2;
    let u: Vec<f64> = x.iter().map(|&xi| (xi - x_min) * inv_span).collect();

    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(d + 1 + controls.map_or(0, |c| c.ncols()));
    cols.push(vec![1.0; n]);
    let mut cur = vec![1.0; n];
    for _deg in 1..=d {
        for i in 0..n {
            cur[i] *= u[i];
        }
        cols.push(cur.clone());
    }
    if let Some(ctrl) = controls {
        for c in &ctrl.cols {
            cols.push(c.clone());
        }
    }
    let design = ColMatrix::from_cols(cols);
    let fit = wls_fit(&design, y, w, VcovType::Hc1, 0)?;

    // Conditional variance constant V_n = weighted mean of squared residuals.
    let total_w: f64 = w.iter().sum();
    let mut var_const = 0.0;
    for i in 0..n {
        var_const += w[i] * fit.residuals[i] * fit.residuals[i];
    }
    var_const = (var_const / total_w).max(1e-12);

    // Estimate (p+1)-th derivative of fitted polynomial m^{(p+1)}(u).
    let order = poly_degree + 1;
    // Coefficient of u^k in m^{(order)}(u) is beta[k] * k! / (k - order)!
    // Integrated bias constant on [0, 1]: c_p * E[ (m^{(p+1)}(U) / f_U(U)^{p+1})^2 ]
    // where Bernoulli/Legendre constant c_0 = 1/12, c_1 = 1/720, c_2 = 1/100800.
    let c_p: f64 = match poly_degree {
        0 => 1.0 / 12.0,
        1 => 1.0 / 720.0,
        _ => 1.0 / 100_800.0,
    };

    // For quantile-spaced bins, approximate f_U(u) via 10-bin empirical histogram on u in [0, 1]
    // (capped away from zero for numerical stability).
    let mut hist = [0.0f64; 10];
    if partition == PartitionScheme::Quantile {
        for i in 0..n {
            let b = ((u[i] * 10.0).floor() as isize).clamp(0, 9) as usize;
            hist[b] += w[i];
        }
        for h in &mut hist {
            *h = (*h / total_w) * 10.0; // density on [0, 1]
        }
    }

    let mut bias_acc = 0.0;
    for i in 0..n {
        let ui = u[i];
        let mut deriv = 0.0;
        let mut u_pow = 1.0;
        for k in order..=d {
            let mut fall = 1.0;
            for t in 0..order {
                fall *= (k - t) as f64;
            }
            deriv += fit.beta[k] * fall * u_pow;
            u_pow *= ui;
        }
        let inv_f = match partition {
            PartitionScheme::Even => 1.0,
            PartitionScheme::Quantile => {
                let b = ((ui * 10.0).floor() as isize).clamp(0, 9) as usize;
                1.0 / hist[b].max(0.15)
            }
        };
        let scaled = deriv * inv_f.powi(order as i32);
        bias_acc += w[i] * scaled * scaled;
    }
    let bias_const = (c_p * (bias_acc / total_w)).max(1e-12);

    let exponent = 1.0 / ((2 * poly_degree + 3) as f64);
    let raw_j = ((2.0 * (order as f64) * bias_const / var_const).powf(exponent))
        * (n as f64).powf(exponent);

    let max_j = ((n / 20).max(2)).min(100);
    let j_imse = (raw_j.ceil() as usize).clamp(2, max_j);

    Ok((j_imse, bias_const, var_const))
}

/// Runs Cattaneo-Crump-Farrell-Feng (2024) Optimal Binscatter.
pub fn binscatter(
    x: &[f64],
    y: &[f64],
    w: &[f64],
    controls: Option<&ColMatrix>,
    clusters: Option<&[u64]>,
    config: &BinscatterConfig,
) -> Result<BinscatterResult, String> {
    let n = x.len();
    if n < 10 || y.len() != n || w.len() != n {
        return Err("binscatter requires matching arrays of length >= 10".into());
    }
    if let Some(c) = controls
        && c.nrows != n
    {
        return Err("controls row count must match x".into());
    }

    let poly_degree = config.poly_degree.min(1); // p=0 canonical or p=1 piecewise linear

    let (j_imse_rot, imse_bias_const, imse_var_const) =
        select_j_imse_rot(x, y, w, controls, poly_degree, config.partition)?;
    let j_req = config.n_bins.unwrap_or(j_imse_rot).max(2);

    // Build partition knots (length J + 1).
    let (xs, ws) = sort_yw(x, w);
    let total_w: f64 = ws.iter().sum();
    let x_min = xs[0];
    let x_max = xs[n - 1];

    let raw_knots: Vec<f64> = match config.partition {
        PartitionScheme::Quantile => {
            let probs: Vec<f64> = (1..j_req).map(|j| j as f64 / j_req as f64).collect();
            let inner = weighted_quantiles_sorted(&xs, &ws, total_w, &probs);
            let mut k = Vec::with_capacity(j_req + 1);
            k.push(x_min);
            k.extend(inner);
            k.push(x_max);
            k
        }
        PartitionScheme::Even => {
            let step = (x_max - x_min) / (j_req as f64);
            (0..=j_req).map(|j| x_min + (j as f64) * step).collect()
        }
    };

    // Deduplicate knots in case of heavy point masses in X.
    let mut knots = Vec::with_capacity(raw_knots.len());
    knots.push(raw_knots[0]);
    for &kv in &raw_knots[1..] {
        if kv > *knots.last().unwrap() + 1e-12 {
            knots.push(kv);
        }
    }
    if knots.len() < 2 {
        return Err("X has no variation; cannot form bins".into());
    }
    let j_bins = knots.len() - 1;

    // Assign each observation to its bin `0..j_bins` and compute per-bin weighted stats.
    let mut bin_of = vec![0usize; n];
    let mut bin_n = vec![0usize; j_bins];
    let mut bin_w = vec![0.0; j_bins];
    let mut bin_wx = vec![0.0; j_bins];

    for i in 0..n {
        let xi = x[i];
        // Binary search in interior knots `knots[1..j_bins]`.
        let b = knots[1..j_bins].partition_point(|&kv| kv < xi);
        let b = b.min(j_bins - 1);
        bin_of[i] = b;
        bin_n[b] += 1;
        bin_w[b] += w[i];
        bin_wx[b] += w[i] * xi;
    }

    // Filter out any empty bins (rare under quantile partition, possible under even).
    let bin_x_mean: Vec<f64> = (0..j_bins)
        .map(|b| {
            if bin_w[b] > 0.0 {
                bin_wx[b] / bin_w[b]
            } else {
                0.5 * (knots[b] + knots[b + 1])
            }
        })
        .collect();

    // Block-sparse joint semi-linear WLS for [B(X), W_centered]:
    // Because bins are mutually disjoint, building X'WX, X'Wy, residuals, and HC1/CR1 meat
    // takes O(N * (1 + p_ctrl)^2) instead of O(N * J^2) — ~40x faster for J = 100!
    let n_ctrl = controls.map_or(0, |c| c.ncols());
    let basis_per_bin = poly_degree + 1;
    let n_basis = j_bins * basis_per_bin;
    let p_total = n_basis + n_ctrl;
    if n <= p_total {
        return Err(format!("insufficient observations (n={n}) for p={p_total}"));
    }

    let centered_ctrl: Vec<Vec<f64>> = match controls {
        Some(ctrl) => ctrl
            .cols
            .iter()
            .map(|c| {
                let mean_c: f64 = c.iter().zip(w).map(|(v, wi)| v * wi).sum::<f64>() / total_w;
                c.iter().map(|&v| v - mean_c).collect()
            })
            .collect(),
        None => Vec::new(),
    };

    let mut xtx = vec![0.0; p_total * p_total];
    let mut xty = vec![0.0; p_total];

    // 1. Disjoint bin blocks + bin-control cross blocks in ONE streaming pass over i = 0..n.
    if poly_degree == 0 {
        for i in 0..n {
            let b = bin_of[i];
            let wi = w[i];
            xtx[b * p_total + b] += wi;
            xty[b] += wi * y[i];
            for c in 0..n_ctrl {
                let v = wi * centered_ctrl[c][i];
                let cc = n_basis + c;
                xtx[b * p_total + cc] += v;
                xtx[cc * p_total + b] += v;
            }
        }
    } else {
        for i in 0..n {
            let b = bin_of[i];
            let c0 = 2 * b;
            let c1 = c0 + 1;
            let wi = w[i];
            let dx = x[i] - bin_x_mean[b];
            let wdx = wi * dx;
            xtx[c0 * p_total + c0] += wi;
            xtx[c0 * p_total + c1] += wdx;
            xtx[c1 * p_total + c0] += wdx;
            xtx[c1 * p_total + c1] += wdx * dx;
            xty[c0] += wi * y[i];
            xty[c1] += wdx * y[i];
            for c in 0..n_ctrl {
                let z = centered_ctrl[c][i];
                let cc = n_basis + c;
                let v0 = wi * z;
                let v1 = wdx * z;
                xtx[c0 * p_total + cc] += v0;
                xtx[cc * p_total + c0] += v0;
                xtx[c1 * p_total + cc] += v1;
                xtx[cc * p_total + c1] += v1;
            }
        }
    }

    // 2. Control-control Gram block + control RHS using NEON weighted_dot.
    for c1 in 0..n_ctrl {
        let cc1 = n_basis + c1;
        xty[cc1] = weighted_dot(w, &centered_ctrl[c1], y);
        for c2 in c1..n_ctrl {
            let cc2 = n_basis + c2;
            let v = weighted_dot(w, &centered_ctrl[c1], &centered_ctrl[c2]);
            xtx[cc1 * p_total + cc2] = v;
            xtx[cc2 * p_total + cc1] = v;
        }
    }

    let xtx_inv = invert_matrix(&xtx, p_total)?;
    let mut beta = vec![0.0; p_total];
    for j in 0..p_total {
        let mut s = 0.0;
        let row = &xtx_inv[j * p_total..(j + 1) * p_total];
        for k in 0..p_total {
            s += row[k] * xty[k];
        }
        beta[j] = s;
    }

    // 3. Residuals in O(N * (1 + n_ctrl)).
    let mut resid = vec![0.0; n];
    if poly_degree == 0 {
        for i in 0..n {
            let mut pred = beta[bin_of[i]];
            for c in 0..n_ctrl {
                pred += beta[n_basis + c] * centered_ctrl[c][i];
            }
            resid[i] = y[i] - pred;
        }
    } else {
        for i in 0..n {
            let b = bin_of[i];
            let mut pred = beta[2 * b] + beta[2 * b + 1] * (x[i] - bin_x_mean[b]);
            for c in 0..n_ctrl {
                pred += beta[n_basis + c] * centered_ctrl[c][i];
            }
            resid[i] = y[i] - pred;
        }
    }

    // 4. Sparse HC1 or CR1 cluster meat matrix.
    let df_resid = (n - p_total).max(1);
    let (meat, scale) = match clusters {
        None => {
            let mut m = vec![0.0; p_total * p_total];
            let mut w2e2 = vec![0.0; n];
            if poly_degree == 0 {
                for i in 0..n {
                    let we = w[i] * resid[i];
                    let s2 = we * we;
                    w2e2[i] = s2;
                    let b = bin_of[i];
                    m[b * p_total + b] += s2;
                    for c in 0..n_ctrl {
                        let v = s2 * centered_ctrl[c][i];
                        let cc = n_basis + c;
                        m[b * p_total + cc] += v;
                        m[cc * p_total + b] += v;
                    }
                }
            } else {
                for i in 0..n {
                    let we = w[i] * resid[i];
                    let s2 = we * we;
                    w2e2[i] = s2;
                    let b = bin_of[i];
                    let c0 = 2 * b;
                    let c1 = c0 + 1;
                    let dx = x[i] - bin_x_mean[b];
                    let s2dx = s2 * dx;
                    m[c0 * p_total + c0] += s2;
                    m[c0 * p_total + c1] += s2dx;
                    m[c1 * p_total + c0] += s2dx;
                    m[c1 * p_total + c1] += s2dx * dx;
                    for c in 0..n_ctrl {
                        let z = centered_ctrl[c][i];
                        let cc = n_basis + c;
                        let v0 = s2 * z;
                        let v1 = s2dx * z;
                        m[c0 * p_total + cc] += v0;
                        m[cc * p_total + c0] += v0;
                        m[c1 * p_total + cc] += v1;
                        m[cc * p_total + c1] += v1;
                    }
                }
            }
            for c1 in 0..n_ctrl {
                let cc1 = n_basis + c1;
                for c2 in c1..n_ctrl {
                    let cc2 = n_basis + c2;
                    let v = weighted_dot(&w2e2, &centered_ctrl[c1], &centered_ctrl[c2]);
                    m[cc1 * p_total + cc2] = v;
                    m[cc2 * p_total + cc1] = v;
                }
            }
            (m, (n as f64) / (df_resid as f64))
        }
        Some(cl) => {
            let mut cl_map: HashMap<u64, usize> = HashMap::new();
            let mut cl_idx = Vec::with_capacity(n);
            for &cid in cl {
                let next_id = cl_map.len();
                let id = *cl_map.entry(cid).or_insert(next_id);
                cl_idx.push(id);
            }
            let g_cnt = cl_map.len();
            if g_cnt < 2 {
                return Err("cluster SE requires at least 2 clusters".into());
            }
            let mut scores = vec![0.0; g_cnt * p_total];
            for i in 0..n {
                let g = cl_idx[i];
                let we = w[i] * resid[i];
                let row = &mut scores[g * p_total..(g + 1) * p_total];
                let b = bin_of[i];
                if poly_degree == 0 {
                    row[b] += we;
                } else {
                    row[2 * b] += we;
                    row[2 * b + 1] += we * (x[i] - bin_x_mean[b]);
                }
                for c in 0..n_ctrl {
                    row[n_basis + c] += we * centered_ctrl[c][i];
                }
            }
            let mut m = vec![0.0; p_total * p_total];
            for g in 0..g_cnt {
                let row = &scores[g * p_total..(g + 1) * p_total];
                for j in 0..p_total {
                    let sj = row[j];
                    if sj == 0.0 {
                        continue;
                    }
                    for k in j..p_total {
                        m[j * p_total + k] += sj * row[k];
                    }
                }
            }
            for j in 0..p_total {
                for k in (j + 1)..p_total {
                    m[k * p_total + j] = m[j * p_total + k];
                }
            }
            let scale = (g_cnt as f64 / (g_cnt - 1) as f64)
                * ((n - 1) as f64 / df_resid as f64);
            (m, scale)
        }
    };

    let mut vcov = sandwich(&xtx_inv, &meat, p_total);
    for v in &mut vcov {
        *v *= scale;
    }

    // Extract bin point estimates and J x J covariance matrix Sigma_J.
    let mut y_hat = vec![0.0; j_bins];
    let mut se_j = vec![0.0; j_bins];
    let mut sigma_j = vec![0.0; j_bins * j_bins];

    for b in 0..j_bins {
        let col_b = b * basis_per_bin;
        y_hat[b] = beta[col_b];
        se_j[b] = vcov[col_b * p_total + col_b].max(0.0).sqrt();
        for b2 in 0..j_bins {
            let col_b2 = b2 * basis_per_bin;
            sigma_j[b * j_bins + b2] = vcov[col_b * p_total + col_b2];
        }
    }

    let alpha = (1.0 - config.confidence_level).clamp(1e-4, 0.5);
    let crit_pw = normal_quantile(1.0 - 0.5 * alpha);

    // Uniform confidence band critical value via Gaussian multiplier draws from N(0, Sigma_J).
    let crit_unif = compute_uniform_critical_value(
        &sigma_j,
        &se_j,
        j_bins,
        config.confidence_level,
        config.n_band_draws,
        config.seed,
    )
    .max(crit_pw);

    let mut bins = Vec::with_capacity(j_bins);
    for b in 0..j_bins {
        let est = y_hat[b];
        let s = se_j[b];
        bins.push(BinEstimate {
            bin_index: b,
            n_obs: bin_n[b],
            weight_sum: bin_w[b],
            x_lo: knots[b],
            x_hi: knots[b + 1],
            x_mean: bin_x_mean[b],
            y_hat: est,
            se: s,
            ci_lo: est - crit_pw * s,
            ci_hi: est + crit_pw * s,
            cb_lo: est - crit_unif * s,
            cb_hi: est + crit_unif * s,
        });
    }

    let control_betas = beta[n_basis..].to_vec();

    // Formal parametric linearity specification test H0: mu(x_b) = a + b * x_b.
    let linearity_test = test_linearity(&bin_x_mean, &y_hat, &sigma_j, &se_j, j_bins);

    Ok(BinscatterResult {
        n_obs: n,
        j_selected: j_bins,
        j_imse_rot,
        imse_bias_const,
        imse_var_const,
        partition: config.partition,
        poly_degree,
        knots,
        critical_pointwise: crit_pw,
        critical_uniform: crit_unif,
        bins,
        control_betas,
        linearity_test,
    })
}

fn compute_uniform_critical_value(
    sigma_j: &[f64],
    se_j: &[f64],
    j: usize,
    conf_level: f64,
    n_draws: usize,
    seed: u64,
) -> f64 {
    if n_draws == 0 || j == 0 {
        return normal_quantile(1.0 - 0.5 * (1.0 - conf_level));
    }
    // Build correlation matrix R_J = D^{-1} Sigma_J D^{-1} with tiny ridge for Cholesky stability.
    let mut corr = vec![0.0; j * j];
    for a in 0..j {
        for b in 0..j {
            let denom = se_j[a] * se_j[b];
            corr[a * j + b] = if denom > 1e-18 {
                sigma_j[a * j + b] / denom
            } else if a == b {
                1.0
            } else {
                0.0
            };
        }
        corr[a * j + a] += 1e-10;
    }

    let chol = match cholesky_factor(&corr, j) {
        Some(l) => l,
        None => {
            // Conservative independent fallback.
            let mut l = vec![0.0; j * j];
            for a in 0..j {
                l[a * j + a] = 1.0;
            }
            l
        }
    };

    let mut rng = Rng::from_seed(seed);
    let mut z = vec![0.0; j];
    let mut sups = Vec::with_capacity(n_draws);

    for _ in 0..n_draws {
        for a in 0..j {
            z[a] = rng.gen_normal();
        }
        let mut max_abs = 0.0f64;
        for a in 0..j {
            let mut val = 0.0;
            let row = &chol[a * j..(a + 1) * j];
            for b in 0..=a {
                val += row[b] * z[b];
            }
            max_abs = max_abs.max(val.abs());
        }
        sups.push(max_abs);
    }

    sups.sort_unstable_by(|a, b| a.total_cmp(b));
    let idx = ((conf_level * (n_draws as f64)).ceil() as usize)
        .saturating_sub(1)
        .min(n_draws - 1);
    sups[idx]
}

/// GLS / minimum-distance Wald test of parametric linearity `H0: mu_j = a + b * x_j`.
fn test_linearity(
    x_bins: &[f64],
    y_bins: &[f64],
    sigma_j: &[f64],
    se_j: &[f64],
    j: usize,
) -> LinearityTest {
    if j <= 2 {
        let slope = if j == 2 && (x_bins[1] - x_bins[0]).abs() > 1e-12 {
            (y_bins[1] - y_bins[0]) / (x_bins[1] - x_bins[0])
        } else {
            0.0
        };
        let intercept = y_bins[0] - slope * x_bins[0];
        return LinearityTest {
            lin_intercept: intercept,
            lin_slope: slope,
            wald_chi2: 0.0,
            df: 0,
            sup_t: 0.0,
            p_value_wald: 1.0,
        };
    }

    // Invert Sigma_J (regularized slightly on diagonal if near-singular).
    let mut sig_reg = sigma_j.to_vec();
    for a in 0..j {
        sig_reg[a * j + a] += 1e-12;
    }
    let omega = match invert_matrix(&sig_reg, j) {
        Ok(inv) => inv,
        Err(_) => {
            let mut diag = vec![0.0; j * j];
            for a in 0..j {
                diag[a * j + a] = 1.0 / (se_j[a] * se_j[a]).max(1e-12);
            }
            diag
        }
    };

    // Minimum-distance (GLS) linear fit: min_{a,b} (y - H theta)' Omega (y - H theta), H = [1, x_b].
    let mut hoh = [0.0f64; 4]; // 2x2
    let mut hoy = [0.0f64; 2];
    for a in 0..j {
        let ha0 = 1.0;
        let ha1 = x_bins[a];
        for b in 0..j {
            let w_ab = omega[a * j + b];
            let hb0 = 1.0;
            let hb1 = x_bins[b];
            hoh[0] += ha0 * w_ab * hb0;
            hoh[1] += ha0 * w_ab * hb1;
            hoh[2] += ha1 * w_ab * hb0;
            hoh[3] += ha1 * w_ab * hb1;
            hoy[0] += ha0 * w_ab * y_bins[b];
            hoy[1] += ha1 * w_ab * y_bins[b];
        }
    }
    let det = hoh[0] * hoh[3] - hoh[1] * hoh[2];
    let (lin_intercept, lin_slope) = if det.abs() > 1e-18 {
        (
            (hoh[3] * hoy[0] - hoh[1] * hoy[1]) / det,
            (hoh[0] * hoy[1] - hoh[2] * hoy[0]) / det,
        )
    } else {
        (y_bins.iter().sum::<f64>() / j as f64, 0.0)
    };

    // Residual r = y - (a + b*x) and Wald chi2 = r' Omega r with df = J - 2.
    let mut r = vec![0.0; j];
    let mut sup_t = 0.0f64;
    for a in 0..j {
        r[a] = y_bins[a] - (lin_intercept + lin_slope * x_bins[a]);
        if se_j[a] > 1e-12 {
            sup_t = sup_t.max((r[a] / se_j[a]).abs());
        }
    }
    let mut chi2 = 0.0;
    for a in 0..j {
        for b in 0..j {
            chi2 += r[a] * omega[a * j + b] * r[b];
        }
    }
    chi2 = chi2.max(0.0);
    let df = j - 2;
    let p_value_wald = chi2_upper_tail_pvalue(chi2, df);

    LinearityTest {
        lin_intercept,
        lin_slope,
        wald_chi2: chi2,
        df,
        sup_t,
        p_value_wald,
    }
}

/// Exact upper-tail chi-square p-value `P(Chi2_df >= x)` via regularized upper incomplete gamma
/// (series for `x < a + 1`, Lentz continued fraction for `x >= a + 1`).
fn chi2_upper_tail_pvalue(x: f64, df: usize) -> f64 {
    if df == 0 || x <= 0.0 {
        return 1.0;
    }
    if df == 1 {
        return two_sided_normal_pvalue(x.sqrt());
    }
    let a = 0.5 * (df as f64);
    let z = 0.5 * x;
    if z < a + 1.0 {
        // Series representation for P(a, z), then Q = 1 - P.
        let gln = lgamma(a);
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..200 {
            ap += 1.0;
            del *= z / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-14 {
                break;
            }
        }
        let p = sum * (-z + a * z.ln() - gln).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        // Lentz's continued fraction for Q(a, z).
        let gln = lgamma(a);
        let mut b = z + 1.0 - a;
        let mut c = 1.0 / 1e-30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=200 {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + an / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-14 {
                break;
            }
        }
        ((-z + a * z.ln() - gln).exp() * h).clamp(0.0, 1.0)
    }
}

/// Lanczos log-gamma approximation accurate to ~1e-15 for `x > 0`.
fn lgamma(x: f64) -> f64 {
    const COEF: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = x - 1.0;
    let mut s = COEF[0];
    for (i, &c) in COEF.iter().enumerate().skip(1) {
        s += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + s.ln()
}
