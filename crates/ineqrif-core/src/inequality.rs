//! Survey-weighted inequality indices, linearized RIF standard errors, Generalized S-Gini,
//! Kakwani/Reynolds-Smolensky progressivity, exact Shorrocks GE(alpha) & Atkinson subgroup
//! decompositions, Lorenz/Palma/top-income shares, and weighted Pareto Hill tail estimation.

use crate::linalg::default_threads;
use crate::simd::{gini_core_sorted, weighted_moments};
use crate::sort::{sort_yw, weighted_mid_ranks, weighted_quantiles_sorted};
use std::collections::BTreeMap;

/// Comprehensive survey-weighted inequality summary matching Stata `ineqdeco` / R `dineq`,
/// augmented with exact linearized RIF analytical standard errors (`rifvar` / Kovacevic-Binder).
#[derive(Clone, Debug)]
pub struct InequalityReport {
    pub n_obs: usize,
    pub n_nonpositive: usize,
    pub total_weight: f64,
    pub mean: f64,
    pub std_dev: f64,
    pub gini: f64,
    pub gini_se: f64,
    pub theil_l: f64, // GE(0), Mean Log Deviation
    pub theil_l_se: f64,
    pub theil_t: f64, // GE(1)
    pub theil_t_se: f64,
    pub ge2: f64, // GE(2) = 0.5 * CV^2
    pub ge2_se: f64,
    pub atkinson_05: f64, // A(0.5)
    pub atkinson_10: f64, // A(1.0)
    pub atkinson_10_se: f64,
    pub atkinson_20: f64, // A(2.0)
    pub p10: f64,
    pub p25: f64,
    pub p50: f64,
    pub p75: f64,
    pub p90: f64,
    pub p90_p10: f64,
    pub p90_p50: f64,
    pub p50_p10: f64,
    pub p75_p25: f64,
    pub bottom_40_share: f64,
    pub bottom_50_share: f64,
    pub top_10_share: f64,
    pub top_5_share: f64,
    pub top_1_share: f64,
    pub top_01_share: f64,
    pub palma_ratio: f64,
    pub pareto_tail: ParetoTail,
}

/// Weighted Hill MLE Pareto tail estimator above threshold `u`.
#[derive(Clone, Debug)]
pub struct ParetoTail {
    pub threshold: f64,
    pub top_tail_fraction: f64,
    pub n_tail: usize,
    pub n_eff_tail: f64,
    pub alpha: f64,
    pub alpha_se: f64,
    pub inverted_pareto_beta: f64,
}

/// Per-subgroup statistics inside a GE(alpha) or Atkinson subgroup decomposition.
#[derive(Clone, Debug)]
pub struct SubgroupEntry {
    pub group_id: u64,
    pub n_obs: usize,
    pub weight_share: f64, // v_g = W_g / W
    pub income_share: f64, // s_g = v_g * mu_g / mu
    pub mean: f64,
    pub relative_mean: f64, // mu_g / mu
    pub index_value: f64,
}

/// Exact Shorrocks (1980) / `ineqdeco` Generalized Entropy subgroup decomposition:
/// `total == within + between`.
#[derive(Clone, Debug)]
pub struct GeDecomposition {
    pub alpha: f64,
    pub total: f64,
    pub within: f64,
    pub between: f64,
    pub within_share: f64,
    pub between_share: f64,
    pub subgroups: Vec<SubgroupEntry>,
}

/// Exact Blackorby-Donaldson-Auersperg (1981) / `ineqdeco` Atkinson subgroup decomposition:
/// `(1 - total) == (1 - within) * (1 - between)`.
#[derive(Clone, Debug)]
pub struct AtkinsonDecomposition {
    pub epsilon: f64,
    pub total: f64,
    pub within: f64,
    pub between: f64,
    pub subgroups: Vec<SubgroupEntry>,
}

/// Kakwani tax progressivity and Reynolds-Smolensky redistributive effect decomposition:
/// `reynolds_smolensky == (avg_tax_rate / (1 - avg_tax_rate)) * kakwani - reranking`.
#[derive(Clone, Debug)]
pub struct RedistributionReport {
    pub gini_pre: f64,
    pub gini_post: f64,
    pub concentration_tax: f64,
    pub concentration_post: f64,
    pub avg_tax_rate: f64,
    pub kakwani: f64,
    pub reynolds_smolensky: f64,
    pub horizontal_reranking: f64,
}

/// Evaluates the exact piecewise-linear empirical Lorenz ordinate `L(p)` at cumulative
/// population shares `probs` in `[0, 1]` on pre-sorted `(y_sorted, w_sorted)`.
pub fn lorenz_ordinates_sorted(
    y_sorted: &[f64],
    w_sorted: &[f64],
    total_w: f64,
    total_wy: f64,
    probs: &[f64],
) -> Vec<f64> {
    let n = y_sorted.len();
    let m = probs.len();
    let mut out = vec![0.0; m];
    if n == 0 || m == 0 || total_w <= 0.0 || total_wy == 0.0 {
        return out;
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| probs[a].total_cmp(&probs[b]));

    let mut cum_w = 0.0;
    let mut cum_wy = 0.0;
    let mut idx = 0usize;

    for &qi in &order {
        let p = probs[qi];
        if p <= 0.0 {
            out[qi] = 0.0;
            continue;
        }
        if p >= 1.0 {
            out[qi] = 1.0;
            continue;
        }
        let target_w = p * total_w;
        while idx < n && cum_w + w_sorted[idx] < target_w {
            cum_w += w_sorted[idx];
            cum_wy += w_sorted[idx] * y_sorted[idx];
            idx += 1;
        }
        if idx >= n {
            out[qi] = 1.0;
        } else {
            let rem_w = (target_w - cum_w).max(0.0);
            let partial_wy = cum_wy + rem_w * y_sorted[idx];
            out[qi] = partial_wy / total_wy;
        }
    }
    out
}

/// Computes the exact survey-weighted Gini coefficient:
/// `G = (2 / mu) * sum_i (w_i / W) * y_i * (F_i - 0.5)`, where `F_i = (cum_w_{i-1} + 0.5 w_i) / W`.
pub fn weighted_gini(y: &[f64], w: &[f64]) -> Result<f64, String> {
    if y.is_empty() || y.len() != w.len() {
        return Err("y and w must be non-empty and equal length".into());
    }
    let (ys, ws) = sort_yw(y, w);
    let [total_w, sum_wy, sum_wy_mid] = gini_core_sorted(&ys, &ws);
    if total_w <= 0.0 || sum_wy <= 0.0 {
        return Err("total weight and total income must be positive for Gini".into());
    }
    let mu = sum_wy / total_w;
    Ok((2.0 * sum_wy_mid) / (mu * total_w * total_w) - 1.0)
}

/// Computes the Donaldson-Weymark (1980) Generalized Gini (S-Gini) `G(rho)` for `rho > 1`.
/// Uses exact integrated Lorenz interval weights `(1 - F_{i-1})^rho - (1 - F_i)^rho`,
/// guaranteeing exact weight-split invariance and equality `G(2) == weighted_gini`.
pub fn weighted_sgini(y: &[f64], w: &[f64], rho: f64) -> Result<f64, String> {
    if rho <= 1.0 {
        return Err("S-Gini parameter rho must be strictly greater than 1".into());
    }
    if y.is_empty() || y.len() != w.len() {
        return Err("y and w must be non-empty and equal length".into());
    }
    let (ys, ws) = sort_yw(y, w);
    let [total_w, sum_wy, _] = weighted_moments(&ys, &ws);
    if total_w <= 0.0 || sum_wy <= 0.0 {
        return Err("total weight and mean income must be positive for S-Gini".into());
    }
    let mu = sum_wy / total_w;
    let inv_w = 1.0 / total_w;
    let mut cum_p = 0.0;
    let mut acc = 0.0;
    let mut prev_pow = 1.0; // (1 - 0)^rho
    for i in 0..ys.len() {
        cum_p = (cum_p + ws[i] * inv_w).min(1.0);
        let next_pow = (1.0 - cum_p).max(0.0).powf(rho);
        let weight_i = prev_pow - next_pow;
        acc += ys[i] * weight_i;
        prev_pow = next_pow;
    }
    Ok(1.0 - acc / mu)
}

/// Computes Kakwani (1977) tax progressivity and Reynolds-Smolensky (1977) redistributive
/// decomposition comparing `pre_tax` and `post_tax` incomes (`tax = pre_tax - post_tax`).
pub fn kakwani_reynolds_smolensky(
    pre_tax: &[f64],
    post_tax: &[f64],
    w: &[f64],
) -> Result<RedistributionReport, String> {
    let n = pre_tax.len();
    if n == 0 || post_tax.len() != n || w.len() != n {
        return Err("pre_tax, post_tax, and w must have matching non-zero length".into());
    }
    let f_pre = weighted_mid_ranks(pre_tax, w, 1.0);
    let total_w: f64 = w.iter().sum();
    if total_w <= 0.0 {
        return Err("total weight must be positive".into());
    }
    let mu_pre: f64 = pre_tax.iter().zip(w).map(|(y, wi)| y * wi).sum::<f64>() / total_w;
    let mu_post: f64 = post_tax.iter().zip(w).map(|(y, wi)| y * wi).sum::<f64>() / total_w;
    let mu_tax = mu_pre - mu_post;
    if mu_pre <= 0.0 || mu_post <= 0.0 {
        return Err("mean pre-tax and post-tax incomes must be positive".into());
    }
    let gini_pre = weighted_gini(pre_tax, w)?;
    let gini_post = weighted_gini(post_tax, w)?;

    let mut sum_post_f = 0.0;
    let mut sum_tax_f = 0.0;
    for i in 0..n {
        let pf = (w[i] / total_w) * (f_pre[i] - 0.5);
        sum_post_f += pf * post_tax[i];
        sum_tax_f += pf * (pre_tax[i] - post_tax[i]);
    }
    let concentration_post = (2.0 / mu_post) * sum_post_f;
    let concentration_tax = if mu_tax.abs() > 1e-12 {
        (2.0 / mu_tax) * sum_tax_f
    } else {
        0.0
    };
    let avg_tax_rate = mu_tax / mu_pre;
    let kakwani = concentration_tax - gini_pre;
    let reynolds_smolensky = gini_pre - gini_post;
    let horizontal_reranking = gini_post - concentration_post;

    Ok(RedistributionReport {
        gini_pre,
        gini_post,
        concentration_tax,
        concentration_post,
        avg_tax_rate,
        kakwani,
        reynolds_smolensky,
        horizontal_reranking,
    })
}

/// Computes survey-weighted Generalized Entropy `GE(alpha)` on strictly positive incomes.
pub fn weighted_ge(y: &[f64], w: &[f64], alpha: f64) -> Result<f64, String> {
    if y.is_empty() || y.len() != w.len() {
        return Err("y and w must be non-empty and equal length".into());
    }
    let [total_w, sum_wy, sum_wyy] = weighted_moments(y, w);
    if total_w <= 0.0 || sum_wy <= 0.0 {
        return Err("total weight and mean income must be positive".into());
    }
    let mu = sum_wy / total_w;
    let inv_mu = 1.0 / mu;

    if alpha.abs() < 1e-12 {
        let mut s = 0.0;
        for i in 0..y.len() {
            if y[i] <= 0.0 {
                return Err("GE(0) / Theil L requires strictly positive y".into());
            }
            s += w[i] * (mu / y[i]).ln();
        }
        Ok(s / total_w)
    } else if (alpha - 1.0).abs() < 1e-12 {
        let mut s = 0.0;
        for i in 0..y.len() {
            if y[i] <= 0.0 {
                return Err("GE(1) / Theil T requires strictly positive y".into());
            }
            let r = y[i] * inv_mu;
            s += w[i] * r * r.ln();
        }
        Ok(s / total_w)
    } else if (alpha - 2.0).abs() < 1e-12 {
        let ey2 = sum_wyy / total_w;
        Ok(0.5 * (ey2 * inv_mu * inv_mu - 1.0))
    } else {
        let mut s = 0.0;
        for i in 0..y.len() {
            if alpha < 0.0 && y[i] <= 0.0 {
                return Err("GE(alpha < 0) requires strictly positive y".into());
            }
            let r = y[i] * inv_mu;
            s += w[i] * (r.powf(alpha) - 1.0);
        }
        Ok(s / (total_w * alpha * (alpha - 1.0)))
    }
}

/// Computes survey-weighted Atkinson index `A(epsilon)` for `epsilon > 0` on strictly positive `y`.
pub fn weighted_atkinson(y: &[f64], w: &[f64], epsilon: f64) -> Result<f64, String> {
    if epsilon <= 0.0 {
        return Err("Atkinson epsilon must be strictly positive".into());
    }
    if y.is_empty() || y.len() != w.len() {
        return Err("y and w must be non-empty and equal length".into());
    }
    let [total_w, sum_wy, _] = weighted_moments(y, w);
    if total_w <= 0.0 || sum_wy <= 0.0 {
        return Err("total weight and mean income must be positive".into());
    }
    let mu = sum_wy / total_w;
    let inv_mu = 1.0 / mu;

    if (epsilon - 1.0).abs() < 1e-12 {
        let mut sum_wln = 0.0;
        for i in 0..y.len() {
            if y[i] <= 0.0 {
                return Err("Atkinson index requires strictly positive y".into());
            }
            sum_wln += w[i] * (y[i] * inv_mu).ln();
        }
        Ok(1.0 - (sum_wln / total_w).exp())
    } else {
        let p = 1.0 - epsilon;
        let mut s = 0.0;
        for i in 0..y.len() {
            if y[i] <= 0.0 {
                return Err("Atkinson index requires strictly positive y".into());
            }
            s += w[i] * (y[i] * inv_mu).powf(p);
        }
        Ok(1.0 - (s / total_w).powf(1.0 / p))
    }
}

/// Weighted Hill MLE Pareto tail exponent above threshold `u` (or top `tail_fraction` of weight
/// when `threshold_override` is `None`, e.g. `0.05` for top 5%).
pub fn pareto_hill_sorted(
    y_sorted: &[f64],
    w_sorted: &[f64],
    total_w: f64,
    tail_fraction: f64,
    threshold_override: Option<f64>,
) -> ParetoTail {
    let n = y_sorted.len();
    let u = match threshold_override {
        Some(v) => v,
        None => {
            let q = weighted_quantiles_sorted(y_sorted, w_sorted, total_w, &[1.0 - tail_fraction]);
            q[0]
        }
    };
    let mut sw = 0.0;
    let mut sw2 = 0.0;
    let mut sw_ln = 0.0;
    let mut n_tail = 0usize;
    if u > 0.0 {
        let start = y_sorted.partition_point(|&v| v <= u);
        for i in start..n {
            let wi = w_sorted[i];
            if wi > 0.0 && y_sorted[i] > u {
                sw += wi;
                sw2 += wi * wi;
                sw_ln += wi * (y_sorted[i] / u).ln();
                n_tail += 1;
            }
        }
    }
    let n_eff = if sw2 > 0.0 { (sw * sw) / sw2 } else { 0.0 };
    let alpha = if sw_ln > 0.0 { sw / sw_ln } else { f64::NAN };
    let alpha_se = if n_eff > 0.0 && alpha.is_finite() {
        alpha / n_eff.sqrt()
    } else {
        f64::NAN
    };
    let inverted_pareto_beta = if alpha > 1.0 {
        alpha / (alpha - 1.0)
    } else {
        f64::NAN
    };
    ParetoTail {
        threshold: u,
        top_tail_fraction: if total_w > 0.0 { sw / total_w } else { 0.0 },
        n_tail,
        n_eff_tail: n_eff,
        alpha,
        alpha_se,
        inverted_pareto_beta,
    }
}

/// Computes the complete survey-weighted inequality suite with exact linearized RIF SEs
/// using a single 11-bit LSD radix sort + NEON Gini/moments + parallelized transcendental passes.
pub fn inequality_summary(
    y: &[f64],
    w: &[f64],
    pareto_top_fraction: f64,
) -> Result<InequalityReport, String> {
    let n = y.len();
    if n == 0 || w.len() != n {
        return Err("y and w must be non-empty and equal length".into());
    }
    let (ys, ws) = sort_yw(y, w);
    let [total_w, sum_wy, sum_wy_mid] = gini_core_sorted(&ys, &ws);
    if total_w <= 0.0 || sum_wy <= 0.0 {
        return Err("total weight and mean income must be strictly positive".into());
    }
    let mu = sum_wy / total_w;
    let inv_mu = 1.0 / mu;
    let gini = (2.0 * sum_wy_mid) / (mu * total_w * total_w) - 1.0;

    // Parallelized fused pass over sorted data for GE(0), GE(1), GE(2), A(0.5), A(1), A(2), var,
    // plus prefix weights for parallel Gini RIF variance.
    let threads = default_threads(n, 32_768);
    let (sum_wyy, sum_ge0, sum_ge1, sum_a05, sum_a20, n_nonpositive) = if threads <= 1 {
        let mut swyy = 0.0;
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut sa05 = 0.0;
        let mut sa20 = 0.0;
        let mut nonpos = 0usize;
        for i in 0..n {
            let yi = ys[i];
            let wi = ws[i];
            swyy += wi * yi * yi;
            if yi <= 0.0 {
                nonpos += 1;
            } else {
                let r = yi * inv_mu;
                let lnr = r.ln();
                s0 -= wi * lnr;
                s1 += wi * r * lnr;
                sa05 += wi * r.sqrt();
                sa20 += wi / r;
            }
        }
        (swyy, s0, s1, sa05, sa20, nonpos)
    } else {
        let chunk = (n + threads - 1) / threads;
        let parts: Vec<(f64, f64, f64, f64, f64, usize)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for t in 0..threads {
                let lo = t * chunk;
                let hi = ((t + 1) * chunk).min(n);
                if lo >= hi {
                    continue;
                }
                let y_sl = &ys[lo..hi];
                let w_sl = &ws[lo..hi];
                handles.push(s.spawn(move || {
                    let mut swyy = 0.0;
                    let mut s0 = 0.0;
                    let mut s1 = 0.0;
                    let mut sa05 = 0.0;
                    let mut sa20 = 0.0;
                    let mut nonpos = 0usize;
                    for i in 0..y_sl.len() {
                        let yi = y_sl[i];
                        let wi = w_sl[i];
                        swyy += wi * yi * yi;
                        if yi <= 0.0 {
                            nonpos += 1;
                        } else {
                            let r = yi * inv_mu;
                            let lnr = r.ln();
                            s0 -= wi * lnr;
                            s1 += wi * r * lnr;
                            sa05 += wi * r.sqrt();
                            sa20 += wi / r;
                        }
                    }
                    (swyy, s0, s1, sa05, sa20, nonpos)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut out = (0.0, 0.0, 0.0, 0.0, 0.0, 0usize);
        for p in parts {
            out.0 += p.0;
            out.1 += p.1;
            out.2 += p.2;
            out.3 += p.3;
            out.4 += p.4;
            out.5 += p.5;
        }
        out
    };

    let all_pos = n_nonpositive == 0;
    let var = (sum_wyy / total_w - mu * mu).max(0.0);
    let std_dev = var.sqrt();
    let ge2 = 0.5 * (sum_wyy / total_w * inv_mu * inv_mu - 1.0);
    let (theil_l, theil_t, atkinson_05, atkinson_10, atkinson_20) = if all_pos {
        let tl = sum_ge0 / total_w;
        let tt = sum_ge1 / total_w;
        let a05 = 1.0 - (sum_a05 / total_w).powi(2);
        let a10 = 1.0 - (-tl).exp();
        let a20 = 1.0 - total_w / sum_a20;
        (tl, tt, a05, a10, a20)
    } else {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    };

    // Linearized RIF SEs (Kovacevic-Binder / Cowell-Flachaire / Stata rifvar):
    // Var(nu) = (n / (n - 1)) * (1 / W^2) * sum_i w_i^2 * IF(y_i; nu)^2.
    let inv_w = 1.0 / total_w;
    let var_scale = if n > 1 {
        (n as f64 / (n - 1) as f64) * inv_w * inv_w
    } else {
        0.0
    };
    let ge2_m2 = 2.0 * ge2 + 1.0;

    // Single streaming pass over sorted data for Gini RIF SE (tie-exact) + GE2/Theil SEs.
    let mut sum_if_gini = 0.0;
    let mut sum_if_ge2 = 0.0;
    let mut sum_if_tl = 0.0;
    let mut sum_if_tt = 0.0;
    let mut cum_p = 0.0;
    let mut cum_py = 0.0;
    let mut i = 0;
    while i < n {
        let val = ys[i];
        let mut j = i + 1;
        let mut block_w = ws[i];
        let mut block_w2 = ws[i] * ws[i];
        while j < n && ys[j] == val {
            block_w += ws[j];
            block_w2 += ws[j] * ws[j];
            j += 1;
        }
        let block_p = block_w * inv_w;
        let mid_f = cum_p + 0.5 * block_p;
        let mid_gl = cum_py + 0.5 * block_p * val;
        let r = val * inv_mu;
        let if_gini = 1.0 + r * (2.0 * mid_f - 1.0 - gini) - 2.0 * inv_mu * mid_gl - gini;
        sum_if_gini += block_w2 * if_gini * if_gini;

        let if_ge2 = 0.5 * (r * r - ge2_m2) - ge2_m2 * (r - 1.0);
        sum_if_ge2 += block_w2 * if_ge2 * if_ge2;

        if all_pos {
            let lnr = r.ln();
            let if_tl = -lnr + r - 1.0 - theil_l;
            let if_tt = r * (lnr - 1.0 - theil_t) + 1.0;
            sum_if_tl += block_w2 * if_tl * if_tl;
            sum_if_tt += block_w2 * if_tt * if_tt;
        }

        cum_p += block_p;
        cum_py += block_p * val;
        i = j;
    }

    let gini_se = (sum_if_gini * var_scale).max(0.0).sqrt();
    let ge2_se = (sum_if_ge2 * var_scale).max(0.0).sqrt();
    let (theil_l_se, theil_t_se, atkinson_10_se) = if all_pos {
        let tl_se = (sum_if_tl * var_scale).max(0.0).sqrt();
        let tt_se = (sum_if_tt * var_scale).max(0.0).sqrt();
        (tl_se, tt_se, (1.0 - atkinson_10) * tl_se)
    } else {
        (f64::NAN, f64::NAN, f64::NAN)
    };

    let qs = weighted_quantiles_sorted(&ys, &ws, total_w, &[0.10, 0.25, 0.50, 0.75, 0.90]);
    let [p10, p25, p50, p75, p90] = [qs[0], qs[1], qs[2], qs[3], qs[4]];

    let lorenz = lorenz_ordinates_sorted(
        &ys,
        &ws,
        total_w,
        sum_wy,
        &[0.40, 0.50, 0.90, 0.95, 0.99, 0.999],
    );
    let bottom_40_share = lorenz[0];
    let bottom_50_share = lorenz[1];
    let top_10_share = 1.0 - lorenz[2];
    let top_5_share = 1.0 - lorenz[3];
    let top_1_share = 1.0 - lorenz[4];
    let top_01_share = 1.0 - lorenz[5];
    let palma_ratio = if bottom_40_share > 0.0 {
        top_10_share / bottom_40_share
    } else {
        f64::NAN
    };

    let pareto_tail = pareto_hill_sorted(&ys, &ws, total_w, pareto_top_fraction, None);

    Ok(InequalityReport {
        n_obs: n,
        n_nonpositive,
        total_weight: total_w,
        mean: mu,
        std_dev,
        gini,
        gini_se,
        theil_l,
        theil_l_se,
        theil_t,
        theil_t_se,
        ge2,
        ge2_se,
        atkinson_05,
        atkinson_10,
        atkinson_10_se,
        atkinson_20,
        p10,
        p25,
        p50,
        p75,
        p90,
        p90_p10: if p10 > 0.0 { p90 / p10 } else { f64::NAN },
        p90_p50: if p50 > 0.0 { p90 / p50 } else { f64::NAN },
        p50_p10: if p10 > 0.0 { p50 / p10 } else { f64::NAN },
        p75_p25: if p25 > 0.0 { p75 / p25 } else { f64::NAN },
        bottom_40_share,
        bottom_50_share,
        top_10_share,
        top_5_share,
        top_1_share,
        top_01_share,
        palma_ratio,
        pareto_tail,
    })
}

/// Exact Shorrocks (1980) / `ineqdeco` Generalized Entropy subgroup decomposition `GE(alpha)`.
/// Satisfies `total == within + between` to floating-point precision, with parallelized
/// inner transcendental passes for large `n`.
pub fn ge_subgroup_decomposition(
    y: &[f64],
    w: &[f64],
    groups: &[u64],
    alpha: f64,
) -> Result<GeDecomposition, String> {
    let n = y.len();
    if n == 0 || w.len() != n || groups.len() != n {
        return Err("y, w, groups must be non-empty and equal length".into());
    }

    let mut g_map: BTreeMap<u64, usize> = BTreeMap::new();
    let mut g_ids: Vec<u64> = Vec::new();
    let mut g_idx: Vec<usize> = Vec::with_capacity(n);
    for &gid in groups {
        let idx = *g_map.entry(gid).or_insert_with(|| {
            g_ids.push(gid);
            g_ids.len() - 1
        });
        g_idx.push(idx);
    }
    let k = g_ids.len();
    let mut g_n = vec![0usize; k];
    let mut g_w = vec![0.0; k];
    let mut g_wy = vec![0.0; k];

    let mut total_w = 0.0;
    let mut total_wy = 0.0;
    for i in 0..n {
        if y[i] <= 0.0 && alpha <= 1.0 {
            return Err("GE subgroup decomposition for alpha <= 1 requires y > 0".into());
        }
        let g = g_idx[i];
        let wi = w[i];
        let wyi = wi * y[i];
        g_n[g] += 1;
        g_w[g] += wi;
        g_wy[g] += wyi;
        total_w += wi;
        total_wy += wyi;
    }
    if total_w <= 0.0 || total_wy <= 0.0 {
        return Err("total weight and mean income must be positive".into());
    }
    let mu = total_wy / total_w;
    let mut g_mu = vec![0.0; k];
    let mut g_inv_mu = vec![0.0; k];
    for g in 0..k {
        g_mu[g] = g_wy[g] / g_w[g];
        g_inv_mu[g] = 1.0 / g_mu[g];
    }

    let is_a0 = alpha.abs() < 1e-12;
    let is_a1 = (alpha - 1.0).abs() < 1e-12;
    let is_a2 = (alpha - 2.0).abs() < 1e-12;

    let threads = if k <= 4096 {
        default_threads(n, 32_768)
    } else {
        1
    };

    let g_acc = if threads <= 1 {
        let mut acc = vec![0.0; k];
        if is_a0 {
            for i in 0..n {
                let g = g_idx[i];
                acc[g] -= w[i] * (y[i] * g_inv_mu[g]).ln();
            }
        } else if is_a1 {
            for i in 0..n {
                let g = g_idx[i];
                let r = y[i] * g_inv_mu[g];
                acc[g] += w[i] * r * r.ln();
            }
        } else if is_a2 {
            for i in 0..n {
                let g = g_idx[i];
                let r = y[i] * g_inv_mu[g];
                acc[g] += w[i] * (r * r - 1.0);
            }
        } else {
            for i in 0..n {
                let g = g_idx[i];
                let r = y[i] * g_inv_mu[g];
                acc[g] += w[i] * (r.powf(alpha) - 1.0);
            }
        }
        acc
    } else {
        let chunk = (n + threads - 1) / threads;
        let inv_ref = &g_inv_mu;
        let parts: Vec<Vec<f64>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for t in 0..threads {
                let lo = t * chunk;
                let hi = ((t + 1) * chunk).min(n);
                if lo >= hi {
                    continue;
                }
                let y_sl = &y[lo..hi];
                let w_sl = &w[lo..hi];
                let g_sl = &g_idx[lo..hi];
                handles.push(s.spawn(move || {
                    let mut acc = vec![0.0; k];
                    if is_a0 {
                        for i in 0..y_sl.len() {
                            let g = g_sl[i];
                            acc[g] -= w_sl[i] * (y_sl[i] * inv_ref[g]).ln();
                        }
                    } else if is_a1 {
                        for i in 0..y_sl.len() {
                            let g = g_sl[i];
                            let r = y_sl[i] * inv_ref[g];
                            acc[g] += w_sl[i] * r * r.ln();
                        }
                    } else if is_a2 {
                        for i in 0..y_sl.len() {
                            let g = g_sl[i];
                            let r = y_sl[i] * inv_ref[g];
                            acc[g] += w_sl[i] * (r * r - 1.0);
                        }
                    } else {
                        for i in 0..y_sl.len() {
                            let g = g_sl[i];
                            let r = y_sl[i] * inv_ref[g];
                            acc[g] += w_sl[i] * (r.powf(alpha) - 1.0);
                        }
                    }
                    acc
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut tot = vec![0.0; k];
        for p in parts {
            for g in 0..k {
                tot[g] += p[g];
            }
        }
        tot
    };

    let mut within = 0.0;
    let mut between = 0.0;
    let mut subgroups = Vec::with_capacity(k);

    for g in 0..k {
        let mu_g = g_mu[g];
        let v_g = g_w[g] / total_w;
        let rel_mu = mu_g / mu;
        let s_g = v_g * rel_mu;
        let ge_g = if is_a0 || is_a1 {
            g_acc[g] / g_w[g]
        } else {
            g_acc[g] / (g_w[g] * alpha * (alpha - 1.0))
        };

        if is_a0 {
            within += v_g * ge_g;
            between += v_g * (mu / mu_g).ln();
        } else if is_a1 {
            within += s_g * ge_g;
            between += s_g * rel_mu.ln();
        } else {
            within += v_g * rel_mu.powf(alpha) * ge_g;
            between += v_g * (rel_mu.powf(alpha) - 1.0) / (alpha * (alpha - 1.0));
        }

        subgroups.push(SubgroupEntry {
            group_id: g_ids[g],
            n_obs: g_n[g],
            weight_share: v_g,
            income_share: s_g,
            mean: mu_g,
            relative_mean: rel_mu,
            index_value: ge_g,
        });
    }

    let total = within + between;
    let within_share = if total > 0.0 { within / total } else { 0.0 };
    let between_share = if total > 0.0 { between / total } else { 0.0 };

    Ok(GeDecomposition {
        alpha,
        total,
        within,
        between,
        within_share,
        between_share,
        subgroups,
    })
}

/// Fused single-pass GE(0) (Theil L) and GE(1) (Theil T) subgroup decomposition sharing one
/// `ln(y / mu_g)` evaluation per observation, parallelized across threads for large `n`.
pub fn ge01_subgroup_decompositions(
    y: &[f64],
    w: &[f64],
    groups: &[u64],
) -> Result<(GeDecomposition, GeDecomposition), String> {
    let n = y.len();
    if n == 0 || w.len() != n || groups.len() != n {
        return Err("y, w, groups must be non-empty and equal length".into());
    }
    let mut g_map: BTreeMap<u64, usize> = BTreeMap::new();
    let mut g_ids: Vec<u64> = Vec::new();
    let mut g_idx: Vec<usize> = Vec::with_capacity(n);
    for &gid in groups {
        let idx = *g_map.entry(gid).or_insert_with(|| {
            g_ids.push(gid);
            g_ids.len() - 1
        });
        g_idx.push(idx);
    }
    let k = g_ids.len();
    let mut g_n = vec![0usize; k];
    let mut g_w = vec![0.0; k];
    let mut g_wy = vec![0.0; k];
    let mut total_w = 0.0;
    let mut total_wy = 0.0;
    for i in 0..n {
        if y[i] <= 0.0 {
            return Err("GE(0)/GE(1) subgroup decomposition requires strictly positive y".into());
        }
        let g = g_idx[i];
        let wi = w[i];
        g_n[g] += 1;
        g_w[g] += wi;
        g_wy[g] += wi * y[i];
        total_w += wi;
        total_wy += wi * y[i];
    }
    let mu = total_wy / total_w;
    let mut g_mu = vec![0.0; k];
    let mut g_inv_mu = vec![0.0; k];
    for g in 0..k {
        g_mu[g] = g_wy[g] / g_w[g];
        g_inv_mu[g] = 1.0 / g_mu[g];
    }

    let threads = if k <= 4096 {
        default_threads(n, 32_768)
    } else {
        1
    };
    let (acc0, acc1) = if threads <= 1 {
        let mut a0 = vec![0.0; k];
        let mut a1 = vec![0.0; k];
        for i in 0..n {
            let g = g_idx[i];
            let r = y[i] * g_inv_mu[g];
            let lnr = r.ln();
            let wi = w[i];
            a0[g] -= wi * lnr;
            a1[g] += wi * r * lnr;
        }
        (a0, a1)
    } else {
        let chunk = (n + threads - 1) / threads;
        let inv_ref = &g_inv_mu;
        let parts: Vec<(Vec<f64>, Vec<f64>)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for t in 0..threads {
                let lo = t * chunk;
                let hi = ((t + 1) * chunk).min(n);
                if lo >= hi {
                    continue;
                }
                let y_sl = &y[lo..hi];
                let w_sl = &w[lo..hi];
                let g_sl = &g_idx[lo..hi];
                handles.push(s.spawn(move || {
                    let mut a0 = vec![0.0; k];
                    let mut a1 = vec![0.0; k];
                    for i in 0..y_sl.len() {
                        let g = g_sl[i];
                        let r = y_sl[i] * inv_ref[g];
                        let lnr = r.ln();
                        let wi = w_sl[i];
                        a0[g] -= wi * lnr;
                        a1[g] += wi * r * lnr;
                    }
                    (a0, a1)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut t0 = vec![0.0; k];
        let mut t1 = vec![0.0; k];
        for (p0, p1) in parts {
            for g in 0..k {
                t0[g] += p0[g];
                t1[g] += p1[g];
            }
        }
        (t0, t1)
    };

    let mut w0 = 0.0;
    let mut b0 = 0.0;
    let mut w1 = 0.0;
    let mut b1 = 0.0;
    let mut sg0 = Vec::with_capacity(k);
    let mut sg1 = Vec::with_capacity(k);
    for g in 0..k {
        let mu_g = g_mu[g];
        let v_g = g_w[g] / total_w;
        let rel = mu_g / mu;
        let s_g = v_g * rel;
        let ge0_g = acc0[g] / g_w[g];
        let ge1_g = acc1[g] / g_w[g];
        w0 += v_g * ge0_g;
        b0 += v_g * (mu / mu_g).ln();
        w1 += s_g * ge1_g;
        b1 += s_g * rel.ln();
        sg0.push(SubgroupEntry {
            group_id: g_ids[g],
            n_obs: g_n[g],
            weight_share: v_g,
            income_share: s_g,
            mean: mu_g,
            relative_mean: rel,
            index_value: ge0_g,
        });
        sg1.push(SubgroupEntry {
            group_id: g_ids[g],
            n_obs: g_n[g],
            weight_share: v_g,
            income_share: s_g,
            mean: mu_g,
            relative_mean: rel,
            index_value: ge1_g,
        });
    }
    let tot0 = w0 + b0;
    let tot1 = w1 + b1;
    Ok((
        GeDecomposition {
            alpha: 0.0,
            total: tot0,
            within: w0,
            between: b0,
            within_share: if tot0 > 0.0 { w0 / tot0 } else { 0.0 },
            between_share: if tot0 > 0.0 { b0 / tot0 } else { 0.0 },
            subgroups: sg0,
        },
        GeDecomposition {
            alpha: 1.0,
            total: tot1,
            within: w1,
            between: b1,
            within_share: if tot1 > 0.0 { w1 / tot1 } else { 0.0 },
            between_share: if tot1 > 0.0 { b1 / tot1 } else { 0.0 },
            subgroups: sg1,
        },
    ))
}

/// Exact Blackorby-Donaldson-Auersperg (1981) / `ineqdeco` multiplicative Atkinson subgroup
/// decomposition: `(1 - total) == (1 - within) * (1 - between)`.
pub fn atkinson_subgroup_decomposition(
    y: &[f64],
    w: &[f64],
    groups: &[u64],
    epsilon: f64,
) -> Result<AtkinsonDecomposition, String> {
    let n = y.len();
    if n == 0 || w.len() != n || groups.len() != n {
        return Err("y, w, groups must be non-empty and equal length".into());
    }
    let total = weighted_atkinson(y, w, epsilon)?;
    let [total_w, total_wy, _] = weighted_moments(y, w);
    let mu = total_wy / total_w;
    let y_ede_total = mu * (1.0 - total);

    let mut buckets: BTreeMap<u64, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    for i in 0..n {
        let entry = buckets.entry(groups[i]).or_default();
        entry.0.push(y[i]);
        entry.1.push(w[i]);
    }

    let mut sum_v_yede = 0.0;
    let mut subgroups = Vec::with_capacity(buckets.len());

    for (gid, (gy, gw)) in buckets {
        let [wg, wyg, _] = weighted_moments(&gy, &gw);
        let mu_g = wyg / wg;
        let v_g = wg / total_w;
        let s_g = v_g * (mu_g / mu);
        let a_g = weighted_atkinson(&gy, &gw, epsilon)?;
        let y_ede_g = mu_g * (1.0 - a_g);
        sum_v_yede += v_g * y_ede_g;

        subgroups.push(SubgroupEntry {
            group_id: gid,
            n_obs: gy.len(),
            weight_share: v_g,
            income_share: s_g,
            mean: mu_g,
            relative_mean: mu_g / mu,
            index_value: a_g,
        });
    }

    let within = 1.0 - sum_v_yede / mu;
    let between = 1.0 - y_ede_total / sum_v_yede;

    Ok(AtkinsonDecomposition {
        epsilon,
        total,
        within,
        between,
        subgroups,
    })
}
