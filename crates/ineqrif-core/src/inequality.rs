//! Survey-weighted inequality indices, exact Shorrocks GE(alpha) & Atkinson subgroup
//! decompositions, Lorenz/Palma/top-income shares, and weighted Pareto Hill tail estimation.

use crate::simd::{gini_core_sorted, weighted_moments};
use crate::sort::{sort_yw, weighted_quantiles_sorted};
use std::collections::BTreeMap;

/// Comprehensive survey-weighted inequality summary matching Stata `ineqdeco` / R `dineq`.
#[derive(Clone, Debug)]
pub struct InequalityReport {
    pub n_obs: usize,
    pub total_weight: f64,
    pub mean: f64,
    pub std_dev: f64,
    pub gini: f64,
    pub theil_l: f64,       // GE(0), Mean Log Deviation
    pub theil_t: f64,       // GE(1)
    pub ge2: f64,           // GE(2) = 0.5 * CV^2
    pub atkinson_05: f64,   // A(0.5)
    pub atkinson_10: f64,   // A(1.0)
    pub atkinson_20: f64,   // A(2.0)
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
    // sum_wy_mid / W^2 = sum_i p_i y_i F_i; G = (2 / mu) * (sum_wy_mid / W^2) - 1.
    Ok((2.0 * sum_wy_mid) / (mu * total_w * total_w) - 1.0)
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
        // GE(0) = Theil L = MLD = (1/W) sum w_i ln(mu / y_i)
        let mut s = 0.0;
        for i in 0..y.len() {
            if y[i] <= 0.0 {
                return Err("GE(0) / Theil L requires strictly positive y".into());
            }
            s += w[i] * (mu / y[i]).ln();
        }
        Ok(s / total_w)
    } else if (alpha - 1.0).abs() < 1e-12 {
        // GE(1) = Theil T = (1/W) sum w_i (y_i / mu) ln(y_i / mu)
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
        // Fast path using NEON moments: GE(2) = 0.5 * (E[y^2] / mu^2 - 1)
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
        // Binary search for first element strictly greater than u.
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

/// Computes the complete survey-weighted inequality suite in a minimal number of passes
/// (single 11-bit LSD radix sort + NEON Gini/moments kernels).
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

    // Single fused pass over sorted positive data for GE(0), GE(1), GE(2), A(0.5), A(1), A(2), var.
    let mut sum_wyy = 0.0;
    let mut sum_ge0 = 0.0;
    let mut sum_ge1 = 0.0;
    let mut sum_a05 = 0.0;
    let mut sum_a20 = 0.0;
    let mut all_pos = true;

    for i in 0..n {
        let yi = ys[i];
        let wi = ws[i];
        sum_wyy += wi * yi * yi;
        if yi <= 0.0 {
            all_pos = false;
        } else {
            let r = yi * inv_mu;
            let lnr = r.ln();
            sum_ge0 -= wi * lnr; // w * ln(mu / y)
            sum_ge1 += wi * r * lnr;
            sum_a05 += wi * r.sqrt();
            sum_a20 += wi / r;
        }
    }

    let var = (sum_wyy / total_w - mu * mu).max(0.0);
    let std_dev = var.sqrt();
    let ge2 = 0.5 * (sum_wyy / total_w * inv_mu * inv_mu - 1.0);
    let (theil_l, theil_t, atkinson_05, atkinson_10, atkinson_20) = if all_pos {
        let tl = sum_ge0 / total_w;
        let tt = sum_ge1 / total_w;
        let a05 = 1.0 - (sum_a05 / total_w).powi(2);
        let a10 = 1.0 - (-tl).exp(); // exact identity: A(1) = 1 - exp(-GE(0))
        let a20 = 1.0 - total_w / sum_a20;
        (tl, tt, a05, a10, a20)
    } else {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN)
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
        total_weight: total_w,
        mean: mu,
        std_dev,
        gini,
        theil_l,
        theil_t,
        ge2,
        atkinson_05,
        atkinson_10,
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
/// Satisfies `total == within + between` to floating-point precision.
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

    // Zero-copy two-pass subgroup accumulation indexed by sorted group_id.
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

    let mut g_acc = vec![0.0; k];
    let is_a0 = alpha.abs() < 1e-12;
    let is_a1 = (alpha - 1.0).abs() < 1e-12;
    let is_a2 = (alpha - 2.0).abs() < 1e-12;

    if is_a0 {
        for i in 0..n {
            let g = g_idx[i];
            g_acc[g] -= w[i] * (y[i] * g_inv_mu[g]).ln();
        }
    } else if is_a1 {
        for i in 0..n {
            let g = g_idx[i];
            let r = y[i] * g_inv_mu[g];
            g_acc[g] += w[i] * r * r.ln();
        }
    } else if is_a2 {
        for i in 0..n {
            let g = g_idx[i];
            let r = y[i] * g_inv_mu[g];
            g_acc[g] += w[i] * (r * r - 1.0);
        }
    } else {
        for i in 0..n {
            let g = g_idx[i];
            let r = y[i] * g_inv_mu[g];
            g_acc[g] += w[i] * (r.powf(alpha) - 1.0);
        }
    }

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

    // Exact Shorrocks identity: total == within + between (verified against weighted_ge in tests).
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
