//! Spatial segregation indices: Duncan Dissimilarity (2-group & multi-group),
//! Theil Information Theory / Entropy Index H (with exact hierarchical spatial decomposition),
//! White/Reardon-Firebaugh Mutual Information M, Lieberson Exposure/Isolation/Interaction,
//! and Atkinson Segregation Index.

use std::collections::BTreeMap;

/// Complete spatial segregation summary for `T` spatial tracts and `G >= 2` groups.
#[derive(Clone, Debug)]
pub struct SegregationReport {
    pub n_tracts: usize,
    pub n_groups: usize,
    pub total_pop: f64,
    pub group_totals: Vec<f64>,
    pub group_shares: Vec<f64>,
    /// Two-group Duncan Dissimilarity D between group 0 and group 1 (None if G < 2).
    pub duncan_d_01: f64,
    /// Multi-group generalized Dissimilarity index (Sakoda 1981 / Morgan-Norbury).
    pub multigroup_d: f64,
    /// Citywide Shannon entropy E = -sum_g pi_g ln(pi_g).
    pub city_entropy: f64,
    /// Theil Information Theory Index H in [0, 1].
    pub theil_h: f64,
    /// Mutual Information Index M = E * H (exact additive spatial/group decomposability).
    pub mutual_info_m: f64,
    /// Exposure matrix P*[a][b] = sum_t (n_{t,a} / N_a) * (n_{t,b} / n_t).
    /// Diagonal P*[a][a] is Lieberson's Isolation index; off-diagonal is Interaction.
    pub exposure_matrix: Vec<Vec<f64>>,
    /// Two-group Atkinson segregation index (group 0 vs group 1) at `atkinson_delta`.
    pub atkinson_delta: f64,
    pub atkinson_seg_01: f64,
}

/// Exact hierarchical spatial decomposition of Theil's H and Mutual Information M
/// across tracts nested within macro-regions (e.g. tracts -> counties / MSAs):
///   `total_m == between_m + within_m`
///   `total_h == between_h + sum_r (N_r * E_r / (N * E)) * H_within_r`
#[derive(Clone, Debug)]
pub struct HierarchicalTheilDecomp {
    pub total_h: f64,
    pub between_h: f64,
    pub within_h: f64,
    pub total_m: f64,
    pub between_m: f64,
    pub within_m: f64,
    pub regions: Vec<RegionSegregation>,
}

#[derive(Clone, Debug)]
pub struct RegionSegregation {
    pub region_id: u64,
    pub n_tracts: usize,
    pub pop: f64,
    pub pop_share: f64,
    pub entropy: f64,
    pub within_h: f64,
    pub within_m: f64,
}

#[inline]
fn shannon_entropy(shares: &[f64]) -> f64 {
    let mut e = 0.0;
    for &p in shares {
        if p > 0.0 {
            e -= p * p.ln();
        }
    }
    e
}

/// Computes Duncan's two-group Dissimilarity Index `D = 0.5 * sum_t |a_t/A - b_t/B|`.
pub fn duncan_dissimilarity(group_a: &[f64], group_b: &[f64]) -> Result<f64, String> {
    if group_a.is_empty() || group_a.len() != group_b.len() {
        return Err("group_a and group_b must be non-empty and equal length".into());
    }
    let sum_a: f64 = group_a.iter().sum();
    let sum_b: f64 = group_b.iter().sum();
    if sum_a <= 0.0 || sum_b <= 0.0 {
        return Err("both groups must have positive total population".into());
    }
    let inv_a = 1.0 / sum_a;
    let inv_b = 1.0 / sum_b;
    let mut acc = 0.0;
    for i in 0..group_a.len() {
        acc += (group_a[i] * inv_a - group_b[i] * inv_b).abs();
    }
    Ok(0.5 * acc)
}

/// Computes the complete spatial segregation suite given a `T x G` count matrix
/// `counts[t][g]` (population of group `g` in tract `t`) and Atkinson shape parameter
/// `atkinson_delta` in `(0, 1)` (typically `0.5` symmetric, `0.1` bottom-sensitive, `0.9` top-sensitive).
pub fn segregation_summary(
    counts: &[Vec<f64>],
    atkinson_delta: f64,
) -> Result<SegregationReport, String> {
    let n_tracts = counts.len();
    if n_tracts == 0 {
        return Err("counts must contain at least one tract".into());
    }
    let n_groups = counts[0].len();
    if n_groups < 2 {
        return Err("segregation requires at least 2 groups".into());
    }
    if !(0.0 < atkinson_delta && atkinson_delta < 1.0) {
        return Err("atkinson_delta must be strictly in (0, 1)".into());
    }

    let mut group_totals = vec![0.0; n_groups];
    let mut tract_totals = vec![0.0; n_tracts];
    let mut total_pop = 0.0;

    for (t, row) in counts.iter().enumerate() {
        if row.len() != n_groups {
            return Err("all tracts must have the same number of groups".into());
        }
        let mut nt = 0.0;
        for (g, &c) in row.iter().enumerate() {
            if c < 0.0 {
                return Err("tract group counts must be non-negative".into());
            }
            group_totals[g] += c;
            nt += c;
        }
        tract_totals[t] = nt;
        total_pop += nt;
    }

    if total_pop <= 0.0 {
        return Err("total population must be positive".into());
    }

    let group_shares: Vec<f64> = group_totals.iter().map(|&gt| gt / total_pop).collect();
    let city_entropy = shannon_entropy(&group_shares);

    // Two-group Duncan D (group 0 vs group 1).
    let duncan_d_01 = if group_totals[0] > 0.0 && group_totals[1] > 0.0 {
        let inv0 = 1.0 / group_totals[0];
        let inv1 = 1.0 / group_totals[1];
        0.5 * counts
            .iter()
            .map(|r| (r[0] * inv0 - r[1] * inv1).abs())
            .sum::<f64>()
    } else {
        f64::NAN
    };

    // Multi-group Dissimilarity D_M, Theil H, Mutual Information M, and Exposure Matrix P*.
    let interaction_denom: f64 = group_shares.iter().map(|&pi| pi * (1.0 - pi)).sum();
    let mut dm_num = 0.0;
    let mut weighted_tract_entropy = 0.0;
    let mut exposure_matrix = vec![vec![0.0; n_groups]; n_groups];
    let mut local_shares = vec![0.0; n_groups];

    for t in 0..n_tracts {
        let nt = tract_totals[t];
        if nt <= 0.0 {
            continue;
        }
        let inv_nt = 1.0 / nt;
        for g in 0..n_groups {
            let p_tg = counts[t][g] * inv_nt;
            local_shares[g] = p_tg;
            dm_num += nt * (p_tg - group_shares[g]).abs();
        }
        let et = shannon_entropy(&local_shares);
        weighted_tract_entropy += nt * et;

        for a in 0..n_groups {
            if group_totals[a] <= 0.0 || counts[t][a] == 0.0 {
                continue;
            }
            let w_ta = counts[t][a] / group_totals[a];
            for b in 0..n_groups {
                exposure_matrix[a][b] += w_ta * local_shares[b];
            }
        }
    }

    let multigroup_d = if interaction_denom > 0.0 {
        dm_num / (2.0 * total_pop * interaction_denom)
    } else {
        0.0
    };
    let mutual_info_m = (city_entropy - weighted_tract_entropy / total_pop).max(0.0);
    let theil_h = if city_entropy > 0.0 {
        mutual_info_m / city_entropy
    } else {
        0.0
    };

    // James-Taeuber / Massey-Denton two-group Atkinson segregation index (group 0 vs group 1):
    // A(delta) = 1 - [P / (1 - P)] * | (1 / (P * T_01)) * sum_t (1 - p_t)^(1 - delta) * p_t^delta * t_01 |^(1 / (1 - delta))
    let t01_tot = group_totals[0] + group_totals[1];
    let atkinson_seg_01 = if group_totals[0] > 0.0 && group_totals[1] > 0.0 {
        let big_p = group_totals[0] / t01_tot;
        let mut s = 0.0;
        for row in counts {
            let nt01 = row[0] + row[1];
            if nt01 <= 0.0 {
                continue;
            }
            let pt = row[0] / nt01;
            if pt > 0.0 && pt < 1.0 {
                s += (1.0 - pt).powf(1.0 - atkinson_delta) * pt.powf(atkinson_delta) * nt01;
            }
        }
        let inner = s / (big_p * t01_tot);
        1.0 - (big_p / (1.0 - big_p)) * inner.powf(1.0 / (1.0 - atkinson_delta))
    } else {
        f64::NAN
    };

    Ok(SegregationReport {
        n_tracts,
        n_groups,
        total_pop,
        group_totals,
        group_shares,
        duncan_d_01,
        multigroup_d,
        city_entropy,
        theil_h,
        mutual_info_m,
        exposure_matrix,
        atkinson_delta,
        atkinson_seg_01,
    })
}

/// Exact hierarchical spatial decomposition of Theil's H and Mutual Information M across
/// tracts nested in `region_ids`.
pub fn hierarchical_theil_decomposition(
    counts: &[Vec<f64>],
    region_ids: &[u64],
) -> Result<HierarchicalTheilDecomp, String> {
    let n_tracts = counts.len();
    if n_tracts == 0 || region_ids.len() != n_tracts {
        return Err("counts and region_ids must be non-empty and equal length".into());
    }
    let n_groups = counts[0].len();
    let total_rep = segregation_summary(counts, 0.5)?;

    let mut reg_map: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (t, &rid) in region_ids.iter().enumerate() {
        reg_map.entry(rid).or_default().push(t);
    }

    // Macro-level counts (one row per region) give exact between-region segregation.
    let mut reg_counts = Vec::with_capacity(reg_map.len());
    let mut regions = Vec::with_capacity(reg_map.len());
    let mut within_m = 0.0;
    let mut within_h_weighted = 0.0;

    for (rid, tract_indices) in reg_map {
        let mut r_sum = vec![0.0; n_groups];
        let mut sub_counts = Vec::with_capacity(tract_indices.len());
        for &t in &tract_indices {
            for g in 0..n_groups {
                r_sum[g] += counts[t][g];
            }
            sub_counts.push(counts[t].clone());
        }
        let r_pop: f64 = r_sum.iter().sum();
        let r_rep = segregation_summary(&sub_counts, 0.5)?;
        let pop_share = r_pop / total_rep.total_pop;

        within_m += pop_share * r_rep.mutual_info_m;
        if total_rep.city_entropy > 0.0 {
            within_h_weighted +=
                (pop_share * r_rep.city_entropy / total_rep.city_entropy) * r_rep.theil_h;
        }

        regions.push(RegionSegregation {
            region_id: rid,
            n_tracts: tract_indices.len(),
            pop: r_pop,
            pop_share,
            entropy: r_rep.city_entropy,
            within_h: r_rep.theil_h,
            within_m: r_rep.mutual_info_m,
        });
        reg_counts.push(r_sum);
    }

    let between_rep = segregation_summary(&reg_counts, 0.5)?;

    Ok(HierarchicalTheilDecomp {
        total_h: total_rep.theil_h,
        between_h: between_rep.theil_h,
        within_h: within_h_weighted,
        total_m: total_rep.mutual_info_m,
        between_m: between_rep.mutual_info_m,
        within_m,
        regions,
    })
}
