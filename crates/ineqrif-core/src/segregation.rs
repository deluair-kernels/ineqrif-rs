//! Spatial segregation indices: Duncan Dissimilarity (2-group & multi-group),
//! Gorard Segregation Index, Theil Information Theory / Entropy Index H (with zero-clone
//! exact hierarchical spatial decomposition), White/Reardon-Firebaugh Mutual Information M,
//! Lieberson Exposure/Isolation/Interaction, Atkinson Segregation Index, and
//! Carrington-Troske (1997) random-allocation bias correction.

use crate::rng::Rng;
use std::collections::BTreeMap;

/// Complete spatial segregation summary for `T` spatial tracts and `G >= 2` groups.
#[derive(Clone, Debug)]
pub struct SegregationReport {
    pub n_tracts: usize,
    pub n_groups: usize,
    pub total_pop: f64,
    pub group_totals: Vec<f64>,
    pub group_shares: Vec<f64>,
    /// Two-group Duncan Dissimilarity D between group 0 and group 1.
    pub duncan_d_01: f64,
    /// Gorard (2000) Segregation index for group 0 vs total population: `0.5 * sum_t |a_t/A - n_t/N|`.
    pub gorard_seg_0: f64,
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

/// Carrington-Troske (1997) random-allocation bias-corrected Duncan Dissimilarity report.
#[derive(Clone, Debug)]
pub struct CarringtonTroskeResult {
    pub d_observed: f64,
    pub d_random_mean: f64,
    /// Systematic segregation index: `(D - D*) / (1 - D*)` when `D >= D*`, else `(D - D*) / D*`.
    pub d_systematic: f64,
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

/// Carrington & Troske (1997) finite-sample bias-corrected Duncan Dissimilarity index
/// via Monte Carlo multinomial allocation preserving tract sizes `n_t = a_t + b_t`.
pub fn carrington_troske_duncan(
    group_a: &[f64],
    group_b: &[f64],
    n_sims: usize,
    seed: u64,
) -> Result<CarringtonTroskeResult, String> {
    let d_obs = duncan_dissimilarity(group_a, group_b)?;
    let sum_a: f64 = group_a.iter().sum();
    let sum_b: f64 = group_b.iter().sum();
    let tot = sum_a + sum_b;
    let p_a = sum_a / tot;
    let reps = n_sims.max(10);
    let mut rng = Rng::from_seed(seed);
    let mut d_sum = 0.0;

    for _ in 0..reps {
        let mut sim_a = vec![0.0; group_a.len()];
        let mut sim_b = vec![0.0; group_a.len()];
        let mut sa = 0.0;
        let mut sb = 0.0;
        for t in 0..group_a.len() {
            let nt = (group_a[t] + group_b[t]).round().max(0.0);
            let a_draw = if nt <= 40.0 {
                let mut k = 0.0;
                for _ in 0..(nt as usize) {
                    if rng.gen_f64() < p_a {
                        k += 1.0;
                    }
                }
                k
            } else {
                // Normal approximation for large tract counts.
                let mean = nt * p_a;
                let sd = (nt * p_a * (1.0 - p_a)).sqrt();
                (mean + sd * rng.gen_normal()).round().clamp(0.0, nt)
            };
            let b_draw = nt - a_draw;
            sim_a[t] = a_draw;
            sim_b[t] = b_draw;
            sa += a_draw;
            sb += b_draw;
        }
        if sa > 0.0 && sb > 0.0 {
            let inv_a = 1.0 / sa;
            let inv_b = 1.0 / sb;
            let mut acc = 0.0;
            for t in 0..sim_a.len() {
                acc += (sim_a[t] * inv_a - sim_b[t] * inv_b).abs();
            }
            d_sum += 0.5 * acc;
        }
    }
    let d_star = d_sum / (reps as f64);
    let d_sys = if d_obs >= d_star {
        if (1.0 - d_star).abs() > 1e-12 {
            (d_obs - d_star) / (1.0 - d_star)
        } else {
            0.0
        }
    } else if d_star > 1e-12 {
        (d_obs - d_star) / d_star
    } else {
        0.0
    };
    Ok(CarringtonTroskeResult {
        d_observed: d_obs,
        d_random_mean: d_star,
        d_systematic: d_sys,
    })
}

/// Computes the complete spatial segregation suite given a `T x G` count matrix
/// `counts[t][g]` (population of group `g` in tract `t`) and Atkinson shape parameter
/// `atkinson_delta` in `(0, 1)`.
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

    let gorard_seg_0 = if group_totals[0] > 0.0 {
        let inv0 = 1.0 / group_totals[0];
        let inv_tot = 1.0 / total_pop;
        0.5 * counts
            .iter()
            .enumerate()
            .map(|(t, r)| (r[0] * inv0 - tract_totals[t] * inv_tot).abs())
            .sum::<f64>()
    } else {
        f64::NAN
    };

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
        gorard_seg_0,
        multigroup_d,
        city_entropy,
        theil_h,
        mutual_info_m,
        exposure_matrix,
        atkinson_delta,
        atkinson_seg_01,
    })
}

/// Zero-clone single-pass exact hierarchical spatial decomposition of Theil's H and
/// Mutual Information M across tracts nested in `region_ids`.
pub fn hierarchical_theil_decomposition(
    counts: &[Vec<f64>],
    region_ids: &[u64],
) -> Result<HierarchicalTheilDecomp, String> {
    let n_tracts = counts.len();
    if n_tracts == 0 || region_ids.len() != n_tracts {
        return Err("counts and region_ids must be non-empty and equal length".into());
    }
    let n_groups = counts[0].len();
    if n_groups < 2 {
        return Err("segregation requires at least 2 groups".into());
    }

    // Compact region IDs in sorted order without BTreeMap lookups in the hot loop.
    let max_rid = region_ids.iter().copied().max().unwrap_or(0);
    let (reg_ids_sorted, reg_of): (Vec<u64>, Vec<usize>) = if max_rid < 65_536 {
        let mut seen = vec![usize::MAX; (max_rid as usize) + 1];
        for &rid in region_ids {
            seen[rid as usize] = 0;
        }
        let mut ids = Vec::new();
        for (rid, slot) in seen.iter_mut().enumerate() {
            if *slot == 0 {
                *slot = ids.len();
                ids.push(rid as u64);
            }
        }
        let mapped: Vec<usize> = region_ids.iter().map(|&rid| seen[rid as usize]).collect();
        (ids, mapped)
    } else {
        let mut reg_map: BTreeMap<u64, usize> = BTreeMap::new();
        for &rid in region_ids {
            reg_map.entry(rid).or_insert(0);
        }
        let mut ids = Vec::with_capacity(reg_map.len());
        for (idx, (&rid, slot)) in reg_map.iter_mut().enumerate() {
            *slot = idx;
            ids.push(rid);
        }
        let mapped: Vec<usize> = region_ids.iter().map(|&rid| reg_map[&rid]).collect();
        (ids, mapped)
    };
    let r_cnt = reg_ids_sorted.len();

    let threads = if r_cnt <= 256 && n_tracts >= 32_768 {
        crate::linalg::default_threads(n_tracts, 12_500)
    } else {
        1
    };

    let (total_group, total_pop, total_w_tract_e, reg_tracts, reg_pop, reg_group, reg_w_tract_e) =
        if threads <= 1 {
            let mut tg = vec![0.0; n_groups];
            let mut tp = 0.0;
            let mut twe = 0.0;
            let mut rt = vec![0usize; r_cnt];
            let mut rp = vec![0.0; r_cnt];
            let mut rg = vec![0.0; r_cnt * n_groups];
            let mut rwe = vec![0.0; r_cnt];
            for t in 0..n_tracts {
                let row = &counts[t];
                if row.len() != n_groups {
                    return Err("all tracts must have the same number of groups".into());
                }
                let r = reg_of[t];
                let mut nt = 0.0;
                for g in 0..n_groups {
                    let c = row[g];
                    if c < 0.0 {
                        return Err("tract group counts must be non-negative".into());
                    }
                    nt += c;
                    tg[g] += c;
                    rg[r * n_groups + g] += c;
                }
                rt[r] += 1;
                rp[r] += nt;
                tp += nt;
                if nt > 0.0 {
                    let inv_nt = 1.0 / nt;
                    let mut et = 0.0;
                    for g in 0..n_groups {
                        let p = row[g] * inv_nt;
                        if p > 0.0 {
                            et -= p * p.ln();
                        }
                    }
                    let w_et = nt * et;
                    twe += w_et;
                    rwe[r] += w_et;
                }
            }
            (tg, tp, twe, rt, rp, rg, rwe)
        } else {
            let chunk = (n_tracts + threads - 1) / threads;
            let parts: Vec<Result<(Vec<f64>, f64, f64, Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>), String>> =
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(threads);
                    for tid in 0..threads {
                        let lo = tid * chunk;
                        let hi = ((tid + 1) * chunk).min(n_tracts);
                        if lo >= hi {
                            continue;
                        }
                        let c_sl = &counts[lo..hi];
                        let r_sl = &reg_of[lo..hi];
                        handles.push(s.spawn(move || {
                            let mut tg = vec![0.0; n_groups];
                            let mut tp = 0.0;
                            let mut twe = 0.0;
                            let mut rt = vec![0usize; r_cnt];
                            let mut rp = vec![0.0; r_cnt];
                            let mut rg = vec![0.0; r_cnt * n_groups];
                            let mut rwe = vec![0.0; r_cnt];
                            for i in 0..c_sl.len() {
                                let row = &c_sl[i];
                                if row.len() != n_groups {
                                    return Err("all tracts must have the same number of groups".into());
                                }
                                let r = r_sl[i];
                                let mut nt = 0.0;
                                for g in 0..n_groups {
                                    let c = row[g];
                                    if c < 0.0 {
                                        return Err("tract group counts must be non-negative".into());
                                    }
                                    nt += c;
                                    tg[g] += c;
                                    rg[r * n_groups + g] += c;
                                }
                                rt[r] += 1;
                                rp[r] += nt;
                                tp += nt;
                                if nt > 0.0 {
                                    let inv_nt = 1.0 / nt;
                                    let mut et = 0.0;
                                    for g in 0..n_groups {
                                        let p = row[g] * inv_nt;
                                        if p > 0.0 {
                                            et -= p * p.ln();
                                        }
                                    }
                                    let w_et = nt * et;
                                    twe += w_et;
                                    rwe[r] += w_et;
                                }
                            }
                            Ok((tg, tp, twe, rt, rp, rg, rwe))
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
            let mut tg = vec![0.0; n_groups];
            let mut tp = 0.0;
            let mut twe = 0.0;
            let mut rt = vec![0usize; r_cnt];
            let mut rp = vec![0.0; r_cnt];
            let mut rg = vec![0.0; r_cnt * n_groups];
            let mut rwe = vec![0.0; r_cnt];
            for res in parts {
                let (ptg, ptp, ptwe, prt, prp, prg, prwe) = res?;
                tp += ptp;
                twe += ptwe;
                for g in 0..n_groups {
                    tg[g] += ptg[g];
                }
                for r in 0..r_cnt {
                    rt[r] += prt[r];
                    rp[r] += prp[r];
                    rwe[r] += prwe[r];
                }
                for idx in 0..(r_cnt * n_groups) {
                    rg[idx] += prg[idx];
                }
            }
            (tg, tp, twe, rt, rp, rg, rwe)
        };

    if total_pop <= 0.0 {
        return Err("total population must be positive".into());
    }

    let inv_tot = 1.0 / total_pop;
    let mut city_entropy = 0.0;
    for g in 0..n_groups {
        let p = total_group[g] * inv_tot;
        if p > 0.0 {
            city_entropy -= p * p.ln();
        }
    }
    let total_m = (city_entropy - total_w_tract_e * inv_tot).max(0.0);
    let total_h = if city_entropy > 0.0 {
        total_m / city_entropy
    } else {
        0.0
    };

    let mut regions = Vec::with_capacity(r_cnt);
    let mut within_m = 0.0;
    let mut within_h_weighted = 0.0;
    let mut weighted_reg_e = 0.0;

    for r in 0..r_cnt {
        let rpop = reg_pop[r];
        let pop_share = rpop * inv_tot;
        let mut r_ent = 0.0;
        if rpop > 0.0 {
            let inv_r = 1.0 / rpop;
            for g in 0..n_groups {
                let p = reg_group[r * n_groups + g] * inv_r;
                if p > 0.0 {
                    r_ent -= p * p.ln();
                }
            }
        }
        weighted_reg_e += rpop * r_ent;
        let r_within_m = if rpop > 0.0 {
            (r_ent - reg_w_tract_e[r] / rpop).max(0.0)
        } else {
            0.0
        };
        let r_within_h = if r_ent > 0.0 { r_within_m / r_ent } else { 0.0 };

        within_m += pop_share * r_within_m;
        if city_entropy > 0.0 {
            within_h_weighted += (pop_share * r_ent / city_entropy) * r_within_h;
        }

        regions.push(RegionSegregation {
            region_id: reg_ids_sorted[r],
            n_tracts: reg_tracts[r],
            pop: rpop,
            pop_share,
            entropy: r_ent,
            within_h: r_within_h,
            within_m: r_within_m,
        });
    }

    let between_m = (city_entropy - weighted_reg_e * inv_tot).max(0.0);
    let between_h = if city_entropy > 0.0 {
        between_m / city_entropy
    } else {
        0.0
    };

    Ok(HierarchicalTheilDecomp {
        total_h,
        between_h,
        within_h: within_h_weighted,
        total_m,
        between_m,
        within_m,
        regions,
    })
}
