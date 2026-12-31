//! Chetty, Hendren, Kline, and Saez (2014, QJE) Intergenerational Mobility Suite:
//! parallel weighted national tie-averaged percentile ranks, rank-rank slope (beta),
//! absolute upward mobility (r_25, r_75) with exact HC1/cluster delta-method SEs,
//! IGE, QxQ transition matrices, Shorrocks mobility index, conditional rank-rank mobility,
//! binned rank-rank curves, and regional/CZ mobility profiles.

use crate::linalg::{ColMatrix, VcovType, WlsResult, wls_fit};
use crate::simd::weighted_rank_stats;
use crate::sort::weighted_mid_ranks;
use std::collections::{BTreeMap, HashMap};

/// Complete Chetty et al. (2014) intergenerational mobility report.
#[derive(Clone, Debug)]
pub struct MobilityReport {
    pub n_obs: usize,
    pub total_weight: f64,
    /// Rank-rank intercept (alpha): expected child rank for parents at rank 0.
    pub alpha: f64,
    pub alpha_se: f64,
    /// Rank-rank slope (beta): relative mobility (higher = lower mobility / more persistence).
    pub beta: f64,
    pub beta_se: f64,
    pub r_squared: f64,
    /// Absolute upward mobility r_25 = alpha + 25 * beta (expected child rank for p25 parents).
    pub r_25: f64,
    pub r_25_se: f64,
    /// Expected child rank for p75 parents: r_75 = alpha + 75 * beta.
    pub r_75: f64,
    pub r_75_se: f64,
    /// Intergenerational Elasticity (IGE) of log child income on log parent income (positive pairs).
    pub ige: f64,
    pub ige_se: f64,
    pub ige_n_obs: usize,
    /// Weighted `Q x Q` (default 5x5 quintile) transition matrix: `transition[j][k]` is
    /// `P(child in quantile k | parent in quantile j)`. Each row sums to 1.0.
    pub transition_matrix: Vec<Vec<f64>>,
    /// Bottom-to-top quantile probability P(child in top | parent in bottom), e.g. P_{1,5}.
    pub p_bottom_to_top: f64,
    /// Bottom persistence P_{1,1} and top persistence P_{Q,Q}.
    pub p_bottom_stay: f64,
    pub p_top_stay: f64,
    /// Shorrocks mobility index `(Q - trace(P)) / (Q - 1)`.
    pub shorrocks_mobility: f64,
}

/// Regional / Commuting Zone mobility profile estimated using national parent & child ranks.
#[derive(Clone, Debug)]
pub struct RegionalMobilityEntry {
    pub region_id: u64,
    pub n_obs: usize,
    pub total_weight: f64,
    pub alpha: f64,
    pub beta: f64,
    pub beta_se: f64,
    pub r_25: f64,
    pub r_25_se: f64,
    pub r_75: f64,
    pub p_bottom_to_top: f64,
}

/// Single bin along the Chetty et al. (2014) binned percentile rank-rank curve.
#[derive(Clone, Debug)]
pub struct RankBinPoint {
    pub bin_index: usize,
    pub n_obs: usize,
    pub mean_parent_rank: f64,
    pub mean_child_rank: f64,
    pub se_child_rank: f64,
}

/// Fast weighted bivariate OLS `y = a + b*x + e` returning `(a, b, r2, v00, v01, v11)`
/// using ARM64+NEON single-pass `weighted_rank_stats` + HC1 or CR1 cluster sandwich SEs.
fn bivariate_wls(
    x: &[f64],
    y: &[f64],
    w: &[f64],
    clusters: Option<&[u64]>,
) -> Result<(f64, f64, f64, f64, f64, f64), String> {
    let n = x.len();
    if n < 3 {
        return Err("bivariate WLS requires at least 3 observations".into());
    }
    let [sw, swx, swy, swxx, swxy, swyy] = weighted_rank_stats(x, y, w);
    if sw <= 0.0 {
        return Err("total weight must be positive".into());
    }
    let det = sw * swxx - swx * swx;
    if det.abs() <= 1e-18 * sw * swxx.max(1.0) {
        return Err("degenerate predictor variance in rank-rank regression".into());
    }

    let inv_det = 1.0 / det;
    let alpha = (swxx * swy - swx * swxy) * inv_det;
    let beta = (sw * swxy - swx * swy) * inv_det;

    let y_bar = swy / sw;
    let x_bar = swx / sw;
    let sxx = (swxx - sw * x_bar * x_bar).max(0.0);
    let syy = (swyy - sw * y_bar * y_bar).max(0.0);
    let sxy = swxy - sw * x_bar * y_bar;
    let r2 = if sxx > 0.0 && syy > 0.0 {
        (sxy * sxy / (sxx * syy)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let b00 = swxx * inv_det;
    let b01 = -swx * inv_det;
    let b11 = sw * inv_det;

    let (m00, m01, m11, scale) = match clusters {
        None => {
            let mut m00 = 0.0;
            let mut m01 = 0.0;
            let mut m11 = 0.0;
            for i in 0..n {
                let e = y[i] - (alpha + beta * x[i]);
                let we = w[i] * e;
                let we2 = we * we;
                let xi = x[i];
                m00 += we2;
                m01 += we2 * xi;
                m11 += we2 * xi * xi;
            }
            (m00, m01, m11, (n as f64) / ((n - 2) as f64))
        }
        Some(cl) => {
            let mut map: HashMap<u64, usize> = HashMap::new();
            let mut scores: Vec<[f64; 2]> = Vec::new();
            for i in 0..n {
                let cid = *map.entry(cl[i]).or_insert_with(|| {
                    scores.push([0.0, 0.0]);
                    scores.len() - 1
                });
                let e = y[i] - (alpha + beta * x[i]);
                let we = w[i] * e;
                scores[cid][0] += we;
                scores[cid][1] += we * x[i];
            }
            let g = scores.len();
            if g < 2 {
                return Err("cluster SE requires at least 2 clusters".into());
            }
            let mut m00 = 0.0;
            let mut m01 = 0.0;
            let mut m11 = 0.0;
            for [s0, s1] in scores {
                m00 += s0 * s0;
                m01 += s0 * s1;
                m11 += s1 * s1;
            }
            let scale = (g as f64 / (g - 1) as f64) * ((n - 1) as f64 / (n - 2) as f64);
            (m00, m01, m11, scale)
        }
    };

    let bm00 = b00 * m00 + b01 * m01;
    let bm01 = b00 * m01 + b01 * m11;
    let bm10 = b01 * m00 + b11 * m01;
    let bm11 = b01 * m01 + b11 * m11;

    let v00 = scale * (bm00 * b00 + bm01 * b01);
    let v01 = scale * (bm00 * b01 + bm01 * b11);
    let v11 = scale * (bm10 * b01 + bm11 * b11);

    Ok((alpha, beta, r2, v00, v01, v11))
}

/// Computes the weighted `n_quantiles x n_quantiles` transition matrix from percentile ranks
/// in `[0, 100]`.
pub fn transition_matrix_from_ranks(
    parent_ranks: &[f64],
    child_ranks: &[f64],
    w: &[f64],
    n_quantiles: usize,
) -> Vec<Vec<f64>> {
    let q = n_quantiles.max(2);
    let mut mat = vec![vec![0.0; q]; q];
    let mut row_w = vec![0.0; q];
    let scale = (q as f64) / 100.0;

    for i in 0..parent_ranks.len() {
        let pj = ((parent_ranks[i] * scale).floor() as isize).clamp(0, (q - 1) as isize) as usize;
        let ck = ((child_ranks[i] * scale).floor() as isize).clamp(0, (q - 1) as isize) as usize;
        let wi = w[i];
        mat[pj][ck] += wi;
        row_w[pj] += wi;
    }

    for j in 0..q {
        if row_w[j] > 0.0 {
            let inv = 1.0 / row_w[j];
            for k in 0..q {
                mat[j][k] *= inv;
            }
        }
    }
    mat
}

fn compute_ige(
    parent_income: &[f64],
    child_income: &[f64],
    w: &[f64],
    clusters: Option<&[u64]>,
) -> (f64, f64, usize) {
    let n = parent_income.len();
    let mut lx = Vec::with_capacity(n);
    let mut ly = Vec::with_capacity(n);
    let mut lw = Vec::with_capacity(n);
    let mut lcl = clusters.map(|_| Vec::with_capacity(n));
    for i in 0..n {
        if parent_income[i] > 0.0 && child_income[i] > 0.0 && w[i] > 0.0 {
            lx.push(parent_income[i].ln());
            ly.push(child_income[i].ln());
            lw.push(w[i]);
            if let (Some(dst), Some(src)) = (&mut lcl, clusters) {
                dst.push(src[i]);
            }
        }
    }
    let ige_n_obs = lx.len();
    let (ige, ige_se) = if ige_n_obs >= 3 {
        match bivariate_wls(&lx, &ly, &lw, lcl.as_deref()) {
            Ok((_, b, _, _, _, vb)) => (b, vb.max(0.0).sqrt()),
            Err(_) => (f64::NAN, f64::NAN),
        }
    } else {
        (f64::NAN, f64::NAN)
    };
    (ige, ige_se, ige_n_obs)
}

/// Runs the full Chetty et al. (2014) intergenerational mobility suite.
/// Parallelizes parent ranking, child ranking, and IGE estimation concurrently via
/// `std::thread::scope` for `n >= 16,384`.
pub fn intergenerational_mobility(
    parent_income: &[f64],
    child_income: &[f64],
    w: &[f64],
    clusters: Option<&[u64]>,
    n_quantiles: usize,
) -> Result<MobilityReport, String> {
    let n = parent_income.len();
    if n < 3 || child_income.len() != n || w.len() != n {
        return Err("parent_income, child_income, and w must have matching length >= 3".into());
    }

    let (parent_ranks, child_ranks, (ige, ige_se, ige_n_obs)) = if n >= 16_384 {
        std::thread::scope(|s| {
            let hp = s.spawn(|| weighted_mid_ranks(parent_income, w, 100.0));
            let hc = s.spawn(|| weighted_mid_ranks(child_income, w, 100.0));
            let hi = s.spawn(|| compute_ige(parent_income, child_income, w, clusters));
            (hp.join().unwrap(), hc.join().unwrap(), hi.join().unwrap())
        })
    } else {
        (
            weighted_mid_ranks(parent_income, w, 100.0),
            weighted_mid_ranks(child_income, w, 100.0),
            compute_ige(parent_income, child_income, w, clusters),
        )
    };

    let total_weight: f64 = w.iter().sum();

    let (alpha, beta, r_squared, v00, v01, v11) =
        bivariate_wls(&parent_ranks, &child_ranks, w, clusters)?;
    let alpha_se = v00.max(0.0).sqrt();
    let beta_se = v11.max(0.0).sqrt();

    let r_25 = alpha + 25.0 * beta;
    let r_25_se = (v00 + 50.0 * v01 + 625.0 * v11).max(0.0).sqrt();
    let r_75 = alpha + 75.0 * beta;
    let r_75_se = (v00 + 150.0 * v01 + 5625.0 * v11).max(0.0).sqrt();

    let q = n_quantiles.max(2);
    let transition_matrix = transition_matrix_from_ranks(&parent_ranks, &child_ranks, w, q);
    let p_bottom_to_top = transition_matrix[0][q - 1];
    let p_bottom_stay = transition_matrix[0][0];
    let p_top_stay = transition_matrix[q - 1][q - 1];
    let trace: f64 = (0..q).map(|j| transition_matrix[j][j]).sum();
    let shorrocks_mobility = (q as f64 - trace) / ((q - 1) as f64);

    Ok(MobilityReport {
        n_obs: n,
        total_weight,
        alpha,
        alpha_se,
        beta,
        beta_se,
        r_squared,
        r_25,
        r_25_se,
        r_75,
        r_75_se,
        ige,
        ige_se,
        ige_n_obs,
        transition_matrix,
        p_bottom_to_top,
        p_bottom_stay,
        p_top_stay,
        shorrocks_mobility,
    })
}

/// Computes a nonparametric binned rank-rank curve (e.g. `n_bins = 20` ventiles or `100`
/// percentiles) showing mean child rank and SE within each parent percentile bin.
pub fn rank_rank_curve(
    parent_income: &[f64],
    child_income: &[f64],
    w: &[f64],
    n_bins: usize,
) -> Result<Vec<RankBinPoint>, String> {
    let n = parent_income.len();
    if n < 3 || child_income.len() != n || w.len() != n {
        return Err("mismatched array lengths in rank_rank_curve".into());
    }
    let b_cnt = n_bins.clamp(2, 100);
    let pr = weighted_mid_ranks(parent_income, w, 100.0);
    let cr = weighted_mid_ranks(child_income, w, 100.0);
    let scale = (b_cnt as f64) / 100.0;

    let mut cnt = vec![0usize; b_cnt];
    let mut sw = vec![0.0; b_cnt];
    let mut sw2 = vec![0.0; b_cnt];
    let mut swp = vec![0.0; b_cnt];
    let mut swc = vec![0.0; b_cnt];
    let mut swc2 = vec![0.0; b_cnt];

    for i in 0..n {
        let b = ((pr[i] * scale).floor() as isize).clamp(0, (b_cnt - 1) as isize) as usize;
        let wi = w[i];
        cnt[b] += 1;
        sw[b] += wi;
        sw2[b] += wi * wi;
        swp[b] += wi * pr[i];
        swc[b] += wi * cr[i];
        swc2[b] += wi * cr[i] * cr[i];
    }

    let mut out = Vec::with_capacity(b_cnt);
    for b in 0..b_cnt {
        if cnt[b] == 0 || sw[b] <= 0.0 {
            continue;
        }
        let mp = swp[b] / sw[b];
        let mc = swc[b] / sw[b];
        let var_c = (swc2[b] / sw[b] - mc * mc).max(0.0);
        let n_eff = (sw[b] * sw[b]) / sw2[b].max(1e-18);
        let se = if n_eff > 1.0 {
            (var_c / (n_eff - 1.0)).sqrt()
        } else {
            0.0
        };
        out.push(RankBinPoint {
            bin_index: b,
            n_obs: cnt[b],
            mean_parent_rank: mp,
            mean_child_rank: mc,
            se_child_rank: se,
        });
    }
    Ok(out)
}

/// Conditional rank-rank regression `child_rank = alpha + beta * parent_rank + gamma' X + e`
/// using national weighted mid-ranks and full `VcovType` inference (HC0–HC3 / CR1 / CR3).
pub fn conditional_mobility(
    parent_income: &[f64],
    child_income: &[f64],
    controls: &ColMatrix,
    w: &[f64],
    vcov_type: VcovType<'_>,
) -> Result<WlsResult, String> {
    let n = parent_income.len();
    if n < 3 || child_income.len() != n || controls.nrows != n || w.len() != n {
        return Err("mismatched dimensions in conditional_mobility".into());
    }
    let pr = weighted_mid_ranks(parent_income, w, 100.0);
    let cr = weighted_mid_ranks(child_income, w, 100.0);
    let mut cols = Vec::with_capacity(controls.ncols() + 2);
    cols.push(vec![1.0; n]);
    cols.push(pr);
    for c in &controls.cols {
        cols.push(c.clone());
    }
    let x_mat = ColMatrix::from_cols(cols);
    wls_fit(&x_mat, &cr, w, vcov_type, 0)
}

/// Computes regional / Commuting-Zone mobility profiles using **national** parent and child
/// percentile ranks (exact Chetty et al. 2014 / Opportunity Insights methodology).
pub fn regional_mobility(
    parent_income: &[f64],
    child_income: &[f64],
    w: &[f64],
    region_ids: &[u64],
) -> Result<Vec<RegionalMobilityEntry>, String> {
    let n = parent_income.len();
    if n < 3 || child_income.len() != n || w.len() != n || region_ids.len() != n {
        return Err("mismatched array lengths in regional_mobility".into());
    }
    let (nat_parent_ranks, nat_child_ranks) = if n >= 16_384 {
        std::thread::scope(|s| {
            let hp = s.spawn(|| weighted_mid_ranks(parent_income, w, 100.0));
            let hc = s.spawn(|| weighted_mid_ranks(child_income, w, 100.0));
            (hp.join().unwrap(), hc.join().unwrap())
        })
    } else {
        (
            weighted_mid_ranks(parent_income, w, 100.0),
            weighted_mid_ranks(child_income, w, 100.0),
        )
    };

    let mut groups: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (i, &rid) in region_ids.iter().enumerate() {
        groups.entry(rid).or_default().push(i);
    }

    let mut out = Vec::with_capacity(groups.len());
    for (rid, idxs) in groups {
        if idxs.len() < 3 {
            continue;
        }
        let rp: Vec<f64> = idxs.iter().map(|&i| nat_parent_ranks[i]).collect();
        let rc: Vec<f64> = idxs.iter().map(|&i| nat_child_ranks[i]).collect();
        let rw: Vec<f64> = idxs.iter().map(|&i| w[i]).collect();
        let tw: f64 = rw.iter().sum();

        if let Ok((alpha, beta, _, v00, v01, v11)) = bivariate_wls(&rp, &rc, &rw, None) {
            let tm = transition_matrix_from_ranks(&rp, &rc, &rw, 5);
            out.push(RegionalMobilityEntry {
                region_id: rid,
                n_obs: idxs.len(),
                total_weight: tw,
                alpha,
                beta,
                beta_se: v11.max(0.0).sqrt(),
                r_25: alpha + 25.0 * beta,
                r_25_se: (v00 + 50.0 * v01 + 625.0 * v11).max(0.0).sqrt(),
                r_75: alpha + 75.0 * beta,
                p_bottom_to_top: tm[0][4],
            });
        }
    }
    Ok(out)
}
