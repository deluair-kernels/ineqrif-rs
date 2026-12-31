use ineqrif_core::binscatter::{BinscatterConfig, PartitionScheme, binscatter};
use ineqrif_core::hdfe::HdfeProjector;
use ineqrif_core::inequality::{
    atkinson_subgroup_decomposition, ge_subgroup_decomposition, ge01_subgroup_decompositions,
    inequality_summary, kakwani_reynolds_smolensky, pareto_hill_sorted, weighted_atkinson,
    weighted_ge, weighted_gini, weighted_sgini,
};
use ineqrif_core::linalg::{ColMatrix, VcovType, wls_fit};
use ineqrif_core::mobility::{
    conditional_mobility, intergenerational_mobility, rank_rank_curve, regional_mobility,
};
use ineqrif_core::oaxaca::{
    CategoricalGroup, OaxacaConfig, OaxacaReference, OaxacaVcov, oaxaca_blinder,
};
use ineqrif_core::rif::{
    DensityKernel, RifStat, compute_rif, dfl_oaxaca_rif, rif_hd_regression,
    rif_hd_regression_multi, rif_hd_regression_with_options,
};
use ineqrif_core::rng::Rng;
use ineqrif_core::segregation::{
    carrington_troske_duncan, duncan_dissimilarity, hierarchical_theil_decomposition,
    segregation_summary,
};
use ineqrif_core::simd::{
    gini_core_sorted, gini_core_sorted_scalar, has_neon_asm, weighted_dot, weighted_dot_scalar,
    weighted_moments, weighted_moments_scalar, weighted_rank_stats, weighted_rank_stats_scalar,
};
use ineqrif_core::sort::{argsort_f64, sort_yw, weighted_mid_ranks};

#[test]
fn test_neon_asm_parity_against_scalar() {
    #[cfg(target_arch = "aarch64")]
    assert!(
        has_neon_asm(),
        "ARM64+NEON assembly kernels must be linked on aarch64"
    );

    let mut rng = Rng::from_seed(42);
    for &n in &[0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 1003, 10_005] {
        let w: Vec<f64> = (0..n).map(|_| 0.2 + 3.0 * rng.gen_f64()).collect();
        let x: Vec<f64> = (0..n).map(|_| rng.gen_normal() * 5.0 + 10.0).collect();
        let y: Vec<f64> = (0..n).map(|_| (rng.gen_normal() * 0.8 + 4.0).exp()).collect();

        let d_simd = weighted_dot(&w, &x, &y);
        let d_ref = weighted_dot_scalar(&w, &x, &y);
        assert!(
            (d_simd - d_ref).abs() <= 1e-9 * d_ref.abs().max(1.0),
            "weighted_dot mismatch at n={n}: {d_simd} vs {d_ref}"
        );

        let m_simd = weighted_moments(&y, &w);
        let m_ref = weighted_moments_scalar(&y, &w);
        for k in 0..3 {
            assert!(
                (m_simd[k] - m_ref[k]).abs() <= 1e-9 * m_ref[k].abs().max(1.0),
                "weighted_moments[{k}] mismatch at n={n}: {} vs {}",
                m_simd[k],
                m_ref[k]
            );
        }

        let r_simd = weighted_rank_stats(&x, &y, &w);
        let r_ref = weighted_rank_stats_scalar(&x, &y, &w);
        for k in 0..6 {
            assert!(
                (r_simd[k] - r_ref[k]).abs() <= 1e-9 * r_ref[k].abs().max(1.0),
                "weighted_rank_stats[{k}] mismatch at n={n}: {} vs {}",
                r_simd[k],
                r_ref[k]
            );
        }

        let (ys, ws) = sort_yw(&y, &w);
        let g_simd = gini_core_sorted(&ys, &ws);
        let g_ref = gini_core_sorted_scalar(&ys, &ws);
        for k in 0..3 {
            assert!(
                (g_simd[k] - g_ref[k]).abs() <= 1e-9 * g_ref[k].abs().max(1.0),
                "gini_core[{k}] mismatch at n={n}: {} vs {}",
                g_simd[k],
                g_ref[k]
            );
        }
    }
}

#[test]
fn test_radix_sort_handles_negatives_ties_and_large_n() {
    let mut rng = Rng::from_seed(999);
    let n = 20_000;
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        let v = if i % 10 == 0 {
            -0.0
        } else if i % 10 == 1 {
            0.0
        } else if i % 5 == 0 {
            -50.0 * rng.gen_f64()
        } else if i % 7 == 0 {
            12.5 // ties
        } else {
            rng.gen_normal() * 100.0
        };
        y.push(v);
        w.push(1.0 + (i % 4) as f64);
    }

    let (ys, ws) = sort_yw(&y, &w);
    for i in 1..n {
        assert!(ys[i - 1] <= ys[i], "sort_yw out of order at {i}");
    }
    let sum_w_orig: f64 = w.iter().sum();
    let sum_w_sorted: f64 = ws.iter().sum();
    assert!((sum_w_orig - sum_w_sorted).abs() < 1e-9);

    let ord = argsort_f64(&y);
    for i in 1..n {
        assert!(y[ord[i - 1]] <= y[ord[i]], "argsort out of order at {i}");
    }
}

#[test]
fn test_inequality_identities_and_decompositions() {
    let mut rng = Rng::from_seed(12345);
    let n = 8_000;
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let mut groups = Vec::with_capacity(n);

    for i in 0..n {
        let g = (i % 4) as u64;
        let shift = 9.5 + 0.35 * (g as f64);
        let sigma = 0.45 + 0.08 * (g as f64);
        y.push((shift + sigma * rng.gen_normal()).exp());
        w.push(0.5 + 2.5 * rng.gen_f64());
        groups.push(g);
    }

    let rep = inequality_summary(&y, &w, 0.05).unwrap();
    // Exact identity: A(1) = 1 - exp(-GE(0))
    assert!((rep.atkinson_10 - (1.0 - (-rep.theil_l).exp())).abs() < 1e-12);
    assert!(rep.gini > 0.0 && rep.gini < 1.0);
    assert!(rep.palma_ratio > 0.0);
    assert!(rep.top_10_share > rep.top_5_share && rep.top_5_share > rep.top_1_share);

    // Weight-splitting invariance of weighted Gini: splitting each observation into 2 halves.
    let mut y2 = Vec::with_capacity(2 * n);
    let mut w2 = Vec::with_capacity(2 * n);
    for i in 0..n {
        y2.push(y[i]);
        y2.push(y[i]);
        w2.push(0.4 * w[i]);
        w2.push(0.6 * w[i]);
    }
    let g1 = weighted_gini(&y, &w).unwrap();
    let g2 = weighted_gini(&y2, &w2).unwrap();
    assert!((g1 - g2).abs() < 1e-12, "Gini weight-split invariance failed: {g1} vs {g2}");

    // Exact Shorrocks additive decomposition for GE(alpha) across multiple alphas.
    for &alpha in &[-0.5, 0.0, 0.5, 1.0, 1.5, 2.0] {
        let dec = ge_subgroup_decomposition(&y, &w, &groups, alpha).unwrap();
        let direct = weighted_ge(&y, &w, alpha).unwrap();
        assert!((dec.total - direct).abs() < 1e-11);
        assert!(
            (dec.total - (dec.within + dec.between)).abs() < 1e-11,
            "GE({alpha}) decomposition failed: {} != {} + {}",
            dec.total,
            dec.within,
            dec.between
        );
    }

    // Exact Blackorby-Donaldson-Auersperg multiplicative Atkinson decomposition.
    for &eps in &[0.5, 1.0, 2.0] {
        let dec = atkinson_subgroup_decomposition(&y, &w, &groups, eps).unwrap();
        let direct = weighted_atkinson(&y, &w, eps).unwrap();
        assert!((dec.total - direct).abs() < 1e-11);
        let prod = 1.0 - (1.0 - dec.within) * (1.0 - dec.between);
        assert!(
            (dec.total - prod).abs() < 1e-11,
            "Atkinson({eps}) decomposition failed: {} vs {}",
            dec.total,
            prod
        );
    }

    // Pareto Hill recovery on synthetic Pareto(alpha = 2.5) sample.
    let mut prng = Rng::from_seed(777);
    let np = 30_000;
    let true_alpha = 2.5;
    let yp: Vec<f64> = (0..np)
        .map(|_| 100.0 * (1.0 - prng.gen_f64()).powf(-1.0 / true_alpha))
        .collect();
    let wp = vec![1.0; np];
    let (yps, wps) = sort_yw(&yp, &wp);
    let tail = pareto_hill_sorted(&yps, &wps, np as f64, 0.20, None);
    assert!(
        (tail.alpha - true_alpha).abs() < 4.0 * tail.alpha_se,
        "Pareto Hill alpha {} far from true {} (SE={})",
        tail.alpha,
        true_alpha,
        tail.alpha_se
    );
}

#[test]
fn test_oaxaca_blinder_identities_and_yun_base_invariance() {
    let mut rng = Rng::from_seed(2026);
    let n = 4_000;
    let mut y = Vec::with_capacity(n);
    let mut x_cont = Vec::with_capacity(n);
    let mut cat = Vec::with_capacity(n); // 3 categories: 0, 1, 2
    let mut w = Vec::with_capacity(n);
    let mut is_a = Vec::with_capacity(n);

    for i in 0..n {
        let g = i % 2 == 0;
        is_a.push(g);
        let xc = rng.gen_normal() + if g { 0.6 } else { 0.0 };
        let c = if rng.gen_f64() < (if g { 0.2 } else { 0.4 }) {
            0usize
        } else if rng.gen_f64() < 0.5 {
            1
        } else {
            2
        };
        let c_eff = match c {
            0 => 0.0,
            1 => if g { 0.35 } else { 0.20 },
            _ => if g { 0.70 } else { 0.50 },
        };
        let yi = (if g { 2.5 } else { 2.1 })
            + (if g { 0.40 } else { 0.30 }) * xc
            + c_eff
            + 0.4 * rng.gen_normal();
        y.push(yi);
        x_cont.push(xc);
        cat.push(c);
        w.push(0.5 + 1.5 * rng.gen_f64());
    }

    // Design 1: omit category 0 (include dummies d1, d2).
    let d0: Vec<f64> = cat.iter().map(|&c| if c == 0 { 1.0 } else { 0.0 }).collect();
    let d1: Vec<f64> = cat.iter().map(|&c| if c == 1 { 1.0 } else { 0.0 }).collect();
    let d2: Vec<f64> = cat.iter().map(|&c| if c == 2 { 1.0 } else { 0.0 }).collect();

    let x_omit0 = ColMatrix::from_cols(vec![x_cont.clone(), d1.clone(), d2.clone()]);
    let x_omit2 = ColMatrix::from_cols(vec![x_cont.clone(), d0.clone(), d1.clone()]);

    for &reference in &[
        OaxacaReference::GroupA,
        OaxacaReference::GroupB,
        OaxacaReference::Reimers,
        OaxacaReference::Cotton,
        OaxacaReference::Neumark,
        OaxacaReference::Pooled,
    ] {
        let cfg0 = OaxacaConfig {
            reference,
            var_names: vec!["x_cont".into(), "cat1".into(), "cat2".into()],
            categorical_groups: vec![CategoricalGroup {
                name: "cat".into(),
                base_name: "cat0".into(),
                col_indices: vec![1, 2],
            }],
            n_bootstrap: 0,
            bootstrap_seed: 1,
            vcov: OaxacaVcov::Hc1,
        };
        let cfg2 = OaxacaConfig {
            reference,
            var_names: vec!["x_cont".into(), "cat0".into(), "cat1".into()],
            categorical_groups: vec![CategoricalGroup {
                name: "cat".into(),
                base_name: "cat2".into(),
                col_indices: vec![1, 2],
            }],
            n_bootstrap: 0,
            bootstrap_seed: 1,
            vcov: OaxacaVcov::Hc1,
        };

        let r0 = oaxaca_blinder(&y, &x_omit0, &w, &is_a, None, &cfg0).unwrap();
        let r2 = oaxaca_blinder(&y, &x_omit2, &w, &is_a, None, &cfg2).unwrap();

        // Exact additive identities for twofold and threefold.
        assert!(
            (r0.total_gap.estimate - (r0.explained.estimate + r0.unexplained.estimate)).abs()
                < 1e-11
        );
        assert!(
            (r0.total_gap.estimate
                - (r0.endowments.estimate + r0.coefficients.estimate + r0.interaction.estimate))
                .abs()
                < 1e-11
        );

        // Exact Yun (2005) invariance to omitted base category: intercept, cat0, cat1, cat2
        // all match to machine precision in BOTH estimate and analytical SE!
        assert!((r0.detail[0].unexplained.estimate - r2.detail[0].unexplained.estimate).abs() < 1e-11);
        assert!((r0.detail[0].unexplained.se - r2.detail[0].unexplained.se).abs() < 1e-11);
        // cat1 is detail[2] in r0 and detail[3] in r2.
        assert!((r0.detail[2].explained.estimate - r2.detail[3].explained.estimate).abs() < 1e-11);
        assert!((r0.detail[2].unexplained.estimate - r2.detail[3].unexplained.estimate).abs() < 1e-11);
        // cat0 is detail[4] (Yun base) in r0 and detail[2] in r2.
        assert!((r0.detail[4].explained.estimate - r2.detail[2].explained.estimate).abs() < 1e-11);
        assert!((r0.detail[4].unexplained.estimate - r2.detail[2].unexplained.estimate).abs() < 1e-11);
        assert!((r0.detail[4].unexplained.se - r2.detail[2].unexplained.se).abs() < 1e-11);
    }

    // Bootstrap SE sanity check.
    let cfg_boot = OaxacaConfig {
        reference: OaxacaReference::Pooled,
        var_names: vec!["x_cont".into(), "cat1".into(), "cat2".into()],
        categorical_groups: vec![],
        n_bootstrap: 40,
        bootstrap_seed: 99,
        vcov: OaxacaVcov::Hc1,
    };
    let rb = oaxaca_blinder(&y, &x_omit0, &w, &is_a, None, &cfg_boot).unwrap();
    let bse = rb.bootstrap_se.expect("bootstrap SE missing");
    assert!(bse[0] > 0.0 && (bse[0] / rb.total_gap.se - 1.0).abs() < 0.45);
}

#[test]
fn test_rif_mean_identities_hdfe_exactness_and_dfl_closure() {
    let mut rng = Rng::from_seed(555);
    let n = 2_000;
    let y: Vec<f64> = (0..n).map(|_| (10.0 + 0.6 * rng.gen_normal()).exp()).collect();
    let w: Vec<f64> = (0..n).map(|_| 0.5 + 2.0 * rng.gen_f64()).collect();
    let sum_w: f64 = w.iter().sum();

    // Exact E_w[RIF] == nu(F) for Variance, Gini, TheilT, TheilL.
    for stat in [RifStat::Variance, RifStat::Gini, RifStat::TheilT, RifStat::TheilL] {
        let rv = compute_rif(&y, &w, stat, DensityKernel::Gaussian, None).unwrap();
        let mean_rif: f64 = rv.values.iter().zip(&w).map(|(v, wi)| v * wi).sum::<f64>() / sum_w;
        assert!(
            (mean_rif - rv.stat_value).abs() < 1e-11 * rv.stat_value.abs().max(1.0),
            "RIF mean identity failed for {stat:?}: mean={mean_rif} vs stat={}",
            rv.stat_value
        );
    }

    // 2-way HDFE absorption exactness vs explicit dummy-variable WLS (coprime dims -> 1 component).
    let n_fe = 400;
    let n_g1 = 7usize;
    let n_g2 = 5usize;
    let mut fe1 = Vec::with_capacity(n_fe);
    let mut fe2 = Vec::with_capacity(n_fe);
    let mut x1 = Vec::with_capacity(n_fe);
    let mut x2 = Vec::with_capacity(n_fe);
    let mut yf = Vec::with_capacity(n_fe);
    let mut wf = Vec::with_capacity(n_fe);

    for i in 0..n_fe {
        let g1 = (i % n_g1) as u64;
        let g2 = ((i * 3 + 1) % n_g2) as u64;
        fe1.push(g1);
        fe2.push(g2);
        let a = rng.gen_normal();
        let b = rng.gen_normal() + 0.3 * (g1 as f64);
        x1.push(a);
        x2.push(b);
        yf.push(2.0 + 1.5 * a - 0.8 * b + 0.5 * (g1 as f64) - 0.3 * (g2 as f64) + 0.2 * rng.gen_normal());
        wf.push(0.5 + rng.gen_f64());
    }

    // Build explicit dummy WLS design: [x1, x2, FE1_0..7, FE2_1..5] (omitting FE2_0 since connected).
    let mut cols = vec![x1.clone(), x2.clone()];
    for g in 0..n_g1 {
        cols.push(fe1.iter().map(|&v| if v == g as u64 { 1.0 } else { 0.0 }).collect());
    }
    for g in 1..n_g2 {
        cols.push(fe2.iter().map(|&v| if v == g as u64 { 1.0 } else { 0.0 }).collect());
    }
    let x_explicit = ColMatrix::from_cols(cols);
    let wls_explicit = wls_fit(&x_explicit, &yf, &wf, VcovType::Hc1, 0).unwrap();

    // Now absorb with HdfeProjector and run WLS on demeaned arrays.
    let proj = HdfeProjector::new(&[&fe1, &fe2], &wf).unwrap();
    assert_eq!(proj.df_absorbed, n_g1 + n_g2 - 1);
    let (y_t, _) = proj.absorb(&yf, 1e-12, 500);
    let (x1_t, _) = proj.absorb(&x1, 1e-12, 500);
    let (x2_t, _) = proj.absorb(&x2, 1e-12, 500);
    let x_t = ColMatrix::from_cols(vec![x1_t, x2_t]);
    let wls_hdfe = wls_fit(&x_t, &y_t, &wf, VcovType::Hc1, proj.df_absorbed).unwrap();

    for j in 0..2 {
        assert!(
            (wls_explicit.beta[j] - wls_hdfe.beta[j]).abs() < 1e-9,
            "HDFE beta[{j}] mismatch: {} vs {}",
            wls_explicit.beta[j],
            wls_hdfe.beta[j]
        );
        assert!(
            (wls_explicit.se[j] - wls_hdfe.se[j]).abs() < 1e-9,
            "HDFE HC1 SE[{j}] mismatch: {} vs {}",
            wls_explicit.se[j],
            wls_hdfe.se[j]
        );
    }

    // RIF-HDFE regression runs cleanly.
    let rif_reg = rif_hd_regression(
        &yf.iter().map(|v| (v + 10.0).exp()).collect::<Vec<_>>(),
        &ColMatrix::from_cols(vec![x1.clone(), x2.clone()]),
        &wf,
        &[&fe1, &fe2],
        RifStat::Quantile(0.5),
        DensityKernel::Gaussian,
        None,
        VcovType::Hc1,
    )
    .unwrap();
    assert_eq!(rif_reg.df_absorbed, n_g1 + n_g2 - 1);
    assert!(rif_reg.wls.se[0].is_finite() && rif_reg.wls.se[0] > 0.0);

    // DFL Reweighted RIF-Oaxaca 4-way exact closure.
    let is_a: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    let x_dfl = ColMatrix::from_cols(vec![
        (0..n)
            .map(|i| rng.gen_normal() + if is_a[i] { 0.4 } else { 0.0 })
            .collect(),
        (0..n)
            .map(|i| rng.gen_normal() - if is_a[i] { 0.2 } else { 0.0 })
            .collect(),
    ]);
    let dfl = dfl_oaxaca_rif(
        &y,
        &x_dfl,
        None,
        &w,
        &is_a,
        RifStat::Gini,
        DensityKernel::Gaussian,
        15,
        7,
    )
    .unwrap();
    assert!((dfl.total_diff - (dfl.composition_total + dfl.structure_total)).abs() < 1e-12);
    assert!((dfl.composition_total - (dfl.pure_composition + dfl.specification_error)).abs() < 1e-12);
    assert!((dfl.structure_total - (dfl.pure_structure + dfl.reweighting_error)).abs() < 1e-12);
    assert!(dfl.bootstrap_se.is_some());
}

#[test]
fn test_chetty_mobility_and_ccff_binscatter_and_segregation() {
    let mut rng = Rng::from_seed(314159);
    let n = 10_000;
    let mut p_inc = Vec::with_capacity(n);
    let mut c_inc = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let mut region = Vec::with_capacity(n);

    for i in 0..n {
        let lp = 10.5 + 0.8 * rng.gen_normal();
        let lc = 6.8 + 0.35 * lp + 0.7 * rng.gen_normal();
        p_inc.push(lp.exp());
        c_inc.push(lc.exp());
        w.push(0.5 + 1.5 * rng.gen_f64());
        region.push((i % 5) as u64);
    }

    let mob = intergenerational_mobility(&p_inc, &c_inc, &w, None, 5).unwrap();
    assert!((mob.r_25 - (mob.alpha + 25.0 * mob.beta)).abs() < 1e-12);
    assert!((mob.r_75 - (mob.alpha + 75.0 * mob.beta)).abs() < 1e-12);
    assert!(mob.beta > 0.2 && mob.beta < 0.5);
    assert!((mob.ige - 0.35).abs() < 0.05);
    for row in &mob.transition_matrix {
        let row_sum: f64 = row.iter().sum();
        assert!((row_sum - 1.0).abs() < 1e-12);
    }

    // Tie-averaged weighted mid-ranks check.
    let tied_y = [10.0, 20.0, 20.0, 30.0];
    let tied_w = [1.0, 2.0, 1.0, 1.0];
    let rks = weighted_mid_ranks(&tied_y, &tied_w, 100.0);
    // Total W = 5:
    // y=10 (w=1): mid = 0.5 / 5 * 100 = 10
    // y=20 (w=2+1=3): mid = (1 + 1.5) / 5 * 100 = 50
    // y=30 (w=1): mid = (4 + 0.5) / 5 * 100 = 90
    assert!((rks[0] - 10.0).abs() < 1e-12);
    assert!((rks[1] - 50.0).abs() < 1e-12);
    assert!((rks[2] - 50.0).abs() < 1e-12);
    assert!((rks[3] - 90.0).abs() < 1e-12);

    let reg = regional_mobility(&p_inc, &c_inc, &w, &region).unwrap();
    assert_eq!(reg.len(), 5);

    // CCFF (2024) Binscatter: nonlinear DGP with correlated control W.
    let nb = 4_000;
    let bx: Vec<f64> = (0..nb).map(|_| rng.gen_normal()).collect();
    let bw_ctrl: Vec<f64> = bx.iter().map(|&xi| 0.8 * xi + 0.6 * rng.gen_normal()).collect();
    let by_quad: Vec<f64> = (0..nb)
        .map(|i| 1.0 + 0.5 * bx[i] * bx[i] + 2.0 * bw_ctrl[i] + 0.5 * rng.gen_normal())
        .collect();
    let by_lin: Vec<f64> = (0..nb)
        .map(|i| 1.0 + 1.2 * bx[i] + 2.0 * bw_ctrl[i] + 0.5 * rng.gen_normal())
        .collect();
    let ones = vec![1.0; nb];
    let ctrl_mat = ColMatrix::from_cols(vec![bw_ctrl]);

    let cfg = BinscatterConfig {
        n_bins: None,
        poly_degree: 0,
        partition: PartitionScheme::Quantile,
        confidence_level: 0.95,
        n_band_draws: 500,
        seed: 7,
    };
    let bres_quad = binscatter(&bx, &by_quad, &ones, Some(&ctrl_mat), None, &cfg).unwrap();
    assert!(bres_quad.j_selected >= 3);
    assert!(bres_quad.critical_uniform >= bres_quad.critical_pointwise);
    assert!((bres_quad.control_betas[0] - 2.0).abs() < 0.05);
    assert!(
        bres_quad.linearity_test.p_value_wald < 1e-6,
        "Expected strong rejection of linearity on quadratic DGP, got p={}",
        bres_quad.linearity_test.p_value_wald
    );

    let cfg_lin = BinscatterConfig {
        n_bins: Some(12),
        ..cfg
    };
    let bres_lin = binscatter(&bx, &by_lin, &ones, Some(&ctrl_mat), None, &cfg_lin).unwrap();
    assert!(
        bres_lin.linearity_test.p_value_wald > 0.01,
        "Should not reject linearity on linear DGP, got p={}",
        bres_lin.linearity_test.p_value_wald
    );

    // Spatial Segregation + exact hierarchical Theil/Mutual Information decomposition.
    let counts = vec![
        vec![90.0, 10.0, 5.0],
        vec![70.0, 25.0, 15.0],
        vec![20.0, 60.0, 20.0],
        vec![10.0, 80.0, 30.0],
        vec![50.0, 20.0, 70.0],
        vec![15.0, 15.0, 85.0],
    ];
    let regions = vec![1, 1, 2, 2, 3, 3];
    let seg = segregation_summary(&counts, 0.5).unwrap();
    let d_direct = duncan_dissimilarity(
        &counts.iter().map(|r| r[0]).collect::<Vec<_>>(),
        &counts.iter().map(|r| r[1]).collect::<Vec<_>>(),
    )
    .unwrap();
    assert!((seg.duncan_d_01 - d_direct).abs() < 1e-12);
    for row in &seg.exposure_matrix {
        let s: f64 = row.iter().sum();
        assert!((s - 1.0).abs() < 1e-12);
    }

    let hier = hierarchical_theil_decomposition(&counts, &regions).unwrap();
    assert!(
        (hier.total_m - (hier.between_m + hier.within_m)).abs() < 1e-12,
        "Hierarchical M decomp failed: {} != {} + {}",
        hier.total_m,
        hier.between_m,
        hier.within_m
    );
    assert!(
        (hier.total_h - (hier.between_h + hier.within_h)).abs() < 1e-12,
        "Hierarchical H decomp failed: {} != {} + {}",
        hier.total_h,
        hier.between_h,
        hier.within_h
    );

    // Carrington-Troske random-allocation bias correction sanity check.
    let ct = carrington_troske_duncan(
        &counts.iter().map(|r| r[0]).collect::<Vec<_>>(),
        &counts.iter().map(|r| r[1]).collect::<Vec<_>>(),
        50,
        123,
    )
    .unwrap();
    assert!((ct.d_observed - seg.duncan_d_01).abs() < 1e-12);
    assert!(ct.d_systematic <= ct.d_observed && ct.d_random_mean > 0.0);
}

#[test]
fn test_sota_v2_vcov_rank_deficiency_and_extended_metrics() {
    let mut rng = Rng::from_seed(20261231);
    let n = 600;
    let x1: Vec<f64> = (0..n).map(|_| rng.gen_normal()).collect();
    let x2: Vec<f64> = (0..n).map(|_| rng.gen_normal()).collect();
    // Exact collinearity: x3 = 2.0 * x1 - 0.5 * x2
    let x3: Vec<f64> = (0..n).map(|i| 2.0 * x1[i] - 0.5 * x2[i]).collect();
    let w: Vec<f64> = (0..n).map(|_| 0.5 + 1.5 * rng.gen_f64()).collect();
    let clusters: Vec<u64> = (0..n).map(|i| (i % 20) as u64).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.5 + 0.8 * x1[i] - 0.4 * x2[i] + 0.5 * rng.gen_normal())
        .collect();

    // 1. Rank-deficient WLS must cleanly drop 1 column and match full-rank fit predictions.
    let x_full = ColMatrix::from_cols(vec![vec![1.0; n], x1.clone(), x2.clone()]);
    let x_collin = ColMatrix::from_cols(vec![vec![1.0; n], x1.clone(), x2.clone(), x3]);
    let fit_full = wls_fit(&x_full, &y, &w, VcovType::Hc1, 0).unwrap();
    let fit_collin = wls_fit(&x_collin, &y, &w, VcovType::Hc1, 0).unwrap();
    assert_eq!(fit_collin.rank, 3);
    assert_eq!(fit_collin.dropped_cols.len(), 1);
    assert!((fit_full.r_squared - fit_collin.r_squared).abs() < 1e-11);

    // 2. HC0 < HC1, HC2, HC3 ordering & CR1 / CR3 / HAC all finite and positive.
    let f_cls = wls_fit(&x_full, &y, &w, VcovType::Classical, 0).unwrap();
    let f_hc0 = wls_fit(&x_full, &y, &w, VcovType::Hc0, 0).unwrap();
    let f_hc1 = wls_fit(&x_full, &y, &w, VcovType::Hc1, 0).unwrap();
    let f_hc2 = wls_fit(&x_full, &y, &w, VcovType::Hc2, 0).unwrap();
    let f_hc3 = wls_fit(&x_full, &y, &w, VcovType::Hc3, 0).unwrap();
    let f_cr1 = wls_fit(&x_full, &y, &w, VcovType::Cluster(&clusters), 0).unwrap();
    let f_cr3 = wls_fit(&x_full, &y, &w, VcovType::ClusterCr3(&clusters), 0).unwrap();
    let f_hac = wls_fit(&x_full, &y, &w, VcovType::Hac { max_lag: 4 }, 0).unwrap();

    for j in 0..3 {
        assert!(f_cls.se[j] > 0.0 && f_hc0.se[j] > 0.0);
        assert!(f_hc1.se[j] > f_hc0.se[j]);
        assert!(f_hc3.se[j] >= f_hc2.se[j] && f_hc2.se[j] >= f_hc0.se[j]);
        assert!(f_cr1.se[j] > 0.0 && f_cr3.se[j] >= f_cr1.se[j] * 0.9);
        assert!(f_hac.se[j] > 0.0 && f_hac.se[j].is_finite());
    }

    // 3. S-Gini(2) == Gini, Kakwani/Reynolds-Smolensky exact identity, fused GE01 parity.
    let inc: Vec<f64> = (0..n).map(|_| (10.0 + 0.65 * rng.gen_normal()).exp()).collect();
    // Progressive tax: 10% below median, 30% above median.
    let post: Vec<f64> = inc
        .iter()
        .map(|&v| if v < 22_000.0 { 0.90 * v } else { 0.70 * v + 4_400.0 })
        .collect();
    let g_std = weighted_gini(&inc, &w).unwrap();
    let g_s2 = weighted_sgini(&inc, &w, 2.0).unwrap();
    let g_s3 = weighted_sgini(&inc, &w, 3.0).unwrap();
    assert!((g_std - g_s2).abs() < 1e-12);
    assert!(g_s3 > g_s2);

    let red = kakwani_reynolds_smolensky(&inc, &post, &w).unwrap();
    let rhs = (red.avg_tax_rate / (1.0 - red.avg_tax_rate)) * red.kakwani - red.horizontal_reranking;
    assert!(
        (red.reynolds_smolensky - rhs).abs() < 1e-12,
        "RS identity failed: {} vs {}",
        red.reynolds_smolensky,
        rhs
    );
    assert!(red.kakwani > 0.0 && red.reynolds_smolensky > 0.0);

    let rep = inequality_summary(&inc, &w, 0.05).unwrap();
    assert!(rep.gini_se > 0.0 && rep.theil_l_se > 0.0 && rep.theil_t_se > 0.0 && rep.ge2_se > 0.0);
    let grp: Vec<u64> = (0..n).map(|i| (i % 5) as u64).collect();
    let (d0, d1) = ge01_subgroup_decompositions(&inc, &w, &grp).unwrap();
    let s0 = ge_subgroup_decomposition(&inc, &w, &grp, 0.0).unwrap();
    let s1 = ge_subgroup_decomposition(&inc, &w, &grp, 1.0).unwrap();
    assert!((d0.within - s0.within).abs() < 1e-12 && (d0.between - s0.between).abs() < 1e-12);
    assert!((d1.within - s1.within).abs() < 1e-12 && (d1.between - s1.between).abs() < 1e-12);

    // 4. Extended RIF mean identities: Mean, Atkinson(0.5, 1.0, 2.0), TopShare(0.10), Palma.
    let sum_w: f64 = w.iter().sum();
    for stat in [
        RifStat::Mean,
        RifStat::Atkinson(0.5),
        RifStat::Atkinson(1.0),
        RifStat::Atkinson(2.0),
    ] {
        let rv = compute_rif(&inc, &w, stat, DensityKernel::Gaussian, None).unwrap();
        let mean_rif: f64 = rv.values.iter().zip(&w).map(|(v, wi)| v * wi).sum::<f64>() / sum_w;
        assert!(
            (mean_rif - rv.stat_value).abs() < 1e-11,
            "Extended RIF mean identity failed for {stat:?}: {mean_rif} vs {}",
            rv.stat_value
        );
    }

    // 5. HDFE singleton dropping & batch multi-stat RIF exact parity.
    let mut fe1: Vec<u64> = (0..n).map(|i| (i % 15) as u64).collect();
    let fe2: Vec<u64> = (0..n).map(|i| ((i * 3) % 7) as u64).collect();
    fe1[0] = 9999; // explicit singleton!
    fe1[1] = 9998; // explicit singleton!
    let x_fe = ColMatrix::from_cols(vec![x1.clone(), x2.clone()]);
    let r_single = rif_hd_regression_with_options(
        &inc,
        &x_fe,
        &w,
        &[&fe1, &fe2],
        RifStat::Gini,
        DensityKernel::Gaussian,
        None,
        VcovType::Hc1,
        true,
    )
    .unwrap();
    assert_eq!(r_single.n_singletons_dropped, 2);
    assert_eq!(r_single.wls.n_obs, n - 2);

    let r_multi = rif_hd_regression_multi(
        &inc,
        &x_fe,
        &w,
        &[&fe1, &fe2],
        &[RifStat::Gini, RifStat::Quantile(0.50), RifStat::TheilT],
        DensityKernel::Gaussian,
        None,
        VcovType::Hc1,
        true,
    )
    .unwrap();
    assert_eq!(r_multi.len(), 3);
    assert!((r_multi[0].wls.beta[0] - r_single.wls.beta[0]).abs() < 1e-12);
    assert!((r_multi[0].wls.se[0] - r_single.wls.se[0]).abs() < 1e-12);

    // 6. Conditional mobility + rank-rank curve + piecewise-quadratic binscatter (degree=2).
    let curve = rank_rank_curve(&inc, &post, &w, 10).unwrap();
    assert_eq!(curve.len(), 10);
    let cmob = conditional_mobility(&inc, &post, &x_fe, &w, VcovType::Hc3).unwrap();
    assert!(cmob.beta[1] > 0.8 && cmob.se[1] > 0.0);

    let b_quad = binscatter(
        &x1,
        &y,
        &w,
        Some(&ColMatrix::from_cols(vec![x2])),
        None,
        &BinscatterConfig {
            n_bins: Some(8),
            poly_degree: 2,
            ..BinscatterConfig::default()
        },
    )
    .unwrap();
    assert_eq!(b_quad.poly_degree, 2);
    assert_eq!(b_quad.bins.len(), 8);
}
