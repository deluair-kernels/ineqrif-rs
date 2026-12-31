//! Dedicated in-process Rust benchmark binary (`ineqrif-bench`).
//! Times core compute loops directly in-process over `REPS` runs after `WARMUP` runs
//! (zero CLI process-spawn overhead) using deterministic SplitMix64 datasets identical
//! to `benchmarks/reference.c` and `benchmarks/check.py`, emitting structured JSON.

use ineqrif_core::binscatter::{BinscatterConfig, PartitionScheme, binscatter};
use ineqrif_core::inequality::{ge_subgroup_decomposition, inequality_summary};
use ineqrif_core::linalg::{ColMatrix, VcovType};
use ineqrif_core::mobility::intergenerational_mobility;
use ineqrif_core::oaxaca::{CategoricalGroup, OaxacaConfig, OaxacaReference, oaxaca_blinder};
use ineqrif_core::rif::{DensityKernel, RifStat, dfl_oaxaca_rif, rif_hd_regression};
use ineqrif_core::segregation::hierarchical_theil_decomposition;
use ineqrif_core::simd::has_neon_asm;
use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

const WARMUP: usize = 2;
const REPS: usize = 9;

#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline(always)]
fn next_u01(state: &mut u64) -> f64 {
    ((splitmix64(state) >> 11) as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0)
}

#[inline(always)]
fn next_normal(state: &mut u64) -> f64 {
    let u1 = next_u01(state);
    let u2 = next_u01(state);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn median_ms(mut samples: Vec<f64>) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let med = if n % 2 == 1 {
        samples[n / 2]
    } else {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    };
    (med, samples[0], samples[n - 1])
}

fn bench_fn<F, T>(mut f: F) -> (f64, f64, f64, T)
where
    F: FnMut() -> T,
{
    let mut last = None;
    for _ in 0..WARMUP {
        last = Some(std::hint::black_box(f()));
    }
    let mut times = Vec::with_capacity(REPS);
    for _ in 0..REPS {
        let t0 = Instant::now();
        let out = std::hint::black_box(f());
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
        last = Some(out);
    }
    let (med, min_ms, max_ms) = median_ms(times);
    (med, min_ms, max_ms, last.unwrap())
}

/// Optional helper mode `--export-stata-csv <path>` writes a deterministic 20,000-row
/// microdata CSV used to cross-verify exact numerical parity against StataNow 19.5 SE.
fn export_stata_csv(path: &str) {
    let mut st = 0x2026_1230_cafe_babe_u64;
    let n = 20_000usize;
    let file = File::create(path).expect("failed to create stata csv");
    let mut out = BufWriter::new(file);
    writeln!(out, "y,log_y,w,grp,x1,x2,cat,fe1,fe2,p_inc,c_inc").unwrap();
    for i in 0..n {
        let grp = if i % 2 == 0 { 1 } else { 0 };
        let x1 = next_normal(&mut st) + if grp == 1 { 0.45 } else { 0.0 };
        let x2 = next_normal(&mut st) - if grp == 1 { 0.25 } else { 0.0 };
        let cat = (splitmix64(&mut st) % 3) as usize;
        let fe1 = (splitmix64(&mut st) % 25) as u64;
        let fe2 = (splitmix64(&mut st) % 15) as u64;
        let cat_eff = match cat {
            0 => 0.0,
            1 => if grp == 1 { 0.25 } else { 0.15 },
            _ => if grp == 1 { 0.55 } else { 0.35 },
        };
        let log_y = (if grp == 1 { 10.35 } else { 10.05 })
            + (if grp == 1 { 0.32 } else { 0.24 }) * x1
            - 0.14 * x2
            + cat_eff
            + 0.02 * (fe1 as f64)
            - 0.015 * (fe2 as f64)
            + 0.45 * next_normal(&mut st);
        let y = log_y.exp();
        let w = 0.5 + 2.5 * next_u01(&mut st);
        let lp = 10.4 + 0.75 * next_normal(&mut st);
        let lc = 6.9 + 0.34 * lp + 0.65 * next_normal(&mut st);
        writeln!(
            out,
            "{:.10},{:.10},{:.10},{},{:.10},{:.10},{},{},{},{:.10},{:.10}",
            y,
            log_y,
            w,
            grp,
            x1,
            x2,
            cat,
            fe1,
            fe2,
            lp.exp(),
            lc.exp()
        )
        .unwrap();
    }
    out.flush().unwrap();
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 3 && args[1] == "--export-stata-csv" {
        export_stata_csv(&args[2]);
        return;
    }

    // -----------------------------------------------------------------------
    // Workload 1: Survey-Weighted Inequality Suite (N = 500,000, 10 groups)
    // -----------------------------------------------------------------------
    let n1 = 500_000usize;
    let mut st = 0x1111_2222_3333_4444_u64;
    let mut y1 = Vec::with_capacity(n1);
    let mut w1 = Vec::with_capacity(n1);
    let mut g1 = Vec::with_capacity(n1);
    for i in 0..n1 {
        let grp = (i % 10) as u64;
        let z = next_normal(&mut st);
        y1.push((10.0 + 0.08 * (grp as f64) + 0.72 * z).exp());
        w1.push(0.5 + 2.5 * next_u01(&mut st));
        g1.push(grp);
    }

    let (w1_med, w1_min, w1_max, (rep1, ge0_dec, ge1_dec)) = bench_fn(|| {
        let r = inequality_summary(&y1, &w1, 0.05).unwrap();
        let d0 = ge_subgroup_decomposition(&y1, &w1, &g1, 0.0).unwrap();
        let d1 = ge_subgroup_decomposition(&y1, &w1, &g1, 1.0).unwrap();
        (r, d0, d1)
    });

    // -----------------------------------------------------------------------
    // Workload 2: FFL (2009) Unconditional Quantile RIF + 2-Way HDFE
    // (N = 250,000, p = 6, FE1 = 500, FE2 = 200, tau = 0.50)
    // -----------------------------------------------------------------------
    let n2 = 250_000usize;
    let mut st2 = 0x2222_3333_4444_5555_u64;
    let mut y2 = Vec::with_capacity(n2);
    let mut w2 = Vec::with_capacity(n2);
    let mut fe1 = Vec::with_capacity(n2);
    let mut fe2 = Vec::with_capacity(n2);
    let mut x2_cols = vec![Vec::with_capacity(n2); 6];
    for _ in 0..n2 {
        let f1 = splitmix64(&mut st2) % 500;
        let f2 = splitmix64(&mut st2) % 200;
        fe1.push(f1);
        fe2.push(f2);
        let mut lin = 10.0 + 0.002 * (f1 as f64) - 0.003 * (f2 as f64);
        for j in 0..6 {
            let xij = next_normal(&mut st2);
            x2_cols[j].push(xij);
            lin += (0.15 - 0.03 * j as f64) * xij;
        }
        y2.push(lin + 0.6 * next_normal(&mut st2));
        w2.push(0.5 + 2.0 * next_u01(&mut st2));
    }
    let x2_mat = ColMatrix::from_cols(x2_cols);

    let (w2_med, w2_min, w2_max, rif_res) = bench_fn(|| {
        rif_hd_regression(
            &y2,
            &x2_mat,
            &w2,
            &[&fe1, &fe2],
            RifStat::Quantile(0.50),
            DensityKernel::Gaussian,
            None,
            VcovType::Hc1,
        )
        .unwrap()
    });

    // -----------------------------------------------------------------------
    // Workload 3: Kitagawa-Oaxaca-Blinder Twofold+Threefold + Yun + Jann SEs
    // (N = 200,000, p = 8 covariates incl. 2 categorical blocks)
    // -----------------------------------------------------------------------
    let n3 = 200_000usize;
    let mut st3 = 0x3333_4444_5555_6666_u64;
    let mut y3 = Vec::with_capacity(n3);
    let mut w3 = Vec::with_capacity(n3);
    let mut is_a3 = Vec::with_capacity(n3);
    let mut x3_cols = vec![Vec::with_capacity(n3); 8];
    for i in 0..n3 {
        let ga = i % 2 == 0;
        is_a3.push(ga);
        let mut lin = if ga { 10.4 } else { 10.1 };
        for j in 0..4 {
            let v = next_normal(&mut st3) + if ga { 0.25 } else { 0.0 };
            x3_cols[j].push(v);
            lin += (if ga { 0.22 } else { 0.17 } - 0.02 * j as f64) * v;
        }
        // Categorical block 1 (3 levels -> 2 dummies at cols 4, 5)
        let c1 = (splitmix64(&mut st3) % 3) as usize;
        x3_cols[4].push(if c1 == 1 { 1.0 } else { 0.0 });
        x3_cols[5].push(if c1 == 2 { 1.0 } else { 0.0 });
        // Categorical block 2 (3 levels -> 2 dummies at cols 6, 7)
        let c2 = (splitmix64(&mut st3) % 3) as usize;
        x3_cols[6].push(if c2 == 1 { 1.0 } else { 0.0 });
        x3_cols[7].push(if c2 == 2 { 1.0 } else { 0.0 });
        lin += 0.15 * (c1 as f64) - 0.10 * (c2 as f64);
        y3.push(lin + 0.5 * next_normal(&mut st3));
        w3.push(0.5 + 2.0 * next_u01(&mut st3));
    }
    let x3_mat = ColMatrix::from_cols(x3_cols);
    let oax_cfg = OaxacaConfig {
        reference: OaxacaReference::Pooled,
        var_names: (0..8).map(|j| format!("x{j}")).collect(),
        categorical_groups: vec![
            CategoricalGroup {
                name: "edu".into(),
                base_name: "base".into(),
                col_indices: vec![4, 5],
            },
            CategoricalGroup {
                name: "occ".into(),
                base_name: "base".into(),
                col_indices: vec![6, 7],
            },
        ],
        n_bootstrap: 0,
        bootstrap_seed: 1,
    };

    let (w3_med, w3_min, w3_max, oax_res) =
        bench_fn(|| oaxaca_blinder(&y3, &x3_mat, &w3, &is_a3, None, &oax_cfg).unwrap());

    // -----------------------------------------------------------------------
    // Workload 4: Chetty et al. (2014) Intergenerational Mobility (N = 500,000)
    // -----------------------------------------------------------------------
    let n4 = 500_000usize;
    let mut st4 = 0x4444_5555_6666_7777_u64;
    let mut p4 = Vec::with_capacity(n4);
    let mut c4 = Vec::with_capacity(n4);
    let mut w4 = Vec::with_capacity(n4);
    for _ in 0..n4 {
        let lp = 10.5 + 0.8 * next_normal(&mut st4);
        let lc = 6.9 + 0.34 * lp + 0.68 * next_normal(&mut st4);
        p4.push(lp.exp());
        c4.push(lc.exp());
        w4.push(0.5 + 2.0 * next_u01(&mut st4));
    }

    let (w4_med, w4_min, w4_max, mob_res) =
        bench_fn(|| intergenerational_mobility(&p4, &c4, &w4, None, 5).unwrap());

    // -----------------------------------------------------------------------
    // Workload 5: CCFF (2024) Optimal Binscatter (N = 200,000, 3 controls)
    // -----------------------------------------------------------------------
    let n5 = 200_000usize;
    let mut st5 = 0x5555_6666_7777_8888_u64;
    let mut x5 = Vec::with_capacity(n5);
    let mut y5 = Vec::with_capacity(n5);
    let mut w5 = Vec::with_capacity(n5);
    let mut c5_cols = vec![Vec::with_capacity(n5); 3];
    for _ in 0..n5 {
        let xi = next_normal(&mut st5);
        let z0 = 0.5 * xi + next_normal(&mut st5);
        let z1 = -0.3 * xi + next_normal(&mut st5);
        let z2 = next_normal(&mut st5);
        let yi = 2.0 + 0.8 * xi + 0.35 * xi * xi + 1.2 * z0 - 0.6 * z1 + 0.4 * z2
            + 0.7 * next_normal(&mut st5);
        x5.push(xi);
        y5.push(yi);
        w5.push(0.5 + 2.0 * next_u01(&mut st5));
        c5_cols[0].push(z0);
        c5_cols[1].push(z1);
        c5_cols[2].push(z2);
    }
    let c5_mat = ColMatrix::from_cols(c5_cols);
    let bin_cfg = BinscatterConfig {
        n_bins: None,
        poly_degree: 0,
        partition: PartitionScheme::Quantile,
        confidence_level: 0.95,
        n_band_draws: 1000,
        seed: 20261230,
    };

    let (w5_med, w5_min, w5_max, bin_res) =
        bench_fn(|| binscatter(&x5, &y5, &w5, Some(&c5_mat), None, &bin_cfg).unwrap());

    // -----------------------------------------------------------------------
    // Workload 6: DFL Reweighted RIF-Oaxaca (N = 100,000, Gini RIF) &
    //             Hierarchical Spatial Segregation (T = 50,000 tracts, 4 groups)
    // -----------------------------------------------------------------------
    let n6 = 100_000usize;
    let x6_mat = ColMatrix::from_cols(x3_mat.cols[0..4].iter().map(|c| c[..n6].to_vec()).collect());
    let y6: Vec<f64> = y3[..n6].iter().map(|&v| v.exp()).collect();
    let (w6_med, w6_min, w6_max, dfl_res) = bench_fn(|| {
        dfl_oaxaca_rif(
            &y6,
            &x6_mat,
            None,
            &w3[..n6],
            &is_a3[..n6],
            RifStat::Gini,
            DensityKernel::Gaussian,
            0,
            1,
        )
        .unwrap()
    });

    let t7 = 50_000usize;
    let mut st7 = 0x7777_8888_9999_aaaa_u64;
    let mut counts7 = Vec::with_capacity(t7);
    let mut reg7 = Vec::with_capacity(t7);
    for i in 0..t7 {
        let r = (i % 50) as u64;
        reg7.push(r);
        let bias = (r as f64) / 50.0;
        counts7.push(vec![
            10.0 + 400.0 * (0.2 + 0.6 * bias) * next_u01(&mut st7),
            10.0 + 300.0 * (0.8 - 0.5 * bias) * next_u01(&mut st7),
            10.0 + 200.0 * next_u01(&mut st7),
            10.0 + 150.0 * next_u01(&mut st7),
        ]);
    }
    let (w7_med, w7_min, w7_max, seg_res) =
        bench_fn(|| hierarchical_theil_decomposition(&counts7, &reg7).unwrap());

    // Emit clean JSON to stdout.
    println!("{{");
    println!("  \"has_neon_asm\": {},", has_neon_asm());
    println!("  \"warmup\": {}, \"reps\": {},", WARMUP, REPS);
    println!("  \"workloads\": {{");
    println!("    \"inequality_500k\": {{");
    println!("      \"n\": {}, \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4},", n1, w1_med, w1_min, w1_max);
    println!("      \"checksums\": {{");
    println!("        \"gini\": {:.12},", rep1.gini);
    println!("        \"theil_l\": {:.12},", rep1.theil_l);
    println!("        \"theil_t\": {:.12},", rep1.theil_t);
    println!("        \"ge2\": {:.12},", rep1.ge2);
    println!("        \"atkinson_05\": {:.12},", rep1.atkinson_05);
    println!("        \"atkinson_10\": {:.12},", rep1.atkinson_10);
    println!("        \"atkinson_20\": {:.12},", rep1.atkinson_20);
    println!("        \"palma_ratio\": {:.12},", rep1.palma_ratio);
    println!("        \"top_1_share\": {:.12},", rep1.top_1_share);
    println!("        \"pareto_alpha\": {:.12},", rep1.pareto_tail.alpha);
    println!("        \"ge0_within\": {:.12},", ge0_dec.within);
    println!("        \"ge0_between\": {:.12},", ge0_dec.between);
    println!("        \"ge1_within\": {:.12},", ge1_dec.within);
    println!("        \"ge1_between\": {:.12}", ge1_dec.between);
    println!("      }}");
    println!("    }},");
    println!("    \"rif_hdfe_250k\": {{");
    println!("      \"n\": {}, \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4},", n2, w2_med, w2_min, w2_max);
    println!("      \"checksums\": {{");
    println!("        \"q50\": {:.12},", rif_res.rif.stat_value);
    println!("        \"density_q50\": {:.12},", rif_res.rif.density_at_q.unwrap());
    println!("        \"beta0\": {:.12},", rif_res.wls.beta[0]);
    println!("        \"beta1\": {:.12},", rif_res.wls.beta[1]);
    println!("        \"se0\": {:.12},", rif_res.wls.se[0]);
    println!("        \"df_absorbed\": {}", rif_res.df_absorbed);
    println!("      }}");
    println!("    }},");
    println!("    \"oaxaca_yun_200k\": {{");
    println!("      \"n\": {}, \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4},", n3, w3_med, w3_min, w3_max);
    println!("      \"checksums\": {{");
    println!("        \"total_gap\": {:.12},", oax_res.total_gap.estimate);
    println!("        \"explained\": {:.12},", oax_res.explained.estimate);
    println!("        \"unexplained\": {:.12},", oax_res.unexplained.estimate);
    println!("        \"endowments\": {:.12},", oax_res.endowments.estimate);
    println!("        \"coefficients\": {:.12},", oax_res.coefficients.estimate);
    println!("        \"interaction\": {:.12},", oax_res.interaction.estimate);
    println!("        \"endowments_se\": {:.12}", oax_res.endowments.se);
    println!("      }}");
    println!("    }},");
    println!("    \"chetty_mobility_500k\": {{");
    println!("      \"n\": {}, \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4},", n4, w4_med, w4_min, w4_max);
    println!("      \"checksums\": {{");
    println!("        \"alpha\": {:.12},", mob_res.alpha);
    println!("        \"beta\": {:.12},", mob_res.beta);
    println!("        \"beta_se\": {:.12},", mob_res.beta_se);
    println!("        \"r_25\": {:.12},", mob_res.r_25);
    println!("        \"r_25_se\": {:.12},", mob_res.r_25_se);
    println!("        \"ige\": {:.12},", mob_res.ige);
    println!("        \"p_1_5\": {:.12},", mob_res.p_bottom_to_top);
    println!("        \"shorrocks\": {:.12}", mob_res.shorrocks_mobility);
    println!("      }}");
    println!("    }},");
    println!("    \"binscatter_ccff_200k\": {{");
    println!("      \"n\": {}, \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4},", n5, w5_med, w5_min, w5_max);
    println!("      \"checksums\": {{");
    println!("        \"j_selected\": {},", bin_res.j_selected);
    println!("        \"j_imse_rot\": {},", bin_res.j_imse_rot);
    println!("        \"ctrl_beta0\": {:.12},", bin_res.control_betas[0]);
    println!("        \"bin0_yhat\": {:.12},", bin_res.bins[0].y_hat);
    println!("        \"bin_last_yhat\": {:.12},", bin_res.bins.last().unwrap().y_hat);
    println!("        \"wald_chi2\": {:.12}", bin_res.linearity_test.wald_chi2);
    println!("      }}");
    println!("    }},");
    println!("    \"dfl_oaxaca_rif_100k\": {{");
    println!("      \"n\": {}, \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4},", n6, w6_med, w6_min, w6_max);
    println!("      \"checksums\": {{");
    println!("        \"total_diff\": {:.12},", dfl_res.total_diff);
    println!("        \"composition_total\": {:.12},", dfl_res.composition_total);
    println!("        \"structure_total\": {:.12},", dfl_res.structure_total);
    println!("        \"pure_composition\": {:.12},", dfl_res.pure_composition);
    println!("        \"pure_structure\": {:.12}", dfl_res.pure_structure);
    println!("      }}");
    println!("    }},");
    println!("    \"segregation_hier_50k\": {{");
    println!("      \"n\": {}, \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4},", t7, w7_med, w7_min, w7_max);
    println!("      \"checksums\": {{");
    println!("        \"total_h\": {:.12},", seg_res.total_h);
    println!("        \"between_h\": {:.12},", seg_res.between_h);
    println!("        \"within_h\": {:.12},", seg_res.within_h);
    println!("        \"total_m\": {:.12}", seg_res.total_m);
    println!("      }}");
    println!("    }}");
    println!("  }}");
    println!("}}");
}
