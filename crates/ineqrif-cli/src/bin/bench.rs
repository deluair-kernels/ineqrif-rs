//! Dedicated in-process Rust benchmark & empirical verification binary (`ineqrif-bench`).
//!
//! 1. Computes exact empirical results on canonical real public datasets in `data/`:
//!    - `data/sipp1991_401k.csv` (SIPP 1991 US households, N=9,915)
//!    - `data/nlsw88.csv` (NLSW 1988 women's wages, N=2,246)
//!    - `data/chilean.csv` (Levinsohn-Petrin Chilean plant panel, N=2,544, 91 singletons)
//!    - `data/mroz.csv` (Mroz 1987 PSID women's labor supply & intergenerational schooling, N=753)
//! 2. Times large-scale in-process compute workloads (100k-500k rows, 2 warmup + 9 timed runs)
//!    with zero process-spawn overhead, emitting structured JSON for 5-engine comparison.

#[path = "../csv_io.rs"]
mod csv_io;

use csv_io::CsvTable;
use ineqrif_core::binscatter::{BinscatterConfig, PartitionScheme, binscatter};
use ineqrif_core::inequality::{ge01_subgroup_decompositions, inequality_summary};
use ineqrif_core::linalg::{ColMatrix, VcovType};
use ineqrif_core::mobility::intergenerational_mobility;
use ineqrif_core::oaxaca::{
    CategoricalGroup, OaxacaConfig, OaxacaReference, OaxacaVcov, oaxaca_blinder,
};
use ineqrif_core::rif::{
    DensityKernel, RifStat, dfl_oaxaca_rif, rif_hd_regression, rif_hd_regression_with_options,
};
use ineqrif_core::segregation::{hierarchical_theil_decomposition, segregation_summary};
use ineqrif_core::simd::has_neon_asm;
use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const WARMUP: usize = 2;
const REPS: usize = 9;

#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d1ce4_e5b9);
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
/// microdata CSV used by smoke tests.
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

/// Optional helper `--export-scale-csv <dir>` exports the large-scale empirical stress CSVs
/// so StataNow 19.5 SE and R can time the exact same large-scale workloads.
fn export_scale_csvs(dir: &str) {
    let dir_p = Path::new(dir);
    std::fs::create_dir_all(dir_p).expect("mkdir scale dir");

    // 1. SIPP 1991 50x empirical stress dataset (495,500 rows)
    let sipp = CsvTable::from_path("data/sipp1991_401k.csv").expect("load sipp1991_401k.csv");
    let pos_rows = sipp.complete_rows(&["inc", "hown", "educ"], &["inc"]).unwrap();
    let inc_base = sipp.extract_f64("inc", &pos_rows).unwrap();
    let hown_base = sipp.extract_u64("hown", &pos_rows).unwrap();
    let educ_base = sipp.extract_f64("educ", &pos_rows).unwrap();

    let mut st1 = 0x1111_2222_3333_4444_u64;
    let f_sipp = File::create(dir_p.join("sipp_scale_495k.csv")).unwrap();
    let mut out1 = BufWriter::new(f_sipp);
    writeln!(out1, "y,w,grp").unwrap();
    for rep in 0..50usize {
        for i in 0..inc_base.len() {
            let jitter = 1.0 + 0.002 * next_normal(&mut st1);
            let y = (inc_base[i] * jitter).max(1.0);
            let w = 0.5 + 2.5 * next_u01(&mut st1);
            let educ_bin = if educ_base[i] < 12.0 {
                0
            } else if educ_base[i] == 12.0 {
                1
            } else if educ_base[i] < 16.0 {
                2
            } else if educ_base[i] == 16.0 {
                3
            } else {
                4
            };
            let grp = (hown_base[i] * 5 + educ_bin) as u64;
            let _ = rep;
            writeln!(out1, "{:.10},{:.10},{}", y, w, grp).unwrap();
        }
    }
    out1.flush().unwrap();

    // 2. RIF + 2-way HDFE 250k
    let n2 = 250_000usize;
    let mut st2 = 0x2222_3333_4444_5555_u64;
    let f2 = File::create(dir_p.join("rif_hdfe_250k.csv")).unwrap();
    let mut out2 = BufWriter::new(f2);
    writeln!(out2, "y,w,fe1,fe2,x0,x1,x2,x3,x4,x5").unwrap();
    for _ in 0..n2 {
        let f1 = splitmix64(&mut st2) % 500;
        let f2 = splitmix64(&mut st2) % 200;
        let mut lin = 10.0 + 0.002 * (f1 as f64) - 0.003 * (f2 as f64);
        let mut xs = [0.0f64; 6];
        for j in 0..6 {
            let xij = next_normal(&mut st2);
            xs[j] = xij;
            lin += (0.15 - 0.03 * j as f64) * xij;
        }
        let y = lin + 0.6 * next_normal(&mut st2);
        let w = 0.5 + 2.0 * next_u01(&mut st2);
        writeln!(
            out2,
            "{:.10},{:.10},{},{},{:.10},{:.10},{:.10},{:.10},{:.10},{:.10}",
            y, w, f1, f2, xs[0], xs[1], xs[2], xs[3], xs[4], xs[5]
        )
        .unwrap();
    }
    out2.flush().unwrap();

    // 3. Oaxaca 200k
    let n3 = 200_000usize;
    let mut st3 = 0x3333_4444_5555_6666_u64;
    let f3 = File::create(dir_p.join("oaxaca_200k.csv")).unwrap();
    let mut out3 = BufWriter::new(f3);
    writeln!(out3, "y,w,grp,x0,x1,x2,x3,x4,x5,x6,x7").unwrap();
    for i in 0..n3 {
        let ga = i % 2 == 0;
        let mut lin = if ga { 10.4 } else { 10.1 };
        let mut xs = [0.0f64; 8];
        for j in 0..4 {
            let v = next_normal(&mut st3) + if ga { 0.25 } else { 0.0 };
            xs[j] = v;
            lin += (if ga { 0.22 } else { 0.17 } - 0.02 * j as f64) * v;
        }
        let c1 = (splitmix64(&mut st3) % 3) as usize;
        xs[4] = if c1 == 1 { 1.0 } else { 0.0 };
        xs[5] = if c1 == 2 { 1.0 } else { 0.0 };
        let c2 = (splitmix64(&mut st3) % 3) as usize;
        xs[6] = if c2 == 1 { 1.0 } else { 0.0 };
        xs[7] = if c2 == 2 { 1.0 } else { 0.0 };
        let y = lin + 0.15 * (c1 as f64) - 0.10 * (c2 as f64) + 0.5 * next_normal(&mut st3);
        let w = 0.5 + 2.0 * next_u01(&mut st3);
        writeln!(
            out3,
            "{:.10},{:.10},{},{:.10},{:.10},{:.10},{:.10},{:.1},{:.1},{:.1},{:.1}",
            y,
            w,
            if ga { 1 } else { 0 },
            xs[0],
            xs[1],
            xs[2],
            xs[3],
            xs[4],
            xs[5],
            xs[6],
            xs[7]
        )
        .unwrap();
    }
    out3.flush().unwrap();

    // 4. Chetty Mobility 500k
    let n4 = 500_000usize;
    let mut st4 = 0x4444_5555_6666_7777_u64;
    let f4 = File::create(dir_p.join("mobility_500k.csv")).unwrap();
    let mut out4 = BufWriter::new(f4);
    writeln!(out4, "p_inc,c_inc,w").unwrap();
    for _ in 0..n4 {
        let lp = 10.5 + 0.8 * next_normal(&mut st4);
        let lc = 6.9 + 0.34 * lp + 0.68 * next_normal(&mut st4);
        let w = 0.5 + 2.0 * next_u01(&mut st4);
        writeln!(out4, "{:.10},{:.10},{:.10}", lp.exp(), lc.exp(), w).unwrap();
    }
    out4.flush().unwrap();
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 3 && args[1] == "--export-stata-csv" {
        export_stata_csv(&args[2]);
        return;
    }
    if args.len() >= 3 && args[1] == "--export-scale-csv" {
        export_scale_csvs(&args[2]);
        return;
    }

    // =======================================================================
    // PART A: CANONICAL REAL EMPIRICAL WORKLOADS (data/*.csv)
    // =======================================================================

    // A1. SIPP 1991 Household Income Inequality (inc > 0, N = 9,910, hown subgroup decomp)
    let sipp = CsvTable::from_path("data/sipp1991_401k.csv").expect("load data/sipp1991_401k.csv");
    let sipp_pos = sipp.complete_rows(&["inc", "hown", "educ", "e401"], &["inc"]).unwrap();
    let sipp_inc = sipp.extract_f64("inc", &sipp_pos).unwrap();
    let sipp_hown = sipp.extract_u64("hown", &sipp_pos).unwrap();
    let sipp_educ = sipp.extract_f64("educ", &sipp_pos).unwrap();
    let sipp_w1 = vec![1.0; sipp_inc.len()];

    let (e1_med, e1_min, e1_max, (sipp_rep, sipp_ge0, sipp_ge1)) = bench_fn(|| {
        let r = inequality_summary(&sipp_inc, &sipp_w1, 0.05).unwrap();
        let (d0, d1) = ge01_subgroup_decompositions(&sipp_inc, &sipp_w1, &sipp_hown).unwrap();
        (r, d0, d1)
    });

    // A2. NLSW 1988 Union Wage Gap Oaxaca-Blinder (log_wage, N = 1,866 complete cases)
    let nlsw = CsvTable::from_path("data/nlsw88.csv").expect("load data/nlsw88.csv");
    let nlsw_oax_rows = nlsw
        .complete_rows(&["log_wage", "grade", "ttl_exp", "tenure", "south", "smsa", "union"], &[])
        .unwrap();
    let nlsw_lw = nlsw.extract_f64("log_wage", &nlsw_oax_rows).unwrap();
    let nlsw_x = ColMatrix::from_cols(vec![
        nlsw.extract_f64("grade", &nlsw_oax_rows).unwrap(),
        nlsw.extract_f64("ttl_exp", &nlsw_oax_rows).unwrap(),
        nlsw.extract_f64("tenure", &nlsw_oax_rows).unwrap(),
        nlsw.extract_f64("south", &nlsw_oax_rows).unwrap(),
        nlsw.extract_f64("smsa", &nlsw_oax_rows).unwrap(),
    ]);
    let nlsw_union: Vec<bool> = nlsw
        .extract_f64("union", &nlsw_oax_rows)
        .unwrap()
        .into_iter()
        .map(|v| v > 0.5)
        .collect();
    let nlsw_w_oax = vec![1.0; nlsw_lw.len()];
    let nlsw_oax_cfg = OaxacaConfig::default_with_names(vec![
        "grade".into(),
        "ttl_exp".into(),
        "tenure".into(),
        "south".into(),
        "smsa".into(),
    ]);
    let (e2_med, e2_min, e2_max, nlsw_oax) = bench_fn(|| {
        oaxaca_blinder(&nlsw_lw, &nlsw_x, &nlsw_w_oax, &nlsw_union, None, &nlsw_oax_cfg).unwrap()
    });

    // A2b. NLSW 1988 DFL Reweighted RIF-Oaxaca-Blinder Union Wage Gap (q10, q50, q90, Gini)
    let nlsw_wage_u = nlsw.extract_f64("wage", &nlsw_oax_rows).unwrap();
    let nlsw_dfl_q10 = dfl_oaxaca_rif(
        &nlsw_lw, &nlsw_x, None, &nlsw_w_oax, &nlsw_union, RifStat::Quantile(0.10), DensityKernel::Gaussian, 0, 1,
    ).unwrap();
    let nlsw_dfl_q50 = dfl_oaxaca_rif(
        &nlsw_lw, &nlsw_x, None, &nlsw_w_oax, &nlsw_union, RifStat::Quantile(0.50), DensityKernel::Gaussian, 0, 1,
    ).unwrap();
    let nlsw_dfl_q90 = dfl_oaxaca_rif(
        &nlsw_lw, &nlsw_x, None, &nlsw_w_oax, &nlsw_union, RifStat::Quantile(0.90), DensityKernel::Gaussian, 0, 1,
    ).unwrap();
    let nlsw_dfl_gini = dfl_oaxaca_rif(
        &nlsw_wage_u, &nlsw_x, None, &nlsw_w_oax, &nlsw_union, RifStat::Gini, DensityKernel::Gaussian, 0, 1,
    ).unwrap();

    // A3. NLSW 1988 FFL (2009) Unconditional Quantile RIF + 2-Way HDFE (industry x occupation)
    let nlsw_rif_rows = nlsw
        .complete_rows(
            &["log_wage", "grade", "ttl_exp", "tenure", "south", "smsa", "industry", "occupation"],
            &[],
        )
        .unwrap();
    let nr_y = nlsw.extract_f64("log_wage", &nlsw_rif_rows).unwrap();
    let nr_x = ColMatrix::from_cols(vec![
        nlsw.extract_f64("grade", &nlsw_rif_rows).unwrap(),
        nlsw.extract_f64("ttl_exp", &nlsw_rif_rows).unwrap(),
        nlsw.extract_f64("tenure", &nlsw_rif_rows).unwrap(),
        nlsw.extract_f64("south", &nlsw_rif_rows).unwrap(),
        nlsw.extract_f64("smsa", &nlsw_rif_rows).unwrap(),
    ]);
    let nr_ind = nlsw.extract_u64("industry", &nlsw_rif_rows).unwrap();
    let nr_occ = nlsw.extract_u64("occupation", &nlsw_rif_rows).unwrap();
    let nr_w = vec![1.0; nr_y.len()];

    let (e3_med, e3_min, e3_max, nlsw_rif) = bench_fn(|| {
        rif_hd_regression(
            &nr_y,
            &nr_x,
            &nr_w,
            &[&nr_ind, &nr_occ],
            RifStat::Quantile(0.50),
            DensityKernel::Gaussian,
            None,
            VcovType::Hc1,
        )
        .unwrap()
    });

    // A4. Chilean Manufacturing Panel 2-Way HDFE (idvar x timevar) with Singleton Dropping & Plant CR1
    let chilean = CsvTable::from_path("data/chilean.csv").expect("load data/chilean.csv");
    let ch_rows = chilean.complete_rows(&["Y", "sX", "fX1", "fX2", "idvar", "timevar"], &[]).unwrap();
    let ch_y = chilean.extract_f64("Y", &ch_rows).unwrap();
    let ch_x = ColMatrix::from_cols(vec![
        chilean.extract_f64("sX", &ch_rows).unwrap(),
        chilean.extract_f64("fX1", &ch_rows).unwrap(),
        chilean.extract_f64("fX2", &ch_rows).unwrap(),
    ]);
    let ch_id = chilean.extract_u64("idvar", &ch_rows).unwrap();
    let ch_yr = chilean.extract_u64("timevar", &ch_rows).unwrap();
    let ch_w = vec![1.0; ch_y.len()];
    let (e4_med, e4_min, e4_max, ch_rif) = bench_fn(|| {
        rif_hd_regression_with_options(
            &ch_y,
            &ch_x,
            &ch_w,
            &[&ch_id, &ch_yr],
            RifStat::Quantile(0.50),
            DensityKernel::Gaussian,
            None,
            VcovType::Cluster(&ch_id),
            true,
        )
        .unwrap()
    });

    // A5. Mroz (1987) PSID Intergenerational Schooling Mobility (parent avg educ -> daughter educ)
    let mroz = CsvTable::from_path("data/mroz.csv").expect("load data/mroz.csv");
    let mroz_rows = mroz.complete_rows(&["motheduc", "fatheduc", "educ"], &[]).unwrap();
    let m_moth = mroz.extract_f64("motheduc", &mroz_rows).unwrap();
    let m_fath = mroz.extract_f64("fatheduc", &mroz_rows).unwrap();
    let m_par: Vec<f64> = m_moth.iter().zip(&m_fath).map(|(a, b)| 0.5 * (a + b)).collect();
    let m_child = mroz.extract_f64("educ", &mroz_rows).unwrap();
    let m_w = vec![1.0; m_par.len()];
    let (e5_med, e5_min, e5_max, mroz_mob) = bench_fn(|| {
        intergenerational_mobility(&m_par, &m_child, &m_w, None, 5).unwrap()
    });

    // A6. SIPP 1991 CCFF (2024) Optimal Binscatter: Household Income vs Age (with controls)
    let sipp_all = sipp.complete_rows(&["age", "inc", "educ", "fsize", "marr", "hown"], &[]).unwrap();
    let sb_age = sipp.extract_f64("age", &sipp_all).unwrap();
    let sb_inc = sipp.extract_f64("inc", &sipp_all).unwrap();
    let sb_ctrl = ColMatrix::from_cols(vec![
        sipp.extract_f64("educ", &sipp_all).unwrap(),
        sipp.extract_f64("fsize", &sipp_all).unwrap(),
        sipp.extract_f64("marr", &sipp_all).unwrap(),
        sipp.extract_f64("hown", &sipp_all).unwrap(),
    ]);
    let sb_w = vec![1.0; sb_age.len()];
    let sb_cfg = BinscatterConfig::default();
    let (e6_med, e6_min, e6_max, sipp_bin) = bench_fn(|| {
        binscatter(&sb_age, &sb_inc, &sb_w, Some(&sb_ctrl), None, &sb_cfg).unwrap()
    });

    // A7. NLSW 1988 Occupational Segregation by Race (13 occupations x 3 racial groups)
    let seg_rows = nlsw.complete_rows(&["occupation", "race"], &[]).unwrap();
    let occ_col = nlsw.extract_u64("occupation", &seg_rows).unwrap();
    let race_col = nlsw.extract_u64("race", &seg_rows).unwrap();
    let mut occ_counts: BTreeMap<u64, [f64; 3]> = BTreeMap::new();
    for (&o, &r) in occ_col.iter().zip(&race_col) {
        let entry = occ_counts.entry(o).or_insert([0.0; 3]);
        if (1..=3).contains(&r) {
            entry[(r - 1) as usize] += 1.0;
        }
    }
    let nlsw_seg_mat: Vec<Vec<f64>> = occ_counts.values().map(|a| a.to_vec()).collect();
    let nlsw_seg = segregation_summary(&nlsw_seg_mat, 0.5).unwrap();

    // =======================================================================
    // PART B: LARGE-SCALE STRESS WORKLOADS (100k - 500k rows)
    // =======================================================================

    // B1. Real SIPP 1991 50x Empirical Stress Workload (N = 495,500, 10 educ x hown groups)
    let n1 = sipp_inc.len() * 50;
    let mut st1 = 0x1111_2222_3333_4444_u64;
    let mut y1 = Vec::with_capacity(n1);
    let mut w1 = Vec::with_capacity(n1);
    let mut g1 = Vec::with_capacity(n1);
    for _rep in 0..50usize {
        for i in 0..sipp_inc.len() {
            let jitter = 1.0 + 0.002 * next_normal(&mut st1);
            y1.push((sipp_inc[i] * jitter).max(1.0));
            w1.push(0.5 + 2.5 * next_u01(&mut st1));
            let educ_bin = if sipp_educ[i] < 12.0 {
                0
            } else if sipp_educ[i] == 12.0 {
                1
            } else if sipp_educ[i] < 16.0 {
                2
            } else if sipp_educ[i] == 16.0 {
                3
            } else {
                4
            };
            g1.push(sipp_hown[i] * 5 + educ_bin);
        }
    }
    let (w1_med, w1_min, w1_max, (rep1, ge0_dec, ge1_dec)) = bench_fn(|| {
        let r = inequality_summary(&y1, &w1, 0.05).unwrap();
        let (d0, d1) = ge01_subgroup_decompositions(&y1, &w1, &g1).unwrap();
        (r, d0, d1)
    });

    // B2. FFL (2009) Unconditional Quantile RIF + 2-Way HDFE (N = 250,000, 500x200 FE)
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

    // B3. Kitagawa-Oaxaca-Blinder Twofold+Threefold + Yun + Jann Exact suest SEs (N = 200,000)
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
        let c1 = (splitmix64(&mut st3) % 3) as usize;
        x3_cols[4].push(if c1 == 1 { 1.0 } else { 0.0 });
        x3_cols[5].push(if c1 == 2 { 1.0 } else { 0.0 });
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
        vcov: OaxacaVcov::Hc1,
    };
    let (w3_med, w3_min, w3_max, oax_res) =
        bench_fn(|| oaxaca_blinder(&y3, &x3_mat, &w3, &is_a3, None, &oax_cfg).unwrap());

    // B4. Chetty et al. (2014) Intergenerational Mobility (N = 500,000)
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

    // B5. CCFF (2024) Optimal Binscatter (N = 200,000, 3 controls)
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

    // B6. DFL Reweighted RIF-Oaxaca (N = 100,000, Gini RIF)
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

    // B7. Hierarchical Spatial Segregation (T = 50,000 tracts, 4 groups, 50 regions)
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

    // Emit structured JSON to stdout.
    println!("{{");
    println!("  \"has_neon_asm\": {},", has_neon_asm());
    println!("  \"warmup\": {}, \"reps\": {},", WARMUP, REPS);
    println!("  \"empirical\": {{");
    println!("    \"sipp1991_ineq\": {{");
    println!("      \"n\": {}, \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4},", sipp_rep.n_obs, e1_med, e1_min, e1_max);
    println!("      \"checksums\": {{");
    println!("        \"mean\": {:.12}, \"gini\": {:.12}, \"gini_se\": {:.12},", sipp_rep.mean, sipp_rep.gini, sipp_rep.gini_se);
    println!("        \"theil_l\": {:.12}, \"theil_l_se\": {:.12}, \"theil_t\": {:.12}, \"theil_t_se\": {:.12},", sipp_rep.theil_l, sipp_rep.theil_l_se, sipp_rep.theil_t, sipp_rep.theil_t_se);
    println!("        \"ge2\": {:.12}, \"atkinson_05\": {:.12}, \"atkinson_10\": {:.12}, \"atkinson_20\": {:.12},", sipp_rep.ge2, sipp_rep.atkinson_05, sipp_rep.atkinson_10, sipp_rep.atkinson_20);
    println!("        \"palma_ratio\": {:.12}, \"top_10_share\": {:.12}, \"top_1_share\": {:.12}, \"pareto_alpha\": {:.12},", sipp_rep.palma_ratio, sipp_rep.top_10_share, sipp_rep.top_1_share, sipp_rep.pareto_tail.alpha);
    println!("        \"ge0_within\": {:.12}, \"ge0_between\": {:.12}, \"ge1_within\": {:.12}, \"ge1_between\": {:.12}", sipp_ge0.within, sipp_ge0.between, sipp_ge1.within, sipp_ge1.between);
    println!("      }}");
    println!("    }},");
    println!("    \"nlsw88_oaxaca\": {{");
    println!("      \"n\": {}, \"n_a\": {}, \"n_b\": {}, \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4},", nlsw_lw.len(), nlsw_oax.n_a, nlsw_oax.n_b, e2_med, e2_min, e2_max);
    println!("      \"checksums\": {{");
    println!("        \"mean_y_a\": {:.12}, \"mean_y_b\": {:.12}, \"total_gap\": {:.12}, \"total_gap_se\": {:.12},", nlsw_oax.mean_y_a, nlsw_oax.mean_y_b, nlsw_oax.total_gap.estimate, nlsw_oax.total_gap.se);
    println!("        \"explained\": {:.12}, \"explained_se\": {:.12}, \"unexplained\": {:.12}, \"unexplained_se\": {:.12},", nlsw_oax.explained.estimate, nlsw_oax.explained.se, nlsw_oax.unexplained.estimate, nlsw_oax.unexplained.se);
    println!("        \"endowments\": {:.12}, \"coefficients\": {:.12}, \"interaction\": {:.12}", nlsw_oax.endowments.estimate, nlsw_oax.coefficients.estimate, nlsw_oax.interaction.estimate);
    println!("      }}");
    println!("    }},");
    println!("    \"nlsw88_dfl_oaxaca\": {{");
    println!("      \"n\": {},", nlsw_lw.len());
    println!("      \"q10\": {{ \"total\": {:.8}, \"pure_comp\": {:.8}, \"spec_err\": {:.8}, \"pure_struct\": {:.8}, \"rw_err\": {:.8} }},", nlsw_dfl_q10.total_diff, nlsw_dfl_q10.pure_composition, nlsw_dfl_q10.specification_error, nlsw_dfl_q10.pure_structure, nlsw_dfl_q10.reweighting_error);
    println!("      \"q50\": {{ \"total\": {:.8}, \"pure_comp\": {:.8}, \"spec_err\": {:.8}, \"pure_struct\": {:.8}, \"rw_err\": {:.8} }},", nlsw_dfl_q50.total_diff, nlsw_dfl_q50.pure_composition, nlsw_dfl_q50.specification_error, nlsw_dfl_q50.pure_structure, nlsw_dfl_q50.reweighting_error);
    println!("      \"q90\": {{ \"total\": {:.8}, \"pure_comp\": {:.8}, \"spec_err\": {:.8}, \"pure_struct\": {:.8}, \"rw_err\": {:.8} }},", nlsw_dfl_q90.total_diff, nlsw_dfl_q90.pure_composition, nlsw_dfl_q90.specification_error, nlsw_dfl_q90.pure_structure, nlsw_dfl_q90.reweighting_error);
    println!("      \"gini\": {{ \"total\": {:.8}, \"pure_comp\": {:.8}, \"spec_err\": {:.8}, \"pure_struct\": {:.8}, \"rw_err\": {:.8} }}", nlsw_dfl_gini.total_diff, nlsw_dfl_gini.pure_composition, nlsw_dfl_gini.specification_error, nlsw_dfl_gini.pure_structure, nlsw_dfl_gini.reweighting_error);
    println!("    }},");
    println!("    \"nlsw88_rif_hdfe\": {{");
    println!("      \"n\": {}, \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4},", nr_y.len(), e3_med, e3_min, e3_max);
    println!("      \"checksums\": {{");
    println!("        \"q50\": {:.12}, \"density_q50\": {:.12}, \"df_absorbed\": {},", nlsw_rif.rif.stat_value, nlsw_rif.rif.density_at_q.unwrap(), nlsw_rif.df_absorbed);
    println!("        \"beta_grade\": {:.12}, \"se_grade\": {:.12}, \"beta_exp\": {:.12}, \"beta_tenure\": {:.12}, \"beta_south\": {:.12}, \"beta_smsa\": {:.12}", nlsw_rif.wls.beta[0], nlsw_rif.wls.se[0], nlsw_rif.wls.beta[1], nlsw_rif.wls.beta[2], nlsw_rif.wls.beta[3], nlsw_rif.wls.beta[4]);
    println!("      }}");
    println!("    }},");
    println!("    \"chilean_rif_hdfe\": {{");
    println!("      \"n_raw\": {}, \"n_used\": {}, \"n_singletons_dropped\": {}, \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4},", ch_y.len(), ch_rif.wls.n_obs, ch_rif.n_singletons_dropped, e4_med, e4_min, e4_max);
    println!("      \"checksums\": {{");
    println!("        \"q50\": {:.12}, \"df_absorbed\": {}, \"n_clusters\": {},", ch_rif.rif.stat_value, ch_rif.df_absorbed, ch_rif.wls.n_clusters.unwrap_or(0));
    println!("        \"beta_sX\": {:.12}, \"se_sX\": {:.12}, \"beta_fX1\": {:.12}, \"beta_fX2\": {:.12}", ch_rif.wls.beta[0], ch_rif.wls.se[0], ch_rif.wls.beta[1], ch_rif.wls.beta[2]);
    println!("      }}");
    println!("    }},");
    println!("    \"mroz_mobility\": {{");
    println!("      \"n\": {}, \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4},", mroz_mob.n_obs, e5_med, e5_min, e5_max);
    println!("      \"checksums\": {{");
    println!("        \"alpha\": {:.12}, \"beta\": {:.12}, \"beta_se\": {:.12}, \"r_25\": {:.12}, \"r_25_se\": {:.12}, \"r_75\": {:.12}, \"p_1_5\": {:.12}, \"shorrocks\": {:.12}", mroz_mob.alpha, mroz_mob.beta, mroz_mob.beta_se, mroz_mob.r_25, mroz_mob.r_25_se, mroz_mob.r_75, mroz_mob.p_bottom_to_top, mroz_mob.shorrocks_mobility);
    println!("      }}");
    println!("    }},");
    println!("    \"sipp1991_binscatter\": {{");
    println!("      \"n\": {}, \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4},", sipp_bin.n_obs, e6_med, e6_min, e6_max);
    println!("      \"checksums\": {{");
    println!("        \"j_selected\": {}, \"j_imse_rot\": {}, \"ctrl_beta_educ\": {:.12}, \"wald_chi2\": {:.12}, \"wald_p_value\": {:.12e}", sipp_bin.j_selected, sipp_bin.j_imse_rot, sipp_bin.control_betas[0], sipp_bin.linearity_test.wald_chi2, sipp_bin.linearity_test.p_value_wald);
    println!("      }}");
    println!("    }},");
    println!("    \"nlsw88_segregation\": {{");
    println!("      \"n_tracts\": {}, \"n_groups\": {}, \"total_pop\": {:.1},", nlsw_seg.n_tracts, nlsw_seg.n_groups, nlsw_seg.total_pop);
    println!("      \"checksums\": {{");
    println!("        \"duncan_d_01\": {:.12}, \"gorard_seg_0\": {:.12}, \"multigroup_d\": {:.12}, \"theil_h\": {:.12}, \"mutual_info_m\": {:.12}, \"atkinson_seg_01\": {:.12}", nlsw_seg.duncan_d_01, nlsw_seg.gorard_seg_0, nlsw_seg.multigroup_d, nlsw_seg.theil_h, nlsw_seg.mutual_info_m, nlsw_seg.atkinson_seg_01);
    println!("      }}");
    println!("    }}");
    println!("  }},");
    println!("  \"workloads\": {{");
    println!("    \"sipp_scale_ineq_495k\": {{");
    println!("      \"n\": {}, \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4},", n1, w1_med, w1_min, w1_max);
    println!("      \"checksums\": {{");
    println!("        \"gini\": {:.12},", rep1.gini);
    println!("        \"gini_se\": {:.12},", rep1.gini_se);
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
