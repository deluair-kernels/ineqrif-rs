mod csv_io;

use csv_io::CsvTable;
use ineqrif_core::binscatter::{BinscatterConfig, PartitionScheme, binscatter};
use ineqrif_core::inequality::{ge01_subgroup_decompositions, inequality_summary};
use ineqrif_core::linalg::{ColMatrix, VcovType};
use ineqrif_core::mobility::intergenerational_mobility;
use ineqrif_core::oaxaca::{OaxacaConfig, OaxacaReference, OaxacaVcov, oaxaca_blinder};
use ineqrif_core::rif::{DensityKernel, RifStat, dfl_oaxaca_rif, rif_hd_regression_with_options};
use ineqrif_core::segregation::{hierarchical_theil_decomposition, segregation_summary};
use ineqrif_core::simd::has_neon_asm;
use std::env;
use std::process;

fn print_usage() {
    eprintln!(
        "ineqrif {} (ARM64+NEON={})\n\
         Usage:\n\
         \tineqrif ineq       <csv> --y <col> [--w <col>] [--group <col>] [--pareto-top 0.05] [--positive-only]\n\
         \tineqrif oaxaca     <csv> --y <col> --x <c1,c2,...> --group <col> [--w <col>] [--ref pooled|groupa|groupb|reimers|cotton|neumark] [--vcov classical|hc0|hc1|hc2|hc3|cr1|cr3] [--cluster <col>] [--boot 0]\n\
         \tineqrif rif        <csv> --y <col> --x <c1,c2,...> --stat mean|q10|q50|q90|gini|var|theil_t|theil_l|atkinson10|palma|top10|top1|iqr90_10|q90_10|lq90_10 [--w <col>] [--fe <f1,f2>] [--vcov classical|hc0|hc1|hc2|hc3|cr1|cr3|hac] [--cluster <col>] [--drop-singletons]\n\
         \tineqrif dfl-oaxaca <csv> --y <col> --x <c1,c2,...> --group <col> --stat q50|gini|var|theil_t|theil_l [--w <col>] [--boot 0]\n\
         \tineqrif mobility   <csv> --parent <col> --child <col> [--w <col>] [--cluster <col>] [--quantiles 5]\n\
         \tineqrif binscatter <csv> --x <col> --y <col> [--w <col>] [--controls <c1,c2>] [--cluster <col>] [--bins auto|N] [--degree 0|1|2] [--partition quantile|even]\n\
         \tineqrif segregation <csv> --groups <g1,g2,...> [--region <col>] [--delta 0.5]",
        env!("CARGO_PKG_VERSION"),
        has_neon_asm()
    );
}

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    for i in 0..args.len().saturating_sub(1) {
        if args[i] == flag {
            return Some(args[i + 1].clone());
        }
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.8}")
    } else {
        "null".to_string()
    }
}

fn json_vec(vs: &[f64]) -> String {
    let parts: Vec<String> = vs.iter().map(|&v| json_f64(v)).collect();
    format!("[{}]", parts.join(", "))
}

fn parse_stat(s: &str) -> Result<RifStat, String> {
    match s {
        "mean" => Ok(RifStat::Mean),
        "gini" => Ok(RifStat::Gini),
        "var" | "variance" => Ok(RifStat::Variance),
        "theil_t" => Ok(RifStat::TheilT),
        "theil_l" | "mld" => Ok(RifStat::TheilL),
        "atkinson05" => Ok(RifStat::Atkinson(0.5)),
        "atkinson10" => Ok(RifStat::Atkinson(1.0)),
        "atkinson20" => Ok(RifStat::Atkinson(2.0)),
        "palma" => Ok(RifStat::Palma),
        "top10" => Ok(RifStat::TopShare(0.10)),
        "top1" => Ok(RifStat::TopShare(0.01)),
        "iqr90_10" => Ok(RifStat::InterquantileRange {
            tau_hi: 0.90,
            tau_lo: 0.10,
        }),
        "q90_10" => Ok(RifStat::QuantileRatio {
            tau_hi: 0.90,
            tau_lo: 0.10,
        }),
        "lq90_10" => Ok(RifStat::LogQuantileRatio {
            tau_hi: 0.90,
            tau_lo: 0.10,
        }),
        other if other.starts_with('q') => {
            let num: f64 = other[1..]
                .parse()
                .map_err(|_| format!("invalid quantile stat '{other}'"))?;
            let tau = if num > 1.0 { num / 100.0 } else { num };
            Ok(RifStat::Quantile(tau))
        }
        other => Err(format!("unknown RIF stat '{other}'")),
    }
}

fn parse_oaxaca_vcov(s: &str) -> OaxacaVcov {
    match s {
        "classical" | "ols" => OaxacaVcov::Classical,
        "hc0" => OaxacaVcov::Hc0,
        "hc2" => OaxacaVcov::Hc2,
        "hc3" => OaxacaVcov::Hc3,
        "cr1" | "cluster" => OaxacaVcov::ClusterCr1,
        "cr3" | "cv3" => OaxacaVcov::ClusterCr3,
        _ => OaxacaVcov::Hc1,
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        print_usage();
        return Err("missing subcommand or CSV path".into());
    }
    let cmd = args[1].as_str();
    let csv_path = args[2].as_str();
    let tbl = CsvTable::from_path(csv_path)?;
    let w_col = get_arg(&args, "--w");

    match cmd {
        "ineq" => {
            let y_col = get_arg(&args, "--y").ok_or("missing --y")?;
            let g_col = get_arg(&args, "--group");
            let pareto_top: f64 = get_arg(&args, "--pareto-top")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.05);
            let positive_only = has_flag(&args, "--positive-only");

            let mut req: Vec<&str> = vec![y_col.as_str()];
            let mut pos: Vec<&str> = Vec::new();
            if positive_only {
                pos.push(y_col.as_str());
            }
            if let Some(ref wc) = w_col {
                req.push(wc.as_str());
                pos.push(wc.as_str());
            }
            if let Some(ref gc) = g_col {
                req.push(gc.as_str());
            }
            let rows = tbl.complete_rows(&req, &pos)?;
            let y = tbl.extract_f64(&y_col, &rows)?;
            let w = match &w_col {
                Some(wc) => tbl.extract_f64(wc, &rows)?,
                None => vec![1.0; rows.len()],
            };

            let rep = inequality_summary(&y, &w, pareto_top)?;
            println!("{{");
            println!("  \"n_rows_raw\": {},", tbl.nrows);
            println!("  \"n_obs\": {},", rep.n_obs);
            println!("  \"n_nonpositive\": {},", rep.n_nonpositive);
            println!("  \"mean\": {},", json_f64(rep.mean));
            println!("  \"gini\": {},", json_f64(rep.gini));
            println!("  \"gini_se\": {},", json_f64(rep.gini_se));
            println!("  \"theil_l\": {},", json_f64(rep.theil_l));
            println!("  \"theil_l_se\": {},", json_f64(rep.theil_l_se));
            println!("  \"theil_t\": {},", json_f64(rep.theil_t));
            println!("  \"theil_t_se\": {},", json_f64(rep.theil_t_se));
            println!("  \"ge2\": {},", json_f64(rep.ge2));
            println!("  \"ge2_se\": {},", json_f64(rep.ge2_se));
            println!("  \"atkinson_05\": {},", json_f64(rep.atkinson_05));
            println!("  \"atkinson_10\": {},", json_f64(rep.atkinson_10));
            println!("  \"atkinson_10_se\": {},", json_f64(rep.atkinson_10_se));
            println!("  \"atkinson_20\": {},", json_f64(rep.atkinson_20));
            println!("  \"p90_p10\": {},", json_f64(rep.p90_p10));
            println!("  \"palma_ratio\": {},", json_f64(rep.palma_ratio));
            println!("  \"top_10_share\": {},", json_f64(rep.top_10_share));
            println!("  \"top_1_share\": {},", json_f64(rep.top_1_share));
            println!("  \"pareto_alpha\": {}", json_f64(rep.pareto_tail.alpha));
            if let Some(gc) = g_col
                && rep.n_nonpositive == 0
            {
                let groups = tbl.extract_u64(&gc, &rows)?;
                let (ge0, ge1) = ge01_subgroup_decompositions(&y, &w, &groups)?;
                println!(",");
                println!("  \"ge0_within\": {},", json_f64(ge0.within));
                println!("  \"ge0_between\": {},", json_f64(ge0.between));
                println!("  \"ge1_within\": {},", json_f64(ge1.within));
                println!("  \"ge1_between\": {}", json_f64(ge1.between));
            }
            println!("}}");
        }
        "oaxaca" => {
            let y_col = get_arg(&args, "--y").ok_or("missing --y")?;
            let x_str = get_arg(&args, "--x").ok_or("missing --x")?;
            let g_col = get_arg(&args, "--group").ok_or("missing --group")?;
            let cl_col = get_arg(&args, "--cluster");
            let ref_str = get_arg(&args, "--ref").unwrap_or_else(|| "pooled".into());
            let vcov_str = get_arg(&args, "--vcov").unwrap_or_else(|| "hc1".into());
            let boot: usize = get_arg(&args, "--boot")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let x_names: Vec<String> = x_str.split(',').map(|s| s.trim().to_string()).collect();

            let mut req: Vec<&str> = vec![y_col.as_str(), g_col.as_str()];
            for xn in &x_names {
                req.push(xn.as_str());
            }
            let mut pos: Vec<&str> = Vec::new();
            if let Some(ref wc) = w_col {
                req.push(wc.as_str());
                pos.push(wc.as_str());
            }
            if let Some(ref cc) = cl_col {
                req.push(cc.as_str());
            }
            let rows = tbl.complete_rows(&req, &pos)?;
            let y = tbl.extract_f64(&y_col, &rows)?;
            let w = match &w_col {
                Some(wc) => tbl.extract_f64(wc, &rows)?,
                None => vec![1.0; rows.len()],
            };
            let x_cols: Result<Vec<Vec<f64>>, String> = x_names
                .iter()
                .map(|c| tbl.extract_f64(c, &rows))
                .collect();
            let x = ColMatrix::from_cols(x_cols?);
            let g_vals = tbl.extract_f64(&g_col, &rows)?;
            let is_a: Vec<bool> = g_vals.iter().map(|&v| v > 0.5).collect();
            let cl_vec = match &cl_col {
                Some(cc) => Some(tbl.extract_u64(cc, &rows)?),
                None => None,
            };

            let reference = match ref_str.as_str() {
                "groupa" => OaxacaReference::GroupA,
                "groupb" => OaxacaReference::GroupB,
                "reimers" => OaxacaReference::Reimers,
                "cotton" => OaxacaReference::Cotton,
                "neumark" => OaxacaReference::Neumark,
                _ => OaxacaReference::Pooled,
            };
            let mut cfg = OaxacaConfig::default_with_names(x_names);
            cfg.reference = reference;
            cfg.vcov = parse_oaxaca_vcov(&vcov_str);
            cfg.n_bootstrap = boot;
            let res = oaxaca_blinder(&y, &x, &w, &is_a, cl_vec.as_deref(), &cfg)?;
            println!("{{");
            println!("  \"n_obs\": {}, \"n_a\": {}, \"n_b\": {},", rows.len(), res.n_a, res.n_b);
            println!(
                "  \"total_gap\": {}, \"total_gap_se\": {},",
                json_f64(res.total_gap.estimate),
                json_f64(res.total_gap.se)
            );
            println!(
                "  \"explained\": {}, \"explained_se\": {},",
                json_f64(res.explained.estimate),
                json_f64(res.explained.se)
            );
            println!(
                "  \"unexplained\": {}, \"unexplained_se\": {},",
                json_f64(res.unexplained.estimate),
                json_f64(res.unexplained.se)
            );
            println!(
                "  \"endowments\": {}, \"coefficients\": {}, \"interaction\": {}",
                json_f64(res.endowments.estimate),
                json_f64(res.coefficients.estimate),
                json_f64(res.interaction.estimate)
            );
            println!("}}");
        }
        "rif" => {
            let y_col = get_arg(&args, "--y").ok_or("missing --y")?;
            let x_str = get_arg(&args, "--x").ok_or("missing --x")?;
            let stat_str = get_arg(&args, "--stat").unwrap_or_else(|| "q50".into());
            let stat = parse_stat(&stat_str)?;
            let vcov_str = get_arg(&args, "--vcov").unwrap_or_else(|| "hc1".into());
            let cl_col = get_arg(&args, "--cluster");
            let drop_singletons = has_flag(&args, "--drop-singletons");
            let x_names: Vec<String> = x_str.split(',').map(|s| s.trim().to_string()).collect();
            let fe_names: Vec<String> = match get_arg(&args, "--fe") {
                Some(fe_str) => fe_str.split(',').map(|s| s.trim().to_string()).collect(),
                None => Vec::new(),
            };

            let mut req: Vec<&str> = vec![y_col.as_str()];
            for xn in &x_names {
                req.push(xn.as_str());
            }
            for fnm in &fe_names {
                req.push(fnm.as_str());
            }
            let mut pos: Vec<&str> = Vec::new();
            if let Some(ref wc) = w_col {
                req.push(wc.as_str());
                pos.push(wc.as_str());
            }
            if let Some(ref cc) = cl_col {
                req.push(cc.as_str());
            }
            let rows = tbl.complete_rows(&req, &pos)?;
            let y = tbl.extract_f64(&y_col, &rows)?;
            let w = match &w_col {
                Some(wc) => tbl.extract_f64(wc, &rows)?,
                None => vec![1.0; rows.len()],
            };
            let x_cols: Result<Vec<Vec<f64>>, String> = x_names
                .iter()
                .map(|c| tbl.extract_f64(c, &rows))
                .collect();
            let x = ColMatrix::from_cols(x_cols?);
            let fe_vecs: Result<Vec<Vec<u64>>, String> = fe_names
                .iter()
                .map(|c| tbl.extract_u64(c, &rows))
                .collect();
            let fe_vecs = fe_vecs?;
            let fe_slices: Vec<&[u64]> = fe_vecs.iter().map(|v| v.as_slice()).collect();
            let cl_vec = match &cl_col {
                Some(cc) => Some(tbl.extract_u64(cc, &rows)?),
                None => None,
            };
            let vcov_type = match vcov_str.as_str() {
                "classical" | "ols" => VcovType::Classical,
                "hc0" => VcovType::Hc0,
                "hc2" => VcovType::Hc2,
                "hc3" => VcovType::Hc3,
                "hac" => VcovType::Hac { max_lag: 0 },
                "cr3" | "cv3" => {
                    let cl = cl_vec.as_deref().ok_or("--vcov cr3 requires --cluster <col>")?;
                    VcovType::ClusterCr3(cl)
                }
                _ if cl_vec.is_some() => VcovType::Cluster(cl_vec.as_deref().unwrap()),
                _ => VcovType::Hc1,
            };

            let res = rif_hd_regression_with_options(
                &y,
                &x,
                &w,
                &fe_slices,
                stat,
                DensityKernel::Gaussian,
                None,
                vcov_type,
                drop_singletons,
            )?;
            println!("{{");
            println!("  \"n_obs\": {},", res.wls.n_obs);
            println!("  \"n_singletons_dropped\": {},", res.n_singletons_dropped);
            println!("  \"stat_value\": {},", json_f64(res.rif.stat_value));
            println!("  \"df_absorbed\": {},", res.df_absorbed);
            println!("  \"rank\": {},", res.wls.rank);
            println!("  \"r_squared\": {},", json_f64(res.wls.r_squared));
            println!("  \"beta\": {},", json_vec(&res.wls.beta));
            println!("  \"se\": {}", json_vec(&res.wls.se));
            println!("}}");
        }
        "dfl-oaxaca" => {
            let y_col = get_arg(&args, "--y").ok_or("missing --y")?;
            let x_str = get_arg(&args, "--x").ok_or("missing --x")?;
            let g_col = get_arg(&args, "--group").ok_or("missing --group")?;
            let stat_str = get_arg(&args, "--stat").unwrap_or_else(|| "q50".into());
            let boot: usize = get_arg(&args, "--boot")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let stat = parse_stat(&stat_str)?;
            let x_names: Vec<String> = x_str.split(',').map(|s| s.trim().to_string()).collect();

            let mut req: Vec<&str> = vec![y_col.as_str(), g_col.as_str()];
            for xn in &x_names {
                req.push(xn.as_str());
            }
            let mut pos: Vec<&str> = Vec::new();
            if let Some(ref wc) = w_col {
                req.push(wc.as_str());
                pos.push(wc.as_str());
            }
            let rows = tbl.complete_rows(&req, &pos)?;
            let y = tbl.extract_f64(&y_col, &rows)?;
            let w = match &w_col {
                Some(wc) => tbl.extract_f64(wc, &rows)?,
                None => vec![1.0; rows.len()],
            };
            let x_cols: Result<Vec<Vec<f64>>, String> = x_names
                .iter()
                .map(|c| tbl.extract_f64(c, &rows))
                .collect();
            let x = ColMatrix::from_cols(x_cols?);
            let is_a: Vec<bool> = tbl
                .extract_f64(&g_col, &rows)?
                .iter()
                .map(|&v| v > 0.5)
                .collect();
            let res = dfl_oaxaca_rif(
                &y,
                &x,
                None,
                &w,
                &is_a,
                stat,
                DensityKernel::Gaussian,
                boot,
                2026,
            )?;
            println!("{{");
            println!("  \"n_obs\": {}, \"n_a\": {}, \"n_b\": {},", rows.len(), res.n_a, res.n_b);
            println!("  \"total_diff\": {},", json_f64(res.total_diff));
            println!("  \"composition_total\": {},", json_f64(res.composition_total));
            println!("  \"structure_total\": {},", json_f64(res.structure_total));
            println!("  \"pure_composition\": {},", json_f64(res.pure_composition));
            println!("  \"specification_error\": {},", json_f64(res.specification_error));
            println!("  \"pure_structure\": {},", json_f64(res.pure_structure));
            println!("  \"reweighting_error\": {}", json_f64(res.reweighting_error));
            println!("}}");
        }
        "mobility" => {
            let p_col = get_arg(&args, "--parent").ok_or("missing --parent")?;
            let c_col = get_arg(&args, "--child").ok_or("missing --child")?;
            let cl_col = get_arg(&args, "--cluster");
            let q: usize = get_arg(&args, "--quantiles")
                .and_then(|s| s.parse().ok())
                .unwrap_or(5);

            let mut req: Vec<&str> = vec![p_col.as_str(), c_col.as_str()];
            let mut pos: Vec<&str> = Vec::new();
            if let Some(ref wc) = w_col {
                req.push(wc.as_str());
                pos.push(wc.as_str());
            }
            if let Some(ref cc) = cl_col {
                req.push(cc.as_str());
            }
            let rows = tbl.complete_rows(&req, &pos)?;
            let p_inc = tbl.extract_f64(&p_col, &rows)?;
            let c_inc = tbl.extract_f64(&c_col, &rows)?;
            let w = match &w_col {
                Some(wc) => tbl.extract_f64(wc, &rows)?,
                None => vec![1.0; rows.len()],
            };
            let cl_vec = match &cl_col {
                Some(cc) => Some(tbl.extract_u64(cc, &rows)?),
                None => None,
            };
            let rep = intergenerational_mobility(&p_inc, &c_inc, &w, cl_vec.as_deref(), q)?;
            println!("{{");
            println!("  \"n_obs\": {},", rep.n_obs);
            println!(
                "  \"alpha\": {}, \"beta\": {}, \"beta_se\": {},",
                json_f64(rep.alpha),
                json_f64(rep.beta),
                json_f64(rep.beta_se)
            );
            println!(
                "  \"r_25\": {}, \"r_25_se\": {},",
                json_f64(rep.r_25),
                json_f64(rep.r_25_se)
            );
            println!(
                "  \"r_75\": {}, \"ige\": {},",
                json_f64(rep.r_75),
                json_f64(rep.ige)
            );
            println!(
                "  \"p_bottom_to_top\": {}, \"shorrocks_mobility\": {}",
                json_f64(rep.p_bottom_to_top),
                json_f64(rep.shorrocks_mobility)
            );
            println!("}}");
        }
        "binscatter" => {
            let x_col = get_arg(&args, "--x").ok_or("missing --x")?;
            let y_col = get_arg(&args, "--y").ok_or("missing --y")?;
            let cl_col = get_arg(&args, "--cluster");
            let ctrl_names: Vec<String> = match get_arg(&args, "--controls") {
                Some(cs) => cs.split(',').map(|s| s.trim().to_string()).collect(),
                None => Vec::new(),
            };
            let n_bins = get_arg(&args, "--bins").and_then(|s| {
                if s == "auto" {
                    None
                } else {
                    s.parse().ok()
                }
            });
            let degree: usize = get_arg(&args, "--degree")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let partition = match get_arg(&args, "--partition").as_deref() {
                Some("even") => PartitionScheme::Even,
                _ => PartitionScheme::Quantile,
            };

            let mut req: Vec<&str> = vec![x_col.as_str(), y_col.as_str()];
            for cn in &ctrl_names {
                req.push(cn.as_str());
            }
            let mut pos: Vec<&str> = Vec::new();
            if let Some(ref wc) = w_col {
                req.push(wc.as_str());
                pos.push(wc.as_str());
            }
            if let Some(ref cc) = cl_col {
                req.push(cc.as_str());
            }
            let rows = tbl.complete_rows(&req, &pos)?;
            let x_vec = tbl.extract_f64(&x_col, &rows)?;
            let y_vec = tbl.extract_f64(&y_col, &rows)?;
            let w = match &w_col {
                Some(wc) => tbl.extract_f64(wc, &rows)?,
                None => vec![1.0; rows.len()],
            };
            let controls = if ctrl_names.is_empty() {
                None
            } else {
                let cols: Result<Vec<Vec<f64>>, String> = ctrl_names
                    .iter()
                    .map(|c| tbl.extract_f64(c, &rows))
                    .collect();
                Some(ColMatrix::from_cols(cols?))
            };
            let cl_vec = match &cl_col {
                Some(cc) => Some(tbl.extract_u64(cc, &rows)?),
                None => None,
            };
            let cfg = BinscatterConfig {
                n_bins,
                poly_degree: degree,
                partition,
                ..BinscatterConfig::default()
            };
            let res = binscatter(
                &x_vec,
                &y_vec,
                &w,
                controls.as_ref(),
                cl_vec.as_deref(),
                &cfg,
            )?;
            println!("{{");
            println!("  \"n_obs\": {},", res.n_obs);
            println!("  \"j_selected\": {}, \"j_imse_rot\": {},", res.j_selected, res.j_imse_rot);
            println!(
                "  \"critical_pointwise\": {}, \"critical_uniform\": {},",
                json_f64(res.critical_pointwise),
                json_f64(res.critical_uniform)
            );
            println!(
                "  \"linearity_wald_chi2\": {}, \"linearity_p_value\": {}",
                json_f64(res.linearity_test.wald_chi2),
                json_f64(res.linearity_test.p_value_wald)
            );
            println!("}}");
        }
        "segregation" => {
            let g_str = get_arg(&args, "--groups").ok_or("missing --groups")?;
            let reg_col = get_arg(&args, "--region");
            let delta: f64 = get_arg(&args, "--delta")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.5);
            let g_names: Vec<String> = g_str.split(',').map(|s| s.trim().to_string()).collect();
            let mut req: Vec<&str> = g_names.iter().map(|s| s.as_str()).collect();
            if let Some(ref rc) = reg_col {
                req.push(rc.as_str());
            }
            let rows = tbl.complete_rows(&req, &[])?;
            let g_cols: Result<Vec<Vec<f64>>, String> = g_names
                .iter()
                .map(|c| tbl.extract_f64(c, &rows))
                .collect();
            let g_cols = g_cols?;
            let mut counts = Vec::with_capacity(rows.len());
            for i in 0..rows.len() {
                counts.push(g_cols.iter().map(|c| c[i]).collect());
            }
            let rep = segregation_summary(&counts, delta)?;
            println!("{{");
            println!("  \"n_tracts\": {}, \"n_groups\": {},", rep.n_tracts, rep.n_groups);
            println!(
                "  \"duncan_d_01\": {}, \"gorard_seg_0\": {}, \"multigroup_d\": {},",
                json_f64(rep.duncan_d_01),
                json_f64(rep.gorard_seg_0),
                json_f64(rep.multigroup_d)
            );
            println!(
                "  \"theil_h\": {}, \"mutual_info_m\": {},",
                json_f64(rep.theil_h),
                json_f64(rep.mutual_info_m)
            );
            println!("  \"atkinson_seg_01\": {}", json_f64(rep.atkinson_seg_01));
            if let Some(rc) = reg_col {
                let rids = tbl.extract_u64(&rc, &rows)?;
                let h = hierarchical_theil_decomposition(&counts, &rids)?;
                println!(",");
                println!("  \"between_h\": {}, \"within_h\": {},", json_f64(h.between_h), json_f64(h.within_h));
                println!("  \"between_m\": {}, \"within_m\": {}", json_f64(h.between_m), json_f64(h.within_m));
            }
            println!("}}");
        }
        _ => {
            print_usage();
            return Err(format!("unknown subcommand '{cmd}'"));
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        process::exit(1);
    }
}
