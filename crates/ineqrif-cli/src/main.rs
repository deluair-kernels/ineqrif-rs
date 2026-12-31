mod csv_io;

use csv_io::CsvTable;
use ineqrif_core::binscatter::{BinscatterConfig, PartitionScheme, binscatter};
use ineqrif_core::inequality::{ge_subgroup_decomposition, inequality_summary};
use ineqrif_core::linalg::{ColMatrix, VcovType};
use ineqrif_core::mobility::intergenerational_mobility;
use ineqrif_core::oaxaca::{OaxacaConfig, OaxacaReference, oaxaca_blinder};
use ineqrif_core::rif::{DensityKernel, RifStat, dfl_oaxaca_rif, rif_hd_regression};
use ineqrif_core::segregation::segregation_summary;
use ineqrif_core::simd::has_neon_asm;
use std::env;
use std::process;

fn print_usage() {
    eprintln!(
        "ineqrif {} (ARM64+NEON={})\n\
         Usage:\n\
         \tineqrif ineq       <csv> --y <col> [--w <col>] [--group <col>] [--pareto-top 0.05]\n\
         \tineqrif oaxaca     <csv> --y <col> --x <c1,c2,...> --group <col> [--w <col>] [--ref pooled|groupa|groupb|reimers|cotton|neumark] [--boot 0]\n\
         \tineqrif rif        <csv> --y <col> --x <c1,c2,...> --stat q50|q10|q90|gini|var|theil_t|theil_l [--w <col>] [--fe <f1,f2>]\n\
         \tineqrif dfl-oaxaca <csv> --y <col> --x <c1,c2,...> --group <col> --stat q50|gini|var [--w <col>] [--boot 0]\n\
         \tineqrif mobility   <csv> --parent <col> --child <col> [--w <col>] [--quantiles 5]\n\
         \tineqrif binscatter <csv> --x <col> --y <col> [--w <col>] [--controls <c1,c2>] [--bins auto|N]\n\
         \tineqrif segregation <csv> --groups <g1,g2,...> [--delta 0.5]",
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

fn parse_stat(s: &str) -> Result<RifStat, String> {
    match s {
        "gini" => Ok(RifStat::Gini),
        "var" | "variance" => Ok(RifStat::Variance),
        "theil_t" => Ok(RifStat::TheilT),
        "theil_l" | "mld" => Ok(RifStat::TheilL),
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

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        print_usage();
        return Err("missing subcommand or CSV path".into());
    }
    let cmd = args[1].as_str();
    let csv_path = args[2].as_str();
    let tbl = CsvTable::from_path(csv_path)?;
    let w_vec: Vec<f64> = match get_arg(&args, "--w") {
        Some(col) => tbl.col(&col)?.to_vec(),
        None => vec![1.0; tbl.nrows],
    };

    match cmd {
        "ineq" => {
            let y_col = get_arg(&args, "--y").ok_or("missing --y")?;
            let pareto_top: f64 = get_arg(&args, "--pareto-top")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.05);
            let y = tbl.col(&y_col)?;
            let rep = inequality_summary(y, &w_vec, pareto_top)?;
            println!("{{");
            println!("  \"n_obs\": {},", rep.n_obs);
            println!("  \"mean\": {:.8},", rep.mean);
            println!("  \"gini\": {:.8},", rep.gini);
            println!("  \"theil_l\": {:.8},", rep.theil_l);
            println!("  \"theil_t\": {:.8},", rep.theil_t);
            println!("  \"ge2\": {:.8},", rep.ge2);
            println!("  \"atkinson_05\": {:.8},", rep.atkinson_05);
            println!("  \"atkinson_10\": {:.8},", rep.atkinson_10);
            println!("  \"atkinson_20\": {:.8},", rep.atkinson_20);
            println!("  \"p90_p10\": {:.8},", rep.p90_p10);
            println!("  \"palma_ratio\": {:.8},", rep.palma_ratio);
            println!("  \"top_10_share\": {:.8},", rep.top_10_share);
            println!("  \"top_1_share\": {:.8},", rep.top_1_share);
            println!("  \"pareto_alpha\": {:.8}", rep.pareto_tail.alpha);
            if let Some(gcol) = get_arg(&args, "--group") {
                let groups = tbl.col_u64(&gcol)?;
                let ge0 = ge_subgroup_decomposition(y, &w_vec, &groups, 0.0)?;
                let ge1 = ge_subgroup_decomposition(y, &w_vec, &groups, 1.0)?;
                println!(",");
                println!("  \"ge0_within\": {:.8},", ge0.within);
                println!("  \"ge0_between\": {:.8},", ge0.between);
                println!("  \"ge1_within\": {:.8},", ge1.within);
                println!("  \"ge1_between\": {:.8}", ge1.between);
            }
            println!("}}");
        }
        "oaxaca" => {
            let y_col = get_arg(&args, "--y").ok_or("missing --y")?;
            let x_str = get_arg(&args, "--x").ok_or("missing --x")?;
            let g_col = get_arg(&args, "--group").ok_or("missing --group")?;
            let ref_str = get_arg(&args, "--ref").unwrap_or_else(|| "pooled".into());
            let boot: usize = get_arg(&args, "--boot")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let x_names: Vec<String> = x_str.split(',').map(|s| s.trim().to_string()).collect();
            let x_cols: Result<Vec<Vec<f64>>, String> =
                x_names.iter().map(|c| Ok(tbl.col(c)?.to_vec())).collect();
            let x = ColMatrix::from_cols(x_cols?);
            let is_a: Vec<bool> = tbl.col(&g_col)?.iter().map(|&v| v > 0.5).collect();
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
            cfg.n_bootstrap = boot;
            let res = oaxaca_blinder(tbl.col(&y_col)?, &x, &w_vec, &is_a, None, &cfg)?;
            println!("{{");
            println!("  \"total_gap\": {:.8}, \"total_gap_se\": {:.8},", res.total_gap.estimate, res.total_gap.se);
            println!("  \"explained\": {:.8}, \"explained_se\": {:.8},", res.explained.estimate, res.explained.se);
            println!("  \"unexplained\": {:.8}, \"unexplained_se\": {:.8},", res.unexplained.estimate, res.unexplained.se);
            println!("  \"endowments\": {:.8}, \"coefficients\": {:.8}, \"interaction\": {:.8}", res.endowments.estimate, res.coefficients.estimate, res.interaction.estimate);
            println!("}}");
        }
        "rif" => {
            let y_col = get_arg(&args, "--y").ok_or("missing --y")?;
            let x_str = get_arg(&args, "--x").ok_or("missing --x")?;
            let stat_str = get_arg(&args, "--stat").unwrap_or_else(|| "q50".into());
            let stat = parse_stat(&stat_str)?;
            let x_names: Vec<String> = x_str.split(',').map(|s| s.trim().to_string()).collect();
            let x_cols: Result<Vec<Vec<f64>>, String> =
                x_names.iter().map(|c| Ok(tbl.col(c)?.to_vec())).collect();
            let x = ColMatrix::from_cols(x_cols?);
            let fe_vecs: Vec<Vec<u64>> = match get_arg(&args, "--fe") {
                Some(fe_str) => fe_str
                    .split(',')
                    .map(|c| tbl.col_u64(c.trim()))
                    .collect::<Result<Vec<_>, _>>()?,
                None => Vec::new(),
            };
            let fe_slices: Vec<&[u64]> = fe_vecs.iter().map(|v| v.as_slice()).collect();
            let res = rif_hd_regression(
                tbl.col(&y_col)?,
                &x,
                &w_vec,
                &fe_slices,
                stat,
                DensityKernel::Gaussian,
                None,
                VcovType::Hc1,
            )?;
            println!("{{");
            println!("  \"stat_value\": {:.8},", res.rif.stat_value);
            println!("  \"df_absorbed\": {},", res.df_absorbed);
            println!("  \"r_squared\": {:.8},", res.wls.r_squared);
            println!("  \"beta\": {:?},", res.wls.beta);
            println!("  \"se\": {:?}", res.wls.se);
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
            let x_cols: Result<Vec<Vec<f64>>, String> =
                x_names.iter().map(|c| Ok(tbl.col(c)?.to_vec())).collect();
            let x = ColMatrix::from_cols(x_cols?);
            let is_a: Vec<bool> = tbl.col(&g_col)?.iter().map(|&v| v > 0.5).collect();
            let res = dfl_oaxaca_rif(
                tbl.col(&y_col)?,
                &x,
                None,
                &w_vec,
                &is_a,
                stat,
                DensityKernel::Gaussian,
                boot,
                2026,
            )?;
            println!("{{");
            println!("  \"total_diff\": {:.8},", res.total_diff);
            println!("  \"composition_total\": {:.8},", res.composition_total);
            println!("  \"structure_total\": {:.8},", res.structure_total);
            println!("  \"pure_composition\": {:.8},", res.pure_composition);
            println!("  \"specification_error\": {:.8},", res.specification_error);
            println!("  \"pure_structure\": {:.8},", res.pure_structure);
            println!("  \"reweighting_error\": {:.8}", res.reweighting_error);
            println!("}}");
        }
        "mobility" => {
            let p_col = get_arg(&args, "--parent").ok_or("missing --parent")?;
            let c_col = get_arg(&args, "--child").ok_or("missing --child")?;
            let q: usize = get_arg(&args, "--quantiles")
                .and_then(|s| s.parse().ok())
                .unwrap_or(5);
            let rep =
                intergenerational_mobility(tbl.col(&p_col)?, tbl.col(&c_col)?, &w_vec, None, q)?;
            println!("{{");
            println!("  \"alpha\": {:.8}, \"beta\": {:.8}, \"beta_se\": {:.8},", rep.alpha, rep.beta, rep.beta_se);
            println!("  \"r_25\": {:.8}, \"r_25_se\": {:.8},", rep.r_25, rep.r_25_se);
            println!("  \"r_75\": {:.8}, \"ige\": {:.8},", rep.r_75, rep.ige);
            println!("  \"p_bottom_to_top\": {:.8}, \"shorrocks_mobility\": {:.8}", rep.p_bottom_to_top, rep.shorrocks_mobility);
            println!("}}");
        }
        "binscatter" => {
            let x_col = get_arg(&args, "--x").ok_or("missing --x")?;
            let y_col = get_arg(&args, "--y").ok_or("missing --y")?;
            let controls = match get_arg(&args, "--controls") {
                Some(cs) => {
                    let cols: Result<Vec<Vec<f64>>, String> =
                        cs.split(',').map(|c| Ok(tbl.col(c.trim())?.to_vec())).collect();
                    Some(ColMatrix::from_cols(cols?))
                }
                None => None,
            };
            let n_bins = get_arg(&args, "--bins").and_then(|s| {
                if s == "auto" { None } else { s.parse().ok() }
            });
            let cfg = BinscatterConfig {
                n_bins,
                partition: PartitionScheme::Quantile,
                ..BinscatterConfig::default()
            };
            let res = binscatter(
                tbl.col(&x_col)?,
                tbl.col(&y_col)?,
                &w_vec,
                controls.as_ref(),
                None,
                &cfg,
            )?;
            println!("{{");
            println!("  \"j_selected\": {}, \"j_imse_rot\": {},", res.j_selected, res.j_imse_rot);
            println!("  \"critical_pointwise\": {:.6}, \"critical_uniform\": {:.6},", res.critical_pointwise, res.critical_uniform);
            println!("  \"linearity_wald_chi2\": {:.6}, \"linearity_p_value\": {:.6e}", res.linearity_test.wald_chi2, res.linearity_test.p_value_wald);
            println!("}}");
        }
        "segregation" => {
            let g_str = get_arg(&args, "--groups").ok_or("missing --groups")?;
            let delta: f64 = get_arg(&args, "--delta")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.5);
            let g_names: Vec<&str> = g_str.split(',').map(|s| s.trim()).collect();
            let g_cols: Result<Vec<&[f64]>, String> =
                g_names.iter().map(|c| tbl.col(c)).collect();
            let g_cols = g_cols?;
            let mut counts = Vec::with_capacity(tbl.nrows);
            for i in 0..tbl.nrows {
                counts.push(g_cols.iter().map(|c| c[i]).collect());
            }
            let rep = segregation_summary(&counts, delta)?;
            println!("{{");
            println!("  \"n_tracts\": {}, \"n_groups\": {},", rep.n_tracts, rep.n_groups);
            println!("  \"duncan_d_01\": {:.8}, \"multigroup_d\": {:.8},", rep.duncan_d_01, rep.multigroup_d);
            println!("  \"theil_h\": {:.8}, \"mutual_info_m\": {:.8},", rep.theil_h, rep.mutual_info_m);
            println!("  \"atkinson_seg_01\": {:.8}", rep.atkinson_seg_01);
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
