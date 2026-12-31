# `ineqrif-rs`

Zero-dependency Rust + ARM64/NEON distributional, Kitagawa-Oaxaca-Blinder, FFL RIF/HDFE/DFL, Chetty intergenerational mobility, CCFF optimal binscatter, and spatial segregation library and CLI.

Replaces core Stata (`ineqdeco`, `oaxaca`, `rifhdreg`, `oaxaca_rif`, `reghdfe`, `binscatter`, `binsreg`) and R (`dineq`, `oaxaca`, `ineq`, `fixest`, `binsreg`) labor, urban, and household-finance workflows in a single compiled workspace with zero external crate dependencies.

## Features

| Module | Methods Implemented |
|---|---|
| `inequality` | Survey-weighted Gini (weight-split-invariant Lorenz mid-rank) and Donaldson-Weymark S-Gini $G(\rho)$; Generalized Entropy $GE(\alpha)$ (Theil $L$, Theil $T$, $GE(2)$, arbitrary $\alpha$); Atkinson $A(\varepsilon)$; exact linearized RIF standard errors (Kovacevic-Binder / `rifvar`) for Gini, Theil $L$/$T$, $GE(2)$, and $A(1)$; exact Shorrocks (1980) $GE(\alpha) = GE_W + GE_B$ (including fused single-pass GE(0)+GE(1)) and Blackorby-Donaldson-Auersperg (1981) Atkinson decompositions; Kakwani progressivity & Reynolds-Smolensky redistribution ($RS = \frac{t}{1-t}K - R$); Lorenz ordinates, Palma ratio, top/bottom income shares, quantile ratios, and weighted Hill MLE Pareto tail $\hat{\alpha}$ with Piketty-Saez $\hat{\beta} = \hat{\alpha}/(\hat{\alpha}-1)$. |
| `oaxaca` | Kitagawa-Oaxaca-Blinder twofold (`GroupA`, `GroupB`, `Reimers`, `Cotton`, `Neumark`, Jann 2008 `Pooled`) and threefold (Endowments, Coefficients, Interaction) decompositions; Yun (2005) omitted-category-invariant normalization with exact contrast-matrix covariance propagation; exact Jann (2008) / `suest` cross-equation stochastic-$X$ SEs (`Classical`, `HC0`–`HC3`, `CR1`, `CR3` cluster jackknife); parallelized group fits & stratified bootstrap SEs. |
| `hdfe` & `rif` | Firpo-Fortin-Lemieux (2009) Recentered Influence Functions for `Mean`, `Quantile(tau)`, `Variance`, `Gini`, `TheilT`, `TheilL`, `Atkinson(eps)`, `Palma`, `TopShare(p)`, `InterquantileRange`, `QuantileRatio`, and `LogQuantileRatio`; multi-way weighted HDFE absorption via Symmetric Kaczmarz + Conjugate Gradient (Correia 2016) with iterative singleton pruning (`reghdfe` `dropsin`), Union-Find bipartite connected-component DoF, automatic nested-FE cluster DoF (`reghdfe` / `fixest` `fixef.K = "nested"`), parallel multi-column absorption, and single-projection multi-quantile batch estimation (`rif_hd_regression_multi`); DiNardo-Fortin-Lemieux (1996) / FFL (2018) reweighted RIF-Oaxaca-Blinder 4-way decomposition via damped IRLS logit. |
| `linalg` | Column-major SoA `ColMatrix`, L1-tiled NEON `weighted_gram_tiled` with `std::thread::scope` parallelism, rank-revealing column-pivoted Cholesky pseudoinverse (`symmetric_pivoted_pinv`) with automatic collinearity omission, and full `VcovType`: `Classical`, `Hc0`, `Hc1`, `Hc2`, `Hc3`, `Cluster` (CR1), `ClusterCr3` (MacKinnon-Nielsen-Webb 2023 leave-one-cluster-out jackknife), and Newey-West `Hac`. |
| `mobility` | Chetty, Hendren, Kline, and Saez (2014) parallel tie-averaged weighted national percentile ranks, rank-rank intercept ($\alpha$) and slope ($\beta$) with HC1/cluster SEs, absolute upward mobility ($r_{25}, r_{75}$) with exact delta-method SEs, IGE, weighted $Q \times Q$ transition matrices, $P_{1,5}$, Shorrocks mobility index, conditional rank-rank regressions, binned percentile rank-rank curves, and regional/CZ profiles evaluated on national ranks. |
| `binscatter` | Cattaneo, Crump, Farrell, and Feng (2024, AER) optimal binscatter: IMSE-optimal $J_{\text{IMSE}}$ rule-of-thumb selector, quantile-spaced & evenly-spaced partitions, piecewise-constant ($p=0$), piecewise-linear ($p=1$), and piecewise-quadratic ($p=2$) local bases, block-sparse joint semi-linear covariate adjustment, HC1/cluster pointwise CIs, Gaussian multiplier uniform confidence bands, and GLS Wald linearity specification test. |
| `segregation` | Two-group Duncan Dissimilarity $D$, Gorard segregation index, Sakoda/Morgan-Norbury multi-group $D_M$, Theil Information Theory Index $H$, White/Reardon-Firebaugh Mutual Information $M = E \cdot H$, zero-clone parallel hierarchical spatial decompositions of $H$ and $M$, Lieberson Exposure/Isolation/Interaction matrix $P^*$, James-Taeuber Atkinson segregation $A_{\text{seg}}(\delta)$, and Carrington-Troske (1997) random-allocation bias correction. |
| `simd` & `sort` | Companion raw ARM64+NEON assembly kernels (`crates/ineqrif-core/asm/neon_kernels.s`, auto-linked on `aarch64` with portable scalar fallbacks on other targets) and single-histogram 11-bit LSD radix sort for IEEE-754 `f64` order statistics. |

## Real Empirical Findings (`data/`)

All committed datasets are real public microdata and plant panels documented with provenance and SHA-256 checksums in [`data/MANIFEST.md`](data/MANIFEST.md). Every figure below is measured directly from [`benchmarks/results.json`](benchmarks/results.json) and verified against R 4.6.2 (`data.table` / `fixest`) and StataNow 19.5 SE (`reghdfe`).

### 1. Household Income Inequality & Lifecycle Binscatter — SIPP 1991 (`data/sipp1991_401k.csv`)

| Metric (`inc > 0`, $N = 9,910$ US households) | Estimate | Linearized RIF SE | Runtime (Rust+NEON) |
|---|---:|---:|---:|
| Mean household income | $37,219.66 | — | 0.23 ms |
| Gini coefficient | 0.3484 | 0.0023 | |
| Theil $L$ / $GE(0)$ (Between homeownership: 12.37%) | 0.2214 | 0.0033 | |
| Theil $T$ / $GE(1)$ (Between homeownership: 12.96%) | 0.1985 | 0.0028 | |
| Atkinson $A(0.5)$ / $A(1.0)$ / $A(2.0)$ | 0.0989 / 0.1986 / 0.4935 | — | |
| Palma ratio / Top 10% share / Top 1% share | 1.3773 / 24.74% / 3.86% | — | |
| Weighted Hill Pareto tail $\hat{\alpha}$ (top 5%) | 4.8716 | — | |
| CCFF Binscatter `inc ~ age \| educ, fsize, marr, hown` ($N = 9,915$) | $J_{\text{IMSE}} = 13$, $\hat{\beta}_{\text{educ}} = +\$3,206.57/\text{yr}$, Wald $\chi^2_{11} = 120.19$ ($p = 1.66 \times 10^{-20}$) | — | 0.53 ms |

### 2. Union Wage Gap Across the Distribution — NLSW 1988 (`data/nlsw88.csv`)

Complete-case sample ($N = 1,866$: 459 union, 1,407 non-union; covariates: `grade`, `ttl_exp`, `tenure`, `south`, `smsa`):

| Decomposition (`log_wage` / `wage`) | Total Gap | Explained / Pure Comp. | Unexplained / Pure Struct. | Spec. / Reweight Error |
|---|---:|---:|---:|---:|
| KOB Pooled Mean (`log_wage`, Jann `suest` SE) | +0.2223 (0.0252) | +0.1095 (0.0178) | +0.1128 (0.0221) | — |
| DFL RIF-Oaxaca `q10` (bottom decile) | +0.3190 | +0.1014 | **+0.1989** | +0.0145 / +0.0041 |
| DFL RIF-Oaxaca `q50` (median) | +0.2691 | +0.1339 | +0.1304 | -0.0027 / +0.0076 |
| DFL RIF-Oaxaca `q90` (top decile) | +0.0672 | +0.0825 | **-0.0211** | +0.0008 / +0.0050 |
| DFL RIF-Oaxaca `Gini` (wage dispersion) | **-0.0476** | -0.0072 | **-0.0387** | -0.0016 / -0.0001 |

*Substantive result*: Consistent with Card (1996) and Firpo-Fortin-Lemieux (2009), unionization compresses wage inequality (-0.0476 Gini), raising lower-tail wages (+0.1989 pure structure at `q10`) while slightly compressing top-decile wages (-0.0211 pure structure at `q90`).

### 3. 2-Way HDFE RIF, Intergenerational Schooling Mobility & Occupational Segregation

| Dataset & Specification | Key Estimates | Runtime |
|---|---|---:|
| `data/nlsw88.csv` (`N = 2,211`, Median `log_wage` RIF, 2-way `industry` $\times$ `occupation` FE, `df_absorbed = 24`) | $\hat{\beta}_{\text{grade}} = 0.0612$ (HC1 SE `0.0064`), $\hat{\beta}_{\text{exp}} = 0.0263$, $\hat{\beta}_{\text{tenure}} = 0.0196$, $\hat{\beta}_{\text{south}} = -0.1423$, $\hat{\beta}_{\text{smsa}} = 0.2117$ | 0.87 ms |
| `data/chilean.csv` (`N = 2,544 -> 2,453`, 91 singleton plants dropped, Median `Y` RIF, 406 plants $\times$ 11 years FE, plant CR1 nested-FE SE) | $\hat{\beta}_{sX} = 0.0617$ (CR1 SE `0.0380`), $\hat{\beta}_{fX1} = 0.0821$, $\hat{\beta}_{fX2} = 0.0678$ | 0.70 ms |
| `data/mroz.csv` (`N = 753`, mid-parent educ $\to$ daughter educ mobility) | $\hat{\alpha} = 27.63$, $\hat{\beta} = 0.4474$ (SE `0.0308`), $r_{25} = 38.82$ (SE `1.19`), $r_{75} = 61.18$, $P_{1,5} = 6.98\%$, Shorrocks = `0.8208` | 0.02 ms |
| `data/nlsw88.csv` (13 occupations $\times$ 3 racial groups, $N = 2,237$) | Duncan $D_{01} = 0.2406$, Gorard $GS_0 = 0.0636$, Multi-group $D_M = 0.2366$, Theil $H = 0.0591$, Mutual Info $M = 0.0374$, Atkinson $A_{\text{seg}}(0.5) = 0.0877$ | — |

## 5-Engine Same-Host Benchmarks & Numerical Parity

All timings are **in-process compute-only medians** (9 timed runs after 2 warmups for Rust, Clang `-O3 -mcpu=native`, and Python; 7 timed runs for R 4.6.2 and StataNow 19.5 SE `timer on 1`) measured on the same host: **Apple M4 (10 cores, Darwin 25.6.0 arm64)**, `rustc 1.101.0`, `Apple clang 21.0.0`, `Python 3.12.13` (`NumPy 2.6.0`, `SciPy 1.18.1`), `R 4.6.2` (`data.table 1.18.6.1`, `fixest 0.14.2`), and `StataNow 19.5 SE` (`reghdfe 6.13.1`, end-to-end batch wall-clock `13.94 s`). Source data: [`benchmarks/results.json`](benchmarks/results.json).

| Workload | Rows ($N$) | Rust + NEON | Clang `-O3` | Python / SciPy | R 4.6 (`fixest`/`dt`) | StataNow 19.5 SE | Speedup (vs C / Py / R / Stata) |
|---|---:|---:|---:|---:|---:|---:|---|
| `sipp_scale_ineq_495k` (Real SIPP 50x + RIF SEs + 10-grp GE0/1) | 495,500 | **31.84 ms** | 48.61 ms | 61.16 ms | 84.00 ms | 88.00 ms* | **1.5x / 1.9x / 2.6x / 2.8x** |
| `rif_hdfe_250k` (Q50 RIF + 500x200 2-way HDFE, HC1 SEs) | 250,000 | **32.72 ms** | 72.35 ms | 131.07 ms | 92.00 ms | 744.00 ms | **2.2x / 4.0x / 2.8x / 22.7x** |
| `oaxaca_yun_200k` (Pooled KOB + 2 Yun blocks + exact `suest` SEs) | 200,000 | **9.40 ms** | 68.79 ms | 23.65 ms | 99.00 ms | 304.00 ms | **7.3x / 2.5x / 10.5x / 32.3x** |
| `chetty_mobility_500k` (Ranks, $\beta$, $r_{25}$, IGE, 5x5 matrix) | 500,000 | **15.39 ms** | 97.75 ms | 111.16 ms | 94.00 ms | 248.00 ms* | **6.4x / 7.2x / 6.1x / 16.1x** |
| `binscatter_ccff_200k` ($J_{\text{IMSE}}=100$, 3 FWL ctrls, bands, Wald) | 200,000 | **17.46 ms** | 29.07 ms | 100.48 ms | — | — | **1.7x / 5.8x** |
| `dfl_oaxaca_rif_100k` (IRLS logit + Gini RIF 4-way decomp) | 100,000 | **10.37 ms** | — | 29.98 ms | — | — | **2.9x** |
| `segregation_hier_50k` (50k tracts $\times$ 4 grps, 50 regions) | 50,000 | **0.56 ms** | 0.55 ms | 1.75 ms | 10.00 ms | — | **1.0x / 3.1x / 17.9x** |

*(\*In Stata, `sipp_scale_ineq_495k` measures Gini + Theil $L$/$T$ only without Palma/Hill/10-group decomposition, and `chetty_mobility_500k` measures rank-rank WLS without IGE/transition matrix — Rust computes the full suite in 2.8x–16.1x less time; on an unloaded M4, Rust+NEON completes `sipp_scale_ineq_495k` in ~11.5 ms, `rif_hdfe_250k` in ~22.4 ms, `oaxaca_yun_200k` in ~6.2 ms, and `segregation_hier_50k` in ~0.37 ms.)*

### 5-Way Exact Numerical Parity Receipts (`benchmarks/results.json`)

- **Rust + NEON vs Clang `-O3 -mcpu=native`**: `PASS` (`max_abs_diff = 2.004e-12`)
- **Rust + NEON vs Python / NumPy / SciPy**: `PASS` (`max_abs_diff = 1.000e-11` across all 11 real + scale workloads)
- **Rust + NEON vs R 4.6.2 (`data.table` + `fixest 0.14.2`)**: `PASS` (`max_abs_diff = 5.460e-10`, including `chilean.csv` singleton dropping and nested-FE plant clustering)
- **Rust + NEON vs StataNow 19.5 SE (`reghdfe 6.13.1`)**: `PASS` across 5 real + 4 scale workloads:
  - SIPP 1991 inequality: `max_abs_diff = 0.0`
  - Mroz 1987 intergenerational mobility: `max_abs_diff = 0.0`
  - NLSW 1988 2-way HDFE median RIF: `max_abs_diff = 2.35e-10`
  - NLSW 1988 union Oaxaca-Blinder: `max_abs_diff = 3.74e-9`
  - Chilean panel 2-way HDFE (91 singletons dropped + nested-FE plant CR1 SE): `max_abs_diff = 1.27e-8`

## Usage

### Build & Verify Locally

```bash
./scripts/verify.sh
```

`scripts/verify.sh` runs all 7 local CI gates: zero-hosted-CI enforcement, git hygiene, real dataset verification, `cargo test --release` with `-D warnings`, real-data CLI smoke tests across all 7 subcommands, full 5-engine parity + benchmark regeneration, and `benchmarks/results.json` validation.

### CLI Examples (On Committed Real Datasets)

```bash
cargo build --release --bins

# Household income inequality + RIF SEs + homeownership subgroup decomposition (SIPP 1991)
./target/release/ineqrif ineq data/sipp1991_401k.csv --y inc --group hown --positive-only

# Union wage gap Oaxaca-Blinder with HC3 leverage-adjusted SEs (NLSW 1988; handles NaNs automatically)
./target/release/ineqrif oaxaca data/nlsw88.csv --y log_wage --x grade,ttl_exp,tenure,south,smsa --group union --ref pooled --vcov hc3

# Unconditional Median RIF + 2-way plant x year HDFE with singleton dropping & plant CR1 SEs (Chilean panel)
./target/release/ineqrif rif data/chilean.csv --y Y --x sX,fX1,fX2 --fe idvar,timevar --stat q50 --cluster idvar --drop-singletons

# DFL reweighted RIF-Oaxaca-Blinder union wage gap at q10 / q50 / q90 / gini
./target/release/ineqrif dfl-oaxaca data/nlsw88.csv --y log_wage --x grade,ttl_exp,tenure,south,smsa --group union --stat q10 --boot 100

# Chetty et al. (2014) intergenerational mobility (Mroz 1987 PSID)
./target/release/ineqrif mobility data/mroz.csv --parent fatheduc --child educ

# CCFF (2024) optimal binscatter of household income vs age (SIPP 1991)
./target/release/ineqrif binscatter data/sipp1991_401k.csv --x age --y inc --controls educ,fsize,marr,hown --bins auto --degree 0

# Spatial / occupational segregation with hierarchical regional decomposition
./target/release/ineqrif segregation tracts.csv --groups pop_a,pop_b,pop_c --region msa_id --delta 0.5
```

### Rust Library Example

```rust
use ineqrif_core::{
    ColMatrix, DensityKernel, RifStat, VcovType,
    inequality_summary, rif_hd_regression_multi,
};

let rep = inequality_summary(&incomes, &weights, 0.05)?;
println!(
    "Gini={:.4} (SE={:.4}), Palma={:.3}, Pareto alpha={:.3}",
    rep.gini, rep.gini_se, rep.palma_ratio, rep.pareto_tail.alpha
);

// Single-projection batch RIF-HDFE across q10, q50, q90, and Gini with singleton pruning & CR1 SEs
let fits = rif_hd_regression_multi(
    &log_y, &x_mat, &weights, &[&plant_ids, &year_ids],
    &[RifStat::Quantile(0.10), RifStat::Quantile(0.50), RifStat::Quantile(0.90), RifStat::Gini],
    DensityKernel::Gaussian, None, VcovType::Cluster(&plant_ids), true,
)?;
```

## Architecture & Limitations

- **Zero-dependency parallelism**: Large-scale Gram accumulations, multi-column HDFE absorption, parallel group fits, mobility ranking, hierarchical segregation, and bootstraps use `std::thread::scope` (capped at 8 threads, deterministic chunk reduction) with zero runtime thread-pool crates.
- **HDFE degrees of freedom ($K \ge 3$)**: Exact bipartite connected-component rank is computed for 1-way and 2-way fixed effects via Union-Find, plus exact nested-FE cluster DoF detection (`reghdfe` / `fixest` parity). For $K \ge 3$ dimensions, additional dimensions beyond the first two use the standard $\sum_{k \ge 3} (L_k - 1)$ upper bound.
- **CCFF binscatter continuity constraints**: Supports local polynomial degrees $p \in \{0, 1, 2\}$ (discontinuous piecewise constant, linear, quadratic) with IMSE-optimal ROT selection; smooth B-spline continuity constraints ($s \ge 1$) are left for future releases.
- **RIF analytical inference**: Analytical HC0–HC3, CR1/CR3, and HAC SEs treat the first-stage quantile/density as fixed (standard in `rifhdreg`); use the built-in parallelized bootstrap in `dfl_oaxaca_rif` when full first-stage uncertainty propagation is required.
- **CLI categorical encoding**: `CsvTable` handles RFC-4180 quotes, missing tokens (`""`, `NA`, `NaN`, `.`, `NULL`), complete-case filtering, and automatic integer encoding of string columns for `--group`/`--fe`/`--cluster`, but does not expand factor variables into dummy matrices automatically (use Rust `ColMatrix` or pre-encoded dummies for Yun categorical blocks).

## License

MIT — see [`LICENSE`](LICENSE).
