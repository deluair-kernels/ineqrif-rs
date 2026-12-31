# `ineqrif-rs`

Zero-dependency Rust + ARM64/NEON distributional, decomposition, RIF/HDFE, intergenerational mobility, optimal binscatter, and spatial segregation library and CLI.

Replaces the core Stata (`ineqdeco`, `oaxaca`, `rifhdreg`, `oaxaca_rif`, `binscatter`, `binsreg`) and R (`dineq`, `oaxaca`, `ineq`, `binsreg`) labor, urban, and household-finance workflows in a single compiled workspace with zero external crate dependencies.

## Features

| Module | Methods Implemented |
|---|---|
| `inequality` | Survey-weighted Gini (tie- and weight-split-invariant Lorenz mid-rank), Generalized Entropy $GE(\alpha)$ (Theil $L$, Theil $T$, $GE(2)$, arbitrary $\alpha$), Atkinson $A(\varepsilon)$, exact Shorrocks (1980) $GE(\alpha) = GE_W + GE_B$ subgroup decompositions, exact Blackorby-Donaldson-Auersperg (1981) multiplicative Atkinson decompositions, exact Lorenz ordinates, Palma ratio, top/bottom income shares (Top 10%/5%/1%/0.1%, Bottom 40%/50%), quantile ratios, and weighted Hill MLE Pareto tail $\hat{\alpha}$ with Piketty-Saez inverted Pareto $\hat{\beta} = \hat{\alpha}/(\hat{\alpha}-1)$. |
| `oaxaca` | Kitagawa-Oaxaca-Blinder twofold (`GroupA`, `GroupB`, `Reimers`, `Cotton`, `Neumark`, Jann 2008 `Pooled`) and threefold (Endowments, Coefficients, Interaction) decompositions; Yun (2005) omitted-category-invariant normalization with exact contrast-matrix covariance propagation; Jann (2008) stochastic-$X$ analytical SEs (HC1 & cluster CR1); stratified bootstrap SEs. |
| `hdfe` & `rif` | Firpo-Fortin-Lemieux (2009) Recentered Influence Functions for unconditional quantiles (Gaussian/Epanechnikov KDE, Silverman adaptive bandwidth), Gini, Variance, Theil $T$, Theil $L$, and quantile/log-quantile ratios; multi-way weighted HDFE absorption via Symmetric Kaczmarz + Conjugate Gradient acceleration (Correia 2016) with Union-Find bipartite connected-component DoF; DiNardo-Fortin-Lemieux (1996) / FFL (2018) reweighted RIF-Oaxaca-Blinder 4-way decomposition (pure composition, specification error, pure structure, reweighting error) via weighted IRLS logit. |
| `mobility` | Chetty, Hendren, Kline, and Saez (2014) tie-averaged weighted national percentile ranks, rank-rank intercept ($\alpha$) and slope ($\beta$) with HC1/cluster SEs, absolute upward mobility ($r_{25}, r_{75}$) with exact delta-method SEs, IGE, weighted $Q \times Q$ transition matrices, $P_{1,5}$, Shorrocks mobility index, and regional/CZ profiles evaluated on national ranks. |
| `binscatter` | Cattaneo, Crump, Farrell, and Feng (2024, AER) optimal binscatter: IMSE-optimal $J_{\text{IMSE}}$ rule-of-thumb selector, quantile-spaced & evenly-spaced partitions, valid joint semi-linear covariate adjustment (block-sparse FWL), HC1/cluster pointwise CIs, Gaussian multiplier uniform confidence bands, and GLS Wald linearity specification test. |
| `segregation` | Two-group Duncan Dissimilarity $D$, Sakoda/Morgan-Norbury multi-group $D_M$, Theil Information Theory Index $H$, White/Reardon-Firebaugh Mutual Information $M = E \cdot H$, exact hierarchical spatial decompositions of $H$ and $M$, Lieberson Exposure/Isolation/Interaction matrix $P^*$, and James-Taeuber Atkinson segregation $A_{\text{seg}}(\delta)$. |
| `simd` & `sort` | Companion raw ARM64+NEON assembly kernels (`crates/ineqrif-core/asm/neon_kernels.s`, auto-linked on `aarch64` with portable scalar fallbacks on other targets), L1-tiled weighted Gram accumulation, and a single-histogram 11-bit LSD radix sort for IEEE-754 `f64` order statistics. |

## Core Formulas

- **Survey-weighted Gini**: For sorted $(y_i, w_i)$ with $W = \sum w_i$, $p_i = w_i/W$, $\mu = \sum p_i y_i$, and mid-rank $F_i = \sum_{j<i} p_j + \frac{1}{2} p_i$,
  $$G = \frac{2}{\mu}\sum_{i=1}^n p_i y_i\left(F_i - \frac{1}{2}\right).$$
- **Exact Discrete Gini RIF**: With mid-point generalized Lorenz ordinate $GL_i = \sum_{j<i} p_j y_j + \frac{1}{2} p_i y_i$,
  $$\operatorname{RIF}(y_i; G) = 1 + \frac{y_i}{\mu}(2 F_i - 1 - G) - \frac{2}{\mu} GL_i, \qquad \sum_{i=1}^n p_i \operatorname{RIF}(y_i; G) = G.$$
- **FFL (2018) Reweighted RIF-Oaxaca-Blinder**: Reweighting group $B$ by $\psi_i = \frac{\hat{p}(Z_i)}{1 - \hat{p}(Z_i)}\frac{1-\hat{P}_A}{\hat{P}_A}$ yields counterfactual $C$ and exact closure
  $$\Delta_O^\nu = \underbrace{(\bar{X}_C - \bar{X}_B)'\hat{\gamma}_B}_{\text{Pure Composition}} + \underbrace{\bar{X}_C'(\hat{\gamma}_C - \hat{\gamma}_B)}_{\text{Spec. Error}} + \underbrace{\bar{X}_A'(\hat{\gamma}_A - \hat{\gamma}_C)}_{\text{Pure Structure}} + \underbrace{(\bar{X}_A - \bar{X}_C)'\hat{\gamma}_C}_{\text{Reweighting Error}}.$$

## Benchmarks & 4-Way Numerical Parity

All timings are **in-process kernel medians over 9 runs after 2 warmup runs** (excluding process-spawn overhead) measured on the same host (`Apple M4`, `Darwin 25.6.0 arm64`, `rustc 1.101.0`, `Apple clang 21.0.0`, `Python 3.13.18`, `NumPy 2.6.0`, `SciPy 1.18.1`, `has_neon_asm = true`). Source data: [`benchmarks/results.json`](benchmarks/results.json).

| Workload | Rows ($N$) | Rust + NEON (ms) | Clang `-O3` (ms) | Py/NumPy/SciPy (ms) | Speedup vs C `-O3` | Speedup vs Python |
|---|---:|---:|---:|---:|---:|---:|
| `inequality_500k` (Gini, GE, Atk, Palma, Hill, 10-grp GE0/1) | 500,000 | **19.41** | 54.57 | 50.09 | **2.81x** | **2.58x** |
| `rif_hdfe_250k` (Quantile 0.50 RIF + 500x200 2-way HDFE) | 250,000 | **69.32** | 80.61 | 102.85 | **1.16x** | **1.48x** |
| `oaxaca_yun_200k` (Pooled KOB + 2 Yun blocks + Jann SEs) | 200,000 | **18.64** | — | 17.90 | — | 0.96x |
| `chetty_mobility_500k` (Ranks, $\beta$, $r_{25}$, IGE, 5x5 matrix) | 500,000 | **26.80** | 98.19 | 91.48 | **3.66x** | **3.41x** |
| `binscatter_ccff_200k` ($J_{\text{IMSE}}=100$, 3 FWL ctrls, bands, Wald) | 200,000 | **17.41** | — | 76.35 | — | **4.39x** |
| `dfl_oaxaca_rif_100k` (IRLS logit + Gini RIF 4-way decomp) | 100,000 | **15.68** | — | — | — | — |
| `segregation_hier_50k` (50k tracts x 4 groups, 50 regions) | 50,000 | **5.97** | — | — | — | — |

*(Note: on `oaxaca_yun_200k`, single-threaded Rust+NEON performs full twofold+threefold+Yun normalization+stochastic-$X$ SEs in ~13–18 ms vs NumPy's multi-threaded Apple Accelerate AMX BLAS `X.T @ WX` at ~16–18 ms.)*

### Cross-Engine Parity Receipts (`benchmarks/results.json`)

- **Rust + NEON vs Clang `-O3` C**: `PASS` (`rtol <= 1e-8` across all checksums).
- **Rust + NEON vs Python / NumPy / SciPy**: `PASS` (`rtol <= 1e-6` across all 5 workloads).
- **Rust CLI vs StataNow 19.5 SE** (`N = 20,000` weighted microdata): `PASS`
  - Inequality (`gini`, `theil_l`, `theil_t`, `atkinson_10`): max abs diff `5.12e-9`
  - Kitagawa-Oaxaca-Blinder (`total_gap`, `explained`, `endowments`): max abs diff `7.07e-9`
  - 2-way FE Quantile(0.50) RIF slopes (`beta1`, `beta2`): max abs diff `4.77e-9`
  - Chetty Mobility (`alpha`, `beta`, `r_25`): max abs diff `3.14e-7`

## Usage

### Build & Verify Locally

```bash
./scripts/verify.sh
```

`scripts/verify.sh` runs all local CI gates: zero-hosted-CI enforcement, git hygiene, `cargo test --release` with `-D warnings`, CLI smoke tests across all 7 subcommands, and full 4-way cross-language parity + benchmark regeneration.

### CLI Examples

```bash
cargo build --release --bins

# Survey-weighted inequality + subgroup decomposition
./target/release/ineqrif ineq data.csv --y income --w weight --group region

# Kitagawa-Oaxaca-Blinder twofold + threefold decomposition
./target/release/ineqrif oaxaca wages.csv --y log_wage --x educ,exper --group male --w weight --ref pooled

# Unconditional Quantile RIF regression with 2-way HDFE absorption
./target/release/ineqrif rif wages.csv --y log_wage --x educ,exper --fe firm_id,state_id --stat q90 --w weight

# DFL reweighted RIF-Oaxaca-Blinder decomposition
./target/release/ineqrif dfl-oaxaca wages.csv --y wage --x educ,exper --group union --stat gini --w weight --boot 100

# Chetty et al. (2014) intergenerational mobility
./target/release/ineqrif mobility pairs.csv --parent parent_inc --child child_inc --w weight

# CCFF (2024) optimal binscatter with controls
./target/release/ineqrif binscatter data.csv --x score --y earnings --controls age,educ --bins auto

# Spatial segregation indices
./target/release/ineqrif segregation tracts.csv --groups pop_a,pop_b,pop_c --delta 0.5
```

### Rust Library Example

```rust
use ineqrif_core::{
    ColMatrix, DensityKernel, OaxacaConfig, OaxacaReference, RifStat, VcovType,
    inequality_summary, intergenerational_mobility, oaxaca_blinder, rif_hd_regression,
};

let rep = inequality_summary(&incomes, &weights, 0.05)?;
println!("Gini={:.4}, Palma={:.3}, Pareto alpha={:.3}", rep.gini, rep.palma_ratio, rep.pareto_tail.alpha);

let rif = rif_hd_regression(
    &log_wages, &x_mat, &weights, &[&firm_ids, &year_ids],
    RifStat::Quantile(0.90), DensityKernel::Gaussian, None, VcovType::Hc1,
)?;
```

## Architecture & Limitations

- **Single-threaded core**: All kernels run single-threaded with zero runtime thread-pool dependencies; callers running many specifications or large bootstraps can parallelize across specs/replicates at the outer level.
- **HDFE degrees of freedom ($K \ge 3$)**: Exact bipartite connected-component rank is computed for 1-way and 2-way fixed effects via Union-Find; for $K \ge 3$ dimensions, additional dimensions use the standard $\sum_{k \ge 3} (L_k - 1)$ upper bound (matching `reghdfe` default).
- **CCFF binscatter polynomial degree**: Currently implements piecewise-constant ($p = 0$, canonical binscatter) and piecewise-linear ($p = 1$) bases with ROT IMSE bin selection; higher-order B-splines ($p \ge 2$ with smoothness constraints) are left for future releases.
- **RIF inference**: Analytical HC1 and cluster-robust (CR1) SEs treat the first-stage estimated quantile/density as fixed (standard in `rifhdreg`); use the built-in bootstrap in `dfl_oaxaca_rif` when full first-stage uncertainty propagation is required.
- **CSV CLI parser**: Expects clean numeric CSV columns without embedded commas or string factor encoding; pre-encode categorical variables or call `ineqrif-core` directly from Rust.

## License

MIT — see [`LICENSE`](LICENSE).
