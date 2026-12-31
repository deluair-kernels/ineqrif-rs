# Codebase Ledger — `ineqrif-rs`

## Workspace Map

| Path | Role |
|---|---|
| `Cargo.toml` | Workspace manifest (`ineqrif-core`, `ineqrif-cli`); release profile tuned (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`). |
| `data/MANIFEST.md` | Provenance, vintage, row/col/missing counts, and SHA-256 checksums for all 4 real empirical datasets (`nlsw88.csv`, `sipp1991_401k.csv`, `mroz.csv`, `chilean.csv`). |
| `crates/ineqrif-core/build.rs` | Assembles `asm/neon_kernels.s` via `clang`/`ar` on `aarch64`, emitting `cfg(has_neon_asm)`. |
| `crates/ineqrif-core/asm/neon_kernels.s` | Raw ARM64+NEON hot kernels (`weighted_dot`, `weighted_moments`, `weighted_rank_stats`, `gini_core`) using caller-saved SIMD registers only. |
| `crates/ineqrif-core/src/simd.rs` | Safe FFI wrappers + portable scalar fallbacks for non-`aarch64` targets. |
| `crates/ineqrif-core/src/sort.rs` | Single-histogram 6-pass 11-bit LSD radix sort for IEEE-754 `f64` (`sort_yw`, `argsort_f64`), weighted quantiles, and tie-averaged mid-ranks. |
| `crates/ineqrif-core/src/rng.rs` | Deterministic `Xoshiro256++` PRNG, Cody rational `erfc`, Acklam normal quantile. |
| `crates/ineqrif-core/src/linalg.rs` | `ColMatrix`, parallel L1-tiled NEON `weighted_gram_tiled`, rank-revealing `symmetric_pivoted_pinv` (pivoted Cholesky collinearity omission), WLS with `Classical`, `Hc0`, `Hc1`, `Hc2`, `Hc3`, `Cluster` (CR1), `ClusterCr3` (MNW 2023 cluster jackknife), and Newey-West `Hac`, plus damped IRLS weighted logit. |
| `crates/ineqrif-core/src/inequality.rs` | Weighted Gini, S-Gini $G(\rho)$, $GE(\alpha)$, Atkinson $A(\varepsilon)$, linearized RIF analytical SEs, Kakwani/Reynolds-Smolensky redistribution, parallelized Shorrocks $GE(\alpha)$ & fused `ge01_subgroup_decompositions`, Atkinson decompositions, Lorenz/Palma/top shares, Hill Pareto tail. |
| `crates/ineqrif-core/src/oaxaca.rs` | Kitagawa-Oaxaca-Blinder twofold (6 reference weights) & threefold decompositions, Yun (2005) contrast normalization, parallel Group A/B fits + zero-copy pooled Gram reuse, exact Jann (2008) / `suest` cross-equation SEs, `Classical`/`HC0`–`HC3`/`CR1`/`CR3`, parallelized bootstrap SEs. |
| `crates/ineqrif-core/src/hdfe.rs` | Multi-way weighted HDFE projector via Symmetric Kaczmarz + CG acceleration, iterative singleton pruning (`drop_singletons`), Union-Find bipartite connected-component DoF, automatic nested-FE cluster DoF (`df_absorbed_for_cluster`), and parallel `absorb_batch`. |
| `crates/ineqrif-core/src/rif.rs` | FFL (2009) RIFs (`Mean`, `Quantile`, `Variance`, `Gini`, `TheilT`, `TheilL`, `Atkinson`, `Palma`, `TopShare`, `InterquantileRange`, `QuantileRatio`, `LogQuantileRatio`), `rif_hd_regression_with_options`, single-projection batch `rif_hd_regression_multi`, and parallelized DFL/FFL (2018) `dfl_oaxaca_rif`. |
| `crates/ineqrif-core/src/mobility.rs` | Chetty et al. (2014) parallel weighted national mid-ranks + IGE, bivariate NEON WLS, $r_{25}/r_{75}$ delta-method SEs, $Q \times Q$ transition matrix, `rank_rank_curve`, `conditional_mobility`, and regional profiles. |
| `crates/ineqrif-core/src/binscatter.rs` | CCFF (2024) IMSE $J_{\text{IMSE}}$ selector, compact L1-resident block-sparse semi-linear FWL estimator supporting $p \in \{0, 1, 2\}$, rank-revealing pivoted Cholesky, Gaussian multiplier uniform bands, GLS Wald linearity test. |
| `crates/ineqrif-core/src/segregation.rs` | Duncan $D$, Gorard segregation, multi-group $D_M$, Theil $H$, Mutual Information $M$, zero-clone parallel hierarchical spatial decomposition, Exposure matrix $P^*$, Atkinson segregation, and Carrington-Troske (1997) random-allocation bias correction. |
| `crates/ineqrif-core/tests/invariants.rs` | End-to-end mathematical invariant, Vcov, rank-deficiency, singleton-dropping, and NEON parity test suite (7 integration test groups). |
| `crates/ineqrif-cli/src/csv_io.rs` | Zero-dependency RFC-4180 CSV parser with missing-value (`NaN`/`.`/`NA`/empty) handling, string categorical auto-encoding, and complete-case filtering. |
| `crates/ineqrif-cli/src/main.rs` | Production CLI (`ineq`, `oaxaca`, `rif`, `dfl-oaxaca`, `mobility`, `binscatter`, `segregation`) with `--vcov`, `--cluster`, `--drop-singletons`, `--positive-only`, `--degree`, `--region`, and valid JSON `null` serialization. |
| `crates/ineqrif-cli/src/bin/bench.rs` | Dedicated in-process empirical & scale benchmark binary (2 warmup + 9 timed runs) + scale CSV exporter. |
| `benchmarks/reference.c` | Symmetric Clang `-O3 -mcpu=native` C reference covering real SIPP 1991 + 6 large-scale workloads. |
| `benchmarks/bench_r.R` | R 4.6.2 (`data.table` + `fixest`) empirical parity & 7-run scale benchmark. |
| `benchmarks/bench_stata.do` | StataNow 19.5 SE (`reghdfe` + `timer on 1`) 5-dataset real parity & 7-run scale benchmark. |
| `benchmarks/check.py` | 5-engine parity verifier & `benchmarks/results.json` generator. |
| `scripts/verify.sh` | Executable 7-gate local CI suite (zero GitHub Actions hosted CI). |

## Verified Mathematical Invariants

1. **ARM64+NEON Assembly Parity**: All 4 NEON kernels match scalar Rust references within `1e-9` relative error across lengths `0..10005`.
2. **Weighted Gini & S-Gini Invariance**: Weight-splitting invariance holds to `< 1e-12`; `weighted_sgini(y, w, 2.0) == weighted_gini(y, w)` to `< 1e-12`.
3. **Shorrocks, Atkinson & Redistribution Exact Closure**: $GE(\alpha) = GE_W + GE_B$, $(1-A) = (1-A_W)(1-A_B)$, $A(1) = 1 - e^{-GE(0)}$, and Reynolds-Smolensky $RS = \frac{t}{1-t}K - R$ all hold to `< 1e-12`.
4. **Yun (2005) Omitted-Category Invariance**: Changing the omitted base category in KOB produces identical normalized coefficients, explained/unexplained contributions, intercept, and analytical SEs to `< 1e-11` across all 6 reference weights.
5. **RIF Mean Identity**: $\mathbb{E}_w[\operatorname{RIF}(y; \nu)] = \nu(F)$ holds to `< 1e-11` for Mean, Variance, Gini, Theil $T$, Theil $L$, and Atkinson($\varepsilon$).
6. **2-Way HDFE, Singleton Pruning & Nested-FE Cluster DoF Exactness**: Symmetric Kaczmarz + CG matches explicit dummy WLS, R `fixest 0.14.2`, and Stata `reghdfe 6.13.1` to `<= 1.27e-8` on real unbalanced plant panels (`data/chilean.csv`, 91 singletons dropped, plant-clustered nested-FE CR1 SEs).
7. **Rank-Deficiency & Vcov Ordering**: Column-pivoted Cholesky drops exact collinear columns cleanly; `HC0 < HC1`, `HC0 <= HC2 <= HC3`, `CR1`, `CR3`, and `HAC` verified.
8. **DFL RIF-Oaxaca 4-Way & Hierarchical Segregation Closure**: All additive decompositions close to `< 1e-12`.

## Verification Receipts (2026-12-31, Apple M4, SOTA v2)

- `./scripts/verify.sh`: **PASS** (exit 0)
- `RUSTFLAGS="-D warnings" cargo test --release`: **7/7 PASS** (0 warnings)
- Rust+NEON vs Clang `-O3 -mcpu=native`: **PASS** (`max_abs_diff = 2.004e-12`)
- Rust+NEON vs Python 3.12 / NumPy 2.6.0 / SciPy 1.18.1: **PASS** (`max_abs_diff = 1.000e-11`)
- Rust+NEON vs R 4.6.2 (`data.table 1.18.6.1`, `fixest 0.14.2`): **PASS** (`max_abs_diff = 5.460e-10`)
- Rust+NEON vs StataNow 19.5 SE (`reghdfe 6.13.1`, wall-clock `13.94 s`): **PASS** (`sipp_ineq = 0.0`, `mroz_mobility = 0.0`, `nlsw_rif_hdfe = 2.35e-10`, `nlsw_oaxaca = 3.74e-9`, `chilean_rif_hdfe = 1.27e-8`)
- Hosted GitHub Actions workflows: **0** (100% local CI in `scripts/verify.sh`)
