# Codebase Ledger — `ineqrif-rs`

## Workspace Map

| Path | Role |
|---|---|
| `Cargo.toml` | Workspace manifest (`ineqrif-core`, `ineqrif-cli`); release profile tuned (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`). |
| `crates/ineqrif-core/build.rs` | Assembles `asm/neon_kernels.s` via `clang`/`ar` on `aarch64`, emitting `cfg(has_neon_asm)`. |
| `crates/ineqrif-core/asm/neon_kernels.s` | Raw ARM64+NEON hot kernels (`weighted_dot`, `weighted_moments`, `weighted_rank_stats`, `gini_core`) using caller-saved SIMD registers only. |
| `crates/ineqrif-core/src/simd.rs` | Safe FFI wrappers + portable scalar fallbacks for non-`aarch64` targets. |
| `crates/ineqrif-core/src/sort.rs` | Single-histogram 6-pass 11-bit LSD radix sort for IEEE-754 `f64` (`sort_yw`, `argsort_f64`), weighted quantiles, and tie-averaged mid-ranks. |
| `crates/ineqrif-core/src/rng.rs` | Deterministic `Xoshiro256++` PRNG, Cody rational `erfc`, Acklam normal quantile. |
| `crates/ineqrif-core/src/linalg.rs` | `ColMatrix`, L1-tiled NEON `weighted_gram_tiled`, Cholesky/Gauss solver, WLS with HC1 & CR1 cluster SEs, damped IRLS weighted logit. |
| `crates/ineqrif-core/src/inequality.rs` | Weighted Gini, $GE(\alpha)$, Atkinson $A(\varepsilon)$, zero-copy Shorrocks $GE(\alpha)$ & Atkinson subgroup decompositions, Lorenz/Palma/top shares, Hill Pareto tail. |
| `crates/ineqrif-core/src/oaxaca.rs` | Kitagawa-Oaxaca-Blinder twofold (6 reference weights) & threefold decompositions, Yun (2005) contrast normalization, zero-copy pooled Gram reuse, Jann (2008) stochastic-$X$ SEs, bootstrap SEs. |
| `crates/ineqrif-core/src/hdfe.rs` | Multi-way weighted HDFE projector via Symmetric Kaczmarz + Conjugate Gradient acceleration and Union-Find bipartite connected-component DoF. |
| `crates/ineqrif-core/src/rif.rs` | FFL (2009) RIFs (`Quantile`, `Gini`, `Variance`, `TheilT`, `TheilL`, `QuantileRatio`, `LogQuantileRatio`), `rif_hd_regression`, and DFL/FFL (2018) `dfl_oaxaca_rif`. |
| `crates/ineqrif-core/src/mobility.rs` | Chetty et al. (2014) national weighted mid-ranks, bivariate NEON WLS, $r_{25}/r_{75}$ delta-method SEs, IGE, $Q \times Q$ transition matrix, regional profiles. |
| `crates/ineqrif-core/src/binscatter.rs` | CCFF (2024) IMSE $J_{\text{IMSE}}$ selector, block-sparse semi-linear FWL estimator, Gaussian multiplier uniform bands, GLS Wald linearity test. |
| `crates/ineqrif-core/src/segregation.rs` | Duncan $D$, multi-group $D_M$, Theil $H$, Mutual Information $M$, exact hierarchical spatial decomposition, Exposure matrix $P^*$, Atkinson segregation. |
| `crates/ineqrif-core/tests/invariants.rs` | End-to-end mathematical invariant and NEON parity test suite (6 integration test groups). |
| `crates/ineqrif-cli/src/main.rs` | Production CLI (`ineq`, `oaxaca`, `rif`, `dfl-oaxaca`, `mobility`, `binscatter`, `segregation`). |
| `crates/ineqrif-cli/src/bin/bench.rs` | Dedicated in-process benchmark binary (2 warmup + 9 timed runs) + Stata CSV exporter. |
| `benchmarks/reference.c` | Clang `-O3` C reference for inequality, RIF-HDFE, and Chetty mobility. |
| `benchmarks/check.py` | Python/NumPy/SciPy reference + 4-way parity verifier + `benchmarks/results.json` generator. |
| `benchmarks/check_stata.do` | StataNow 19.5 SE cross-verification script (`N = 20,000`). |
| `scripts/verify.sh` | Executable local CI suite (zero GitHub Actions hosted CI). |

## Verified Mathematical Invariants

1. **ARM64+NEON Assembly Parity**: All 4 NEON kernels match scalar Rust references within `1e-9` relative error across lengths `0..10005` (odd, prime, and unaligned tail lengths).
2. **Weighted Gini Invariance**: Splitting every observation into unequal weight fragments produces identical Gini to `< 1e-12`.
3. **Shorrocks & Atkinson Exact Closure**: $GE(\alpha) = GE_W(\alpha) + GE_B(\alpha)$ for $\alpha \in \{-0.5, 0, 0.5, 1, 1.5, 2\}$ and $(1-A) = (1-A_W)(1-A_B)$ for $\varepsilon \in \{0.5, 1, 2\}$ hold to `< 1e-11`; $A(1) = 1 - e^{-GE(0)}$ holds to `< 1e-12`.
4. **Yun (2005) Omitted-Category Invariance**: Changing the omitted base category in KOB produces identical normalized coefficients, explained/unexplained contributions, intercept, and analytical SEs to `< 1e-11` across all 6 reference weights.
5. **RIF Mean Identity**: $\mathbb{E}_w[\operatorname{RIF}(y; \nu)] = \nu(F)$ holds to `< 1e-11` for Variance, Gini, Theil $T$, and Theil $L$.
6. **2-Way HDFE Exactness**: Symmetric Kaczmarz + CG absorption matches explicit dummy-variable WLS slopes and HC1 SEs to `< 1e-9` with exact Union-Find `df_absorbed`.
7. **DFL RIF-Oaxaca 4-Way Closure**: Total = Composition + Structure, Composition = Pure Composition + Spec Error, Structure = Pure Structure + Reweighting Error all hold to `< 1e-12`.
8. **Hierarchical Segregation Closure**: $M_{\text{total}} = M_{\text{between}} + M_{\text{within}}$ and $H_{\text{total}} = H_{\text{between}} + H_{\text{within}}$ hold to `< 1e-12`.

## Verification Receipts (2026-12-30, Apple M4)

- `./scripts/verify.sh`: **PASS** (exit 0)
- `RUSTFLAGS="-D warnings" cargo test --release`: **6/6 PASS** (0 warnings)
- Rust+NEON vs Clang `-O3`: **PASS** (`rtol <= 1e-8`)
- Rust+NEON vs Python 3.13 / NumPy 2.6.0 / SciPy 1.18.1: **PASS** (`rtol <= 1e-6`)
- Rust CLI vs StataNow 19.5 SE (`N = 20,000`): **PASS** (`max_abs_diff_ineq = 5.12e-9`, `max_abs_diff_oaxaca = 7.07e-9`, `max_abs_diff_rif_beta = 4.77e-9`, `max_abs_diff_mobility = 3.14e-7`)
- Hosted GitHub Actions workflows: **0** (100% local CI in `scripts/verify.sh`)
