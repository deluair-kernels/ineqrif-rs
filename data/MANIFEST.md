# Real Empirical Data Manifest — `ineqrif-rs`

All datasets in `data/` are canonical public microdata and plant-panel files used for real-world empirical verification, cross-engine parity (Rust vs Clang `-O3` vs Python vs R vs StataNow 19.5 SE), and CLI integration tests. Total committed size: 1.01 MB.

| File | Source & Citation | Vintage | Rows | Cols | Bytes | Missing Values | SHA-256 |
|---|---|---|---:|---:|---:|---|---|
| `nlsw88.csv` | U.S. BLS National Longitudinal Survey of Young Women (1988 wave), exported from StataNow 19.5 SE `sysuse nlsw88` (numeric codes + `log_wage = ln(wage)`) | 1988 wave (Stata 19.5 `nlsw88.dta`, 1 May 2024) | 2,246 | 18 | 178,184 | `grade`: 2, `industry`: 14, `occupation`: 9, `union`: 368, `hours`: 4, `tenure`: 15 | `630318079c2341fb35f51a57aa7567a111804afe3a1e293a01c6950a09ff4de9` |
| `sipp1991_401k.csv` | U.S. Census Bureau 1991 Survey of Income and Program Participation (SIPP); Poterba, Venti, & Wise (1994, 1995), Abadie (2003), Chernozhukov & Hansen (2004) | 1991 SIPP wave | 9,915 | 14 | 510,098 | None (`inc <= 0`: 5 rows; `net_tfa <= 0`: 3,685 rows; `tw <= 0`: 1,363 rows) | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |
| `mroz.csv` | 1976 Panel Study of Income Dynamics (PSID) married women's labor supply & wages; Mroz (1987, *Econometrica* 55(4): 765–799) | 1975/1976 PSID | 753 | 22 | 98,778 | `wage`: 325, `lwage`: 325 | `d3337cd32d7845484b6924b03dfc8408a89769139baacea23447bfa6243d5c90` |
| `chilean.csv` | Chile INE *Encuesta Nacional Industrial Anual* (ENIA) manufacturing plant panel; Levinsohn & Petrin (2003, *Review of Economic Studies* 70(2): 317–341) | 1996–2006 (497 plants, 11 years, 91 singletons) | 2,544 | 8 | 248,204 | None | `ba3db35eed094522dbdb55332f3bd2ec0299dc903e11773f545356e7582470de` |

## Empirical Workloads Covered

- **`nlsw88.csv`**: Hourly wage inequality (Gini, Theil $T$/$L$, Atkinson, Palma, Pareto tail) and college/race subgroup decompositions; union vs. non-union Kitagawa-Oaxaca-Blinder decomposition with Yun (2005) normalization; FFL (2009) unconditional quantile (`q10`, `q50`, `q90`) and Gini RIF regressions with 2-way `industry` $\times$ `occupation` HDFE; DFL (1996) / FFL (2018) reweighted RIF-Oaxaca-Blinder union wage gap; CCFF (2024) optimal binscatter of `log_wage` on `ttl_exp` controlling for `grade`, `tenure`, `south`, `smsa`; occupational segregation across 13 occupations by race/college status.
- **`sipp1991_401k.csv`**: Household income (`inc > 0`) and wealth (`net_tfa`, `tw`) inequality with linearized RIF standard errors and homeownership / 401(k) eligibility subgroup decompositions; 401(k) eligibility (`e401`) Kitagawa-Oaxaca-Blinder and DFL RIF-Oaxaca-Blinder decompositions; CCFF (2024) optimal binscatter of household income on `age`; empirical-bootstrap scale-up (`25x = 247,875` and `50x = 495,750` rows) for large-scale multi-engine benchmarks.
- **`mroz.csv`**: Complete-case missing-value ingestion (`wage`/`lwage` NaNs); Chetty et al. (2014) intergenerational educational mobility (`0.5 * (motheduc + fatheduc)` $\to$ `educ` rank-rank slope, $r_{25}$, $r_{75}$, quintile transition matrix).
- **`chilean.csv`**: Unbalanced 2-way plant $\times$ year (`idvar`, `timevar`) HDFE RIF quantile regressions with iterative singleton dropping (`91` singleton plants) and plant-clustered CR1/CR3 inference.
