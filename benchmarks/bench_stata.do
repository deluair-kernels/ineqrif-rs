* StataNow 19.5 SE real empirical parity & large-scale timing benchmark for ineqrif-rs.
* Measures BOTH compute-only (timer on 1 / timer off 1, median of 7 runs after 1 warmup)
* and exact numerical parity on canonical real datasets + 200k-500k scale workloads.

clear all
set more off
version 19.5

args data_dir scale_dir outfile

* =========================================================================
* PART A: REAL EMPIRICAL DATASETS (PARITY + TIMING)
* =========================================================================

* A1. SIPP 1991 Household Income Inequality (inc > 0, N = 9,910)
import delimited using "`data_dir'/sipp1991_401k.csv", clear varnames(1)
keep if inc > 0 & !missing(inc)
quietly summarize inc
scalar sipp_N = r(N)
scalar sipp_mu = r(mean)
sort inc
gen double cum_w = _n
gen double mid_f = (cum_w - 0.5) / sipp_N
gen double yf = inc * mid_f
quietly summarize yf, meanonly
scalar sipp_gini = 2.0 * r(sum) / (sipp_mu * sipp_N) - 1.0
gen double r_inc = inc / sipp_mu
gen double tl = -ln(r_inc)
gen double tt = r_inc * ln(r_inc)
quietly summarize tl, meanonly
scalar sipp_tl = r(mean)
quietly summarize tt, meanonly
scalar sipp_tt = r(mean)
scalar sipp_a10 = 1.0 - exp(-sipp_tl)

* A2. NLSW 1988 Union Wage Gap (Oaxaca-Blinder, N = 1,866)
import delimited using "`data_dir'/nlsw88.csv", clear varnames(1)
keep if !missing(log_wage, grade, ttl_exp, tenure, south, smsa, union)
quietly regress log_wage grade ttl_exp tenure south smsa if union == 1, vce(robust)
matrix bA = e(b)
quietly regress log_wage grade ttl_exp tenure south smsa if union == 0, vce(robust)
matrix bB = e(b)
quietly regress log_wage grade ttl_exp tenure south smsa union, vce(robust)
matrix bP = e(b)

quietly summarize log_wage if union == 1
scalar n_myA = r(mean)
quietly summarize log_wage if union == 0
scalar n_myB = r(mean)
scalar nlsw_gap = n_myA - n_myB

scalar nlsw_exp = 0
scalar nlsw_end = 0
local j = 1
foreach v in grade ttl_exp tenure south smsa {
    quietly summarize `v' if union == 1
    local mA = r(mean)
    quietly summarize `v' if union == 0
    local mB = r(mean)
    scalar nlsw_exp = nlsw_exp + (`mA' - `mB') * bP[1, `j']
    scalar nlsw_end = nlsw_end + (`mA' - `mB') * bB[1, `j']
    local j = `j' + 1
}

* A3. NLSW 1988 Median RIF + 2-Way FE (industry x occupation) via reghdfe
import delimited using "`data_dir'/nlsw88.csv", clear varnames(1)
keep if !missing(log_wage, grade, ttl_exp, tenure, south, smsa, industry, occupation)
quietly summarize log_wage, detail
scalar nr_q50 = r(p50)
scalar nr_sd = sqrt(r(Var) * (_N - 1) / _N)
scalar nr_iqr = r(p75) - r(p25)
scalar nr_h = 0.9 * min(nr_sd, nr_iqr / 1.349) * (_N ^ (-0.2))
gen double kw = normalden((log_wage - nr_q50) / nr_h) / nr_h
quietly summarize kw, meanonly
scalar nr_fq = r(mean)
gen double rif_q50 = nr_q50 + (0.50 - (log_wage <= nr_q50)) / nr_fq
quietly reghdfe rif_q50 grade ttl_exp tenure south smsa, absorb(industry occupation) vce(robust) keepsingletons
scalar nr_b_grade = _b[grade]
scalar nr_se_grade = _se[grade]
scalar nr_b_exp = _b[ttl_exp]
scalar nr_b_ten = _b[tenure]

* A4. Chilean Manufacturing Panel 2-Way FE (idvar x timevar) via reghdfe with singleton dropping + plant CR1
import delimited using "`data_dir'/chilean.csv", clear varnames(1)
* Drop singletons iteratively (matching reghdfe default) before computing RIF
local dropped = 1
while `dropped' > 0 {
    local n0 = _N
    bysort idvar: drop if _N == 1
    bysort timevar: drop if _N == 1
    local dropped = `n0' - _N
}
scalar ch_n_used = _N
quietly summarize y, detail
scalar ch_q50 = r(p50)
scalar ch_sd = sqrt(r(Var) * (_N - 1) / _N)
scalar ch_iqr = r(p75) - r(p25)
scalar ch_h = 0.9 * min(ch_sd, ch_iqr / 1.349) * (_N ^ (-0.2))
gen double kw = normalden((y - ch_q50) / ch_h) / ch_h
quietly summarize kw, meanonly
scalar ch_fq = r(mean)
gen double rif_q50 = ch_q50 + (0.50 - (y <= ch_q50)) / ch_fq
quietly reghdfe rif_q50 sx fx1 fx2, absorb(idvar timevar) vce(cluster idvar)
scalar ch_b_sx = _b[sx]
scalar ch_se_sx = _se[sx]
scalar ch_b_fx1 = _b[fx1]
scalar ch_b_fx2 = _b[fx2]

* A5. Mroz (1987) PSID Intergenerational Schooling Mobility (N = 753)
import delimited using "`data_dir'/mroz.csv", clear varnames(1)
gen double par_ed = 0.5 * (motheduc + fatheduc)
scalar m_N = _N
sort par_ed
gen double cp = _n
by par_ed: gen double cp_end = cp[_N]
by par_ed: gen double bp = _N
gen double r_p = (cp_end - 0.5 * bp) / m_N * 100.0
sort educ
gen double cc = _n
by educ: gen double cc_end = cc[_N]
by educ: gen double bc = _N
gen double r_c = (cc_end - 0.5 * bc) / m_N * 100.0
quietly regress r_c r_p, vce(robust)
scalar mroz_alpha = _b[_cons]
scalar mroz_beta  = _b[r_p]
scalar mroz_bse   = _se[r_p]
scalar mroz_r25   = mroz_alpha + 25.0 * mroz_beta

* =========================================================================
* PART B: LARGE-SCALE TIMED WORKLOADS (7 timed runs after 1 warmup, timer on 1)
* =========================================================================

* Helper program to compute median of 7 timings in matrix T (1x7) -> scalar out
capture program drop _med7
program define _med7
    args matname outscalar
    mata: v = sort(st_matrix("`matname'")', 1); st_numscalar("`outscalar'", v[4])
end

* B1. Real SIPP 50x scale inequality (N = 495,500)
import delimited using "`scale_dir'/sipp_scale_495k.csv", clear varnames(1)
matrix T1 = J(1, 7, .)
forvalues rep = 0/7 {
    timer clear 1
    timer on 1
    quietly summarize y [aw=w]
    local W = r(sum_w)
    local mu = r(mean)
    sort y
    gen double _cw = sum(w)
    gen double _wyf = w * y * (_cw - 0.5 * w)
    quietly summarize _wyf, meanonly
    scalar b1_gini = 2.0 * r(sum) / (`mu' * `W' * `W') - 1.0
    gen double _r = y / `mu'
    gen double _tl = -ln(_r)
    gen double _tt = _r * ln(_r)
    quietly summarize _tl [aw=w]
    scalar b1_tl = r(mean)
    quietly summarize _tt [aw=w]
    scalar b1_tt = r(mean)
    timer off 1
    drop _cw _wyf _r _tl _tt
    if `rep' >= 1 {
        quietly timer list 1
        matrix T1[1, `rep'] = r(t1) * 1000.0
    }
}
_med7 T1 b1_med_ms

* B2. FFL Quantile(0.50) RIF + 2-Way HDFE (N = 250,000, 500x200 FE) via reghdfe
import delimited using "`scale_dir'/rif_hdfe_250k.csv", clear varnames(1)
matrix T2 = J(1, 7, .)
forvalues rep = 0/7 {
    timer clear 1
    timer on 1
    quietly summarize y [aw=w], detail
    local q50 = r(p50)
    local sd_y = sqrt(r(Var) * (_N - 1) / _N)
    local iqr = r(p75) - r(p25)
    local h = 0.9 * min(`sd_y', `iqr' / 1.349) * (_N ^ (-0.2))
    gen double _kw = w * normalden((y - `q50') / `h') / `h'
    quietly summarize _kw, meanonly
    local ksum = r(sum)
    quietly summarize w, meanonly
    local fq = `ksum' / r(sum)
    gen double _rif = `q50' + (0.50 - (y <= `q50')) / `fq'
    quietly reghdfe _rif x0 x1 x2 x3 x4 x5 [aw=w], absorb(fe1 fe2) vce(robust) keepsingletons
    scalar b2_q50 = `q50'
    scalar b2_beta0 = _b[x0]
    scalar b2_beta1 = _b[x1]
    scalar b2_se0 = _se[x0]
    timer off 1
    drop _kw _rif
    if `rep' >= 1 {
        quietly timer list 1
        matrix T2[1, `rep'] = r(t1) * 1000.0
    }
}
_med7 T2 b2_med_ms

* B3. Oaxaca-Blinder Pooled (N = 200,000, p = 8 covariates)
import delimited using "`scale_dir'/oaxaca_200k.csv", clear varnames(1)
matrix T3 = J(1, 7, .)
forvalues rep = 0/7 {
    timer clear 1
    timer on 1
    quietly regress y x0 x1 x2 x3 x4 x5 x6 x7 [aw=w] if grp == 1, vce(robust)
    matrix _bA = e(b)
    quietly regress y x0 x1 x2 x3 x4 x5 x6 x7 [aw=w] if grp == 0, vce(robust)
    matrix _bB = e(b)
    quietly regress y x0 x1 x2 x3 x4 x5 x6 x7 grp [aw=w], vce(robust)
    matrix _bP = e(b)
    quietly summarize y [aw=w] if grp == 1
    local myA = r(mean)
    quietly summarize y [aw=w] if grp == 0
    local myB = r(mean)
    scalar b3_gap = `myA' - `myB'
    scalar b3_exp = 0
    scalar b3_end = 0
    forvalues j = 0/7 {
        local jj = `j' + 1
        quietly summarize x`j' [aw=w] if grp == 1
        local mA = r(mean)
        quietly summarize x`j' [aw=w] if grp == 0
        local mB = r(mean)
        scalar b3_exp = b3_exp + (`mA' - `mB') * _bP[1, `jj']
        scalar b3_end = b3_end + (`mA' - `mB') * _bB[1, `jj']
    }
    timer off 1
    if `rep' >= 1 {
        quietly timer list 1
        matrix T3[1, `rep'] = r(t1) * 1000.0
    }
}
_med7 T3 b3_med_ms

* B4. Chetty Mobility (N = 500,000)
import delimited using "`scale_dir'/mobility_500k.csv", clear varnames(1)
matrix T4 = J(1, 7, .)
forvalues rep = 0/7 {
    timer clear 1
    timer on 1
    quietly summarize w, meanonly
    local W = r(sum)
    sort p_inc
    gen double _cwp = sum(w)
    gen double rk_p = (_cwp - 0.5 * w) / `W' * 100.0
    sort c_inc
    gen double _cwc = sum(w)
    gen double rk_c = (_cwc - 0.5 * w) / `W' * 100.0
    quietly regress rk_c rk_p [aw=w], vce(robust)
    scalar b4_alpha = _b[_cons]
    scalar b4_beta = _b[rk_p]
    scalar b4_bse = _se[rk_p]
    scalar b4_r25 = b4_alpha + 25.0 * b4_beta
    timer off 1
    drop _cwp rk_p _cwc rk_c
    if `rep' >= 1 {
        quietly timer list 1
        matrix T4[1, `rep'] = r(t1) * 1000.0
    }
}
_med7 T4 b4_med_ms

local sv = c(stata_version)
local ed = c(edition_real)
file open fh using "`outfile'", write replace
file write fh "{" _n
file write fh `"  "stata_version": "`sv' `ed'","' _n
file write fh `"  "reps": 7,"' _n
file write fh `"  "empirical": {"' _n
file write fh `"    "sipp1991_ineq": {"' _n
file write fh `"      "gini": "' %18.12f (sipp_gini) `", "theil_l": "' %18.12f (sipp_tl) `", "theil_t": "' %18.12f (sipp_tt) `", "atkinson_10": "' %18.12f (sipp_a10) _n
file write fh `"    },"' _n
file write fh `"    "nlsw88_oaxaca": {"' _n
file write fh `"      "total_gap": "' %18.12f (nlsw_gap) `", "explained": "' %18.12f (nlsw_exp) `", "endowments": "' %18.12f (nlsw_end) _n
file write fh `"    },"' _n
file write fh `"    "nlsw88_rif_hdfe": {"' _n
file write fh `"      "q50": "' %18.12f (nr_q50) `", "beta_grade": "' %18.12f (nr_b_grade) `", "se_grade": "' %18.12f (nr_se_grade) `", "beta_exp": "' %18.12f (nr_b_exp) `", "beta_tenure": "' %18.12f (nr_b_ten) _n
file write fh `"    },"' _n
file write fh `"    "chilean_rif_hdfe": {"' _n
file write fh `"      "n_used": "' %10.0f (ch_n_used) `", "q50": "' %18.12f (ch_q50) `", "beta_sX": "' %18.12f (ch_b_sx) `", "se_sX": "' %18.12f (ch_se_sx) `", "beta_fX1": "' %18.12f (ch_b_fx1) `", "beta_fX2": "' %18.12f (ch_b_fx2) _n
file write fh `"    },"' _n
file write fh `"    "mroz_mobility": {"' _n
file write fh `"      "alpha": "' %18.12f (mroz_alpha) `", "beta": "' %18.12f (mroz_beta) `", "beta_se": "' %18.12f (mroz_bse) `", "r_25": "' %18.12f (mroz_r25) _n
file write fh `"    }"' _n
file write fh `"  },"' _n
file write fh `"  "workloads": {"' _n
file write fh `"    "sipp_scale_ineq_495k": { "compute_median_ms": "' %12.4f (b1_med_ms) `", "gini": "' %18.12f (b1_gini) `", "theil_l": "' %18.12f (b1_tl) `", "theil_t": "' %18.12f (b1_tt) `" },"' _n
file write fh `"    "rif_hdfe_250k": { "compute_median_ms": "' %12.4f (b2_med_ms) `", "q50": "' %18.12f (b2_q50) `", "beta0": "' %18.12f (b2_beta0) `", "beta1": "' %18.12f (b2_beta1) `", "se0": "' %18.12f (b2_se0) `" },"' _n
file write fh `"    "oaxaca_yun_200k": { "compute_median_ms": "' %12.4f (b3_med_ms) `", "total_gap": "' %18.12f (b3_gap) `", "explained": "' %18.12f (b3_exp) `", "endowments": "' %18.12f (b3_end) `" },"' _n
file write fh `"    "chetty_mobility_500k": { "compute_median_ms": "' %12.4f (b4_med_ms) `", "alpha": "' %18.12f (b4_alpha) `", "beta": "' %18.12f (b4_beta) `", "beta_se": "' %18.12f (b4_bse) `", "r_25": "' %18.12f (b4_r25) `" }"' _n
file write fh `"  }"' _n
file write fh "}" _n
file close fh
exit
