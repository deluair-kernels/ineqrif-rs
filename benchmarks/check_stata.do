* StataNow 19.5 SE cross-verification do-file for ineqrif-rs
* Verifies survey-weighted Gini/Theil/Atkinson, Kitagawa-Oaxaca-Blinder,
* FFL (2009) Unconditional Quantile RIF + 2-way FE regression, and
* Chetty et al. (2014) rank-rank slope & upward mobility (r_25).

clear all
set more off
version 19.5

args csvfile outfile
import delimited using "`csvfile'", clear varnames(1)

* 1. Survey-weighted inequality indices (exact Lorenz/Theil/Atkinson)
quietly summarize y [aw=w]
scalar W_tot = r(sum_w)
scalar mu_y  = r(mean)

* Exact weighted Gini via sorted mid-rank F_i
sort y
gen double cum_w = sum(w)
gen double mid_f = (cum_w - 0.5 * w) / W_tot
gen double wy_f = w * y * mid_f
quietly summarize wy_f, meanonly
scalar gini_st = 2.0 * r(sum) / (mu_y * W_tot) - 1.0

gen double r_inc = y / mu_y
gen double t_l_i = -ln(r_inc)
gen double t_t_i = r_inc * ln(r_inc)
quietly summarize t_l_i [aw=w]
scalar theil_l_st = r(mean)
quietly summarize t_t_i [aw=w]
scalar theil_t_st = r(mean)
scalar atk10_st = 1.0 - exp(-theil_l_st)

* 2. Kitagawa-Oaxaca-Blinder (log_y on x1, x2, group=grp)
quietly regress log_y x1 x2 [aw=w] if grp == 1, vce(robust)
matrix bA = e(b)
quietly regress log_y x1 x2 [aw=w] if grp == 0, vce(robust)
matrix bB = e(b)
quietly regress log_y x1 x2 grp [aw=w], vce(robust)
matrix bP = e(b)

quietly summarize log_y [aw=w] if grp == 1
scalar myA = r(mean)
quietly summarize log_y [aw=w] if grp == 0
scalar myB = r(mean)
scalar kob_gap = myA - myB

quietly summarize x1 [aw=w] if grp == 1
scalar mx1A = r(mean)
quietly summarize x1 [aw=w] if grp == 0
scalar mx1B = r(mean)
quietly summarize x2 [aw=w] if grp == 1
scalar mx2A = r(mean)
quietly summarize x2 [aw=w] if grp == 0
scalar mx2B = r(mean)

scalar kob_exp_pooled = (mx1A - mx1B) * bP[1,1] + (mx2A - mx2B) * bP[1,2]
scalar kob_unexp_pooled = kob_gap - kob_exp_pooled
scalar kob_endow = (mx1A - mx1B) * bB[1,1] + (mx2A - mx2B) * bB[1,2]

* 3. FFL (2009) Quantile(0.50) RIF + 2-way FE regression (fe1, fe2)
quietly summarize log_y [aw=w], detail
scalar q50_st = r(p50)
scalar sd_ly  = r(sd)
scalar iqr_ly = r(p75) - r(p25)
scalar h_silv = 0.9 * min(sd_ly, iqr_ly / 1.349) * (_N ^ (-0.2))
gen double u_k = (log_y - q50_st) / h_silv
gen double kw = w * normalden(u_k) / h_silv
quietly summarize kw, meanonly
scalar fq50_st = r(sum) / W_tot
gen double rif_q50 = q50_st + (0.50 - (log_y <= q50_st)) / fq50_st

quietly regress rif_q50 x1 x2 i.fe1 i.fe2 [aw=w], vce(robust)
scalar rif_b1_st = _b[x1]
scalar rif_b2_st = _b[x2]
scalar rif_se1_st = _se[x1]

* 4. Chetty et al. (2014) weighted mid-rank percentiles & rank-rank slope
sort p_inc
gen double cw_p = sum(w)
by p_inc: egen double bw_p = total(w)
by p_inc: gen double cw_p_end = cw_p[_N]
gen double r_p = (cw_p_end - 0.5 * bw_p) / W_tot * 100.0

sort c_inc
gen double cw_c = sum(w)
by c_inc: egen double bw_c = total(w)
by c_inc: gen double cw_c_end = cw_c[_N]
gen double r_c = (cw_c_end - 0.5 * bw_c) / W_tot * 100.0

quietly regress r_c r_p [aw=w], vce(robust)
scalar mob_alpha_st = _b[_cons]
scalar mob_beta_st  = _b[r_p]
scalar mob_bse_st   = _se[r_p]
scalar mob_r25_st   = mob_alpha_st + 25.0 * mob_beta_st

local sv = c(stata_version)
local ed = c(edition_real)
file open fh using "`outfile'", write replace
file write fh "{" _n
file write fh `"  "stata_version": "`sv' `ed'","' _n
file write fh `"  "gini": "' %18.12f (gini_st) "," _n
file write fh `"  "theil_l": "' %18.12f (theil_l_st) "," _n
file write fh `"  "theil_t": "' %18.12f (theil_t_st) "," _n
file write fh `"  "atkinson_10": "' %18.12f (atk10_st) "," _n
file write fh `"  "kob_gap": "' %18.12f (kob_gap) "," _n
file write fh `"  "kob_exp_pooled": "' %18.12f (kob_exp_pooled) "," _n
file write fh `"  "kob_endow": "' %18.12f (kob_endow) "," _n
file write fh `"  "rif_q50": "' %18.12f (q50_st) "," _n
file write fh `"  "rif_b1": "' %18.12f (rif_b1_st) "," _n
file write fh `"  "rif_b2": "' %18.12f (rif_b2_st) "," _n
file write fh `"  "rif_se1": "' %18.12f (rif_se1_st) "," _n
file write fh `"  "mob_alpha": "' %18.12f (mob_alpha_st) "," _n
file write fh `"  "mob_beta": "' %18.12f (mob_beta_st) "," _n
file write fh `"  "mob_bse": "' %18.12f (mob_bse_st) "," _n
file write fh `"  "mob_r25": "' %18.12f (mob_r25_st) _n
file write fh "}" _n
file close fh
exit
