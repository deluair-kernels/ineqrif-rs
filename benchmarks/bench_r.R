#!/usr/bin/env Rscript
# Same-host R 4.6.2 benchmark & exact parity verification for ineqrif-rs
# Uses data.table + fixest (the SOTA R HDFE engine) on real empirical datasets
# and large-scale (50k-500k) workloads exported by ineqrif-bench.

suppressPackageStartupMessages({
  library(data.table)
  library(fixest)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("Usage: Rscript bench_r.R <scale_csv_dir> <out_json>")
scale_dir <- args[1]
out_json  <- args[2]

WARMUP <- 2L
REPS   <- 7L

bench_r <- function(fn, warmup = WARMUP, reps = REPS) {
  res <- NULL
  for (i in seq_len(warmup)) res <- fn()
  ts <- numeric(reps)
  for (i in seq_len(reps)) {
    t0 <- proc.time()[["elapsed"]]
    res <- fn()
    ts[i] <- (proc.time()[["elapsed"]] - t0) * 1000.0
  }
  ts <- sort(ts)
  med <- if (reps %% 2L == 1L) ts[(reps + 1L) / 2L] else 0.5 * (ts[reps / 2L] + ts[reps / 2L + 1L])
  list(median_ms = med, min_ms = ts[1L], max_ms = ts[reps], res = res)
}

w_quantile_sorted <- function(ys, ws, total_w, tau) {
  cw <- cumsum(ws)
  target <- tau * total_w
  idx <- findInterval(target, cw, left.open = TRUE) + 1L
  if (idx > length(ys)) return(ys[length(ys)])
  if (abs(cw[idx] - target) <= 1e-12 * total_w && idx < length(ys)) {
    return(0.5 * (ys[idx] + ys[idx + 1L]))
  }
  ys[idx]
}

lorenz_sorted <- function(ys, ws, total_w, total_wy, p) {
  cw <- cumsum(ws)
  target <- p * total_w
  idx <- findInterval(target, cw, left.open = TRUE) + 1L
  if (idx > length(ys)) return(1.0)
  prev_w <- if (idx > 1L) cw[idx - 1L] else 0.0
  prev_wy <- if (idx > 1L) sum(ws[1:(idx - 1L)] * ys[1:(idx - 1L)]) else 0.0
  rem <- max(0.0, target - prev_w)
  (prev_wy + rem * ys[idx]) / total_wy
}

run_ineq_r <- function(y, w, grp) {
  ord <- order(y)
  ys <- y[ord]; ws <- w[ord]
  cw <- cumsum(ws)
  W <- cw[length(cw)]
  mid_w <- cw - 0.5 * ws
  wy <- ws * ys
  sum_wy <- sum(wy)
  mu <- sum_wy / W
  gini <- (2.0 * sum(wy * mid_w)) / (mu * W * W) - 1.0

  r <- ys / mu
  lnr <- log(r)
  theil_l <- -sum(ws * lnr) / W
  theil_t <- sum(ws * r * lnr) / W
  ge2 <- 0.5 * (sum(ws * ys * ys) / W / (mu * mu) - 1.0)
  a05 <- 1.0 - (sum(ws * sqrt(r)) / W)^2
  a10 <- 1.0 - exp(-theil_l)
  a20 <- 1.0 - W / sum(ws / r)

  l40 <- lorenz_sorted(ys, ws, W, sum_wy, 0.40)
  l90 <- lorenz_sorted(ys, ws, W, sum_wy, 0.90)
  l99 <- lorenz_sorted(ys, ws, W, sum_wy, 0.99)
  palma <- (1.0 - l90) / l40
  top1 <- 1.0 - l99

  u <- w_quantile_sorted(ys, ws, W, 0.95)
  m <- ys > u
  pareto_alpha <- sum(ws[m]) / sum(ws[m] * log(ys[m] / u))

  dt <- data.table(y = y, w = w, grp = grp)
  gstat <- dt[, {
    Wg <- sum(w); mug <- sum(w * y) / Wg
    rg <- y / mug; lnrg <- log(rg)
    list(Wg = Wg, mug = mug, ge0 = -sum(w * lnrg) / Wg, ge1 = sum(w * rg * lnrg) / Wg)
  }, by = grp]
  vg <- gstat$Wg / W
  rel <- gstat$mug / mu
  sg <- vg * rel
  list(
    gini = gini, theil_l = theil_l, theil_t = theil_t, ge2 = ge2,
    atkinson_05 = a05, atkinson_10 = a10, atkinson_20 = a20,
    palma_ratio = palma, top_1_share = top1, pareto_alpha = pareto_alpha,
    ge0_within = sum(vg * gstat$ge0), ge0_between = sum(vg * log(mu / gstat$mug)),
    ge1_within = sum(sg * gstat$ge1), ge1_between = sum(sg * log(rel))
  )
}

wls_hc1_r <- function(X, y, w) {
  n <- nrow(X); p <- ncol(X)
  fit <- lm.wfit(X, y, w)
  beta <- unname(fit$coefficients)
  e <- fit$residuals
  bread <- solve(crossprod(X, X * w))
  meat <- crossprod(X, X * ((w * e)^2))
  vcov <- (bread %*% meat %*% bread) * (n / (n - p))
  list(beta = beta, vcov = vcov)
}

run_oaxaca_r <- function(X, y, w, is_a) {
  n <- nrow(X); p <- ncol(X)
  Xf <- cbind(1.0, X)
  ma <- is_a == 1L; mb <- !ma
  fa <- wls_hc1_r(Xf[ma, , drop = FALSE], y[ma], w[ma])
  fb <- wls_hc1_r(Xf[mb, , drop = FALSE], y[mb], w[mb])
  Xp <- cbind(Xf, as.numeric(ma))
  fp <- wls_hc1_r(Xp, y, w)
  bref <- fp$beta[1:(p + 1L)]

  Wa <- sum(w[ma]); Wb <- sum(w[mb])
  mxa <- colSums(Xf[ma, , drop = FALSE] * w[ma]) / Wa
  mxb <- colSums(Xf[mb, , drop = FALSE] * w[mb]) / Wb
  mya <- sum(w[ma] * y[ma]) / Wa
  myb <- sum(w[mb] * y[mb]) / Wb
  gap <- mya - myb
  dx <- mxa - mxb
  db <- fa$beta - fb$beta
  list(
    total_gap = gap,
    explained = sum(dx * bref),
    unexplained = gap - sum(dx * bref),
    endowments = sum(dx * fb$beta),
    coefficients = sum(mxb * db),
    interaction = sum(dx * db)
  )
}

mid_ranks_r <- function(y, w) {
  ord <- order(y)
  ys <- y[ord]; ws <- w[ord]
  W <- sum(ws)
  cw <- cumsum(ws)
  r_s <- (cw - 0.5 * ws) / W * 100.0
  if (any(ys[-1L] == ys[-length(ys)])) {
    dt <- data.table(y = ys, w = ws)
    grp <- dt[, .(bw = sum(w)), by = y]
    grp[, mid := (cumsum(bw) - 0.5 * bw) / W * 100.0]
    r_s <- rep(grp$mid, times = rle(ys)$lengths)
  }
  out <- numeric(length(y))
  out[ord] <- r_s
  out
}

run_mobility_r <- function(p_inc, c_inc, w) {
  pr <- mid_ranks_r(p_inc, w)
  cr <- mid_ranks_r(c_inc, w)
  f <- wls_hc1_r(cbind(1.0, pr), cr, w)
  alpha <- f$beta[1L]; beta <- f$beta[2L]
  beta_se <- sqrt(f$vcov[2L, 2L])
  r25 <- alpha + 25.0 * beta
  r25_se <- sqrt(f$vcov[1L, 1L] + 50.0 * f$vcov[1L, 2L] + 625.0 * f$vcov[2L, 2L])

  pos <- (p_inc > 0) & (c_inc > 0) & (w > 0)
  lx <- log(p_inc[pos]); ly <- log(c_inc[pos]); lw <- w[pos]
  sw <- sum(lw); mx <- sum(lw * lx) / sw; my <- sum(lw * ly) / sw
  ige <- sum(lw * (lx - mx) * (ly - my)) / sum(lw * (lx - mx)^2)

  pj <- pmin(pmax(as.integer(floor(pr * 0.05)), 0L), 4L) + 1L
  ck <- pmin(pmax(as.integer(floor(cr * 0.05)), 0L), 4L) + 1L
  tm <- matrix(0.0, 5L, 5L)
  idx <- (ck - 1L) * 5L + pj
  agg <- rowsum(w, idx, reorder = FALSE)
  tm[as.integer(rownames(agg))] <- agg[, 1L]
  tm <- tm / rowSums(tm)
  shorrocks <- (5.0 - sum(diag(tm))) / 4.0
  list(alpha = alpha, beta = beta, beta_se = beta_se, r_25 = r25, r_25_se = r25_se,
       ige = ige, p_1_5 = tm[1L, 5L], shorrocks = shorrocks)
}

compute_q50_rif_r <- function(y, w) {
  n <- length(y)
  ord <- order(y)
  ys <- y[ord]; ws <- w[ord]
  W <- sum(ws)
  mu <- sum(ws * ys) / W
  sd_y <- sqrt(max(0.0, sum(ws * ys * ys) / W - mu * mu))
  q25 <- w_quantile_sorted(ys, ws, W, 0.25)
  q50 <- w_quantile_sorted(ys, ws, W, 0.50)
  q75 <- w_quantile_sorted(ys, ws, W, 0.75)
  iqr <- q75 - q25
  sc <- if (iqr > 0) min(sd_y, iqr / 1.349) else sd_y
  h <- 0.9 * sc * (n^(-0.2))
  u <- (ys - q50) / h
  fq <- sum(ws * dnorm(u)) / (h * W)
  list(q50 = q50, density_q50 = fq, rif = q50 + (0.50 - as.numeric(y <= q50)) / fq)
}

# =========================================================================
# PART A: REAL EMPIRICAL DATASETS
# =========================================================================

# A1. SIPP 1991
sipp <- fread("data/sipp1991_401k.csv")[inc > 0]
e_sipp <- bench_r(function() run_ineq_r(sipp$inc, rep(1.0, nrow(sipp)), sipp$hown))

# A2. NLSW 1988 Oaxaca (Union wage gap)
nlsw <- fread("data/nlsw88.csv")
noax <- na.omit(nlsw[, .(log_wage, grade, ttl_exp, tenure, south, smsa, union)])
Xn_oax <- as.matrix(noax[, .(grade, ttl_exp, tenure, south, smsa)])
e_noax <- bench_r(function() run_oaxaca_r(Xn_oax, noax$log_wage, rep(1.0, nrow(noax)), as.integer(noax$union)))

# A3. NLSW 1988 RIF + 2-Way HDFE via fixest::feols
nrif <- na.omit(nlsw[, .(log_wage, grade, ttl_exp, tenure, south, smsa, industry, occupation)])
e_nrif <- bench_r(function() {
  rv <- compute_q50_rif_r(nrif$log_wage, rep(1.0, nrow(nrif)))
  d <- copy(nrif); d[, rif := rv$rif]
  m <- feols(rif ~ grade + ttl_exp + tenure + south + smsa | industry + occupation,
             data = d, vcov = "HC1", fixef.rm = "none", notes = FALSE)
  cf <- coef(m); ses <- se(m)
  list(q50 = rv$q50, density_q50 = rv$density_q50,
       beta_grade = unname(cf["grade"]), se_grade = unname(ses["grade"]),
       beta_exp = unname(cf["ttl_exp"]), beta_tenure = unname(cf["tenure"]))
})

# A4. Chilean Manufacturing Panel 2-Way HDFE with singleton dropping & plant clustering (fixest)
ch <- fread("data/chilean.csv")
e_ch <- bench_r(function() {
  # Drop singletons first so RIF is evaluated on the exact estimation sample
  dc <- copy(ch)
  repeat {
    n0 <- nrow(dc)
    dc <- dc[, if (.N > 1L) .SD, by = idvar]
    dc <- dc[, if (.N > 1L) .SD, by = timevar]
    if (nrow(dc) == n0) break
  }
  rv <- compute_q50_rif_r(dc$Y, rep(1.0, nrow(dc)))
  dc[, rif := rv$rif]
  m <- feols(rif ~ sX + fX1 + fX2 | idvar + timevar, data = dc, cluster = ~idvar, notes = FALSE)
  cf <- coef(m); ses <- se(m)
  list(n_used = nrow(dc), q50 = rv$q50,
       beta_sX = unname(cf["sX"]), se_sX = unname(ses["sX"]),
       beta_fX1 = unname(cf["fX1"]), beta_fX2 = unname(cf["fX2"]))
})

# A5. Mroz (1987) PSID Intergenerational Schooling Mobility
mroz <- fread("data/mroz.csv")
m_par <- 0.5 * (mroz$motheduc + mroz$fatheduc)
e_mroz <- bench_r(function() run_mobility_r(m_par, mroz$educ, rep(1.0, nrow(mroz))))

# =========================================================================
# PART B: LARGE-SCALE WORKLOADS (50k - 500k)
# =========================================================================

# B1. Real SIPP 50x scale (495,500 rows)
d1 <- fread(file.path(scale_dir, "sipp_scale_495k.csv"))
b1 <- bench_r(function() run_ineq_r(d1$y, d1$w, d1$grp))

# B2. RIF + 2-Way HDFE 250k via fixest::feols (the fastest R HDFE solver!)
d2 <- fread(file.path(scale_dir, "rif_hdfe_250k.csv"))
b2 <- bench_r(function() {
  rv <- compute_q50_rif_r(d2$y, d2$w)
  d2[, rif := rv$rif]
  m <- feols(rif ~ x0 + x1 + x2 + x3 + x4 + x5 | fe1 + fe2,
             data = d2, weights = ~w, vcov = "HC1", fixef.rm = "none", notes = FALSE)
  cf <- coef(m); ses <- se(m)
  list(q50 = rv$q50, density_q50 = rv$density_q50,
       beta0 = unname(cf["x0"]), beta1 = unname(cf["x1"]), se0 = unname(ses["x0"]))
})

# B3. Oaxaca 200k
d3 <- fread(file.path(scale_dir, "oaxaca_200k.csv"))
X3 <- as.matrix(d3[, .(x0, x1, x2, x3, x4, x5, x6, x7)])
b3 <- bench_r(function() run_oaxaca_r(X3, d3$y, d3$w, d3$grp))

# B4. Chetty Mobility 500k
d4 <- fread(file.path(scale_dir, "mobility_500k.csv"))
b4 <- bench_r(function() run_mobility_r(d4$p_inc, d4$c_inc, d4$w))

# B7. Hierarchical Spatial Segregation 50k via data.table
set.seed(1)
n_tr <- 50000L
reg_s <- rep(0:49, length.out = n_tr)
dt_seg <- data.table(
  reg = reg_s,
  g0 = 10 + 400 * (0.2 + 0.6 * (reg_s / 50)) * runif(n_tr),
  g1 = 10 + 300 * (0.8 - 0.5 * (reg_s / 50)) * runif(n_tr),
  g2 = 10 + 200 * runif(n_tr),
  g3 = 10 + 150 * runif(n_tr)
)
b7 <- bench_r(function() {
  nt <- dt_seg$g0 + dt_seg$g1 + dt_seg$g2 + dt_seg$g3
  tot <- sum(nt)
  p0 <- dt_seg$g0 / nt; p1 <- dt_seg$g1 / nt; p2 <- dt_seg$g2 / nt; p3 <- dt_seg$g3 / nt
  et <- -(p0 * log(p0) + p1 * log(p1) + p2 * log(p2) + p3 * log(p3))
  gp <- c(sum(dt_seg$g0), sum(dt_seg$g1), sum(dt_seg$g2), sum(dt_seg$g3)) / tot
  ce <- -sum(gp * log(gp))
  tot_m <- ce - sum(nt * et) / tot
  dt_seg[, `:=`(nt = nt, wet = nt * et)]
  rg <- dt_seg[, .(rp = sum(nt), r0 = sum(g0), r1 = sum(g1), r2 = sum(g2), r3 = sum(g3), rwe = sum(wet)), by = reg]
  re <- -((rg$r0/rg$rp)*log(rg$r0/rg$rp) + (rg$r1/rg$rp)*log(rg$r1/rg$rp) +
          (rg$r2/rg$rp)*log(rg$r2/rg$rp) + (rg$r3/rg$rp)*log(rg$r3/rg$rp))
  bm <- ce - sum(rg$rp * re) / tot
  list(total_h = tot_m / ce, between_h = bm / ce, total_m = tot_m)
})

# Minimal JSON serializer (no external jsonlite dependency needed)
fmt_kv <- function(lst) {
  parts <- vapply(names(lst), function(k) {
    v <- lst[[k]]
    if (is.character(v)) sprintf('"%s": "%s"', k, v)
    else if (is.integer(v)) sprintf('"%s": %d', k, v)
    else sprintf('"%s": %.12f', k, as.numeric(v))
  }, character(1L))
  paste0("{ ", paste(parts, collapse = ", "), " }")
}

json_txt <- paste0(
  "{\n",
  sprintf('  "r_version": "%s",\n', R.version.string),
  sprintf('  "fixest_version": "%s",\n', as.character(packageVersion("fixest"))),
  sprintf('  "data_table_version": "%s",\n', as.character(packageVersion("data.table"))),
  sprintf('  "reps": %d,\n', REPS),
  '  "empirical": {\n',
  sprintf('    "sipp1991_ineq": { "median_ms": %.4f, "checksums": %s },\n', e_sipp$median_ms, fmt_kv(e_sipp$res)),
  sprintf('    "nlsw88_oaxaca": { "median_ms": %.4f, "checksums": %s },\n', e_noax$median_ms, fmt_kv(e_noax$res)),
  sprintf('    "nlsw88_rif_hdfe": { "median_ms": %.4f, "checksums": %s },\n', e_nrif$median_ms, fmt_kv(e_nrif$res)),
  sprintf('    "chilean_rif_hdfe": { "median_ms": %.4f, "checksums": %s },\n', e_ch$median_ms, fmt_kv(e_ch$res)),
  sprintf('    "mroz_mobility": { "median_ms": %.4f, "checksums": %s }\n', e_mroz$median_ms, fmt_kv(e_mroz$res)),
  '  },\n',
  '  "workloads": {\n',
  sprintf('    "sipp_scale_ineq_495k": { "median_ms": %.4f, "min_ms": %.4f, "max_ms": %.4f, "checksums": %s },\n', b1$median_ms, b1$min_ms, b1$max_ms, fmt_kv(b1$res)),
  sprintf('    "rif_hdfe_250k": { "median_ms": %.4f, "min_ms": %.4f, "max_ms": %.4f, "checksums": %s },\n', b2$median_ms, b2$min_ms, b2$max_ms, fmt_kv(b2$res)),
  sprintf('    "oaxaca_yun_200k": { "median_ms": %.4f, "min_ms": %.4f, "max_ms": %.4f, "checksums": %s },\n', b3$median_ms, b3$min_ms, b3$max_ms, fmt_kv(b3$res)),
  sprintf('    "chetty_mobility_500k": { "median_ms": %.4f, "min_ms": %.4f, "max_ms": %.4f, "checksums": %s },\n', b4$median_ms, b4$min_ms, b4$max_ms, fmt_kv(b4$res)),
  sprintf('    "segregation_hier_50k": { "median_ms": %.4f, "min_ms": %.4f, "max_ms": %.4f, "checksums": %s }\n', b7$median_ms, b7$min_ms, b7$max_ms, fmt_kv(b7$res)),
  '  }\n',
  "}\n"
)

writeLines(json_txt, out_json)
