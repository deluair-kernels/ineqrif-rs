/*
 * Symmetric Clang -O3 -mcpu=native C reference implementation for ineqrif-rs.
 * Runs identical real empirical (`data/sipp1991_401k.csv`) and large-scale
 * (50k-500k) workloads over 2 warmup + 9 timed in-process iterations,
 * emitting JSON timings and numerical checksums for direct comparison against Rust + NEON.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define WARMUP 2
#define REPS   9

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double next_u01(uint64_t *state) {
    return ((double)(splitmix64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static inline double next_normal(uint64_t *state) {
    double u1 = next_u01(state);
    double u2 = next_u01(state);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

typedef struct { double y, w; } YWPair;
static int cmp_yw(const void *a, const void *b) {
    double da = ((const YWPair *)a)->y;
    double db = ((const YWPair *)b)->y;
    return (da > db) - (da < db);
}

typedef struct { double val; size_t idx; } ValIdx;
static int cmp_val_idx(const void *a, const void *b) {
    double da = ((const ValIdx *)a)->val;
    double db = ((const ValIdx *)b)->val;
    return (da > db) - (da < db);
}

static void summarize_times(double *t, int n, double *med, double *mn, double *mx) {
    qsort(t, (size_t)n, sizeof(double), cmp_double);
    *mn = t[0];
    *mx = t[n - 1];
    *med = (n % 2 == 1) ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
}

static double weighted_quantile_sorted(const YWPair *yw, size_t n, double total_w, double tau) {
    double target = tau * total_w;
    double cum = 0.0;
    for (size_t i = 0; i < n; i++) {
        cum += yw[i].w;
        if (cum > target) return yw[i].y;
        if (fabs(cum - target) <= 1e-12 * total_w) {
            return (i + 1 < n) ? 0.5 * (yw[i].y + yw[i + 1].y) : yw[i].y;
        }
    }
    return yw[n - 1].y;
}

static double lorenz_at_sorted(const YWPair *yw, size_t n, double total_w, double total_wy, double p) {
    double target = p * total_w;
    double cum_w = 0.0, cum_wy = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (cum_w + yw[i].w >= target) {
            double rem = target - cum_w;
            if (rem < 0.0) rem = 0.0;
            return (cum_wy + rem * yw[i].y) / total_wy;
        }
        cum_w += yw[i].w;
        cum_wy += yw[i].w * yw[i].y;
    }
    return 1.0;
}

static int invert_mat(const double *a, double *inv, int k) {
    double *m = (double *)calloc((size_t)(k * 2 * k), sizeof(double));
    for (int i = 0; i < k; i++) {
        for (int j = 0; j < k; j++) m[i * 2 * k + j] = a[i * k + j];
        m[i * 2 * k + k + i] = 1.0;
    }
    for (int col = 0; col < k; col++) {
        int piv = col;
        double mx = fabs(m[col * 2 * k + col]);
        for (int r = col + 1; r < k; r++) {
            double v = fabs(m[r * 2 * k + col]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (piv != col) {
            for (int j = 0; j < 2 * k; j++) {
                double tmp = m[col * 2 * k + j];
                m[col * 2 * k + j] = m[piv * 2 * k + j];
                m[piv * 2 * k + j] = tmp;
            }
        }
        double inv_d = 1.0 / m[col * 2 * k + col];
        for (int j = 0; j < 2 * k; j++) m[col * 2 * k + j] *= inv_d;
        for (int r = 0; r < k; r++) {
            if (r == col) continue;
            double f = m[r * 2 * k + col];
            if (f != 0.0) {
                for (int j = 0; j < 2 * k; j++) m[r * 2 * k + j] -= f * m[col * 2 * k + j];
            }
        }
    }
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++)
            inv[i * k + j] = m[i * 2 * k + k + j];
    free(m);
    return 0;
}

/* Load positive-income rows from data/sipp1991_401k.csv (cols: inc=4, educ=6, hown=13) */
static size_t load_sipp_pos(const char *path, double **inc_out, double **educ_out, uint64_t **hown_out) {
    FILE *fp = fopen(path, "r");
    if (!fp) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    size_t cap = 10000, n = 0;
    double *inc = (double *)malloc(cap * sizeof(double));
    double *educ = (double *)malloc(cap * sizeof(double));
    uint64_t *hown = (uint64_t *)malloc(cap * sizeof(uint64_t));
    char line[512];
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); exit(1); } /* header */
    while (fgets(line, sizeof(line), fp)) {
        double cols[14];
        char *p = line;
        int ok = 1;
        for (int c = 0; c < 14; c++) {
            char *endp;
            cols[c] = strtod(p, &endp);
            if (endp == p) { ok = 0; break; }
            p = (*endp == ',') ? endp + 1 : endp;
        }
        if (ok && cols[4] > 0.0) {
            if (n == cap) {
                cap *= 2;
                inc = (double *)realloc(inc, cap * sizeof(double));
                educ = (double *)realloc(educ, cap * sizeof(double));
                hown = (uint64_t *)realloc(hown, cap * sizeof(uint64_t));
            }
            inc[n] = cols[4];
            educ[n] = cols[6];
            hown[n] = (uint64_t)(cols[13] + 0.5);
            n++;
        }
    }
    fclose(fp);
    *inc_out = inc; *educ_out = educ; *hown_out = hown;
    return n;
}

/* =========================================================================
 * Workload 1: Survey-Weighted Inequality Suite (SIPP real & 495k scale)
 * ========================================================================= */
typedef struct {
    double gini, gini_se, theil_l, theil_t, ge2, a05, a10, a20, palma, top1, pareto_alpha;
    double ge0_w, ge0_b, ge1_w, ge1_b;
} IneqOut;

static IneqOut run_ineq_c(const double *y, const double *w, const uint64_t *grp, size_t n, int n_grps) {
    YWPair *yw = (YWPair *)malloc(n * sizeof(YWPair));
    for (size_t i = 0; i < n; i++) { yw[i].y = y[i]; yw[i].w = w[i]; }
    qsort(yw, n, sizeof(YWPair), cmp_yw);

    double cum_w = 0.0, sum_wy = 0.0, sum_wy_mid = 0.0, sum_wyy = 0.0;
    for (size_t i = 0; i < n; i++) {
        double wi = yw[i].w, yi = yw[i].y;
        double wy = wi * yi;
        sum_wy_mid += wy * (cum_w + 0.5 * wi);
        cum_w += wi;
        sum_wy += wy;
        sum_wyy += wy * yi;
    }
    double mu = sum_wy / cum_w;
    double inv_mu = 1.0 / mu;
    double gini = (2.0 * sum_wy_mid) / (mu * cum_w * cum_w) - 1.0;

    double s_ge0 = 0.0, s_ge1 = 0.0, s_a05 = 0.0, s_a20 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double r = yw[i].y * inv_mu;
        double lnr = log(r);
        double wi = yw[i].w;
        s_ge0 -= wi * lnr;
        s_ge1 += wi * r * lnr;
        s_a05 += wi * sqrt(r);
        s_a20 += wi / r;
    }
    IneqOut out;
    out.gini = gini;
    out.theil_l = s_ge0 / cum_w;
    out.theil_t = s_ge1 / cum_w;
    out.ge2 = 0.5 * ((sum_wyy / cum_w) * inv_mu * inv_mu - 1.0);
    double m_a05 = s_a05 / cum_w;
    out.a05 = 1.0 - m_a05 * m_a05;
    out.a10 = 1.0 - exp(-out.theil_l);
    out.a20 = 1.0 - cum_w / s_a20;

    /* Linearized Gini RIF SE */
    double inv_w = 1.0 / cum_w;
    double sum_if_g = 0.0, cp = 0.0, cpy = 0.0;
    size_t i = 0;
    while (i < n) {
        double val = yw[i].y;
        size_t j = i + 1;
        double bw = yw[i].w, bw2 = yw[i].w * yw[i].w;
        while (j < n && yw[j].y == val) { bw += yw[j].w; bw2 += yw[j].w * yw[j].w; j++; }
        double bp = bw * inv_w;
        double mf = cp + 0.5 * bp;
        double mgl = cpy + 0.5 * bp * val;
        double if_g = 1.0 + (val * inv_mu) * (2.0 * mf - 1.0 - gini) - 2.0 * inv_mu * mgl - gini;
        sum_if_g += bw2 * if_g * if_g;
        cp += bp; cpy += bp * val;
        i = j;
    }
    out.gini_se = sqrt(sum_if_g * ((double)n / (double)(n - 1)) * inv_w * inv_w);

    double l40 = lorenz_at_sorted(yw, n, cum_w, sum_wy, 0.40);
    double l90 = lorenz_at_sorted(yw, n, cum_w, sum_wy, 0.90);
    double l99 = lorenz_at_sorted(yw, n, cum_w, sum_wy, 0.99);
    out.palma = (1.0 - l90) / l40;
    out.top1 = 1.0 - l99;

    double u = weighted_quantile_sorted(yw, n, cum_w, 0.95);
    double tail_w = 0.0, tail_ln = 0.0;
    for (size_t k = 0; k < n; k++) {
        if (yw[k].y > u) {
            tail_w += yw[k].w;
            tail_ln += yw[k].w * log(yw[k].y / u);
        }
    }
    out.pareto_alpha = tail_w / tail_ln;

    /* Subgroup GE(0) & GE(1) decomposition */
    double *gw = (double *)calloc((size_t)n_grps, sizeof(double));
    double *gwy = (double *)calloc((size_t)n_grps, sizeof(double));
    for (size_t k = 0; k < n; k++) {
        uint64_t g = grp[k];
        gw[g] += w[k];
        gwy[g] += w[k] * y[k];
    }
    double *gmu = (double *)malloc((size_t)n_grps * sizeof(double));
    for (int g = 0; g < n_grps; g++) gmu[g] = gwy[g] / gw[g];
    double *g_ge0 = (double *)calloc((size_t)n_grps, sizeof(double));
    double *g_ge1 = (double *)calloc((size_t)n_grps, sizeof(double));
    for (size_t k = 0; k < n; k++) {
        uint64_t g = grp[k];
        double r = y[k] / gmu[g];
        double lnr = log(r);
        g_ge0[g] -= w[k] * lnr;
        g_ge1[g] += w[k] * r * lnr;
    }
    out.ge0_w = 0.0; out.ge0_b = 0.0;
    out.ge1_w = 0.0; out.ge1_b = 0.0;
    for (int g = 0; g < n_grps; g++) {
        if (gw[g] <= 0.0) continue;
        double vg = gw[g] / cum_w;
        double rel = gmu[g] / mu;
        double sg = vg * rel;
        out.ge0_w += vg * (g_ge0[g] / gw[g]);
        out.ge0_b += vg * log(mu / gmu[g]);
        out.ge1_w += sg * (g_ge1[g] / gw[g]);
        out.ge1_b += sg * log(rel);
    }

    free(gw); free(gwy); free(gmu); free(g_ge0); free(g_ge1); free(yw);
    return out;
}

/* =========================================================================
 * Workload 2: RIF Quantile(0.50) + 2-Way HDFE (N = 250,000, p = 6, 500x200)
 * ========================================================================= */
typedef struct { double q50, density_q50, beta0, beta1, se0; } RifHdfeOut;

static void demean_dim_c(const uint64_t *fe, size_t n_levels, const double *inv_lw,
                         const double *w, double *buf, size_t n, double *scratch) {
    memset(scratch, 0, n_levels * sizeof(double));
    for (size_t i = 0; i < n; i++) scratch[fe[i]] += w[i] * buf[i];
    for (size_t g = 0; g < n_levels; g++) scratch[g] *= inv_lw[g];
    for (size_t i = 0; i < n; i++) buf[i] -= scratch[fe[i]];
}

static void absorb_2way_c(const uint64_t *fe1, size_t l1, const double *inv1,
                          const uint64_t *fe2, size_t l2, const double *inv2,
                          const double *w, const double *y, double *out, size_t n) {
    double *scratch = (double *)malloc((l1 > l2 ? l1 : l2) * sizeof(double));
    double *py = (double *)malloc(n * sizeof(double));
    double *r = (double *)malloc(n * sizeof(double));
    double *u = (double *)calloc(n, sizeof(double));
    double *d = (double *)malloc(n * sizeof(double));
    double *pd = (double *)malloc(n * sizeof(double));
    double *q = (double *)malloc(n * sizeof(double));

    double yn2 = 0.0;
    for (size_t i = 0; i < n; i++) yn2 += w[i] * y[i] * y[i];
    double target = 1e-20 * yn2;

    memcpy(py, y, n * sizeof(double));
    demean_dim_c(fe1, l1, inv1, w, py, n, scratch);
    demean_dim_c(fe2, l2, inv2, w, py, n, scratch);
    demean_dim_c(fe1, l1, inv1, w, py, n, scratch);

    double rho = 0.0;
    for (size_t i = 0; i < n; i++) {
        r[i] = y[i] - py[i];
        d[i] = r[i];
        rho += w[i] * r[i] * r[i];
    }

    for (int it = 0; it < 200 && rho > target; it++) {
        memcpy(pd, d, n * sizeof(double));
        demean_dim_c(fe1, l1, inv1, w, pd, n, scratch);
        demean_dim_c(fe2, l2, inv2, w, pd, n, scratch);
        demean_dim_c(fe1, l1, inv1, w, pd, n, scratch);
        double dq = 0.0;
        for (size_t i = 0; i < n; i++) {
            q[i] = d[i] - pd[i];
            dq += w[i] * d[i] * q[i];
        }
        if (dq <= 1e-30) break;
        double alpha = rho / dq;
        double rho_new = 0.0;
        for (size_t i = 0; i < n; i++) {
            u[i] += alpha * d[i];
            r[i] -= alpha * q[i];
            rho_new += w[i] * r[i] * r[i];
        }
        if (rho_new <= target) break;
        double beta = rho_new / rho;
        for (size_t i = 0; i < n; i++) d[i] = r[i] + beta * d[i];
        rho = rho_new;
    }

    for (size_t i = 0; i < n; i++) out[i] = y[i] - u[i];
    demean_dim_c(fe1, l1, inv1, w, out, n, scratch);
    demean_dim_c(fe2, l2, inv2, w, out, n, scratch);
    demean_dim_c(fe1, l1, inv1, w, out, n, scratch);

    free(scratch); free(py); free(r); free(u); free(d); free(pd); free(q);
}

static RifHdfeOut run_rif_hdfe_c(const double *y, double **xcols, int p,
                                 const double *w, const uint64_t *fe1, size_t l1,
                                 const uint64_t *fe2, size_t l2, size_t n) {
    YWPair *yw = (YWPair *)malloc(n * sizeof(YWPair));
    double sw = 0.0, swy = 0.0, swyy = 0.0;
    for (size_t i = 0; i < n; i++) {
        yw[i].y = y[i]; yw[i].w = w[i];
        sw += w[i]; swy += w[i] * y[i]; swyy += w[i] * y[i] * y[i];
    }
    qsort(yw, n, sizeof(YWPair), cmp_yw);
    double mu = swy / sw;
    double sd = sqrt(fmax(0.0, swyy / sw - mu * mu));
    double q25 = weighted_quantile_sorted(yw, n, sw, 0.25);
    double q50 = weighted_quantile_sorted(yw, n, sw, 0.50);
    double q75 = weighted_quantile_sorted(yw, n, sw, 0.75);
    double iqr = q75 - q25;
    double scale = (iqr > 0.0 && iqr / 1.349 < sd) ? (iqr / 1.349) : sd;
    double h = 0.9 * scale * pow((double)n, -0.2);

    double inv_h = 1.0 / h;
    double ksum = 0.0;
    for (size_t i = 0; i < n; i++) {
        double u = (yw[i].y - q50) * inv_h;
        if (fabs(u) < 8.5) ksum += yw[i].w * exp(-0.5 * u * u);
    }
    double fq = (ksum * 0.3989422804014327 * inv_h) / sw;
    free(yw);

    double *rif = (double *)malloc(n * sizeof(double));
    double inv_fq = 1.0 / fq;
    for (size_t i = 0; i < n; i++) rif[i] = q50 + (0.50 - (y[i] <= q50 ? 1.0 : 0.0)) * inv_fq;

    double *lw1 = (double *)calloc(l1, sizeof(double));
    double *lw2 = (double *)calloc(l2, sizeof(double));
    for (size_t i = 0; i < n; i++) { lw1[fe1[i]] += w[i]; lw2[fe2[i]] += w[i]; }
    for (size_t g = 0; g < l1; g++) lw1[g] = lw1[g] > 0.0 ? 1.0 / lw1[g] : 0.0;
    for (size_t g = 0; g < l2; g++) lw2[g] = lw2[g] > 0.0 ? 1.0 / lw2[g] : 0.0;

    double *yt = (double *)malloc(n * sizeof(double));
    absorb_2way_c(fe1, l1, lw1, fe2, l2, lw2, w, rif, yt, n);
    double **xt = (double **)malloc((size_t)p * sizeof(double *));
    for (int j = 0; j < p; j++) {
        xt[j] = (double *)malloc(n * sizeof(double));
        absorb_2way_c(fe1, l1, lw1, fe2, l2, lw2, w, xcols[j], xt[j], n);
    }

    double *xtx = (double *)calloc((size_t)(p * p), sizeof(double));
    double *xty = (double *)calloc((size_t)p, sizeof(double));
    for (int j = 0; j < p; j++) {
        double sy = 0.0;
        for (size_t i = 0; i < n; i++) sy += w[i] * xt[j][i] * yt[i];
        xty[j] = sy;
        for (int k = j; k < p; k++) {
            double s = 0.0;
            for (size_t i = 0; i < n; i++) s += w[i] * xt[j][i] * xt[k][i];
            xtx[j * p + k] = s;
            xtx[k * p + j] = s;
        }
    }
    double *inv = (double *)malloc((size_t)(p * p) * sizeof(double));
    invert_mat(xtx, inv, p);
    double *beta = (double *)calloc((size_t)p, sizeof(double));
    for (int j = 0; j < p; j++)
        for (int k = 0; k < p; k++)
            beta[j] += inv[j * p + k] * xty[k];

    double *resid = (double *)malloc(n * sizeof(double));
    memcpy(resid, yt, n * sizeof(double));
    for (int j = 0; j < p; j++)
        for (size_t i = 0; i < n; i++) resid[i] -= beta[j] * xt[j][i];

    double *meat = (double *)calloc((size_t)(p * p), sizeof(double));
    for (int j = 0; j < p; j++) {
        for (int k = j; k < p; k++) {
            double s = 0.0;
            for (size_t i = 0; i < n; i++) {
                double we = w[i] * resid[i];
                s += (we * we) * xt[j][i] * xt[k][i];
            }
            meat[j * p + k] = s;
            meat[k * p + j] = s;
        }
    }
    double v00 = 0.0;
    for (int a = 0; a < p; a++)
        for (int b = 0; b < p; b++)
            v00 += inv[0 * p + a] * meat[a * p + b] * inv[b * p + 0];
    size_t df_resid = n - (size_t)p - (l1 + l2 - 1);
    double se0 = sqrt(v00 * ((double)n / (double)df_resid));

    RifHdfeOut res = { q50, fq, beta[0], beta[1], se0 };

    free(rif); free(lw1); free(lw2); free(yt);
    for (int j = 0; j < p; j++) free(xt[j]);
    free(xt); free(xtx); free(xty); free(inv); free(beta); free(resid); free(meat);
    return res;
}

/* =========================================================================
 * Workload 3: Kitagawa-Oaxaca-Blinder Pooled (N = 200,000, p = 8 covariates)
 * ========================================================================= */
typedef struct {
    double total_gap, explained, unexplained, endowments, coefficients, interaction, endowments_se;
} OaxacaOut;

static void wls_fit_c(double **cols, int p, const double *y, const double *w, size_t n,
                      double *beta, double *vcov) {
    double *xtx = (double *)calloc((size_t)(p * p), sizeof(double));
    double *xty = (double *)calloc((size_t)p, sizeof(double));
    for (int j = 0; j < p; j++) {
        double sy = 0.0;
        for (size_t i = 0; i < n; i++) sy += w[i] * cols[j][i] * y[i];
        xty[j] = sy;
        for (int k = j; k < p; k++) {
            double s = 0.0;
            for (size_t i = 0; i < n; i++) s += w[i] * cols[j][i] * cols[k][i];
            xtx[j * p + k] = s;
            xtx[k * p + j] = s;
        }
    }
    double *inv = (double *)malloc((size_t)(p * p) * sizeof(double));
    invert_mat(xtx, inv, p);
    for (int j = 0; j < p; j++) {
        double s = 0.0;
        for (int k = 0; k < p; k++) s += inv[j * p + k] * xty[k];
        beta[j] = s;
    }
    double *w2e2 = (double *)malloc(n * sizeof(double));
    for (size_t i = 0; i < n; i++) {
        double pred = 0.0;
        for (int j = 0; j < p; j++) pred += beta[j] * cols[j][i];
        double we = w[i] * (y[i] - pred);
        w2e2[i] = we * we;
    }
    double *meat = (double *)calloc((size_t)(p * p), sizeof(double));
    for (int j = 0; j < p; j++) {
        for (int k = j; k < p; k++) {
            double s = 0.0;
            for (size_t i = 0; i < n; i++) s += w2e2[i] * cols[j][i] * cols[k][i];
            meat[j * p + k] = s;
            meat[k * p + j] = s;
        }
    }
    double *bm = (double *)calloc((size_t)(p * p), sizeof(double));
    for (int i = 0; i < p; i++)
        for (int t = 0; t < p; t++)
            for (int j = 0; j < p; j++)
                bm[i * p + j] += inv[i * p + t] * meat[t * p + j];
    double sc = (double)n / (double)(n - (size_t)p);
    memset(vcov, 0, (size_t)(p * p) * sizeof(double));
    for (int i = 0; i < p; i++)
        for (int t = 0; t < p; t++)
            for (int j = 0; j < p; j++)
                vcov[i * p + j] += sc * bm[i * p + t] * inv[t * p + j];
    free(xtx); free(xty); free(inv); free(w2e2); free(meat); free(bm);
}

static OaxacaOut run_oaxaca_c(const double *y, double **xcols, int p_cov, const double *w,
                              const int *is_a, size_t n) {
    int p = p_cov + 1;
    size_t na = 0, nb = 0;
    for (size_t i = 0; i < n; i++) { if (is_a[i]) na++; else nb++; }

    double **xa = (double **)malloc((size_t)p * sizeof(double *));
    double **xb = (double **)malloc((size_t)p * sizeof(double *));
    double **xp = (double **)malloc((size_t)(p + 1) * sizeof(double *));
    for (int j = 0; j < p; j++) {
        xa[j] = (double *)malloc(na * sizeof(double));
        xb[j] = (double *)malloc(nb * sizeof(double));
        xp[j] = (double *)malloc(n * sizeof(double));
    }
    xp[p] = (double *)malloc(n * sizeof(double));
    double *ya = (double *)malloc(na * sizeof(double));
    double *yb = (double *)malloc(nb * sizeof(double));
    double *wa = (double *)malloc(na * sizeof(double));
    double *wb = (double *)malloc(nb * sizeof(double));

    size_t ia = 0, ib = 0;
    for (size_t i = 0; i < n; i++) {
        xp[0][i] = 1.0;
        for (int j = 0; j < p_cov; j++) xp[j + 1][i] = xcols[j][i];
        xp[p][i] = is_a[i] ? 1.0 : 0.0;
        if (is_a[i]) {
            xa[0][ia] = 1.0;
            for (int j = 0; j < p_cov; j++) xa[j + 1][ia] = xcols[j][i];
            ya[ia] = y[i]; wa[ia] = w[i]; ia++;
        } else {
            xb[0][ib] = 1.0;
            for (int j = 0; j < p_cov; j++) xb[j + 1][ib] = xcols[j][i];
            yb[ib] = y[i]; wb[ib] = w[i]; ib++;
        }
    }

    double *ba = (double *)malloc((size_t)p * sizeof(double));
    double *vba = (double *)malloc((size_t)(p * p) * sizeof(double));
    double *bb = (double *)malloc((size_t)p * sizeof(double));
    double *vbb = (double *)malloc((size_t)(p * p) * sizeof(double));
    double *bp = (double *)malloc((size_t)(p + 1) * sizeof(double));
    double *vbp = (double *)malloc((size_t)((p + 1) * (p + 1)) * sizeof(double));

    wls_fit_c(xa, p, ya, wa, na, ba, vba);
    wls_fit_c(xb, p, yb, wb, nb, bb, vbb);
    wls_fit_c(xp, p + 1, y, w, n, bp, vbp);

    double twa = 0, twb = 0, mya = 0, myb = 0;
    for (size_t i = 0; i < na; i++) { twa += wa[i]; mya += wa[i] * ya[i]; }
    for (size_t i = 0; i < nb; i++) { twb += wb[i]; myb += wb[i] * yb[i]; }
    mya /= twa; myb /= twb;

    double *mxa = (double *)calloc((size_t)p, sizeof(double));
    double *mxb = (double *)calloc((size_t)p, sizeof(double));
    for (int j = 0; j < p; j++) {
        double sa = 0, sb = 0;
        for (size_t i = 0; i < na; i++) sa += wa[i] * xa[j][i];
        for (size_t i = 0; i < nb; i++) sb += wb[i] * xb[j][i];
        mxa[j] = sa / twa; mxb[j] = sb / twb;
    }

    double *vxa = (double *)calloc((size_t)(p * p), sizeof(double));
    double *vxb = (double *)calloc((size_t)(p * p), sizeof(double));
    double sca = ((double)na / (double)(na - 1)) / (twa * twa);
    double scb = ((double)nb / (double)(nb - 1)) / (twb * twb);
    for (int j = 1; j < p; j++) {
        for (int k = j; k < p; k++) {
            double sa = 0, sb = 0;
            for (size_t i = 0; i < na; i++)
                sa += wa[i] * wa[i] * (xa[j][i] - mxa[j]) * (xa[k][i] - mxa[k]);
            for (size_t i = 0; i < nb; i++)
                sb += wb[i] * wb[i] * (xb[j][i] - mxb[j]) * (xb[k][i] - mxb[k]);
            vxa[j * p + k] = vxa[k * p + j] = sa * sca;
            vxb[j * p + k] = vxb[k * p + j] = sb * scb;
        }
    }

    double dx[16], db[16];
    double exp_v = 0, end_v = 0, coef_v = 0, int_v = 0;
    for (int j = 0; j < p; j++) {
        dx[j] = mxa[j] - mxb[j];
        db[j] = ba[j] - bb[j];
        exp_v += dx[j] * bp[j];
        end_v += dx[j] * bb[j];
        coef_v += mxb[j] * db[j];
        int_v += dx[j] * db[j];
    }
    double end_var = 0.0;
    for (int i = 0; i < p; i++) {
        for (int j = 0; j < p; j++) {
            double vdx = vxa[i * p + j] + vxb[i * p + j];
            double vb = vbb[i * p + j];
            end_var += dx[i] * vb * dx[j] + bb[i] * vdx * bb[j] + vdx * vb;
        }
    }

    OaxacaOut out;
    out.total_gap = mya - myb;
    out.explained = exp_v;
    out.unexplained = out.total_gap - exp_v;
    out.endowments = end_v;
    out.coefficients = coef_v;
    out.interaction = int_v;
    out.endowments_se = sqrt(fmax(0.0, end_var));

    for (int j = 0; j < p; j++) { free(xa[j]); free(xb[j]); free(xp[j]); }
    free(xp[p]); free(xa); free(xb); free(xp);
    free(ya); free(yb); free(wa); free(wb);
    free(ba); free(vba); free(bb); free(vbb); free(bp); free(vbp);
    free(mxa); free(mxb); free(vxa); free(vxb);
    return out;
}

/* =========================================================================
 * Workload 4: Chetty et al. (2014) Intergenerational Mobility (N = 500,000)
 * ========================================================================= */
typedef struct {
    double alpha, beta, beta_se, r25, r25_se, ige, p15, shorrocks;
} MobOut;

static void weighted_mid_ranks_c(const double *y, const double *w, size_t n, double *ranks) {
    ValIdx *arr = (ValIdx *)malloc(n * sizeof(ValIdx));
    double total_w = 0.0;
    for (size_t i = 0; i < n; i++) { arr[i].val = y[i]; arr[i].idx = i; total_w += w[i]; }
    qsort(arr, n, sizeof(ValIdx), cmp_val_idx);
    double inv_w = 100.0 / total_w;
    double cum_w = 0.0;
    size_t i = 0;
    while (i < n) {
        double v = arr[i].val;
        size_t j = i + 1;
        double bw = w[arr[i].idx];
        while (j < n && arr[j].val == v) { bw += w[arr[j].idx]; j++; }
        double mr = (cum_w + 0.5 * bw) * inv_w;
        for (size_t k = i; k < j; k++) ranks[arr[k].idx] = mr;
        cum_w += bw;
        i = j;
    }
    free(arr);
}

static MobOut run_mobility_c(const double *p_inc, const double *c_inc, const double *w, size_t n) {
    double *pr = (double *)malloc(n * sizeof(double));
    double *cr = (double *)malloc(n * sizeof(double));
    weighted_mid_ranks_c(p_inc, w, n, pr);
    weighted_mid_ranks_c(c_inc, w, n, cr);

    double sw = 0, swx = 0, swy = 0, swxx = 0, swxy = 0;
    for (size_t i = 0; i < n; i++) {
        double wi = w[i], xi = pr[i], yi = cr[i];
        sw += wi; swx += wi * xi; swy += wi * yi;
        swxx += wi * xi * xi; swxy += wi * xi * yi;
    }
    double det = sw * swxx - swx * swx;
    double alpha = (swxx * swy - swx * swxy) / det;
    double beta = (sw * swxy - swx * swy) / det;

    double b00 = swxx / det, b01 = -swx / det, b11 = sw / det;
    double m00 = 0, m01 = 0, m11 = 0;
    for (size_t i = 0; i < n; i++) {
        double we = w[i] * (cr[i] - (alpha + beta * pr[i]));
        double we2 = we * we;
        m00 += we2; m01 += we2 * pr[i]; m11 += we2 * pr[i] * pr[i];
    }
    double sc = (double)n / (double)(n - 2);
    double bm00 = b00 * m00 + b01 * m01, bm01 = b00 * m01 + b01 * m11;
    double bm10 = b01 * m00 + b11 * m01, bm11 = b01 * m01 + b11 * m11;
    double v00 = sc * (bm00 * b00 + bm01 * b01);
    double v01 = sc * (bm00 * b01 + bm01 * b11);
    double v11 = sc * (bm10 * b01 + bm11 * b11);

    double lsw = 0, lswx = 0, lswy = 0, lswxx = 0, lswxy = 0;
    for (size_t i = 0; i < n; i++) {
        double lx = log(p_inc[i]), ly = log(c_inc[i]), wi = w[i];
        lsw += wi; lswx += wi * lx; lswy += wi * ly;
        lswxx += wi * lx * lx; lswxy += wi * lx * ly;
    }
    double ige = (lsw * lswxy - lswx * lswy) / (lsw * lswxx - lswx * lswx);

    double tm[5][5] = {{0}};
    double rw[5] = {0};
    for (size_t i = 0; i < n; i++) {
        int pj = (int)(pr[i] * 0.05); if (pj < 0) pj = 0; if (pj > 4) pj = 4;
        int ck = (int)(cr[i] * 0.05); if (ck < 0) ck = 0; if (ck > 4) ck = 4;
        tm[pj][ck] += w[i];
        rw[pj] += w[i];
    }
    double trace = 0.0;
    for (int j = 0; j < 5; j++) {
        for (int k = 0; k < 5; k++) tm[j][k] /= rw[j];
        trace += tm[j][j];
    }

    MobOut out;
    out.alpha = alpha;
    out.beta = beta;
    out.beta_se = sqrt(v11);
    out.r25 = alpha + 25.0 * beta;
    out.r25_se = sqrt(v00 + 50.0 * v01 + 625.0 * v11);
    out.ige = ige;
    out.p15 = tm[0][4];
    out.shorrocks = (5.0 - trace) / 4.0;
    free(pr); free(cr);
    return out;
}

/* =========================================================================
 * Workload 5: CCFF Binscatter (N = 200,000, J = 100, 3 controls)
 * ========================================================================= */
typedef struct { double ctrl_beta0, bin0_yhat, bin_last_yhat; } BinOut;

static BinOut run_binscatter_c(const double *x, const double *y, const double *w,
                               double **ctrl, int n_ctrl, int j_bins, size_t n) {
    YWPair *xw = (YWPair *)malloc(n * sizeof(YWPair));
    double total_w = 0.0;
    for (size_t i = 0; i < n; i++) { xw[i].y = x[i]; xw[i].w = w[i]; total_w += w[i]; }
    qsort(xw, n, sizeof(YWPair), cmp_yw);

    double *knots = (double *)malloc((size_t)(j_bins - 1) * sizeof(double));
    for (int b = 1; b < j_bins; b++)
        knots[b - 1] = weighted_quantile_sorted(xw, n, total_w, (double)b / (double)j_bins);
    free(xw);

    double **cc = (double **)malloc((size_t)n_ctrl * sizeof(double *));
    for (int c = 0; c < n_ctrl; c++) {
        double sc = 0.0;
        for (size_t i = 0; i < n; i++) sc += w[i] * ctrl[c][i];
        double mc = sc / total_w;
        cc[c] = (double *)malloc(n * sizeof(double));
        for (size_t i = 0; i < n; i++) cc[c][i] = ctrl[c][i] - mc;
    }

    int p = j_bins + n_ctrl;
    double *xtx = (double *)calloc((size_t)(p * p), sizeof(double));
    double *xty = (double *)calloc((size_t)p, sizeof(double));
    for (size_t i = 0; i < n; i++) {
        double xi = x[i];
        int lo = 0, hi = j_bins - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (knots[mid] < xi) lo = mid + 1; else hi = mid;
        }
        int b = lo;
        double wi = w[i];
        xtx[b * p + b] += wi;
        xty[b] += wi * y[i];
        for (int c = 0; c < n_ctrl; c++) {
            double v = wi * cc[c][i];
            int col = j_bins + c;
            xtx[b * p + col] += v;
            xtx[col * p + b] += v;
        }
    }
    for (int c1 = 0; c1 < n_ctrl; c1++) {
        double sy = 0.0;
        for (size_t i = 0; i < n; i++) sy += w[i] * cc[c1][i] * y[i];
        xty[j_bins + c1] = sy;
        for (int c2 = c1; c2 < n_ctrl; c2++) {
            double s = 0.0;
            for (size_t i = 0; i < n; i++) s += w[i] * cc[c1][i] * cc[c2][i];
            xtx[(j_bins + c1) * p + (j_bins + c2)] = s;
            xtx[(j_bins + c2) * p + (j_bins + c1)] = s;
        }
    }
    double *inv = (double *)malloc((size_t)(p * p) * sizeof(double));
    invert_mat(xtx, inv, p);
    double *beta = (double *)calloc((size_t)p, sizeof(double));
    for (int j = 0; j < p; j++)
        for (int k = 0; k < p; k++)
            beta[j] += inv[j * p + k] * xty[k];

    BinOut out = { beta[j_bins], beta[0], beta[j_bins - 1] };
    free(knots); for (int c = 0; c < n_ctrl; c++) free(cc[c]); free(cc);
    free(xtx); free(xty); free(inv); free(beta);
    return out;
}

/* =========================================================================
 * Workload 7: Hierarchical Spatial Segregation (T = 50,000, 4 grps, 50 regs)
 * ========================================================================= */
typedef struct { double total_h, between_h, within_h, total_m; } SegOut;

static SegOut run_segregation_c(const double *counts, const uint64_t *reg, size_t n_tracts, int n_regs) {
    double tot_g[4] = {0}, tot_pop = 0.0, tot_we = 0.0;
    double *r_pop = (double *)calloc((size_t)n_regs, sizeof(double));
    double *r_g = (double *)calloc((size_t)(n_regs * 4), sizeof(double));
    double *r_we = (double *)calloc((size_t)n_regs, sizeof(double));

    for (size_t t = 0; t < n_tracts; t++) {
        uint64_t r = reg[t];
        const double *row = counts + t * 4;
        double nt = row[0] + row[1] + row[2] + row[3];
        r_pop[r] += nt;
        tot_pop += nt;
        for (int g = 0; g < 4; g++) { tot_g[g] += row[g]; r_g[r * 4 + g] += row[g]; }
        if (nt > 0.0) {
            double inv_nt = 1.0 / nt, et = 0.0;
            for (int g = 0; g < 4; g++) {
                double p = row[g] * inv_nt;
                if (p > 0.0) et -= p * log(p);
            }
            tot_we += nt * et;
            r_we[r] += nt * et;
        }
    }
    double city_e = 0.0;
    for (int g = 0; g < 4; g++) { double p = tot_g[g] / tot_pop; if (p > 0.0) city_e -= p * log(p); }
    double total_m = city_e - tot_we / tot_pop;
    double total_h = total_m / city_e;

    double w_re = 0.0, within_m = 0.0, within_h = 0.0;
    for (int r = 0; r < n_regs; r++) {
        double rp = r_pop[r], re = 0.0;
        for (int g = 0; g < 4; g++) { double p = r_g[r * 4 + g] / rp; if (p > 0.0) re -= p * log(p); }
        w_re += rp * re;
        double wm = re - r_we[r] / rp;
        double ps = rp / tot_pop;
        within_m += ps * wm;
        within_h += (ps * re / city_e) * (wm / re);
    }
    double between_m = city_e - w_re / tot_pop;
    double between_h = between_m / city_e;
    free(r_pop); free(r_g); free(r_we);
    SegOut out = { total_h, between_h, within_h, total_m };
    return out;
}

int main(void) {
    /* Load real SIPP 1991 dataset */
    double *sipp_inc, *sipp_educ;
    uint64_t *sipp_hown;
    size_t n_sipp = load_sipp_pos("data/sipp1991_401k.csv", &sipp_inc, &sipp_educ, &sipp_hown);
    double *sipp_w = (double *)malloc(n_sipp * sizeof(double));
    for (size_t i = 0; i < n_sipp; i++) sipp_w[i] = 1.0;

    IneqOut r_sipp;
    double t_sipp[REPS];
    for (int i = 0; i < WARMUP; i++) r_sipp = run_ineq_c(sipp_inc, sipp_w, sipp_hown, n_sipp, 2);
    for (int i = 0; i < REPS; i++) {
        double a = now_ms();
        r_sipp = run_ineq_c(sipp_inc, sipp_w, sipp_hown, n_sipp, 2);
        t_sipp[i] = now_ms() - a;
    }
    double m_sipp, mn_sipp, mx_sipp;
    summarize_times(t_sipp, REPS, &m_sipp, &mn_sipp, &mx_sipp);

    /* Workload 1: Real SIPP 50x scale (495,500 rows, 10 groups) */
    size_t n1 = n_sipp * 50;
    double *y1 = (double *)malloc(n1 * sizeof(double));
    double *w1 = (double *)malloc(n1 * sizeof(double));
    uint64_t *g1 = (uint64_t *)malloc(n1 * sizeof(uint64_t));
    uint64_t st1 = 0x1111222233334444ULL;
    size_t pos1 = 0;
    for (int rep = 0; rep < 50; rep++) {
        for (size_t i = 0; i < n_sipp; i++) {
            double jitter = 1.0 + 0.002 * next_normal(&st1);
            double v = sipp_inc[i] * jitter;
            y1[pos1] = v > 1.0 ? v : 1.0;
            w1[pos1] = 0.5 + 2.5 * next_u01(&st1);
            double ed = sipp_educ[i];
            uint64_t eb = (ed < 12.0) ? 0 : (ed == 12.0 ? 1 : (ed < 16.0 ? 2 : (ed == 16.0 ? 3 : 4)));
            g1[pos1] = sipp_hown[i] * 5 + eb;
            pos1++;
        }
    }
    IneqOut r1;
    double t1[REPS];
    for (int i = 0; i < WARMUP; i++) r1 = run_ineq_c(y1, w1, g1, n1, 10);
    for (int i = 0; i < REPS; i++) {
        double a = now_ms();
        r1 = run_ineq_c(y1, w1, g1, n1, 10);
        t1[i] = now_ms() - a;
    }
    double m1, mn1, mx1;
    summarize_times(t1, REPS, &m1, &mn1, &mx1);

    /* Workload 2: RIF + 2-Way HDFE 250k */
    size_t n2 = 250000;
    double *y2 = (double *)malloc(n2 * sizeof(double));
    double *w2 = (double *)malloc(n2 * sizeof(double));
    uint64_t *fe1 = (uint64_t *)malloc(n2 * sizeof(uint64_t));
    uint64_t *fe2 = (uint64_t *)malloc(n2 * sizeof(uint64_t));
    double *x2[6];
    for (int j = 0; j < 6; j++) x2[j] = (double *)malloc(n2 * sizeof(double));
    uint64_t st2 = 0x2222333344445555ULL;
    for (size_t i = 0; i < n2; i++) {
        uint64_t f1 = splitmix64(&st2) % 500;
        uint64_t f2 = splitmix64(&st2) % 200;
        fe1[i] = f1; fe2[i] = f2;
        double lin = 10.0 + 0.002 * (double)f1 - 0.003 * (double)f2;
        for (int j = 0; j < 6; j++) {
            double v = next_normal(&st2);
            x2[j][i] = v;
            lin += (0.15 - 0.03 * (double)j) * v;
        }
        y2[i] = lin + 0.6 * next_normal(&st2);
        w2[i] = 0.5 + 2.0 * next_u01(&st2);
    }
    RifHdfeOut r2;
    double t2[REPS];
    for (int i = 0; i < WARMUP; i++) r2 = run_rif_hdfe_c(y2, x2, 6, w2, fe1, 500, fe2, 200, n2);
    for (int i = 0; i < REPS; i++) {
        double a = now_ms();
        r2 = run_rif_hdfe_c(y2, x2, 6, w2, fe1, 500, fe2, 200, n2);
        t2[i] = now_ms() - a;
    }
    double m2, mn2, mx2;
    summarize_times(t2, REPS, &m2, &mn2, &mx2);

    /* Workload 3: Oaxaca 200k */
    size_t n3 = 200000;
    double *y3 = (double *)malloc(n3 * sizeof(double));
    double *w3 = (double *)malloc(n3 * sizeof(double));
    int *is_a3 = (int *)malloc(n3 * sizeof(int));
    double *x3[8];
    for (int j = 0; j < 8; j++) x3[j] = (double *)malloc(n3 * sizeof(double));
    uint64_t st3 = 0x3333444455556666ULL;
    for (size_t i = 0; i < n3; i++) {
        int ga = (i % 2 == 0) ? 1 : 0;
        is_a3[i] = ga;
        double lin = ga ? 10.4 : 10.1;
        for (int j = 0; j < 4; j++) {
            double v = next_normal(&st3) + (ga ? 0.25 : 0.0);
            x3[j][i] = v;
            lin += ((ga ? 0.22 : 0.17) - 0.02 * (double)j) * v;
        }
        uint64_t c1 = splitmix64(&st3) % 3;
        x3[4][i] = (c1 == 1) ? 1.0 : 0.0;
        x3[5][i] = (c1 == 2) ? 1.0 : 0.0;
        uint64_t c2 = splitmix64(&st3) % 3;
        x3[6][i] = (c2 == 1) ? 1.0 : 0.0;
        x3[7][i] = (c2 == 2) ? 1.0 : 0.0;
        y3[i] = lin + 0.15 * (double)c1 - 0.10 * (double)c2 + 0.5 * next_normal(&st3);
        w3[i] = 0.5 + 2.0 * next_u01(&st3);
    }
    OaxacaOut r3;
    double t3[REPS];
    for (int i = 0; i < WARMUP; i++) r3 = run_oaxaca_c(y3, x3, 8, w3, is_a3, n3);
    for (int i = 0; i < REPS; i++) {
        double a = now_ms();
        r3 = run_oaxaca_c(y3, x3, 8, w3, is_a3, n3);
        t3[i] = now_ms() - a;
    }
    double m3, mn3, mx3;
    summarize_times(t3, REPS, &m3, &mn3, &mx3);

    /* Workload 4: Chetty Mobility 500k */
    size_t n4 = 500000;
    double *p4 = (double *)malloc(n4 * sizeof(double));
    double *c4 = (double *)malloc(n4 * sizeof(double));
    double *w4 = (double *)malloc(n4 * sizeof(double));
    uint64_t st4 = 0x4444555566667777ULL;
    for (size_t i = 0; i < n4; i++) {
        double lp = 10.5 + 0.8 * next_normal(&st4);
        double lc = 6.9 + 0.34 * lp + 0.68 * next_normal(&st4);
        p4[i] = exp(lp); c4[i] = exp(lc);
        w4[i] = 0.5 + 2.0 * next_u01(&st4);
    }
    MobOut r4;
    double t4[REPS];
    for (int i = 0; i < WARMUP; i++) r4 = run_mobility_c(p4, c4, w4, n4);
    for (int i = 0; i < REPS; i++) {
        double a = now_ms();
        r4 = run_mobility_c(p4, c4, w4, n4);
        t4[i] = now_ms() - a;
    }
    double m4, mn4, mx4;
    summarize_times(t4, REPS, &m4, &mn4, &mx4);

    /* Workload 5: Binscatter 200k */
    size_t n5 = 200000;
    double *x5 = (double *)malloc(n5 * sizeof(double));
    double *y5 = (double *)malloc(n5 * sizeof(double));
    double *w5 = (double *)malloc(n5 * sizeof(double));
    double *c5[3];
    for (int j = 0; j < 3; j++) c5[j] = (double *)malloc(n5 * sizeof(double));
    uint64_t st5 = 0x5555666677778888ULL;
    for (size_t i = 0; i < n5; i++) {
        double xi = next_normal(&st5);
        double z0 = 0.5 * xi + next_normal(&st5);
        double z1 = -0.3 * xi + next_normal(&st5);
        double z2 = next_normal(&st5);
        x5[i] = xi;
        y5[i] = 2.0 + 0.8 * xi + 0.35 * xi * xi + 1.2 * z0 - 0.6 * z1 + 0.4 * z2 + 0.7 * next_normal(&st5);
        w5[i] = 0.5 + 2.0 * next_u01(&st5);
        c5[0][i] = z0; c5[1][i] = z1; c5[2][i] = z2;
    }
    BinOut r5;
    double t5[REPS];
    for (int i = 0; i < WARMUP; i++) r5 = run_binscatter_c(x5, y5, w5, c5, 3, 100, n5);
    for (int i = 0; i < REPS; i++) {
        double a = now_ms();
        r5 = run_binscatter_c(x5, y5, w5, c5, 3, 100, n5);
        t5[i] = now_ms() - a;
    }
    double m5, mn5, mx5;
    summarize_times(t5, REPS, &m5, &mn5, &mx5);

    /* Workload 7: Hierarchical Segregation 50k */
    size_t t7 = 50000;
    double *cnt7 = (double *)malloc(t7 * 4 * sizeof(double));
    uint64_t *reg7 = (uint64_t *)malloc(t7 * sizeof(uint64_t));
    uint64_t st7 = 0x777788889999aaaaULL;
    for (size_t i = 0; i < t7; i++) {
        uint64_t r = i % 50;
        reg7[i] = r;
        double bias = (double)r / 50.0;
        cnt7[i * 4 + 0] = 10.0 + 400.0 * (0.2 + 0.6 * bias) * next_u01(&st7);
        cnt7[i * 4 + 1] = 10.0 + 300.0 * (0.8 - 0.5 * bias) * next_u01(&st7);
        cnt7[i * 4 + 2] = 10.0 + 200.0 * next_u01(&st7);
        cnt7[i * 4 + 3] = 10.0 + 150.0 * next_u01(&st7);
    }
    SegOut r7;
    double t7_arr[REPS];
    for (int i = 0; i < WARMUP; i++) r7 = run_segregation_c(cnt7, reg7, t7, 50);
    for (int i = 0; i < REPS; i++) {
        double a = now_ms();
        r7 = run_segregation_c(cnt7, reg7, t7, 50);
        t7_arr[i] = now_ms() - a;
    }
    double m7, mn7, mx7;
    summarize_times(t7_arr, REPS, &m7, &mn7, &mx7);

    printf("{\n");
    printf("  \"empirical\": {\n");
    printf("    \"sipp1991_ineq\": {\n");
    printf("      \"median_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f,\n", m_sipp, mn_sipp, mx_sipp);
    printf("      \"checksums\": {\n");
    printf("        \"gini\": %.12f, \"gini_se\": %.12f, \"theil_l\": %.12f, \"theil_t\": %.12f, \"ge2\": %.12f,\n",
           r_sipp.gini, r_sipp.gini_se, r_sipp.theil_l, r_sipp.theil_t, r_sipp.ge2);
    printf("        \"palma_ratio\": %.12f, \"top_1_share\": %.12f, \"pareto_alpha\": %.12f,\n",
           r_sipp.palma, r_sipp.top1, r_sipp.pareto_alpha);
    printf("        \"ge0_within\": %.12f, \"ge0_between\": %.12f\n", r_sipp.ge0_w, r_sipp.ge0_b);
    printf("      }\n");
    printf("    }\n");
    printf("  },\n");
    printf("  \"workloads\": {\n");
    printf("    \"sipp_scale_ineq_495k\": {\n");
    printf("      \"median_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f,\n", m1, mn1, mx1);
    printf("      \"checksums\": {\n");
    printf("        \"gini\": %.12f, \"gini_se\": %.12f, \"theil_l\": %.12f, \"theil_t\": %.12f, \"ge2\": %.12f,\n",
           r1.gini, r1.gini_se, r1.theil_l, r1.theil_t, r1.ge2);
    printf("        \"atkinson_05\": %.12f, \"atkinson_10\": %.12f, \"atkinson_20\": %.12f,\n",
           r1.a05, r1.a10, r1.a20);
    printf("        \"palma_ratio\": %.12f, \"top_1_share\": %.12f, \"pareto_alpha\": %.12f,\n",
           r1.palma, r1.top1, r1.pareto_alpha);
    printf("        \"ge0_within\": %.12f, \"ge0_between\": %.12f, \"ge1_within\": %.12f, \"ge1_between\": %.12f\n",
           r1.ge0_w, r1.ge0_b, r1.ge1_w, r1.ge1_b);
    printf("      }\n");
    printf("    },\n");
    printf("    \"rif_hdfe_250k\": {\n");
    printf("      \"median_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f,\n", m2, mn2, mx2);
    printf("      \"checksums\": {\n");
    printf("        \"q50\": %.12f, \"density_q50\": %.12f, \"beta0\": %.12f, \"beta1\": %.12f, \"se0\": %.12f\n",
           r2.q50, r2.density_q50, r2.beta0, r2.beta1, r2.se0);
    printf("      }\n");
    printf("    },\n");
    printf("    \"oaxaca_yun_200k\": {\n");
    printf("      \"median_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f,\n", m3, mn3, mx3);
    printf("      \"checksums\": {\n");
    printf("        \"total_gap\": %.12f, \"explained\": %.12f, \"unexplained\": %.12f,\n",
           r3.total_gap, r3.explained, r3.unexplained);
    printf("        \"endowments\": %.12f, \"coefficients\": %.12f, \"interaction\": %.12f, \"endowments_se\": %.12f\n",
           r3.endowments, r3.coefficients, r3.interaction, r3.endowments_se);
    printf("      }\n");
    printf("    },\n");
    printf("    \"chetty_mobility_500k\": {\n");
    printf("      \"median_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f,\n", m4, mn4, mx4);
    printf("      \"checksums\": {\n");
    printf("        \"alpha\": %.12f, \"beta\": %.12f, \"beta_se\": %.12f, \"r_25\": %.12f, \"r_25_se\": %.12f,\n",
           r4.alpha, r4.beta, r4.beta_se, r4.r25, r4.r25_se);
    printf("        \"ige\": %.12f, \"p_1_5\": %.12f, \"shorrocks\": %.12f\n",
           r4.ige, r4.p15, r4.shorrocks);
    printf("      }\n");
    printf("    },\n");
    printf("    \"binscatter_ccff_200k\": {\n");
    printf("      \"median_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f,\n", m5, mn5, mx5);
    printf("      \"checksums\": {\n");
    printf("        \"ctrl_beta0\": %.12f, \"bin0_yhat\": %.12f, \"bin_last_yhat\": %.12f\n",
           r5.ctrl_beta0, r5.bin0_yhat, r5.bin_last_yhat);
    printf("      }\n");
    printf("    },\n");
    printf("    \"segregation_hier_50k\": {\n");
    printf("      \"median_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f,\n", m7, mn7, mx7);
    printf("      \"checksums\": {\n");
    printf("        \"total_h\": %.12f, \"between_h\": %.12f, \"within_h\": %.12f, \"total_m\": %.12f\n",
           r7.total_h, r7.between_h, r7.within_h, r7.total_m);
    printf("      }\n");
    printf("    }\n");
    printf("  }\n");
    printf("}\n");
    return 0;
}
