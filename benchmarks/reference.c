/*
 * Clang -O3 C reference implementation for ineqrif-rs benchmark & parity verification.
 * Runs identical SplitMix64 datasets over 2 warmup + 9 timed in-process iterations,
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

typedef struct {
    double y;
    double w;
} YWPair;

static int cmp_yw(const void *a, const void *b) {
    double da = ((const YWPair *)a)->y;
    double db = ((const YWPair *)b)->y;
    return (da > db) - (da < db);
}

typedef struct {
    double val;
    size_t idx;
} ValIdx;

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

/* Gauss-Jordan invert k x k matrix */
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

/* =========================================================================
 * Workload 1: Survey-Weighted Inequality Suite (N = 500,000, 10 groups)
 * ========================================================================= */
typedef struct {
    double gini, theil_l, theil_t, ge2, a05, a10, a20, palma, top1, pareto_alpha;
    double ge0_w, ge0_b, ge1_w, ge1_b;
} IneqOut;

static IneqOut run_ineq_c(const double *y, const double *w, const uint64_t *grp, size_t n) {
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

    double l40 = lorenz_at_sorted(yw, n, cum_w, sum_wy, 0.40);
    double l90 = lorenz_at_sorted(yw, n, cum_w, sum_wy, 0.90);
    double l99 = lorenz_at_sorted(yw, n, cum_w, sum_wy, 0.99);
    out.palma = (1.0 - l90) / l40;
    out.top1 = 1.0 - l99;

    double u = weighted_quantile_sorted(yw, n, cum_w, 0.95);
    double tail_w = 0.0, tail_ln = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (yw[i].y > u) {
            tail_w += yw[i].w;
            tail_ln += yw[i].w * log(yw[i].y / u);
        }
    }
    out.pareto_alpha = tail_w / tail_ln;

    /* 10-group GE(0) & GE(1) subgroup decomposition */
    double gw[10] = {0}, gwy[10] = {0};
    for (size_t i = 0; i < n; i++) {
        uint64_t g = grp[i];
        gw[g] += w[i];
        gwy[g] += w[i] * y[i];
    }
    double gmu[10];
    for (int g = 0; g < 10; g++) gmu[g] = gwy[g] / gw[g];
    double g_ge0[10] = {0}, g_ge1[10] = {0};
    for (size_t i = 0; i < n; i++) {
        uint64_t g = grp[i];
        double r = y[i] / gmu[g];
        double lnr = log(r);
        g_ge0[g] -= w[i] * lnr;
        g_ge1[g] += w[i] * r * lnr;
    }
    out.ge0_w = 0.0; out.ge0_b = 0.0;
    out.ge1_w = 0.0; out.ge1_b = 0.0;
    for (int g = 0; g < 10; g++) {
        double vg = gw[g] / cum_w;
        double rel = gmu[g] / mu;
        double sg = vg * rel;
        out.ge0_w += vg * (g_ge0[g] / gw[g]);
        out.ge0_b += vg * log(mu / gmu[g]);
        out.ge1_w += sg * (g_ge1[g] / gw[g]);
        out.ge1_b += sg * log(rel);
    }

    free(yw);
    return out;
}

/* =========================================================================
 * Workload 2: RIF Quantile(0.50) + 2-Way HDFE (N = 250,000, p = 6, 500x200)
 * ========================================================================= */
typedef struct {
    double q50, density_q50, beta0, beta1, se0;
} RifHdfeOut;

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
    /* 1. Compute q50, Silverman bandwidth, Gaussian KDE, RIF */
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

    /* 2. Precompute FE inverse weights & absorb */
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

    /* 3. WLS + HC1 SE */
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
    /* Compute vcov[0,0] = scale * (inv * meat * inv)[0,0] */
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

    /* IGE */
    double lsw = 0, lswx = 0, lswy = 0, lswxx = 0, lswxy = 0;
    for (size_t i = 0; i < n; i++) {
        double lx = log(p_inc[i]), ly = log(c_inc[i]), wi = w[i];
        lsw += wi; lswx += wi * lx; lswy += wi * ly;
        lswxx += wi * lx * lx; lswxy += wi * lx * ly;
    }
    double ige = (lsw * lswxy - lswx * lswy) / (lsw * lswxx - lswx * lswx);

    /* 5x5 transition matrix */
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

int main(void) {
    /* Workload 1: Inequality 500k */
    size_t n1 = 500000;
    double *y1 = (double *)malloc(n1 * sizeof(double));
    double *w1 = (double *)malloc(n1 * sizeof(double));
    uint64_t *g1 = (uint64_t *)malloc(n1 * sizeof(uint64_t));
    uint64_t st1 = 0x1111222233334444ULL;
    for (size_t i = 0; i < n1; i++) {
        uint64_t grp = i % 10;
        double z = next_normal(&st1);
        y1[i] = exp(10.0 + 0.08 * (double)grp + 0.72 * z);
        w1[i] = 0.5 + 2.5 * next_u01(&st1);
        g1[i] = grp;
    }
    IneqOut r1;
    double t1[REPS];
    for (int i = 0; i < WARMUP; i++) r1 = run_ineq_c(y1, w1, g1, n1);
    for (int i = 0; i < REPS; i++) {
        double a = now_ms();
        r1 = run_ineq_c(y1, w1, g1, n1);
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

    /* Workload 4: Chetty Mobility 500k */
    size_t n4 = 500000;
    double *p4 = (double *)malloc(n4 * sizeof(double));
    double *c4 = (double *)malloc(n4 * sizeof(double));
    double *w4 = (double *)malloc(n4 * sizeof(double));
    uint64_t st4 = 0x4444555566667777ULL;
    for (size_t i = 0; i < n4; i++) {
        double lp = 10.5 + 0.8 * next_normal(&st4);
        double lc = 6.9 + 0.34 * lp + 0.68 * next_normal(&st4);
        p4[i] = exp(lp);
        c4[i] = exp(lc);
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

    printf("{\n");
    printf("  \"workloads\": {\n");
    printf("    \"inequality_500k\": {\n");
    printf("      \"median_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f,\n", m1, mn1, mx1);
    printf("      \"checksums\": {\n");
    printf("        \"gini\": %.12f, \"theil_l\": %.12f, \"theil_t\": %.12f, \"ge2\": %.12f,\n",
           r1.gini, r1.theil_l, r1.theil_t, r1.ge2);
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
    printf("    \"chetty_mobility_500k\": {\n");
    printf("      \"median_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f,\n", m4, mn4, mx4);
    printf("      \"checksums\": {\n");
    printf("        \"alpha\": %.12f, \"beta\": %.12f, \"beta_se\": %.12f, \"r_25\": %.12f, \"r_25_se\": %.12f,\n",
           r4.alpha, r4.beta, r4.beta_se, r4.r25, r4.r25_se);
    printf("        \"ige\": %.12f, \"p_1_5\": %.12f, \"shorrocks\": %.12f\n",
           r4.ige, r4.p15, r4.shorrocks);
    printf("      }\n");
    printf("    }\n");
    printf("  }\n");
    printf("}\n");

    free(y1); free(w1); free(g1);
    free(y2); free(w2); free(fe1); free(fe2);
    for (int j = 0; j < 6; j++) free(x2[j]);
    free(p4); free(c4); free(w4);
    return 0;
}
