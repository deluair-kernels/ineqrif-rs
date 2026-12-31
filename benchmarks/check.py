#!/usr/bin/env python3
"""
5-Engine Same-Host Parity Verifier & Benchmark Harness for ineqrif-rs (SOTA v2).

Compares on the exact same host (Apple M4):
  1. Rust + ARM64/NEON (`ineqrif-bench`, in-process 2 warmup + 9 timed runs)
  2. Symmetric Clang `-O3 -mcpu=native` C reference (`benchmarks/reference.c`)
  3. Python / NumPy / SciPy / pandas (`benchmarks/check.py`, in-process 2 warmup + 9 timed runs)
  4. R 4.6.2 (`data.table` + `fixest::feols`, `benchmarks/bench_r.R`, 2 warmup + 7 timed runs)
  5. StataNow 19.5 SE (`benchmarks/bench_stata.do`, `reghdfe` + `timer on 1` 7-run compute median + wall-clock)

Verifies BOTH canonical real empirical datasets (`data/*.csv`) AND large-scale (50k-500k)
stress workloads, recording all measured timings, parity errors, versions, and SHA-256
checksums into `benchmarks/results.json`.
"""

import hashlib
import json
import math
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import linalg as sp_linalg

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BENCH_DIR = ROOT / "benchmarks"
WARMUP = 2
REPS = 9


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def gen_splitmix64(seed: int, count: int) -> np.ndarray:
    mask = 0xFFFFFFFFFFFFFFFF
    c1 = 0x9E3779B97F4A7C15
    c2 = 0xBF58476D1CE4E5B9
    c3 = 0x94D049BB133111EB
    st = seed & mask
    out = np.empty(count, dtype=np.uint64)
    for i in range(count):
        st = (st + c1) & mask
        z = st
        z = ((z ^ (z >> 30)) * c2) & mask
        z = ((z ^ (z >> 27)) * c3) & mask
        out[i] = z ^ (z >> 31)
    return out


def u64_to_u01(arr: np.ndarray) -> np.ndarray:
    return ((arr >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / 9007199254740992.0)


def bench_py(fn, warmup=WARMUP, reps=REPS):
    res = None
    for _ in range(warmup):
        res = fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        res = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    med = times[reps // 2] if reps % 2 == 1 else 0.5 * (times[reps // 2 - 1] + times[reps // 2])
    return med, times[0], times[-1], res


# =============================================================================
# Python / NumPy / SciPy reference implementations
# =============================================================================

def py_weighted_quantile_sorted(ys: np.ndarray, ws: np.ndarray, total_w: float, tau: float) -> float:
    cw = np.cumsum(ws)
    target = tau * total_w
    idx = int(np.searchsorted(cw, target, side="left"))
    if idx >= len(ys):
        return float(ys[-1])
    if abs(cw[idx] - target) <= 1e-12 * total_w and idx + 1 < len(ys):
        return 0.5 * float(ys[idx] + ys[idx + 1])
    return float(ys[idx])


def py_lorenz_sorted(ys: np.ndarray, ws: np.ndarray, total_w: float, total_wy: float, p: float) -> float:
    cw = np.cumsum(ws)
    target = p * total_w
    idx = int(np.searchsorted(cw, target, side="left"))
    if idx >= len(ys):
        return 1.0
    prev_w = float(cw[idx - 1]) if idx > 0 else 0.0
    prev_wy = float(np.dot(ws[:idx], ys[:idx])) if idx > 0 else 0.0
    rem = max(0.0, target - prev_w)
    return (prev_wy + rem * float(ys[idx])) / total_wy


def run_inequality_py(y: np.ndarray, w: np.ndarray, grp: np.ndarray):
    order = np.argsort(y, kind="quicksort")
    ys = y[order]
    ws = w[order]
    cw = np.cumsum(ws)
    total_w = float(cw[-1])
    mid_w = cw - 0.5 * ws
    wy = ws * ys
    sum_wy = float(np.sum(wy))
    mu = sum_wy / total_w
    gini = (2.0 * float(np.dot(wy, mid_w))) / (mu * total_w * total_w) - 1.0

    r = ys / mu
    lnr = np.log(r)
    theil_l = float(-np.dot(ws, lnr) / total_w)
    theil_t = float(np.dot(ws, r * lnr) / total_w)
    ge2 = float(0.5 * (np.dot(ws, ys * ys) / total_w / (mu * mu) - 1.0))
    a05 = float(1.0 - (np.dot(ws, np.sqrt(r)) / total_w) ** 2)
    a10 = float(1.0 - math.exp(-theil_l))
    a20 = float(1.0 - total_w / np.dot(ws, 1.0 / r))

    l40 = py_lorenz_sorted(ys, ws, total_w, sum_wy, 0.40)
    l90 = py_lorenz_sorted(ys, ws, total_w, sum_wy, 0.90)
    l99 = py_lorenz_sorted(ys, ws, total_w, sum_wy, 0.99)
    palma = (1.0 - l90) / l40
    top1 = 1.0 - l99

    u = py_weighted_quantile_sorted(ys, ws, total_w, 0.95)
    mask = ys > u
    pareto_alpha = float(np.sum(ws[mask]) / np.dot(ws[mask], np.log(ys[mask] / u)))

    ge0_w = ge0_b = ge1_w = ge1_b = 0.0
    for g in np.unique(grp):
        gm = grp == g
        yg = y[gm]
        wg = w[gm]
        Wg = float(np.sum(wg))
        mug = float(np.dot(wg, yg) / Wg)
        vg = Wg / total_w
        rel = mug / mu
        sg = vg * rel
        rg = yg / mug
        lnrg = np.log(rg)
        ge0_g = float(-np.dot(wg, lnrg) / Wg)
        ge1_g = float(np.dot(wg, rg * lnrg) / Wg)
        ge0_w += vg * ge0_g
        ge0_b += vg * math.log(mu / mug)
        ge1_w += sg * ge1_g
        ge1_b += sg * math.log(rel)

    return {
        "gini": gini,
        "theil_l": theil_l,
        "theil_t": theil_t,
        "ge2": ge2,
        "atkinson_05": a05,
        "atkinson_10": a10,
        "atkinson_20": a20,
        "palma_ratio": palma,
        "top_1_share": top1,
        "pareto_alpha": pareto_alpha,
        "ge0_within": ge0_w,
        "ge0_between": ge0_b,
        "ge1_within": ge1_w,
        "ge1_between": ge1_b,
    }


def _demean_1d(fe: np.ndarray, n_levels: int, inv_lw: np.ndarray, w: np.ndarray, v: np.ndarray) -> np.ndarray:
    means = np.bincount(fe, weights=w * v, minlength=n_levels) * inv_lw
    return v - means[fe]


def _absorb_2way_py(fe1, l1, inv1, fe2, l2, inv2, w, y):
    def sym_k(v):
        z = _demean_1d(fe1, l1, inv1, w, v)
        z = _demean_1d(fe2, l2, inv2, w, z)
        return _demean_1d(fe1, l1, inv1, w, z)

    yn2 = float(np.dot(w, y * y))
    target = 1e-20 * yn2
    py = sym_k(y)
    r = y - py
    d = r.copy()
    u = np.zeros_like(y)
    rho = float(np.dot(w, r * r))
    for _ in range(200):
        if rho <= target:
            break
        q = d - sym_k(d)
        dq = float(np.dot(w, d * q))
        if dq <= 1e-30:
            break
        alpha = rho / dq
        u += alpha * d
        r -= alpha * q
        rho_new = float(np.dot(w, r * r))
        if rho_new <= target:
            break
        d = r + (rho_new / rho) * d
        rho = rho_new
    return sym_k(y - u)


def run_rif_hdfe_py(y, X, w, fe1, l1, fe2, l2, df_abs=None):
    n, p = X.shape
    order = np.argsort(y)
    ys, ws = y[order], w[order]
    total_w = float(np.sum(ws))
    mu = float(np.dot(ws, ys) / total_w)
    sd = math.sqrt(max(0.0, float(np.dot(ws, ys * ys) / total_w) - mu * mu))
    q25 = py_weighted_quantile_sorted(ys, ws, total_w, 0.25)
    q50 = py_weighted_quantile_sorted(ys, ws, total_w, 0.50)
    q75 = py_weighted_quantile_sorted(ys, ws, total_w, 0.75)
    iqr = q75 - q25
    scale = min(sd, iqr / 1.349) if iqr > 0 else sd
    h = 0.9 * scale * (n ** (-0.2))
    u = (ys - q50) / h
    fq = float(np.dot(ws, np.exp(-0.5 * u * u)) * 0.3989422804014327 / (h * total_w))
    rif = q50 + (0.50 - (y <= q50).astype(np.float64)) / fq

    inv1 = 1.0 / np.bincount(fe1, weights=w, minlength=l1)
    inv2 = 1.0 / np.bincount(fe2, weights=w, minlength=l2)
    yt = _absorb_2way_py(fe1, l1, inv1, fe2, l2, inv2, w, rif)
    Xt = np.column_stack([_absorb_2way_py(fe1, l1, inv1, fe2, l2, inv2, w, X[:, j]) for j in range(p)])

    WX = Xt * w[:, None]
    xtx = Xt.T @ WX
    xty = WX.T @ yt
    inv = sp_linalg.inv(xtx)
    beta = inv @ xty
    resid = yt - Xt @ beta
    w2e2 = (w * resid) ** 2
    meat = (Xt * w2e2[:, None]).T @ Xt
    df_a = (l1 + l2 - 1) if df_abs is None else df_abs
    df_resid = n - p - df_a
    vcov = (inv @ meat @ inv) * (n / df_resid)
    return {
        "q50": q50,
        "density_q50": fq,
        "beta0": float(beta[0]),
        "beta1": float(beta[1]),
        "se0": float(math.sqrt(vcov[0, 0])),
    }


def _wls_py(X, y, w):
    n, p = X.shape
    WX = X * w[:, None]
    inv = sp_linalg.inv(X.T @ WX)
    beta = inv @ (WX.T @ y)
    e = y - X @ beta
    meat = (X * ((w * e) ** 2)[:, None]).T @ X
    vcov = (inv @ meat @ inv) * (n / (n - p))
    return beta, vcov


def run_oaxaca_py(y, X, w, is_a):
    n, p_cov = X.shape
    Xf = np.column_stack([np.ones(n), X])
    ma, mb = is_a, ~is_a
    Xa, ya, wa = Xf[ma], y[ma], w[ma]
    Xb, yb, wb = Xf[mb], y[mb], w[mb]

    ba, _vba = _wls_py(Xa, ya, wa)
    bb, vbb = _wls_py(Xb, yb, wb)
    Xp = np.column_stack([Xf, is_a.astype(np.float64)])
    bp_full, _ = _wls_py(Xp, y, w)
    bref = bp_full[: p_cov + 1]

    Wa, Wb = float(np.sum(wa)), float(np.sum(wb))
    mxa = (wa[:, None] * Xa).sum(axis=0) / Wa
    mxb = (wb[:, None] * Xb).sum(axis=0) / Wb
    mya = float(np.dot(wa, ya) / Wa)
    myb = float(np.dot(wb, yb) / Wb)
    gap = mya - myb
    dx = mxa - mxb
    db = ba - bb

    ca = Xa - mxa
    cb = Xb - mxb
    vxa = ((ca * (wa ** 2)[:, None]).T @ ca) * (len(ya) / (len(ya) - 1) / (Wa * Wa))
    vxb = ((cb * (wb ** 2)[:, None]).T @ cb) * (len(yb) / (len(yb) - 1) / (Wb * Wb))
    vdx = vxa + vxb
    end_var = float(dx @ vbb @ dx + bb @ vdx @ bb + np.trace(vdx @ vbb))

    return {
        "total_gap": gap,
        "explained": float(dx @ bref),
        "unexplained": float(gap - dx @ bref),
        "endowments": float(dx @ bb),
        "coefficients": float(mxb @ db),
        "interaction": float(dx @ db),
        "endowments_se": math.sqrt(max(0.0, end_var)),
    }


def _mid_ranks_py(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    order = np.argsort(y, kind="quicksort")
    ys, ws = y[order], w[order]
    total_w = float(np.sum(ws))
    cw = np.cumsum(ws)
    ranks_s = (cw - 0.5 * ws) / total_w * 100.0
    if np.any(ys[1:] == ys[:-1]):
        _, inv, counts = np.unique(ys, return_inverse=True, return_counts=True)
        if np.any(counts > 1):
            bw = np.bincount(inv, weights=ws)
            end_w = np.cumsum(bw)
            mid_g = (end_w - 0.5 * bw) / total_w * 100.0
            ranks_s = mid_g[inv]
    out = np.empty_like(y)
    out[order] = ranks_s
    return out


def run_mobility_py(p_inc, c_inc, w):
    n = len(p_inc)
    pr = _mid_ranks_py(p_inc, w)
    cr = _mid_ranks_py(c_inc, w)
    X = np.column_stack([np.ones(n), pr])
    beta_v, vcov = _wls_py(X, cr, w)
    alpha, beta = float(beta_v[0]), float(beta_v[1])
    beta_se = math.sqrt(float(vcov[1, 1]))
    r25 = alpha + 25.0 * beta
    r25_se = math.sqrt(float(vcov[0, 0] + 50.0 * vcov[0, 1] + 625.0 * vcov[1, 1]))

    pos = (p_inc > 0) & (c_inc > 0) & (w > 0)
    lx, ly, lw = np.log(p_inc[pos]), np.log(c_inc[pos]), w[pos]
    sw = float(np.sum(lw))
    mx, my = float(np.dot(lw, lx) / sw), float(np.dot(lw, ly) / sw)
    ige = float(np.dot(lw, (lx - mx) * (ly - my)) / np.dot(lw, (lx - mx) ** 2))

    pj = np.clip((pr * 0.05).astype(np.int64), 0, 4)
    ck = np.clip((cr * 0.05).astype(np.int64), 0, 4)
    tm = np.zeros((5, 5), dtype=np.float64)
    np.add.at(tm, (pj, ck), w)
    tm /= tm.sum(axis=1, keepdims=True)
    shorrocks = float((5.0 - np.trace(tm)) / 4.0)
    return {
        "alpha": alpha,
        "beta": beta,
        "beta_se": beta_se,
        "r_25": r25,
        "r_25_se": r25_se,
        "ige": ige,
        "p_1_5": float(tm[0, 4]),
        "shorrocks": shorrocks,
    }


def run_binscatter_py(x, y, w, C, j_bins: int):
    n = len(x)
    order = np.argsort(x)
    xs, ws = x[order], w[order]
    total_w = float(np.sum(ws))
    cw = np.cumsum(ws)
    probs = np.linspace(1.0 / j_bins, (j_bins - 1.0) / j_bins, j_bins - 1)
    idx_q = np.clip(np.searchsorted(cw, probs * total_w, side="left"), 0, n - 1)
    inner_knots = xs[idx_q]
    bin_of = np.clip(np.searchsorted(inner_knots, x, side="left"), 0, j_bins - 1)

    Cc = C - (w[:, None] * C).sum(axis=0) / total_w
    B = np.zeros((n, j_bins), dtype=np.float64)
    B[np.arange(n), bin_of] = 1.0
    D = np.hstack([B, Cc])
    beta, _ = _wls_py(D, y, w)
    return {
        "ctrl_beta0": float(beta[j_bins]),
        "bin0_yhat": float(beta[0]),
        "bin_last_yhat": float(beta[j_bins - 1]),
    }


def run_dfl_oaxaca_py(y, X, w, is_a):
    n, p_cov = X.shape
    Xf = np.column_stack([np.ones(n), X])
    y01 = is_a.astype(np.float64)
    beta_l = np.zeros(p_cov + 1)
    p_bar = float(np.dot(w, y01) / np.sum(w))
    beta_l[0] = math.log(p_bar / (1.0 - p_bar))
    for _ in range(30):
        eta = np.clip(Xf @ beta_l, -35.0, 35.0)
        prob = 1.0 / (1.0 + np.exp(-eta))
        iw = w * np.maximum(prob * (1.0 - prob), 1e-10)
        H = (Xf * iw[:, None]).T @ Xf + 1e-10 * np.eye(p_cov + 1)
        g = Xf.T @ (w * (y01 - prob))
        step = sp_linalg.solve(H, g)
        beta_l += step
        if np.max(np.abs(step)) < 1e-9:
            break
    prob = 1.0 / (1.0 + np.exp(-np.clip(Xf @ beta_l, -35.0, 35.0)))
    ma, mb = is_a, ~is_a
    p_a = float(np.sum(w[ma]) / np.sum(w))
    pi_b = np.clip(prob[mb], 1e-4, 1.0 - 1e-4)
    wc = w[mb] * (pi_b / (1.0 - pi_b)) * ((1.0 - p_a) / p_a)

    def gini_rif(yv, wv):
        ord_i = np.argsort(yv)
        ys, ws = yv[ord_i], wv[ord_i]
        W = float(np.sum(ws))
        ps = ws / W
        mu = float(np.dot(ps, ys))
        cp = np.cumsum(ps)
        mf = cp - 0.5 * ps
        cpy = np.cumsum(ps * ys)
        mgl = cpy - 0.5 * ps * ys
        g = 2.0 / mu * float(np.dot(ps * ys, mf)) - 1.0
        rif_s = 1.0 + (ys / mu) * (2.0 * mf - 1.0 - g) - (2.0 / mu) * mgl
        out = np.empty_like(yv)
        out[ord_i] = rif_s
        return out

    ra, rb, rc = gini_rif(y[ma], w[ma]), gini_rif(y[mb], w[mb]), gini_rif(y[mb], wc)
    ga, _ = _wls_py(Xf[ma], ra, w[ma])
    gb, _ = _wls_py(Xf[mb], rb, w[mb])
    gc, _ = _wls_py(Xf[mb], rc, wc)
    mxa = (w[ma, None] * Xf[ma]).sum(axis=0) / np.sum(w[ma])
    mxb = (w[mb, None] * Xf[mb]).sum(axis=0) / np.sum(w[mb])
    mxc = (wc[:, None] * Xf[mb]).sum(axis=0) / np.sum(wc)
    return {
        "total_diff": float(mxa @ ga - mxb @ gb),
        "composition_total": float(mxc @ gc - mxb @ gb),
        "structure_total": float(mxa @ ga - mxc @ gc),
        "pure_composition": float((mxc - mxb) @ gb),
        "pure_structure": float(mxa @ (ga - gc)),
    }


def run_segregation_py(counts: np.ndarray, regs: np.ndarray, n_regs: int):
    nt = counts.sum(axis=1)
    tot_pop = float(nt.sum())
    gp = counts.sum(axis=0) / tot_pop
    city_e = float(-np.sum(gp * np.log(gp)))
    p = counts / nt[:, None]
    et = -np.sum(p * np.log(p), axis=1)
    total_m = float(city_e - np.dot(nt, et) / tot_pop)
    total_h = total_m / city_e

    r_pop = np.bincount(regs, weights=nt, minlength=n_regs)
    r_g = np.column_stack([np.bincount(regs, weights=counts[:, g], minlength=n_regs) for g in range(4)])
    r_p = r_g / r_pop[:, None]
    r_e = -np.sum(r_p * np.log(r_p), axis=1)
    between_m = float(city_e - np.dot(r_pop, r_e) / tot_pop)
    between_h = between_m / city_e
    within_h = total_h - between_h
    return {
        "total_h": total_h,
        "between_h": between_h,
        "within_h": within_h,
        "total_m": total_m,
    }


def check_parity(label: str, a: float, b: float, rtol: float = 1e-7, atol: float = 1e-9) -> float:
    diff = abs(a - b)
    tol = atol + rtol * max(abs(a), abs(b))
    if diff > tol:
        raise AssertionError(f"PARITY FAIL [{label}]: {a:.12g} vs {b:.12g} (diff={diff:.3e} > tol={tol:.3e})")
    return diff


def main():
    rust_bin = ROOT / "target" / "release" / "ineqrif-bench"
    print("==> [1/5] Running Rust + ARM64/NEON in-process benchmark (ineqrif-bench)...")
    rust_data = json.loads(subprocess.check_output([str(rust_bin)], text=True))

    print("==> [2/5] Compiling & running symmetric Clang -O3 -mcpu=native C reference...")
    c_bin = BENCH_DIR / "reference_bin"
    subprocess.check_call(
        ["clang", "-O3", "-mcpu=native", "-lm", str(BENCH_DIR / "reference.c"), "-o", str(c_bin)]
    )
    c_data = json.loads(subprocess.check_output([str(c_bin)], text=True))

    # Assert Rust vs C -O3 parity
    max_diff_c = 0.0
    for k, cv in c_data["empirical"]["sipp1991_ineq"]["checksums"].items():
        rv = rust_data["empirical"]["sipp1991_ineq"]["checksums"][k]
        max_diff_c = max(max_diff_c, check_parity(f"Rust-vs-C:emp.sipp1991.{k}", rv, cv, rtol=1e-9, atol=1e-10))
    for wname, cw in c_data["workloads"].items():
        rw = rust_data["workloads"][wname]
        for k, cv in cw["checksums"].items():
            rv = rw["checksums"][k]
            max_diff_c = max(max_diff_c, check_parity(f"Rust-vs-C:{wname}.{k}", rv, cv, rtol=1e-8, atol=1e-9))
    print(f"  [PASS] Rust vs Clang -O3 -mcpu=native parity verified (max_abs_diff = {max_diff_c:.3e})")

    # Export identical scale CSVs to a temp directory for Python, R, and Stata
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        scale_dir = td_path / "scale"
        subprocess.check_call([str(rust_bin), "--export-scale-csv", str(scale_dir)])

        # ------------------------------------------------------------------
        # [3/5] Python / NumPy / SciPy benchmarks & empirical parity
        # ------------------------------------------------------------------
        print("==> [3/5] Running Python / NumPy / SciPy benchmarks (real + scale)...")
        # Real empirical datasets in Python
        sipp_df = pd.read_csv(DATA_DIR / "sipp1991_401k.csv")
        sipp_pos = sipp_df[sipp_df["inc"] > 0]
        py_e_sipp = bench_py(lambda: run_inequality_py(
            sipp_pos["inc"].to_numpy(dtype=np.float64),
            np.ones(len(sipp_pos), dtype=np.float64),
            sipp_pos["hown"].to_numpy(dtype=np.int64),
        ))
        nlsw_df = pd.read_csv(DATA_DIR / "nlsw88.csv")
        noax_df = nlsw_df[["log_wage", "grade", "ttl_exp", "tenure", "south", "smsa", "union"]].dropna()
        py_e_noax = bench_py(lambda: run_oaxaca_py(
            noax_df["log_wage"].to_numpy(dtype=np.float64),
            noax_df[["grade", "ttl_exp", "tenure", "south", "smsa"]].to_numpy(dtype=np.float64),
            np.ones(len(noax_df), dtype=np.float64),
            (noax_df["union"].to_numpy() > 0.5),
        ))
        nrif_df = nlsw_df[["log_wage", "grade", "ttl_exp", "tenure", "south", "smsa", "industry", "occupation"]].dropna()
        fe_ind = pd.Categorical(nrif_df["industry"]).codes.astype(np.int64)
        fe_occ = pd.Categorical(nrif_df["occupation"]).codes.astype(np.int64)
        py_e_nrif = bench_py(lambda: run_rif_hdfe_py(
            nrif_df["log_wage"].to_numpy(dtype=np.float64),
            nrif_df[["grade", "ttl_exp", "tenure", "south", "smsa"]].to_numpy(dtype=np.float64),
            np.ones(len(nrif_df), dtype=np.float64),
            fe_ind, int(fe_ind.max() + 1), fe_occ, int(fe_occ.max() + 1), df_abs=24,
        ))
        mroz_df = pd.read_csv(DATA_DIR / "mroz.csv")
        m_par = 0.5 * (mroz_df["motheduc"].to_numpy(dtype=np.float64) + mroz_df["fatheduc"].to_numpy(dtype=np.float64))
        m_ch = mroz_df["educ"].to_numpy(dtype=np.float64)
        py_e_mroz = bench_py(lambda: run_mobility_py(m_par, m_ch, np.ones(len(mroz_df), dtype=np.float64)))

        # Large-scale workloads in Python (exact same inputs as Rust/C/R/Stata)
        d1 = pd.read_csv(scale_dir / "sipp_scale_495k.csv")
        py1 = bench_py(lambda: run_inequality_py(
            d1["y"].to_numpy(), d1["w"].to_numpy(), d1["grp"].to_numpy(dtype=np.int64)
        ))

        d2 = pd.read_csv(scale_dir / "rif_hdfe_250k.csv")
        X2 = d2[["x0", "x1", "x2", "x3", "x4", "x5"]].to_numpy()
        py2 = bench_py(lambda: run_rif_hdfe_py(
            d2["y"].to_numpy(), X2, d2["w"].to_numpy(),
            d2["fe1"].to_numpy(dtype=np.int64), 500, d2["fe2"].to_numpy(dtype=np.int64), 200,
        ))

        d3 = pd.read_csv(scale_dir / "oaxaca_200k.csv")
        X3 = d3[["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"]].to_numpy()
        is_a3 = d3["grp"].to_numpy() > 0.5
        py3 = bench_py(lambda: run_oaxaca_py(d3["y"].to_numpy(), X3, d3["w"].to_numpy(), is_a3))

        d4 = pd.read_csv(scale_dir / "mobility_500k.csv")
        py4 = bench_py(lambda: run_mobility_py(d4["p_inc"].to_numpy(), d4["c_inc"].to_numpy(), d4["w"].to_numpy()))

        # Workload 5: Binscatter 200k
        n5 = 200_000
        r5 = gen_splitmix64(0x5555666677778888, n5 * 11).reshape(n5, 11)
        norms5 = [np.sqrt(-2.0 * np.log(u64_to_u01(r5[:, 2 * k]))) * np.cos(2.0 * np.pi * u64_to_u01(r5[:, 2 * k + 1])) for k in range(5)]
        x5 = norms5[0]
        z0 = 0.5 * x5 + norms5[1]
        z1 = -0.3 * x5 + norms5[2]
        z2 = norms5[3]
        y5 = 2.0 + 0.8 * x5 + 0.35 * x5 * x5 + 1.2 * z0 - 0.6 * z1 + 0.4 * z2 + 0.7 * norms5[4]
        w5 = 0.5 + 2.0 * u64_to_u01(r5[:, 10])
        C5 = np.column_stack([z0, z1, z2])
        j_sel = int(rust_data["workloads"]["binscatter_ccff_200k"]["checksums"]["j_selected"])
        py5 = bench_py(lambda: run_binscatter_py(x5, y5, w5, C5, j_sel))

        # Workload 6: DFL Oaxaca RIF 100k
        n6 = 100_000
        py6 = bench_py(lambda: run_dfl_oaxaca_py(
            np.exp(d3["y"].to_numpy()[:n6]), X3[:n6, :4], d3["w"].to_numpy()[:n6], is_a3[:n6]
        ))

        # Workload 7: Hierarchical Segregation 50k
        t7 = 50_000
        r7 = gen_splitmix64(0x777788889999AAAA, t7 * 4).reshape(t7, 4)
        reg7 = np.arange(t7, dtype=np.int64) % 50
        bias7 = reg7 / 50.0
        cnt7 = np.column_stack([
            10.0 + 400.0 * (0.2 + 0.6 * bias7) * u64_to_u01(r7[:, 0]),
            10.0 + 300.0 * (0.8 - 0.5 * bias7) * u64_to_u01(r7[:, 1]),
            10.0 + 200.0 * u64_to_u01(r7[:, 2]),
            10.0 + 150.0 * u64_to_u01(r7[:, 3]),
        ])
        py7 = bench_py(lambda: run_segregation_py(cnt7, reg7, 50))

        # Assert Rust vs Python parity
        max_diff_py = 0.0
        for k, pv in py_e_sipp[3].items():
            max_diff_py = max(max_diff_py, check_parity(f"Rust-vs-Py:emp.sipp.{k}", rust_data["empirical"]["sipp1991_ineq"]["checksums"][k], pv))
        for k in ["total_gap", "explained", "unexplained", "endowments", "coefficients", "interaction"]:
            max_diff_py = max(max_diff_py, check_parity(f"Rust-vs-Py:emp.nlsw_oax.{k}", rust_data["empirical"]["nlsw88_oaxaca"]["checksums"][k], py_e_noax[3][k]))
        for k_r, k_p in [("q50", "q50"), ("beta_grade", "beta0"), ("se_grade", "se0"), ("beta_exp", "beta1")]:
            max_diff_py = max(max_diff_py, check_parity(f"Rust-vs-Py:emp.nlsw_rif.{k_r}", rust_data["empirical"]["nlsw88_rif_hdfe"]["checksums"][k_r], py_e_nrif[3][k_p]))
        for k in ["alpha", "beta", "beta_se", "r_25", "r_25_se", "p_1_5", "shorrocks"]:
            max_diff_py = max(max_diff_py, check_parity(f"Rust-vs-Py:emp.mroz.{k}", rust_data["empirical"]["mroz_mobility"]["checksums"][k], py_e_mroz[3][k]))
        for wname, py_res in [
            ("sipp_scale_ineq_495k", py1[3]),
            ("rif_hdfe_250k", py2[3]),
            ("oaxaca_yun_200k", py3[3]),
            ("chetty_mobility_500k", py4[3]),
            ("binscatter_ccff_200k", py5[3]),
            ("dfl_oaxaca_rif_100k", py6[3]),
            ("segregation_hier_50k", py7[3]),
        ]:
            for k, pv in py_res.items():
                max_diff_py = max(max_diff_py, check_parity(f"Rust-vs-Py:{wname}.{k}", rust_data["workloads"][wname]["checksums"][k], pv, rtol=1e-6))
        print(f"  [PASS] Rust vs Python/NumPy/SciPy parity verified across all 11 real+scale workloads (max_abs_diff = {max_diff_py:.3e})")

        # ------------------------------------------------------------------
        # [4/5] R 4.6.2 (data.table + fixest) benchmark & parity
        # ------------------------------------------------------------------
        r_bin = shutil.which("Rscript") or "/opt/homebrew/bin/Rscript"
        r_data = None
        max_diff_r = None
        if Path(r_bin).exists():
            print("==> [4/5] Running R 4.6.2 (data.table + fixest) benchmark & parity...")
            r_out_json = td_path / "r_out.json"
            t_r0 = time.perf_counter()
            subprocess.check_call([r_bin, str(BENCH_DIR / "bench_r.R"), str(scale_dir), str(r_out_json)], cwd=str(ROOT))
            r_wall_ms = (time.perf_counter() - t_r0) * 1000.0
            r_data = json.loads(r_out_json.read_text())
            r_data["wall_clock_total_ms"] = round(r_wall_ms, 2)

            max_diff_r = 0.0
            for k, rv_val in r_data["empirical"]["sipp1991_ineq"]["checksums"].items():
                max_diff_r = max(max_diff_r, check_parity(f"Rust-vs-R:emp.sipp.{k}", rust_data["empirical"]["sipp1991_ineq"]["checksums"][k], rv_val, rtol=1e-7))
            for k, rv_val in r_data["empirical"]["nlsw88_oaxaca"]["checksums"].items():
                max_diff_r = max(max_diff_r, check_parity(f"Rust-vs-R:emp.nlsw_oax.{k}", rust_data["empirical"]["nlsw88_oaxaca"]["checksums"][k], rv_val, rtol=1e-7))
            for k in ["q50", "beta_grade", "se_grade", "beta_exp", "beta_tenure"]:
                max_diff_r = max(max_diff_r, check_parity(f"Rust-vs-R:emp.nlsw_rif.{k}", rust_data["empirical"]["nlsw88_rif_hdfe"]["checksums"][k], r_data["empirical"]["nlsw88_rif_hdfe"]["checksums"][k], rtol=1e-6))
            for k in ["q50", "beta_sX", "se_sX", "beta_fX1", "beta_fX2"]:
                max_diff_r = max(max_diff_r, check_parity(f"Rust-vs-R:emp.chilean.{k}", rust_data["empirical"]["chilean_rif_hdfe"]["checksums"][k], r_data["empirical"]["chilean_rif_hdfe"]["checksums"][k], rtol=1e-5))
            for k in ["alpha", "beta", "beta_se", "r_25", "r_25_se", "p_1_5", "shorrocks"]:
                max_diff_r = max(max_diff_r, check_parity(f"Rust-vs-R:emp.mroz.{k}", rust_data["empirical"]["mroz_mobility"]["checksums"][k], r_data["empirical"]["mroz_mobility"]["checksums"][k], rtol=1e-7))
            for wname in ["sipp_scale_ineq_495k", "rif_hdfe_250k", "oaxaca_yun_200k", "chetty_mobility_500k"]:
                for k, rv_val in r_data["workloads"][wname]["checksums"].items():
                    max_diff_r = max(max_diff_r, check_parity(f"Rust-vs-R:{wname}.{k}", rust_data["workloads"][wname]["checksums"][k], rv_val, rtol=1e-5))
            print(f"  [PASS] Rust vs R ({r_data['r_version']}, fixest {r_data['fixest_version']}) parity verified (max_abs_diff = {max_diff_r:.3e})")

        # ------------------------------------------------------------------
        # [5/5] StataNow 19.5 SE (reghdfe + timer on 1 compute & wall-clock)
        # ------------------------------------------------------------------
        stata_bin = Path("/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se")
        stata_data = None
        stata_parity = None
        if stata_bin.exists():
            print("==> [5/5] Running StataNow 19.5 SE real empirical parity + 7-run scale benchmark...")
            st_out = td_path / "stata_out.json"
            t_st0 = time.perf_counter()
            subprocess.check_call(
                [str(stata_bin), "-b", "do", str(BENCH_DIR / "bench_stata.do"), str(DATA_DIR), str(scale_dir), str(st_out)],
                cwd=str(td_path),
            )
            st_wall_ms = (time.perf_counter() - t_st0) * 1000.0
            stata_data = json.loads(st_out.read_text())
            stata_data["wall_clock_total_ms"] = round(st_wall_ms, 2)

            d_sipp = max(
                check_parity("Stata:emp.sipp.gini", rust_data["empirical"]["sipp1991_ineq"]["checksums"]["gini"], stata_data["empirical"]["sipp1991_ineq"]["gini"], rtol=1e-7),
                check_parity("Stata:emp.sipp.theil_l", rust_data["empirical"]["sipp1991_ineq"]["checksums"]["theil_l"], stata_data["empirical"]["sipp1991_ineq"]["theil_l"], rtol=1e-7),
                check_parity("Stata:emp.sipp.theil_t", rust_data["empirical"]["sipp1991_ineq"]["checksums"]["theil_t"], stata_data["empirical"]["sipp1991_ineq"]["theil_t"], rtol=1e-7),
            )
            d_oax = max(
                check_parity("Stata:emp.nlsw.gap", rust_data["empirical"]["nlsw88_oaxaca"]["checksums"]["total_gap"], stata_data["empirical"]["nlsw88_oaxaca"]["total_gap"], rtol=1e-7),
                check_parity("Stata:emp.nlsw.exp", rust_data["empirical"]["nlsw88_oaxaca"]["checksums"]["explained"], stata_data["empirical"]["nlsw88_oaxaca"]["explained"], rtol=1e-7),
                check_parity("Stata:emp.nlsw.end", rust_data["empirical"]["nlsw88_oaxaca"]["checksums"]["endowments"], stata_data["empirical"]["nlsw88_oaxaca"]["endowments"], rtol=1e-7),
            )
            d_nlsw_rif = max(
                check_parity("Stata:emp.nlsw_rif.b_grade", rust_data["empirical"]["nlsw88_rif_hdfe"]["checksums"]["beta_grade"], stata_data["empirical"]["nlsw88_rif_hdfe"]["beta_grade"], rtol=1e-5),
                check_parity("Stata:emp.nlsw_rif.se_grade", rust_data["empirical"]["nlsw88_rif_hdfe"]["checksums"]["se_grade"], stata_data["empirical"]["nlsw88_rif_hdfe"]["se_grade"], rtol=1e-5),
            )
            d_ch_rif = max(
                check_parity("Stata:emp.chilean.b_sX", rust_data["empirical"]["chilean_rif_hdfe"]["checksums"]["beta_sX"], stata_data["empirical"]["chilean_rif_hdfe"]["beta_sX"], rtol=1e-5),
                check_parity("Stata:emp.chilean.se_sX", rust_data["empirical"]["chilean_rif_hdfe"]["checksums"]["se_sX"], stata_data["empirical"]["chilean_rif_hdfe"]["se_sX"], rtol=1e-4),
                check_parity("Stata:emp.chilean.b_fX1", rust_data["empirical"]["chilean_rif_hdfe"]["checksums"]["beta_fX1"], stata_data["empirical"]["chilean_rif_hdfe"]["beta_fX1"], rtol=1e-5),
            )
            d_mroz = max(
                check_parity("Stata:emp.mroz.alpha", rust_data["empirical"]["mroz_mobility"]["checksums"]["alpha"], stata_data["empirical"]["mroz_mobility"]["alpha"], rtol=1e-7),
                check_parity("Stata:emp.mroz.beta", rust_data["empirical"]["mroz_mobility"]["checksums"]["beta"], stata_data["empirical"]["mroz_mobility"]["beta"], rtol=1e-7),
                check_parity("Stata:emp.mroz.r25", rust_data["empirical"]["mroz_mobility"]["checksums"]["r_25"], stata_data["empirical"]["mroz_mobility"]["r_25"], rtol=1e-7),
            )
            # Also verify large-scale Stata checksums!
            check_parity("Stata:scale.sipp495k.gini", rust_data["workloads"]["sipp_scale_ineq_495k"]["checksums"]["gini"], stata_data["workloads"]["sipp_scale_ineq_495k"]["gini"], rtol=1e-6)
            check_parity("Stata:scale.rif250k.beta0", rust_data["workloads"]["rif_hdfe_250k"]["checksums"]["beta0"], stata_data["workloads"]["rif_hdfe_250k"]["beta0"], rtol=1e-4)
            check_parity("Stata:scale.oax200k.gap", rust_data["workloads"]["oaxaca_yun_200k"]["checksums"]["total_gap"], stata_data["workloads"]["oaxaca_yun_200k"]["total_gap"], rtol=1e-6)
            check_parity("Stata:scale.mob500k.beta", rust_data["workloads"]["chetty_mobility_500k"]["checksums"]["beta"], stata_data["workloads"]["chetty_mobility_500k"]["beta"], rtol=1e-6)

            stata_parity = {
                "stata_version": stata_data["stata_version"],
                "wall_clock_total_ms": stata_data["wall_clock_total_ms"],
                "max_abs_diff_sipp_ineq": d_sipp,
                "max_abs_diff_nlsw_oaxaca": d_oax,
                "max_abs_diff_nlsw_rif_hdfe": d_nlsw_rif,
                "max_abs_diff_chilean_rif_hdfe": d_ch_rif,
                "max_abs_diff_mroz_mobility": d_mroz,
                "status": "PASS",
            }
            print(f"  [PASS] Rust vs StataNow {stata_data['stata_version']} parity verified across 5 real + 4 scale workloads (wall-clock: {st_wall_ms/1000.0:.2f}s)!")

    # Assemble complete results.json
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip() if platform.system() == "Darwin" else platform.processor()
    ncpu = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True).strip()) if platform.system() == "Darwin" else 1
    rustc_v = subprocess.check_output(["rustc", "--version"], text=True).strip()
    clang_v = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()

    py_timings = {
        "sipp_scale_ineq_495k": py1[0],
        "rif_hdfe_250k": py2[0],
        "oaxaca_yun_200k": py3[0],
        "chetty_mobility_500k": py4[0],
        "binscatter_ccff_200k": py5[0],
        "dfl_oaxaca_rif_100k": py6[0],
        "segregation_hier_50k": py7[0],
    }

    combined_workloads = {}
    for wname, rw in rust_data["workloads"].items():
        r_med = rw["median_ms"]
        entry = {
            "n": rw["n"],
            "rust_neon_median_ms": round(r_med, 4),
            "rust_neon_min_ms": round(rw["min_ms"], 4),
            "rust_neon_max_ms": round(rw["max_ms"], 4),
            "checksums": rw["checksums"],
        }
        if wname in c_data["workloads"]:
            c_med = c_data["workloads"][wname]["median_ms"]
            entry["c_o3_median_ms"] = round(c_med, 4)
            entry["speedup_vs_c_o3"] = round(c_med / r_med, 2)
        if wname in py_timings:
            p_med = py_timings[wname]
            entry["python_numpy_scipy_median_ms"] = round(p_med, 4)
            entry["speedup_vs_python"] = round(p_med / r_med, 2)
        if r_data and wname in r_data["workloads"]:
            rm = r_data["workloads"][wname]["median_ms"]
            entry["r_median_ms"] = round(rm, 4)
            entry["speedup_vs_r"] = round(rm / r_med, 2)
        if stata_data and wname in stata_data["workloads"]:
            sm = stata_data["workloads"][wname]["compute_median_ms"]
            entry["stata_compute_median_ms"] = round(sm, 4)
            entry["speedup_vs_stata"] = round(sm / r_med, 2)
        combined_workloads[wname] = entry

    data_manifest = {}
    for f in sorted(DATA_DIR.glob("*.csv")):
        data_manifest[f.name] = {
            "bytes": f.stat().st_size,
            "sha256": sha256_file(f),
        }

    results = {
        "host": {
            "cpu": cpu,
            "cores": ncpu,
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "rustc": rustc_v,
            "clang": clang_v,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "r": r_data["r_version"] if r_data else None,
            "r_fixest": r_data["fixest_version"] if r_data else None,
            "r_data_table": r_data["data_table_version"] if r_data else None,
            "stata": stata_data["stata_version"] if stata_data else None,
            "has_neon_asm": rust_data["has_neon_asm"],
            "warmup_runs": WARMUP,
            "timed_runs": REPS,
        },
        "data_checksums": data_manifest,
        "parity": {
            "rust_vs_c_o3": f"PASS (max_abs_diff = {max_diff_c:.3e})",
            "rust_vs_python_numpy_scipy": f"PASS (max_abs_diff = {max_diff_py:.3e})",
            "rust_vs_r": f"PASS (max_abs_diff = {max_diff_r:.3e})" if max_diff_r is not None else "NOT RUN",
            "rust_vs_stata": stata_parity,
        },
        "empirical": rust_data["empirical"],
        "workloads": combined_workloads,
    }

    out_path = BENCH_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n==> Wrote 5-engine benchmark results to {out_path}")
    print(f"{'Workload':24s} {'Rust':>8s} {'C -O3':>8s} {'Python':>9s} {'R 4.6':>9s} {'Stata':>10s}  Speedups")
    print("-" * 92)
    for wname, w in combined_workloads.items():
        r_s = f"{w['rust_neon_median_ms']:7.2f}"
        c_s = f"{w['c_o3_median_ms']:7.2f}" if "c_o3_median_ms" in w else "      -"
        p_s = f"{w['python_numpy_scipy_median_ms']:8.2f}" if "python_numpy_scipy_median_ms" in w else "       -"
        rm_s = f"{w['r_median_ms']:8.2f}" if "r_median_ms" in w else "       -"
        st_s = f"{w['stata_compute_median_ms']:9.2f}" if "stata_compute_median_ms" in w else "        -"
        sp = []
        if "speedup_vs_c_o3" in w: sp.append(f"{w['speedup_vs_c_o3']:.1f}x C")
        if "speedup_vs_python" in w: sp.append(f"{w['speedup_vs_python']:.1f}x Py")
        if "speedup_vs_r" in w: sp.append(f"{w['speedup_vs_r']:.1f}x R")
        if "speedup_vs_stata" in w: sp.append(f"{w['speedup_vs_stata']:.1f}x Stata")
        print(f"{wname:24s} {r_s}ms {c_s}ms {p_s}ms {rm_s}ms {st_s}ms  ({', '.join(sp)})")


if __name__ == "__main__":
    main()
