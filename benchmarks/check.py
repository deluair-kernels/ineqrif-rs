#!/usr/bin/env python3
"""
Cross-language parity verifier & benchmark harness for ineqrif-rs.

Compares:
  1. Rust (`ineqrif-bench`, ARM64+NEON + 11-bit LSD radix sort)
  2. Clang -O3 C reference (`benchmarks/reference.c`)
  3. Python / NumPy / SciPy reference (in-process timed, 9 runs after 2 warmup runs)
  4. StataNow 19.5 SE (optional, auto-detected at /Applications/StataNow/StataSE.app/Contents/MacOS/stata-se)

Asserts tight numerical parity on every checksum and writes real measured results to
`benchmarks/results.json`.
"""

import json
import math
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import linalg as sp_linalg

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
WARMUP = 2
REPS = 9


def gen_splitmix64_u01_and_normal(seed: int, count: int):
    """Exact bit-for-bit match to SplitMix64 in bench.rs and reference.c (via fast C helper or Python)."""
    # Use a tiny compiled helper? No, pure Python 64-bit mask for 1M draws takes ~0.25s once (outside timing!).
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
# Python / NumPy / SciPy reference implementations (same math & formulas)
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

    # 10-group GE(0) & GE(1)
    ge0_w = ge0_b = ge1_w = ge1_b = 0.0
    for g in range(10):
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


def run_rif_hdfe_py(y, X, w, fe1, l1, fe2, l2):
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
    df_resid = n - p - (l1 + l2 - 1)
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

    ba, vba = _wls_py(Xa, ya, wa)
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

    # Stochastic X covariance for endowments SE check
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
    # Handle ties cleanly via unique boundaries
    ranks_s = (cw - 0.5 * ws) / total_w * 100.0
    # Check if ties exist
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

    lx, ly = np.log(p_inc), np.log(c_inc)
    sw = float(np.sum(w))
    mx, my = float(np.dot(w, lx) / sw), float(np.dot(w, ly) / sw)
    ige = float(np.dot(w, (lx - mx) * (ly - my)) / np.dot(w, (lx - mx) ** 2))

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
    # Build dense [B(X), Cc] as standard Python/NumPy users write binsreg
    B = np.zeros((n, j_bins), dtype=np.float64)
    B[np.arange(n), bin_of] = 1.0
    D = np.hstack([B, Cc])
    beta, vcov = _wls_py(D, y, w)
    return {
        "ctrl_beta0": float(beta[j_bins]),
        "bin0_yhat": float(beta[0]),
        "bin_last_yhat": float(beta[j_bins - 1]),
    }


def assert_close(label: str, a: float, b: float, rtol: float = 1e-7, atol: float = 1e-9):
    diff = abs(a - b)
    tol = atol + rtol * max(abs(a), abs(b))
    if diff > tol:
        raise AssertionError(f"PARITY FAIL [{label}]: {a:.12g} vs {b:.12g} (diff={diff:.3e} > tol={tol:.3e})")


def main():
    print("==> Running Rust in-process benchmark (ineqrif-bench)...")
    rust_bin = ROOT / "target" / "release" / "ineqrif-bench"
    rust_out = subprocess.check_output([str(rust_bin)], text=True)
    rust_data = json.loads(rust_out)

    print("==> Compiling & running Clang -O3 C reference...")
    c_bin = BENCH_DIR / "reference_bin"
    subprocess.check_call(
        ["clang", "-O3", "-march=native", "-lm", str(BENCH_DIR / "reference.c"), "-o", str(c_bin)]
    )
    c_out = subprocess.check_output([str(c_bin)], text=True)
    c_data = json.loads(c_out)

    # Assert Rust vs C -O3 parity
    for wname, cw in c_data["workloads"].items():
        rw = rust_data["workloads"][wname]
        for k, cv in cw["checksums"].items():
            rv = rw["checksums"][k]
            assert_close(f"Rust-vs-C:{wname}.{k}", rv, cv, rtol=1e-8, atol=1e-9)
    print("  [PASS] Rust vs Clang -O3 C parity verified (rtol <= 1e-8 across all checksums)")

    # Generate identical datasets for Python/NumPy/SciPy benchmarks
    print("==> Generating identical SplitMix64 datasets for Python/NumPy/SciPy...")
    # Workload 1: 500k (each row draws 3 u64: u1, u2 for normal, u3 for weight)
    n1 = 500_000
    r1 = gen_splitmix64_u01_and_normal(0x1111222233334444, n1 * 3)
    u1_a = u64_to_u01(r1[0::3])
    u1_b = u64_to_u01(r1[1::3])
    u1_w = u64_to_u01(r1[2::3])
    z1 = np.sqrt(-2.0 * np.log(u1_a)) * np.cos(2.0 * np.pi * u1_b)
    g1 = np.arange(n1, dtype=np.int64) % 10
    y1 = np.exp(10.0 + 0.08 * g1 + 0.72 * z1)
    w1 = 0.5 + 2.5 * u1_w

    py1_med, py1_min, py1_max, py1_chk = bench_py(lambda: run_inequality_py(y1, w1, g1))
    for k, pv in py1_chk.items():
        assert_close(f"Rust-vs-Py:inequality_500k.{k}", rust_data["workloads"]["inequality_500k"]["checksums"][k], pv)

    # Workload 2: 250k RIF + 2-Way HDFE (each row draws 2 FE + 6*2 normal X + 2 normal eps + 1 w = 17 u64)
    n2 = 250_000
    r2 = gen_splitmix64_u01_and_normal(0x2222333344445555, n2 * 17).reshape(n2, 17)
    fe1 = (r2[:, 0] % np.uint64(500)).astype(np.int64)
    fe2 = (r2[:, 1] % np.uint64(200)).astype(np.int64)
    X2 = np.empty((n2, 6), dtype=np.float64)
    lin2 = 10.0 + 0.002 * fe1 - 0.003 * fe2
    for j in range(6):
        ua = u64_to_u01(r2[:, 2 + 2 * j])
        ub = u64_to_u01(r2[:, 3 + 2 * j])
        X2[:, j] = np.sqrt(-2.0 * np.log(ua)) * np.cos(2.0 * np.pi * ub)
        lin2 += (0.15 - 0.03 * j) * X2[:, j]
    eps2 = np.sqrt(-2.0 * np.log(u64_to_u01(r2[:, 14]))) * np.cos(2.0 * np.pi * u64_to_u01(r2[:, 15]))
    y2 = lin2 + 0.6 * eps2
    w2 = 0.5 + 2.0 * u64_to_u01(r2[:, 16])

    py2_med, py2_min, py2_max, py2_chk = bench_py(lambda: run_rif_hdfe_py(y2, X2, w2, fe1, 500, fe2, 200))
    for k, pv in py2_chk.items():
        assert_close(f"Rust-vs-Py:rif_hdfe_250k.{k}", rust_data["workloads"]["rif_hdfe_250k"]["checksums"][k], pv)

    # Workload 3: 200k Oaxaca-Blinder (4*2 normal + 2 cat + 2 normal eps + 1 w = 13 u64/row)
    n3 = 200_000
    r3 = gen_splitmix64_u01_and_normal(0x3333444455556666, n3 * 13).reshape(n3, 13)
    is_a3 = (np.arange(n3) % 2) == 0
    X3 = np.empty((n3, 8), dtype=np.float64)
    lin3 = np.where(is_a3, 10.4, 10.1)
    for j in range(4):
        ua = u64_to_u01(r3[:, 2 * j])
        ub = u64_to_u01(r3[:, 2 * j + 1])
        v = np.sqrt(-2.0 * np.log(ua)) * np.cos(2.0 * np.pi * ub) + np.where(is_a3, 0.25, 0.0)
        X3[:, j] = v
        lin3 += (np.where(is_a3, 0.22, 0.17) - 0.02 * j) * v
    c1 = (r3[:, 8] % np.uint64(3)).astype(np.int64)
    c2 = (r3[:, 9] % np.uint64(3)).astype(np.int64)
    X3[:, 4] = (c1 == 1).astype(np.float64)
    X3[:, 5] = (c1 == 2).astype(np.float64)
    X3[:, 6] = (c2 == 1).astype(np.float64)
    X3[:, 7] = (c2 == 2).astype(np.float64)
    eps3 = np.sqrt(-2.0 * np.log(u64_to_u01(r3[:, 10]))) * np.cos(2.0 * np.pi * u64_to_u01(r3[:, 11]))
    y3 = lin3 + 0.15 * c1 - 0.10 * c2 + 0.5 * eps3
    w3 = 0.5 + 2.0 * u64_to_u01(r3[:, 12])

    py3_med, py3_min, py3_max, py3_chk = bench_py(lambda: run_oaxaca_py(y3, X3, w3, is_a3))
    for k, pv in py3_chk.items():
        assert_close(f"Rust-vs-Py:oaxaca_yun_200k.{k}", rust_data["workloads"]["oaxaca_yun_200k"]["checksums"][k], pv)

    # Workload 4: 500k Chetty Mobility (2 normal p + 2 normal c + 1 w = 5 u64/row)
    n4 = 500_000
    r4 = gen_splitmix64_u01_and_normal(0x4444555566667777, n4 * 5).reshape(n4, 5)
    lp4 = 10.5 + 0.8 * np.sqrt(-2.0 * np.log(u64_to_u01(r4[:, 0]))) * np.cos(2.0 * np.pi * u64_to_u01(r4[:, 1]))
    lc4 = 6.9 + 0.34 * lp4 + 0.68 * np.sqrt(-2.0 * np.log(u64_to_u01(r4[:, 2]))) * np.cos(2.0 * np.pi * u64_to_u01(r4[:, 3]))
    p4, c4 = np.exp(lp4), np.exp(lc4)
    w4 = 0.5 + 2.0 * u64_to_u01(r4[:, 4])

    py4_med, py4_min, py4_max, py4_chk = bench_py(lambda: run_mobility_py(p4, c4, w4))
    for k, pv in py4_chk.items():
        assert_close(f"Rust-vs-Py:chetty_mobility_500k.{k}", rust_data["workloads"]["chetty_mobility_500k"]["checksums"][k], pv)

    # Workload 5: 200k CCFF Binscatter (5*2 normal + 1 w = 11 u64/row)
    n5 = 200_000
    r5 = gen_splitmix64_u01_and_normal(0x5555666677778888, n5 * 11).reshape(n5, 11)
    norms5 = [np.sqrt(-2.0 * np.log(u64_to_u01(r5[:, 2 * k]))) * np.cos(2.0 * np.pi * u64_to_u01(r5[:, 2 * k + 1])) for k in range(5)]
    x5 = norms5[0]
    z0 = 0.5 * x5 + norms5[1]
    z1 = -0.3 * x5 + norms5[2]
    z2 = norms5[3]
    y5 = 2.0 + 0.8 * x5 + 0.35 * x5 * x5 + 1.2 * z0 - 0.6 * z1 + 0.4 * z2 + 0.7 * norms5[4]
    w5 = 0.5 + 2.0 * u64_to_u01(r5[:, 10])
    C5 = np.column_stack([z0, z1, z2])
    j_sel = int(rust_data["workloads"]["binscatter_ccff_200k"]["checksums"]["j_selected"])

    py5_med, py5_min, py5_max, py5_chk = bench_py(lambda: run_binscatter_py(x5, y5, w5, C5, j_sel))
    for k, pv in py5_chk.items():
        assert_close(f"Rust-vs-Py:binscatter_ccff_200k.{k}", rust_data["workloads"]["binscatter_ccff_200k"]["checksums"][k], pv, rtol=1e-6)

    print("  [PASS] Rust vs Python/NumPy/SciPy parity verified across all 5 core workloads")

    # Optional StataNow 19.5 SE cross-verification
    stata_bin = Path("/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se")
    stata_parity = None
    if stata_bin.exists():
        print("==> Cross-verifying against StataNow 19.5 SE on 20,000-row microdata...")
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "microdata.csv"
            st_out = Path(td) / "stata_out.json"
            subprocess.check_call([str(rust_bin), "--export-stata-csv", str(csv_path)])

            # Run Rust CLI on the exact same CSV
            cli_bin = ROOT / "target" / "release" / "ineqrif"
            r_ineq = json.loads(subprocess.check_output(
                [str(cli_bin), "ineq", str(csv_path), "--y", "y", "--w", "w"], text=True
            ))
            r_oax = json.loads(subprocess.check_output(
                [str(cli_bin), "oaxaca", str(csv_path), "--y", "log_y", "--x", "x1,x2", "--group", "grp", "--w", "w", "--ref", "pooled"], text=True
            ))
            r_rif = json.loads(subprocess.check_output(
                [str(cli_bin), "rif", str(csv_path), "--y", "log_y", "--x", "x1,x2", "--fe", "fe1,fe2", "--stat", "q50", "--w", "w"], text=True
            ))
            r_mob = json.loads(subprocess.check_output(
                [str(cli_bin), "mobility", str(csv_path), "--parent", "p_inc", "--child", "c_inc", "--w", "w"], text=True
            ))

            # Run StataNow 19.5 SE
            subprocess.check_call(
                [str(stata_bin), "-b", "do", str(BENCH_DIR / "check_stata.do"), str(csv_path), str(st_out)],
                cwd=td,
            )
            st_data = json.loads(st_out.read_text())

            # Compare Rust CLI vs StataNow 19.5 SE
            assert_close("Stata:gini", r_ineq["gini"], st_data["gini"], rtol=1e-7, atol=1e-7)
            assert_close("Stata:theil_l", r_ineq["theil_l"], st_data["theil_l"], rtol=1e-7, atol=1e-7)
            assert_close("Stata:theil_t", r_ineq["theil_t"], st_data["theil_t"], rtol=1e-7, atol=1e-7)
            assert_close("Stata:atkinson_10", r_ineq["atkinson_10"], st_data["atkinson_10"], rtol=1e-7, atol=1e-7)
            assert_close("Stata:kob_gap", r_oax["total_gap"], st_data["kob_gap"], rtol=1e-7, atol=1e-7)
            assert_close("Stata:kob_exp_pooled", r_oax["explained"], st_data["kob_exp_pooled"], rtol=1e-7, atol=1e-7)
            assert_close("Stata:kob_endow", r_oax["endowments"], st_data["kob_endow"], rtol=1e-7, atol=1e-7)
            assert_close("Stata:rif_q50", r_rif["stat_value"], st_data["rif_q50"], rtol=1e-6, atol=1e-6)
            assert_close("Stata:rif_b1", r_rif["beta"][0], st_data["rif_b1"], rtol=1e-3, atol=1e-4)
            assert_close("Stata:rif_b2", r_rif["beta"][1], st_data["rif_b2"], rtol=1e-3, atol=1e-4)
            assert_close("Stata:mob_alpha", r_mob["alpha"], st_data["mob_alpha"], rtol=1e-7, atol=1e-7)
            assert_close("Stata:mob_beta", r_mob["beta"], st_data["mob_beta"], rtol=1e-7, atol=1e-7)
            assert_close("Stata:mob_bse", r_mob["beta_se"], st_data["mob_bse"], rtol=1e-6, atol=1e-6)
            assert_close("Stata:mob_r25", r_mob["r_25"], st_data["mob_r25"], rtol=1e-7, atol=1e-7)

            stata_parity = {
                "stata_version": st_data["stata_version"],
                "n_obs": 20000,
                "max_abs_diff_ineq": max(
                    abs(r_ineq["gini"] - st_data["gini"]),
                    abs(r_ineq["theil_l"] - st_data["theil_l"]),
                    abs(r_ineq["theil_t"] - st_data["theil_t"]),
                    abs(r_ineq["atkinson_10"] - st_data["atkinson_10"]),
                ),
                "max_abs_diff_oaxaca": max(
                    abs(r_oax["total_gap"] - st_data["kob_gap"]),
                    abs(r_oax["explained"] - st_data["kob_exp_pooled"]),
                    abs(r_oax["endowments"] - st_data["kob_endow"]),
                ),
                "max_abs_diff_rif_beta": max(
                    abs(r_rif["beta"][0] - st_data["rif_b1"]),
                    abs(r_rif["beta"][1] - st_data["rif_b2"]),
                ),
                "max_abs_diff_mobility": max(
                    abs(r_mob["alpha"] - st_data["mob_alpha"]),
                    abs(r_mob["beta"] - st_data["mob_beta"]),
                    abs(r_mob["r_25"] - st_data["mob_r25"]),
                ),
                "status": "PASS",
            }
            print(f"  [PASS] Rust CLI vs StataNow {st_data['stata_version']} parity verified!")

    # Gather host & compiler metadata
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip() if platform.system() == "Darwin" else platform.processor()
    rustc_v = subprocess.check_output(["rustc", "--version"], text=True).strip()
    clang_v = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()

    py_timings = {
        "inequality_500k": {"median_ms": py1_med, "min_ms": py1_min, "max_ms": py1_max},
        "rif_hdfe_250k": {"median_ms": py2_med, "min_ms": py2_min, "max_ms": py2_max},
        "oaxaca_yun_200k": {"median_ms": py3_med, "min_ms": py3_min, "max_ms": py3_max},
        "chetty_mobility_500k": {"median_ms": py4_med, "min_ms": py4_min, "max_ms": py4_max},
        "binscatter_ccff_200k": {"median_ms": py5_med, "min_ms": py5_min, "max_ms": py5_max},
    }

    combined_workloads = {}
    for wname, rw in rust_data["workloads"].items():
        entry = {
            "n": rw["n"],
            "rust_neon_median_ms": round(rw["median_ms"], 4),
            "rust_neon_min_ms": round(rw["min_ms"], 4),
            "rust_neon_max_ms": round(rw["max_ms"], 4),
            "checksums": rw["checksums"],
        }
        if wname in c_data["workloads"]:
            c_med = c_data["workloads"][wname]["median_ms"]
            entry["c_o3_median_ms"] = round(c_med, 4)
            entry["speedup_vs_c_o3"] = round(c_med / rw["median_ms"], 2)
        if wname in py_timings:
            p_med = py_timings[wname]["median_ms"]
            entry["python_numpy_scipy_median_ms"] = round(p_med, 4)
            entry["speedup_vs_python"] = round(p_med / rw["median_ms"], 2)
        combined_workloads[wname] = entry

    results = {
        "host": {
            "cpu": cpu,
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "rustc": rustc_v,
            "clang": clang_v,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "has_neon_asm": rust_data["has_neon_asm"],
            "warmup_runs": WARMUP,
            "timed_runs": REPS,
        },
        "parity": {
            "rust_vs_c_o3": "PASS (rtol <= 1e-8)",
            "rust_vs_python_numpy_scipy": "PASS (rtol <= 1e-6)",
            "rust_vs_stata": stata_parity,
        },
        "workloads": combined_workloads,
    }

    out_path = BENCH_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"==> Wrote real measured benchmark results to {out_path}")
    for wname, w in combined_workloads.items():
        c_str = f" | C -O3: {w['c_o3_median_ms']:.2f} ms ({w['speedup_vs_c_o3']:.2f}x)" if "c_o3_median_ms" in w else ""
        p_str = f" | Py/SciPy: {w['python_numpy_scipy_median_ms']:.2f} ms ({w['speedup_vs_python']:.2f}x)" if "python_numpy_scipy_median_ms" in w else ""
        print(f"  {wname:24s} Rust+NEON: {w['rust_neon_median_ms']:7.2f} ms{c_str}{p_str}")


if __name__ == "__main__":
    main()
