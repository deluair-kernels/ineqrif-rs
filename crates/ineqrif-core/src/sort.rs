//! High-speed 11-bit LSD radix sort for IEEE-754 f64 order statistics, weighted quantiles,
//! and tie-averaged mid-ranks.

/// Exact order-preserving bijection from finite `f64` to `u64` (canonicalizing `-0.0` to `+0.0`).
#[inline(always)]
pub fn f64_to_sortable_u64(x: f64) -> u64 {
    let bits = if x == 0.0 { 0u64 } else { x.to_bits() };
    let mask = ((bits as i64) >> 63) as u64 | 0x8000_0000_0000_0000;
    bits ^ mask
}

/// Inverse of `f64_to_sortable_u64`.
#[inline(always)]
pub fn sortable_u64_to_f64(u: u64) -> f64 {
    let mask = (((u >> 63) as i64).wrapping_sub(1) as u64) | 0x8000_0000_0000_0000;
    f64::from_bits(u ^ mask)
}

/// Sorts `(y, w)` jointly by ascending `y` into contiguous `(y_sorted, w_sorted)` vectors.
/// Uses a single-histogram-pass, 6-pass 11-bit LSD radix sort (skipping uniform passes)
/// for `n >= 512`, and `sort_unstable_by` for small inputs.
pub fn sort_yw(y: &[f64], w: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = y.len();
    assert_eq!(n, w.len(), "y and w must have identical length");
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n < 512 {
        let mut pairs: Vec<(f64, f64)> = y.iter().copied().zip(w.iter().copied()).collect();
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut ys = Vec::with_capacity(n);
        let mut ws = Vec::with_capacity(n);
        for (yi, wi) in pairs {
            ys.push(yi);
            ws.push(wi);
        }
        return (ys, ws);
    }

    let mut src: Vec<(u64, f64)> = Vec::with_capacity(n);
    let mut h0 = [0u32; 2048];
    let mut h1 = [0u32; 2048];
    let mut h2 = [0u32; 2048];
    let mut h3 = [0u32; 2048];
    let mut h4 = [0u32; 2048];
    let mut h5 = [0u32; 512];

    for i in 0..n {
        let k = f64_to_sortable_u64(y[i]);
        src.push((k, w[i]));
        h0[(k & 0x7FF) as usize] += 1;
        h1[((k >> 11) & 0x7FF) as usize] += 1;
        h2[((k >> 22) & 0x7FF) as usize] += 1;
        h3[((k >> 33) & 0x7FF) as usize] += 1;
        h4[((k >> 44) & 0x7FF) as usize] += 1;
        h5[(k >> 55) as usize] += 1;
    }

    let mut dst: Vec<(u64, f64)> = vec![(0, 0.0); n];
    let n_u32 = n as u32;

    let passes: [(u32, u64, &mut [u32]); 6] = [
        (0, 0x7FF, &mut h0),
        (11, 0x7FF, &mut h1),
        (22, 0x7FF, &mut h2),
        (33, 0x7FF, &mut h3),
        (44, 0x7FF, &mut h4),
        (55, 0x1FF, &mut h5),
    ];

    for (shift, mask, hist) in passes {
        let mut sum = 0u32;
        let mut single_bucket = false;
        for c in hist.iter_mut() {
            let v = *c;
            if v == n_u32 {
                single_bucket = true;
                break;
            }
            *c = sum;
            sum += v;
        }
        if single_bucket {
            continue;
        }
        for &(k, wi) in &src {
            let b = ((k >> shift) & mask) as usize;
            let pos = hist[b] as usize;
            hist[b] = (pos + 1) as u32;
            // SAFETY: prefix sums partition `0..n` exactly.
            unsafe {
                *dst.get_unchecked_mut(pos) = (k, wi);
            }
        }
        std::mem::swap(&mut src, &mut dst);
    }

    let mut ys = Vec::with_capacity(n);
    let mut ws = Vec::with_capacity(n);
    for (k, wi) in src {
        ys.push(sortable_u64_to_f64(k));
        ws.push(wi);
    }
    (ys, ws)
}

/// Returns the permutation `order` of `0..y.len()` sorting `y` in ascending order,
/// using 11-bit LSD radix sort for `n >= 512`.
pub fn argsort_f64(y: &[f64]) -> Vec<usize> {
    let n = y.len();
    if n == 0 {
        return Vec::new();
    }
    if n < 512 {
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_unstable_by(|&a, &b| y[a].total_cmp(&y[b]));
        return idx;
    }

    let mut src: Vec<(u64, u32)> = Vec::with_capacity(n);
    let mut h0 = [0u32; 2048];
    let mut h1 = [0u32; 2048];
    let mut h2 = [0u32; 2048];
    let mut h3 = [0u32; 2048];
    let mut h4 = [0u32; 2048];
    let mut h5 = [0u32; 512];

    for (i, &yi) in y.iter().enumerate() {
        let k = f64_to_sortable_u64(yi);
        src.push((k, i as u32));
        h0[(k & 0x7FF) as usize] += 1;
        h1[((k >> 11) & 0x7FF) as usize] += 1;
        h2[((k >> 22) & 0x7FF) as usize] += 1;
        h3[((k >> 33) & 0x7FF) as usize] += 1;
        h4[((k >> 44) & 0x7FF) as usize] += 1;
        h5[(k >> 55) as usize] += 1;
    }

    let mut dst: Vec<(u64, u32)> = vec![(0, 0); n];
    let n_u32 = n as u32;

    let passes: [(u32, u64, &mut [u32]); 6] = [
        (0, 0x7FF, &mut h0),
        (11, 0x7FF, &mut h1),
        (22, 0x7FF, &mut h2),
        (33, 0x7FF, &mut h3),
        (44, 0x7FF, &mut h4),
        (55, 0x1FF, &mut h5),
    ];

    for (shift, mask, hist) in passes {
        let mut sum = 0u32;
        let mut single_bucket = false;
        for c in hist.iter_mut() {
            let v = *c;
            if v == n_u32 {
                single_bucket = true;
                break;
            }
            *c = sum;
            sum += v;
        }
        if single_bucket {
            continue;
        }
        for &(k, idx) in &src {
            let b = ((k >> shift) & mask) as usize;
            let pos = hist[b] as usize;
            hist[b] = (pos + 1) as u32;
            unsafe {
                *dst.get_unchecked_mut(pos) = (k, idx);
            }
        }
        std::mem::swap(&mut src, &mut dst);
    }

    src.into_iter().map(|(_, idx)| idx as usize).collect()
}

/// Evaluates the exact weighted empirical quantile `q_tau` on pre-sorted `(y_sorted, w_sorted)`
/// with pre-computed total weight `total_w`, using the standard lower-CDF step definition
/// matching Stata `_pctile` / `rifhdreg` (linear midpoint interpolation when cumulative weight
/// lands exactly on `tau * W`).
pub fn weighted_quantile_sorted(
    y_sorted: &[f64],
    w_sorted: &[f64],
    total_w: f64,
    tau: f64,
) -> f64 {
    let n = y_sorted.len();
    assert!(n > 0 && total_w > 0.0);
    if tau <= 0.0 {
        return y_sorted[0];
    }
    if tau >= 1.0 {
        return y_sorted[n - 1];
    }
    let target = tau * total_w;
    let mut cum = 0.0;
    for i in 0..n {
        cum += w_sorted[i];
        if cum > target {
            return y_sorted[i];
        }
        if (cum - target).abs() <= 1e-12 * total_w {
            if i + 1 < n {
                return 0.5 * (y_sorted[i] + y_sorted[i + 1]);
            } else {
                return y_sorted[i];
            }
        }
    }
    y_sorted[n - 1]
}

/// Computes multiple weighted quantiles in a single pass over pre-sorted `(y_sorted, w_sorted)`.
/// `taus` need not be sorted; returned vector matches `taus` order.
pub fn weighted_quantiles_sorted(
    y_sorted: &[f64],
    w_sorted: &[f64],
    total_w: f64,
    taus: &[f64],
) -> Vec<f64> {
    let n = y_sorted.len();
    let m = taus.len();
    let mut out = vec![0.0; m];
    if n == 0 || m == 0 {
        return out;
    }
    let mut q_order: Vec<usize> = (0..m).collect();
    q_order.sort_by(|&a, &b| taus[a].total_cmp(&taus[b]));

    let mut cum = 0.0;
    let mut idx = 0usize;
    let mut qi = 0usize;

    while qi < m && taus[q_order[qi]] <= 0.0 {
        out[q_order[qi]] = y_sorted[0];
        qi += 1;
    }

    while qi < m {
        let tau = taus[q_order[qi]];
        if tau >= 1.0 {
            out[q_order[qi]] = y_sorted[n - 1];
            qi += 1;
            continue;
        }
        let target = tau * total_w;
        while idx < n && cum + w_sorted[idx] < target - 1e-12 * total_w {
            cum += w_sorted[idx];
            idx += 1;
        }
        if idx >= n {
            out[q_order[qi]] = y_sorted[n - 1];
        } else {
            let next_cum = cum + w_sorted[idx];
            if (next_cum - target).abs() <= 1e-12 * total_w && idx + 1 < n {
                out[q_order[qi]] = 0.5 * (y_sorted[idx] + y_sorted[idx + 1]);
            } else {
                out[q_order[qi]] = y_sorted[idx];
            }
        }
        qi += 1;
    }
    out
}

/// Computes exact tie-averaged weighted percentile ranks in `[0, scale]` (use `scale = 100.0`
/// for Chetty et al. 2014 national percentile ranks, or `scale = 1.0` for empirical CDF).
///
/// For any tied block of identical `y` values with combined weight `W_tie` and preceding
/// cumulative weight `W_below`, every member receives `(W_below + 0.5 * W_tie) / W_total * scale`.
pub fn weighted_mid_ranks(y: &[f64], w: &[f64], scale: f64) -> Vec<f64> {
    let n = y.len();
    assert_eq!(n, w.len());
    if n == 0 {
        return Vec::new();
    }
    let order = argsort_f64(y);
    let total_w: f64 = w.iter().sum();
    assert!(total_w > 0.0, "total weight must be positive");
    let inv_w = scale / total_w;

    let mut ranks = vec![0.0; n];
    let mut cum_w = 0.0;
    let mut i = 0;
    while i < n {
        let val = y[order[i]];
        let mut j = i + 1;
        let mut block_w = w[order[i]];
        while j < n && y[order[j]] == val {
            block_w += w[order[j]];
            j += 1;
        }
        let mid_rank = (cum_w + 0.5 * block_w) * inv_w;
        for &orig_idx in &order[i..j] {
            ranks[orig_idx] = mid_rank;
        }
        cum_w += block_w;
        i = j;
    }
    ranks
}
