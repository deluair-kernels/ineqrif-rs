//! Multi-way survey-weighted High-Dimensional Fixed Effects (HDFE) absorption
//! using Symmetric Kaczmarz alternating projections with Conjugate Gradient (CG)
//! acceleration (Correia 2016 `reghdfe` / Gaure 2013 `lfe`), iterative singleton
//! pruning (Correia 2015), Union-Find bipartite connected-component DoF, and
//! parallel multi-column absorption via `std::thread::scope`.

use crate::simd::weighted_dot;
use std::collections::HashMap;

/// Pre-indexed multi-way weighted HDFE projector for fast repeated absorption of `y` and `X`.
#[derive(Clone, Debug)]
pub struct HdfeProjector {
    n_obs: usize,
    w: Vec<f64>,
    /// Compact dense group indices `0..n_levels[d]` per FE dimension `d` (on kept observations).
    dims: Vec<Vec<u32>>,
    /// Number of unique levels in each FE dimension.
    n_levels: Vec<usize>,
    /// Precomputed inverse weight sums `1.0 / sum_{i in level} w_i` per FE dimension.
    inv_level_w: Vec<Vec<f64>>,
    /// Original row indices kept after optional iterative singleton pruning.
    pub kept_indices: Vec<usize>,
    /// Number of singleton observations dropped (0 when `drop_singletons == false`).
    pub n_singletons_dropped: usize,
    /// Exact absorbed degrees of freedom (accounting for connected components in 2-way FE).
    pub df_absorbed: usize,
}

impl HdfeProjector {
    /// Builds an `HdfeProjector` from one or more fixed-effect grouping arrays and positive weights
    /// without dropping singletons.
    pub fn new(fe_dims: &[&[u64]], w: &[f64]) -> Result<Self, String> {
        Self::new_with_options(fe_dims, w, false)
    }

    /// Builds an `HdfeProjector` with optional iterative singleton pruning (`reghdfe` `dropsin`).
    pub fn new_with_options(
        fe_dims: &[&[u64]],
        w: &[f64],
        drop_singletons: bool,
    ) -> Result<Self, String> {
        let n_raw = w.len();
        if n_raw == 0 {
            return Err("empty sample for HDFE projection".into());
        }
        if fe_dims.is_empty() {
            return Ok(Self {
                n_obs: n_raw,
                w: w.to_vec(),
                dims: Vec::new(),
                n_levels: Vec::new(),
                inv_level_w: Vec::new(),
                kept_indices: (0..n_raw).collect(),
                n_singletons_dropped: 0,
                df_absorbed: 0,
            });
        }

        for &raw in fe_dims {
            if raw.len() != n_raw {
                return Err("FE dimension length mismatch with weights".into());
            }
        }

        // First compact each FE dimension on the raw sample so iterative singleton dropping
        // operates on dense `u32` arrays rather than HashMaps.
        let mut raw_compact: Vec<Vec<u32>> = Vec::with_capacity(fe_dims.len());
        let mut raw_levels: Vec<usize> = Vec::with_capacity(fe_dims.len());
        for &raw in fe_dims {
            let mut map: HashMap<u64, u32> = HashMap::new();
            let mut compact = Vec::with_capacity(n_raw);
            for &id in raw {
                let next_id = map.len() as u32;
                let idx = *map.entry(id).or_insert(next_id);
                compact.push(idx);
            }
            raw_levels.push(map.len());
            raw_compact.push(compact);
        }

        let mut kept_indices: Vec<usize> = (0..n_raw).collect();
        let mut n_singletons_dropped = 0usize;

        if drop_singletons {
            let mut active = vec![true; n_raw];
            let mut counts: Vec<Vec<u32>> = raw_levels.iter().map(|&l| vec![0u32; l]).collect();
            loop {
                let mut changed = false;
                for d in 0..fe_dims.len() {
                    let cnt = &mut counts[d];
                    cnt.fill(0);
                    let col = &raw_compact[d];
                    for i in 0..n_raw {
                        if active[i] {
                            cnt[col[i] as usize] += 1;
                        }
                    }
                    for i in 0..n_raw {
                        if active[i] && cnt[col[i] as usize] <= 1 {
                            active[i] = false;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            kept_indices.clear();
            for (i, &keep) in active.iter().enumerate() {
                if keep {
                    kept_indices.push(i);
                }
            }
            n_singletons_dropped = n_raw - kept_indices.len();
            if kept_indices.is_empty() {
                return Err("all observations were dropped as FE singletons".into());
            }
        }

        let n = kept_indices.len();
        let w_kept: Vec<f64> = if n_singletons_dropped == 0 {
            w.to_vec()
        } else {
            kept_indices.iter().map(|&i| w[i]).collect()
        };

        // Re-compact active levels tightly on the kept sample.
        let mut dims = Vec::with_capacity(fe_dims.len());
        let mut n_levels = Vec::with_capacity(fe_dims.len());
        let mut inv_level_w = Vec::with_capacity(fe_dims.len());

        for d in 0..fe_dims.len() {
            let compact = if n_singletons_dropped == 0 {
                std::mem::take(&mut raw_compact[d])
            } else {
                let mut remap = vec![u32::MAX; raw_levels[d]];
                let mut next_id = 0u32;
                let mut c = Vec::with_capacity(n);
                let src = &raw_compact[d];
                for &orig_i in &kept_indices {
                    let old = src[orig_i] as usize;
                    let mapped = remap[old];
                    let id = if mapped == u32::MAX {
                        let id = next_id;
                        remap[old] = id;
                        next_id += 1;
                        id
                    } else {
                        mapped
                    };
                    c.push(id);
                }
                c
            };
            let l_cnt = if n_singletons_dropped == 0 {
                raw_levels[d]
            } else {
                compact.iter().copied().max().map_or(0, |m| m as usize + 1)
            };
            let mut lw = vec![0.0; l_cnt];
            for i in 0..n {
                lw[compact[i] as usize] += w_kept[i];
            }
            let inv_lw: Vec<f64> = lw
                .into_iter()
                .map(|s| if s > 0.0 { 1.0 / s } else { 0.0 })
                .collect();
            dims.push(compact);
            n_levels.push(l_cnt);
            inv_level_w.push(inv_lw);
        }

        // Exact absorbed degrees of freedom:
        // K = 1: L_0
        // K = 2: L_0 + L_1 - connected_components(FE_0, FE_1) (exact bipartite graph rank!)
        // K >= 3: exact rank of first 2 dims + sum_{d >= 2} (L_d - 1)
        let df_absorbed = if dims.len() == 1 {
            n_levels[0]
        } else {
            let comps = count_bipartite_components(&dims[0], n_levels[0], &dims[1], n_levels[1]);
            let mut df = n_levels[0] + n_levels[1] - comps;
            for &lk in &n_levels[2..] {
                df += lk.saturating_sub(1);
            }
            df
        };

        Ok(Self {
            n_obs: n,
            w: w_kept,
            dims,
            n_levels,
            inv_level_w,
            kept_indices,
            n_singletons_dropped,
            df_absorbed,
        })
    }

    #[inline]
    pub fn num_dims(&self) -> usize {
        self.dims.len()
    }

    #[inline]
    pub fn n_obs(&self) -> usize {
        self.n_obs
    }

    /// Computes absorbed degrees of freedom for cluster-robust CR1 inference, excluding
    /// fixed-effect dimensions nested within `clusters` (matching Stata `reghdfe` and
    /// R `fixest` `fixef.K = "nested"` / Cameron & Miller 2015).
    pub fn df_absorbed_for_cluster(&self, clusters: &[u64]) -> usize {
        if self.dims.is_empty() || clusters.len() != self.n_obs {
            return self.df_absorbed;
        }
        let mut nested_levels = 0usize;
        let mut any_nested = false;
        for d in 0..self.dims.len() {
            let l_cnt = self.n_levels[d];
            let mut seen_cl = vec![u64::MAX; l_cnt];
            let mut is_nested = true;
            let idx = &self.dims[d];
            for i in 0..self.n_obs {
                let g = idx[i] as usize;
                let c = clusters[i];
                let prev = seen_cl[g];
                if prev == u64::MAX {
                    seen_cl[g] = c;
                } else if prev != c {
                    is_nested = false;
                    break;
                }
            }
            if is_nested {
                any_nested = true;
                nested_levels += l_cnt;
            }
        }
        if any_nested {
            // Subtract nested FE levels, retaining 1 DoF for the absorbed grand constant
            // (matching reghdfe `N - (K + df_a + 1)` and fixest `fixef.K = "nested"`).
            self.df_absorbed.saturating_sub(nested_levels) + 1
        } else {
            self.df_absorbed
        }
    }

    /// Demeans `buf` in-place along single FE dimension `d`.
    #[inline]
    fn demean_dim(&self, d: usize, buf: &mut [f64], scratch: &mut [f64]) {
        let levels = self.n_levels[d];
        let sums = &mut scratch[..levels];
        sums.fill(0.0);
        let idx = &self.dims[d];
        let w = &self.w;
        let n = self.n_obs;
        // SAFETY: `idx[i] < levels` and `n == buf.len() == w.len() == idx.len()` by construction.
        unsafe {
            for i in 0..n {
                let g = *idx.get_unchecked(i) as usize;
                *sums.get_unchecked_mut(g) += *w.get_unchecked(i) * *buf.get_unchecked(i);
            }
            let inv_lw = &self.inv_level_w[d];
            for g in 0..levels {
                *sums.get_unchecked_mut(g) *= *inv_lw.get_unchecked(g);
            }
            for i in 0..n {
                let g = *idx.get_unchecked(i) as usize;
                *buf.get_unchecked_mut(i) -= *sums.get_unchecked(g);
            }
        }
    }

    /// Applies the Symmetric Kaczmarz projection `P(v) = P_0 P_1 ... P_{K-1} ... P_1 P_0 v`.
    /// `P` is self-adjoint and positive semi-definite in the weighted inner product `<u, v>_W`.
    fn apply_sym_kaczmarz(&self, v: &[f64], out: &mut [f64], scratch: &mut [f64]) {
        out.copy_from_slice(v);
        let k = self.dims.len();
        for d in 0..k {
            self.demean_dim(d, out, scratch);
        }
        if k > 1 {
            for d in (0..k - 1).rev() {
                self.demean_dim(d, out, scratch);
            }
        }
    }

    /// Absorbs all fixed effects from `y`, returning the orthogonalized residual `y_perp`
    /// and number of CG iterations performed.
    pub fn absorb(&self, y: &[f64], tol: f64, max_iter: usize) -> (Vec<f64>, usize) {
        assert_eq!(y.len(), self.n_obs);
        let k = self.dims.len();
        if k == 0 {
            return (y.to_vec(), 0);
        }

        let max_levels = self.n_levels.iter().copied().max().unwrap_or(0);
        let mut scratch = vec![0.0; max_levels];

        if k == 1 {
            let mut out = y.to_vec();
            self.demean_dim(0, &mut out, &mut scratch);
            return (out, 1);
        }

        let n = self.n_obs;
        let w = &self.w;
        let y_norm_sq = weighted_dot(w, y, y);
        if y_norm_sq <= 1e-30 {
            return (vec![0.0; n], 0);
        }
        let target_rho = (tol * tol) * y_norm_sq;

        let mut py = vec![0.0; n];
        self.apply_sym_kaczmarz(y, &mut py, &mut scratch);

        let mut r = vec![0.0; n];
        for i in 0..n {
            r[i] = y[i] - py[i];
        }
        let mut rho = weighted_dot(w, &r, &r);
        if rho <= target_rho {
            return (py, 1);
        }

        let mut u = vec![0.0; n];
        let mut d = r.clone();
        let mut pd = vec![0.0; n];
        let mut q = vec![0.0; n];
        let mut iters = 0usize;

        for iter in 1..=max_iter {
            iters = iter;
            self.apply_sym_kaczmarz(&d, &mut pd, &mut scratch);
            for i in 0..n {
                q[i] = d[i] - pd[i];
            }
            let dq = weighted_dot(w, &d, &q);
            if dq <= 1e-30 {
                break;
            }
            let alpha = rho / dq;
            for i in 0..n {
                u[i] += alpha * d[i];
                r[i] -= alpha * q[i];
            }
            let rho_new = weighted_dot(w, &r, &r);
            if rho_new <= target_rho {
                break;
            }
            let beta = rho_new / rho;
            for i in 0..n {
                d[i] = r[i] + beta * d[i];
            }
            rho = rho_new;
        }

        let mut y_perp = vec![0.0; n];
        for i in 0..n {
            y_perp[i] = y[i] - u[i];
        }
        let mut polished = vec![0.0; n];
        self.apply_sym_kaczmarz(&y_perp, &mut polished, &mut scratch);
        (polished, iters)
    }

    /// Absorbs all fixed effects from multiple columns concurrently using `std::thread::scope`.
    pub fn absorb_batch(&self, cols: &[&[f64]], tol: f64, max_iter: usize) -> Vec<(Vec<f64>, usize)> {
        if cols.len() <= 1 || self.n_obs < 4_096 {
            return cols.iter().map(|c| self.absorb(c, tol, max_iter)).collect();
        }
        let avail = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
            .min(8);
        if avail <= 1 {
            return cols.iter().map(|c| self.absorb(c, tol, max_iter)).collect();
        }
        let n_workers = avail.min(cols.len());
        let chunk = (cols.len() + n_workers - 1) / n_workers;
        let parts: Vec<Vec<(Vec<f64>, usize)>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_workers);
            for w_idx in 0..n_workers {
                let lo = w_idx * chunk;
                let hi = ((w_idx + 1) * chunk).min(cols.len());
                if lo >= hi {
                    continue;
                }
                let slice = &cols[lo..hi];
                handles.push(s.spawn(move || {
                    slice
                        .iter()
                        .map(|c| self.absorb(c, tol, max_iter))
                        .collect::<Vec<_>>()
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut out = Vec::with_capacity(cols.len());
        for p in parts {
            out.extend(p);
        }
        out
    }
}

/// Counts connected components in the bipartite graph of two FE dimensions via Union-Find.
fn count_bipartite_components(dim0: &[u32], l0: usize, dim1: &[u32], l1: usize) -> usize {
    let total = l0 + l1;
    let mut parent: Vec<usize> = (0..total).collect();
    let mut rank = vec![0u8; total];

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    for i in 0..dim0.len() {
        let a = find(&mut parent, dim0[i] as usize);
        let b = find(&mut parent, l0 + dim1[i] as usize);
        if a != b {
            if rank[a] < rank[b] {
                parent[a] = b;
            } else if rank[a] > rank[b] {
                parent[b] = a;
            } else {
                parent[b] = a;
                rank[a] += 1;
            }
        }
    }

    let mut roots = 0usize;
    for i in 0..total {
        if parent[i] == i {
            roots += 1;
        }
    }
    roots
}
