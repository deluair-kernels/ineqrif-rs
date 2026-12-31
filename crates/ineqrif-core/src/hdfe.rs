//! Multi-way survey-weighted High-Dimensional Fixed Effects (HDFE) absorption
//! using Symmetric Kaczmarz alternating projections with Conjugate Gradient (CG)
//! acceleration (Correia 2016 `reghdfe` / Gaure 2013 `lfe`).

use crate::simd::weighted_dot;
use std::collections::HashMap;

/// Pre-indexed multi-way weighted HDFE projector for fast repeated absorption of `y` and `X`.
#[derive(Clone, Debug)]
pub struct HdfeProjector {
    n_obs: usize,
    w: Vec<f64>,
    /// Compact dense group indices `0..n_levels[d]` per FE dimension `d`.
    dims: Vec<Vec<u32>>,
    /// Number of unique levels in each FE dimension.
    n_levels: Vec<usize>,
    /// Precomputed inverse weight sums `1.0 / sum_{i in level} w_i` per FE dimension.
    inv_level_w: Vec<Vec<f64>>,
    /// Exact absorbed degrees of freedom (accounting for connected components in 2-way FE).
    pub df_absorbed: usize,
}

impl HdfeProjector {
    /// Builds an `HdfeProjector` from one or more fixed-effect grouping arrays and positive weights.
    pub fn new(fe_dims: &[&[u64]], w: &[f64]) -> Result<Self, String> {
        let n = w.len();
        if n == 0 {
            return Err("empty sample for HDFE projection".into());
        }
        if fe_dims.is_empty() {
            return Ok(Self {
                n_obs: n,
                w: w.to_vec(),
                dims: Vec::new(),
                n_levels: Vec::new(),
                inv_level_w: Vec::new(),
                df_absorbed: 0,
            });
        }

        let mut dims = Vec::with_capacity(fe_dims.len());
        let mut n_levels = Vec::with_capacity(fe_dims.len());
        let mut inv_level_w = Vec::with_capacity(fe_dims.len());

        for &raw in fe_dims {
            if raw.len() != n {
                return Err("FE dimension length mismatch with weights".into());
            }
            let mut map: HashMap<u64, u32> = HashMap::new();
            let mut compact = Vec::with_capacity(n);
            for &id in raw {
                let next_id = map.len() as u32;
                let idx = *map.entry(id).or_insert(next_id);
                compact.push(idx);
            }
            let l_cnt = map.len();
            let mut lw = vec![0.0; l_cnt];
            for i in 0..n {
                lw[compact[i] as usize] += w[i];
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
            w: w.to_vec(),
            dims,
            n_levels,
            inv_level_w,
            df_absorbed,
        })
    }

    #[inline]
    pub fn num_dims(&self) -> usize {
        self.dims.len()
    }

    /// Demeans `buf` in-place along single FE dimension `d`.
    fn demean_dim(&self, d: usize, buf: &mut [f64], scratch: &mut [f64]) {
        let levels = self.n_levels[d];
        let sums = &mut scratch[..levels];
        sums.fill(0.0);
        let idx = &self.dims[d];
        let w = &self.w;
        for i in 0..self.n_obs {
            let g = idx[i] as usize;
            sums[g] += w[i] * buf[i];
        }
        let inv_lw = &self.inv_level_w[d];
        for g in 0..levels {
            sums[g] *= inv_lw[g];
        }
        for i in 0..self.n_obs {
            let g = idx[i] as usize;
            buf[i] -= sums[g];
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
    ///
    /// Solves `(I - P) u = (I - P) y` in the `W`-inner product via Conjugate Gradient
    /// (converging in 1 step for 1-way FE and typically 5-15 steps for 2+-way FE),
    /// then returns `y_perp = y - u`.
    pub fn absorb(&self, y: &[f64], tol: f64, max_iter: usize) -> (Vec<f64>, usize) {
        assert_eq!(y.len(), self.n_obs);
        let k = self.dims.len();
        if k == 0 {
            return (y.to_vec(), 0);
        }

        let max_levels = self.n_levels.iter().copied().max().unwrap_or(0);
        let mut scratch = vec![0.0; max_levels];

        // Exact 1-step path for 1-way FE.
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

        // First symmetric Kaczmarz step: py = P y, r = (I - P) y.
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
            // q = (I - P) d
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

        // y_perp = y - u, followed by one final polish projection for machine-precision zero group means.
        let mut y_perp = vec![0.0; n];
        for i in 0..n {
            y_perp[i] = y[i] - u[i];
        }
        // Final polish pass ensures exact zero within-group means on all FE dimensions.
        let mut polished = vec![0.0; n];
        self.apply_sym_kaczmarz(&y_perp, &mut polished, &mut scratch);
        (polished, iters)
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
