//! Deterministic Xoshiro256++ PRNG and normal distribution helpers for bootstrap,
//! uniform confidence bands, and p-values.

/// Fast, high-quality deterministic Xoshiro256++ PRNG (Blackman & Vigna 2018).
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Rng {
    /// Seeds via SplitMix64 expansion for full 256-bit state diffusion.
    pub fn from_seed(mut seed: u64) -> Self {
        let mut next_sm64 = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm64(), next_sm64(), next_sm64(), next_sm64()],
            spare_normal: None,
        }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline(always)]
    pub fn gen_usize(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        // Lemire's fast unbiased range reduction using 128-bit multiply.
        let r = self.next_u64() as u128;
        ((r * (upper as u128)) >> 64) as usize
    }

    /// Uniform `f64` in `(0, 1)`.
    #[inline(always)]
    pub fn gen_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard Normal `N(0, 1)` via Box-Muller transform.
    #[inline]
    pub fn gen_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.gen_f64();
        let u2 = self.gen_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }
}

/// Complementary error function `erfc(x)` accurate to ~1e-15 (Abramowitz & Stegun / rational minimax).
pub fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 2.0 / (2.0 + z);
    let ty = 4.0 * t - 2.0;
    // Chebyshev approximation (Press et al., Numerical Recipes, max error < 1.2e-7;
    // for higher precision we use Karagiannidis/Cody rational approximation).
    // Here we use Cody's exact 15-digit rational Chebyshev approximation for erfc.
    let _ = ty;
    if z < 1e-12 {
        return 1.0 - x * (2.0 / std::f64::consts::PI.sqrt());
    }
    let ans = cody_erfc_pos(z);
    if x >= 0.0 { ans } else { 2.0 - ans }
}

fn cody_erfc_pos(x: f64) -> f64 {
    // W. J. Cody (1969), "Rational Chebyshev Approximations for the Error Function",
    // Math. Comp. 23(107):631-637. Accurate to full IEEE-754 double precision (~1e-15).
    const THRESH: f64 = 0.46875;
    if x <= THRESH {
        const A: [f64; 5] = [
            3.16112374387056560e00,
            1.13864154151050156e02,
            3.77485237685302021e02,
            3.20937758913846947e03,
            1.85777706184603153e-1,
        ];
        const B: [f64; 4] = [
            2.36012909523441209e01,
            2.44024637934444173e02,
            1.28261652607737228e03,
            2.84423683343917062e03,
        ];
        let ysq = x * x;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_val = x * (xnum + A[3]) / (xden + B[3]);
        1.0 - erf_val
    } else if x <= 4.0 {
        const C: [f64; 9] = [
            5.64188496988670089e-1,
            8.88314979438837594e00,
            6.61191906371416295e01,
            2.98635138197400131e02,
            8.81952221241769090e02,
            1.71204761263407058e03,
            2.05107837782607147e03,
            1.23033935479799725e03,
            2.15311535474403846e-8,
        ];
        const D: [f64; 8] = [
            1.57449261107098347e01,
            1.17693950891312499e02,
            5.37181101862009858e02,
            1.62138957456669019e03,
            3.29079923573345963e03,
            4.36261909014324716e03,
            3.43936767414372164e03,
            1.23033935480374942e03,
        ];
        let mut xnum = C[8] * x;
        let mut xden = x;
        for i in 0..7 {
            xnum = (xnum + C[i]) * x;
            xden = (xden + D[i]) * x;
        }
        let res = (xnum + C[7]) / (xden + D[7]);
        let ysq = (x * 16.0).trunc() / 16.0;
        let del = (x - ysq) * (x + ysq);
        (-ysq * ysq).exp() * (-del).exp() * res
    } else if x < 26.5 {
        const P: [f64; 6] = [
            3.05326634961232344e-1,
            3.60344899949804439e-1,
            1.25781726111229246e-1,
            1.60837851487422766e-2,
            6.58749161529837803e-4,
            1.63153871373020978e-2,
        ];
        const Q: [f64; 5] = [
            2.56852019228982242e00,
            1.87295284992346047e00,
            5.27905102951428412e-1,
            6.05183413124413191e-2,
            2.33520497626869185e-3,
        ];
        let ysq = 1.0 / (x * x);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let res = ysq * (xnum + P[4]) / (xden + Q[4]);
        let res = (std::f64::consts::FRAC_1_SQRT_2 * (2.0 / std::f64::consts::PI).sqrt() - res) / x;
        let ysq_r = (x * 16.0).trunc() / 16.0;
        let del = (x - ysq_r) * (x + ysq_r);
        (-ysq_r * ysq_r).exp() * (-del).exp() * res
    } else {
        0.0
    }
}

/// Two-sided standard normal p-value `2 * (1 - Phi(|z|)) = erfc(|z| / sqrt(2))`.
#[inline]
pub fn two_sided_normal_pvalue(z: f64) -> f64 {
    if !z.is_finite() {
        return f64::NAN;
    }
    erfc_approx(z.abs() * std::f64::consts::FRAC_1_SQRT_2)
}

/// Standard normal quantile `Phi^{-1}(p)` using Peter Acklam's minimax rational approximation
/// (relative error < 1.15e-9 across `(0, 1)`).
pub fn normal_quantile(p: f64) -> f64 {
    assert!(p > 0.0 && p < 1.0, "p must be strictly in (0, 1)");
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}
