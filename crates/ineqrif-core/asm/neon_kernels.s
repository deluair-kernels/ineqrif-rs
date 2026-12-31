// ARM64 + NEON hot-loop kernels for ineqrif-core.
// Uses only caller-saved SIMD registers (v0-v7, v16-v31) so zero stack spills occur.

#if defined(__APPLE__)
#define SYM(name) _##name
#else
#define SYM(name) name
#endif

.text
.align 4

// ---------------------------------------------------------------------------
// double ineqrif_neon_weighted_dot(const double *w, const double *x,
//                                  const double *y, size_t n)
// Computes sum_{i=0}^{n-1} w[i] * x[i] * y[i] using 4x-unrolled NEON (8 f64/iter).
// x0 = w, x1 = x, x2 = y, x3 = n
// ---------------------------------------------------------------------------
.globl SYM(ineqrif_neon_weighted_dot)
SYM(ineqrif_neon_weighted_dot):
    movi    v16.2d, #0
    movi    v17.2d, #0
    movi    v18.2d, #0
    movi    v19.2d, #0

    cmp     x3, #8
    b.lo    .Ldot_tail2

.Ldot_loop8:
    ldp     q0, q1, [x0], #32       // w[0..4]
    ldp     q2, q3, [x1], #32       // x[0..4]
    ldp     q4, q5, [x2], #32       // y[0..4]
    fmul    v6.2d, v0.2d, v2.2d
    fmul    v7.2d, v1.2d, v3.2d
    fmla    v16.2d, v6.2d, v4.2d
    fmla    v17.2d, v7.2d, v5.2d

    ldp     q0, q1, [x0], #32       // w[4..8]
    ldp     q2, q3, [x1], #32       // x[4..8]
    ldp     q4, q5, [x2], #32       // y[4..8]
    fmul    v6.2d, v0.2d, v2.2d
    fmul    v7.2d, v1.2d, v3.2d
    fmla    v18.2d, v6.2d, v4.2d
    fmla    v19.2d, v7.2d, v5.2d

    sub     x3, x3, #8
    cmp     x3, #8
    b.hs    .Ldot_loop8

.Ldot_tail2:
    fadd    v16.2d, v16.2d, v17.2d
    fadd    v18.2d, v18.2d, v19.2d
    fadd    v16.2d, v16.2d, v18.2d

    cmp     x3, #2
    b.lo    .Ldot_tail1

.Ldot_loop2:
    ldr     q0, [x0], #16
    ldr     q2, [x1], #16
    ldr     q4, [x2], #16
    fmul    v6.2d, v0.2d, v2.2d
    fmla    v16.2d, v6.2d, v4.2d
    sub     x3, x3, #2
    cmp     x3, #2
    b.hs    .Ldot_loop2

.Ldot_tail1:
    faddp   d0, v16.2d
    cbz     x3, .Ldot_done
    ldr     d1, [x0]
    ldr     d2, [x1]
    ldr     d3, [x2]
    fmul    d1, d1, d2
    fmadd   d0, d1, d3, d0

.Ldot_done:
    ret

// ---------------------------------------------------------------------------
// void ineqrif_neon_weighted_moments(const double *y, const double *w,
//                                    size_t n, double *out_3)
// out_3[0] = sum(w), out_3[1] = sum(w*y), out_3[2] = sum(w*y*y)
// x0 = y, x1 = w, x2 = n, x3 = out_3
// ---------------------------------------------------------------------------
.align 4
.globl SYM(ineqrif_neon_weighted_moments)
SYM(ineqrif_neon_weighted_moments):
    movi    v16.2d, #0      // sum_w a
    movi    v17.2d, #0      // sum_w b
    movi    v18.2d, #0      // sum_wy a
    movi    v19.2d, #0      // sum_wy b
    movi    v20.2d, #0      // sum_wyy a
    movi    v21.2d, #0      // sum_wyy b

    cmp     x2, #4
    b.lo    .Lmom_tail2

.Lmom_loop4:
    ldp     q0, q1, [x0], #32       // y[0..2], y[2..4]
    ldp     q2, q3, [x1], #32       // w[0..2], w[2..4]

    fadd    v16.2d, v16.2d, v2.2d
    fadd    v17.2d, v17.2d, v3.2d

    fmul    v4.2d, v2.2d, v0.2d     // wy0
    fmul    v5.2d, v3.2d, v1.2d     // wy1
    fadd    v18.2d, v18.2d, v4.2d
    fadd    v19.2d, v19.2d, v5.2d

    fmla    v20.2d, v4.2d, v0.2d    // wy0 * y0
    fmla    v21.2d, v5.2d, v1.2d    // wy1 * y1

    sub     x2, x2, #4
    cmp     x2, #4
    b.hs    .Lmom_loop4

.Lmom_tail2:
    fadd    v16.2d, v16.2d, v17.2d
    fadd    v18.2d, v18.2d, v19.2d
    fadd    v20.2d, v20.2d, v21.2d

    cmp     x2, #2
    b.lo    .Lmom_tail1

.Lmom_loop2:
    ldr     q0, [x0], #16
    ldr     q2, [x1], #16
    fadd    v16.2d, v16.2d, v2.2d
    fmul    v4.2d, v2.2d, v0.2d
    fadd    v18.2d, v18.2d, v4.2d
    fmla    v20.2d, v4.2d, v0.2d
    sub     x2, x2, #2
    cmp     x2, #2
    b.hs    .Lmom_loop2

.Lmom_tail1:
    faddp   d16, v16.2d
    faddp   d18, v18.2d
    faddp   d20, v20.2d
    cbz     x2, .Lmom_store
    ldr     d0, [x0]
    ldr     d2, [x1]
    fadd    d16, d16, d2
    fmul    d4, d2, d0
    fadd    d18, d18, d4
    fmadd   d20, d4, d0, d20

.Lmom_store:
    str     d16, [x3]
    str     d18, [x3, #8]
    str     d20, [x3, #16]
    ret

// ---------------------------------------------------------------------------
// void ineqrif_neon_weighted_rank_stats(const double *x, const double *y,
//                                       const double *w, size_t n, double *out_6)
// Computes [sum_w, sum_wx, sum_wy, sum_wxx, sum_wxy, sum_wyy] in one pass.
// x0 = x, x1 = y, x2 = w, x3 = n, x4 = out_6
// ---------------------------------------------------------------------------
.align 4
.globl SYM(ineqrif_neon_weighted_rank_stats)
SYM(ineqrif_neon_weighted_rank_stats):
    movi    v16.2d, #0      // sum_w  a
    movi    v17.2d, #0      // sum_w  b
    movi    v18.2d, #0      // sum_wx a
    movi    v19.2d, #0      // sum_wx b
    movi    v20.2d, #0      // sum_wy a
    movi    v21.2d, #0      // sum_wy b
    movi    v22.2d, #0      // sum_wxx a
    movi    v23.2d, #0      // sum_wxx b
    movi    v24.2d, #0      // sum_wxy a
    movi    v25.2d, #0      // sum_wxy b
    movi    v26.2d, #0      // sum_wyy a
    movi    v27.2d, #0      // sum_wyy b

    cmp     x3, #4
    b.lo    .Lrk_tail2

.Lrk_loop4:
    ldp     q0, q1, [x0], #32       // x0, x1
    ldp     q2, q3, [x1], #32       // y0, y1
    ldp     q4, q5, [x2], #32       // w0, w1

    fadd    v16.2d, v16.2d, v4.2d
    fadd    v17.2d, v17.2d, v5.2d

    fmul    v6.2d, v4.2d, v0.2d     // wx0
    fmul    v7.2d, v5.2d, v1.2d     // wx1
    fadd    v18.2d, v18.2d, v6.2d
    fadd    v19.2d, v19.2d, v7.2d

    fmla    v22.2d, v6.2d, v0.2d    // wxx0
    fmla    v23.2d, v7.2d, v1.2d    // wxx1
    fmla    v24.2d, v6.2d, v2.2d    // wxy0
    fmla    v25.2d, v7.2d, v3.2d    // wxy1

    fmul    v6.2d, v4.2d, v2.2d     // wy0
    fmul    v7.2d, v5.2d, v3.2d     // wy1
    fadd    v20.2d, v20.2d, v6.2d
    fadd    v21.2d, v21.2d, v7.2d
    fmla    v26.2d, v6.2d, v2.2d    // wyy0
    fmla    v27.2d, v7.2d, v3.2d    // wyy1

    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    .Lrk_loop4

.Lrk_tail2:
    fadd    v16.2d, v16.2d, v17.2d
    fadd    v18.2d, v18.2d, v19.2d
    fadd    v20.2d, v20.2d, v21.2d
    fadd    v22.2d, v22.2d, v23.2d
    fadd    v24.2d, v24.2d, v25.2d
    fadd    v26.2d, v26.2d, v27.2d

    cmp     x3, #2
    b.lo    .Lrk_tail1

.Lrk_loop2:
    ldr     q0, [x0], #16
    ldr     q2, [x1], #16
    ldr     q4, [x2], #16
    fadd    v16.2d, v16.2d, v4.2d
    fmul    v6.2d, v4.2d, v0.2d
    fadd    v18.2d, v18.2d, v6.2d
    fmla    v22.2d, v6.2d, v0.2d
    fmla    v24.2d, v6.2d, v2.2d
    fmul    v7.2d, v4.2d, v2.2d
    fadd    v20.2d, v20.2d, v7.2d
    fmla    v26.2d, v7.2d, v2.2d
    sub     x3, x3, #2
    cmp     x3, #2
    b.hs    .Lrk_loop2

.Lrk_tail1:
    faddp   d16, v16.2d
    faddp   d18, v18.2d
    faddp   d20, v20.2d
    faddp   d22, v22.2d
    faddp   d24, v24.2d
    faddp   d26, v26.2d
    cbz     x3, .Lrk_store
    ldr     d0, [x0]
    ldr     d2, [x1]
    ldr     d4, [x2]
    fadd    d16, d16, d4
    fmul    d6, d4, d0
    fadd    d18, d18, d6
    fmadd   d22, d6, d0, d22
    fmadd   d24, d6, d2, d24
    fmul    d7, d4, d2
    fadd    d20, d20, d7
    fmadd   d26, d7, d2, d26

.Lrk_store:
    str     d16, [x4]
    str     d18, [x4, #8]
    str     d20, [x4, #16]
    str     d22, [x4, #24]
    str     d24, [x4, #32]
    str     d26, [x4, #40]
    ret

// ---------------------------------------------------------------------------
// void ineqrif_neon_gini_core(const double *y_sorted, const double *w_sorted,
//                             size_t n, double *out_3)
// Single-pass fused scan over sorted (y, w):
//   out_3[0] = W = sum(w_i)
//   out_3[1] = sum_wy = sum(w_i * y_i)
//   out_3[2] = sum_wy_cum = sum(w_i * y_i * (cum_w_before_i + 0.5 * w_i))
// x0 = y_sorted, x1 = w_sorted, x2 = n, x3 = out_3
// ---------------------------------------------------------------------------
.align 4
.globl SYM(ineqrif_neon_gini_core)
SYM(ineqrif_neon_gini_core):
    fmov    d16, xzr        // cum_w (also W)
    fmov    d17, xzr        // sum_wy acc 0
    fmov    d18, xzr        // sum_wy acc 1
    fmov    d19, xzr        // sum_wy_cum acc 0
    fmov    d20, xzr        // sum_wy_cum acc 1
    fmov    d21, #0.5       // constant 0.5

    cmp     x2, #4
    b.lo    .Lgini_tail1

.Lgini_loop4:
    ldp     d0, d1, [x0], #16       // y0, y1
    ldp     d4, d5, [x1], #16       // w0, w1
    ldp     d2, d3, [x0], #16       // y2, y3
    ldp     d6, d7, [x1], #16       // w2, w3

    // Element 0
    fmul    d22, d4, d0             // wy0
    fmadd   d23, d21, d4, d16       // mid0 = cum_w + 0.5 * w0
    fadd    d16, d16, d4            // cum_w += w0
    fadd    d17, d17, d22
    fmadd   d19, d22, d23, d19

    // Element 1
    fmul    d24, d5, d1             // wy1
    fmadd   d25, d21, d5, d16       // mid1 = cum_w + 0.5 * w1
    fadd    d16, d16, d5            // cum_w += w1
    fadd    d18, d18, d24
    fmadd   d20, d24, d25, d20

    // Element 2
    fmul    d22, d6, d2             // wy2
    fmadd   d23, d21, d6, d16       // mid2 = cum_w + 0.5 * w2
    fadd    d16, d16, d6            // cum_w += w2
    fadd    d17, d17, d22
    fmadd   d19, d22, d23, d19

    // Element 3
    fmul    d24, d7, d3             // wy3
    fmadd   d25, d21, d7, d16       // mid3 = cum_w + 0.5 * w3
    fadd    d16, d16, d7            // cum_w += w3
    fadd    d18, d18, d24
    fmadd   d20, d24, d25, d20

    sub     x2, x2, #4
    cmp     x2, #4
    b.hs    .Lgini_loop4

.Lgini_tail1:
    fadd    d17, d17, d18
    fadd    d19, d19, d20
    cbz     x2, .Lgini_store

.Lgini_loop1:
    ldr     d0, [x0], #8
    ldr     d4, [x1], #8
    fmul    d22, d4, d0
    fmadd   d23, d21, d4, d16
    fadd    d16, d16, d4
    fadd    d17, d17, d22
    fmadd   d19, d22, d23, d19
    subs    x2, x2, #1
    b.ne    .Lgini_loop1

.Lgini_store:
    str     d16, [x3]
    str     d17, [x3, #8]
    str     d19, [x3, #16]
    ret
