/* Numbers solver of CatMAP in C, with MPFR. Built and called by c_backend.py.
 *
 * This is catmap.solvers.solver_base.NewtonRootNumbers (Newton steps from an LU
 * solve, with step halving) operation by operation: every intermediate has the
 * same precision and is rounded the same way as in mpmath, and sums are exact
 * and rounded once, so the results are the same to the last digit. Change the
 * Python and the C version together; tests/test_c_backend.py compares them.
 *
 * The rate equations of a model are not in this file. They arrive as a list of
 * instructions on the registers w (inputs, constants, temporaries), recorded by
 * c_backend.py from the generated Python functions.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpfr.h>
#define R MPFR_RNDN
typedef struct { int op, d, a, b, c, e; } instr;
enum { ADD, SUB, MUL, DIV, NEG, EXP, SQRT, MULSI, POWSI, SEL_LE, SEL_LT, SEL_EQ, SET };

typedef struct {
  int nw, nin, n, ns, expo, damp; mpfr_prec_t P;
  mpfr_t *w; int *fidx, *jidx; int *site; mpfr_t *tot;
  instr *tres, *tjac; int ntres, ntjac;
  int th0;                                   /* first theta register */
  mpfr_t *x0, *x1, *th, *D, *A, *b, *t2, *S, *S2, *xq, *Jx;
  mpfr_t f0, fn, l, q1, q2, q3, h1, h2, h3, tol, resid;
  mpfr_ptr *ptr; char *buf; size_t cap;
} ctx;

static mpfr_t *arr(int n, mpfr_prec_t p) {
  mpfr_t *a = malloc(sizeof(mpfr_t) * (n ? n : 1));
  for (int i = 0; i < n; i++) { mpfr_init2(a[i], p); mpfr_set_zero(a[i], 1); }
  return a;
}
/* registers with their own precision: 53 bits where Python computes with floats */
static mpfr_t *registers(int n, const int *bits) {
  mpfr_t *a = malloc(sizeof(mpfr_t) * (n ? n : 1));
  for (int i = 0; i < n; i++) { mpfr_init2(a[i], bits[i]); mpfr_set_zero(a[i], 1); }
  return a;
}
static void run_tape(instr *t, int n, mpfr_t *w) {
  for (; n--; t++) switch (t->op) {
    case ADD: mpfr_add(w[t->d], w[t->a], w[t->b], R); break;
    case SUB: mpfr_sub(w[t->d], w[t->a], w[t->b], R); break;
    case MUL: mpfr_mul(w[t->d], w[t->a], w[t->b], R); break;
    case DIV: mpfr_div(w[t->d], w[t->a], w[t->b], R); break;
    case NEG: mpfr_neg(w[t->d], w[t->a], R); break;
    case EXP: mpfr_exp(w[t->d], w[t->a], R); break;
    case SQRT: mpfr_sqrt(w[t->d], w[t->a], R); break;
    case MULSI: mpfr_mul_si(w[t->d], w[t->a], t->b, R); break;
    case POWSI: mpfr_pow_si(w[t->d], w[t->a], t->b, R); break;
    case SEL_LE: mpfr_set(w[t->d], mpfr_lessequal_p(w[t->a], w[t->b]) ? w[t->c] : w[t->e], R); break;
    case SEL_LT: mpfr_set(w[t->d], mpfr_less_p(w[t->a], w[t->b]) ? w[t->c] : w[t->e], R); break;
    case SEL_EQ: mpfr_set(w[t->d], mpfr_equal_p(w[t->a], w[t->b]) ? w[t->c] : w[t->e], R); break;
    case SET: mpfr_set(w[t->d], w[t->a], R); break;
  }
}
static const char *rd(mpfr_t *v, int n, const char *s) {
  char *e; for (int i = 0; i < n; i++) { mpfr_strtofr(v[i], s, &e, 16, R); s = e; } return s;
}
/* bits: precision of each register; fidx, jidx: registers of the residual and the Jacobian (-1: zero entry);
 * site: site index of each species, the free site last on its site;
 * consts: values of the registers after the nin inputs */
ctx *cm_new(int prec, const int *bits, int nw, int nin, int nconst, const char *consts, int th0, int n, int ns,
            int *fidx, int *jidx, int *site, const char *tot, int expo, int damp,
            instr *tres, int ntres, instr *tjac, int ntjac) {
  ctx *c = calloc(1, sizeof *c);
  c->P = prec; c->nw = nw; c->nin = nin; c->n = n; c->ns = ns; c->expo = expo; c->damp = damp; c->th0 = th0;
  c->w = registers(nw, bits); rd(c->w + nin, nconst, consts);
#define DUP(dst, src, m, T) c->dst = malloc((m) * sizeof(T) + 1); memcpy(c->dst, src, (m) * sizeof(T))
  DUP(fidx, fidx, n, int); DUP(jidx, jidx, n * n, int); DUP(site, site, n, int);
  DUP(tres, tres, ntres, instr); DUP(tjac, tjac, ntjac, instr);
  c->ntres = ntres; c->ntjac = ntjac;
  c->tot = arr(ns, prec); rd(c->tot, ns, tot);
  c->x0 = arr(n, prec); c->x1 = arr(n, prec); c->th = arr(n, prec); c->xq = arr(n, prec);
  c->D = arr(n * n, prec); c->Jx = arr(n * n, prec); c->S = arr(ns, prec); c->S2 = arr(ns, prec);
  c->A = arr(n * n, prec + 10); c->b = arr(n, prec + 10); c->t2 = arr(n, 2 * prec);
  mpfr_inits2(prec, c->f0, c->fn, c->l, c->q1, c->q2, c->q3, c->tol, c->resid, (mpfr_ptr)0);
  mpfr_inits2(prec + 10, c->h1, c->h2, c->h3, (mpfr_ptr)0);
  c->ptr = malloc(sizeof(mpfr_ptr) * (n + 1)); c->cap = (size_t)(2 * n + 1) * (prec / 4 + 64); c->buf = malloc(c->cap);
  return c;
}
static void theta_of(ctx *c, mpfr_t *x) {           /* change_x_to_theta */
  int n = c->n;
  for (int i = 0; i < n; i++) c->expo ? mpfr_exp(c->xq[i], x[i], R) : mpfr_sqr(c->xq[i], x[i], R);
  for (int s = 0; s < c->ns; s++) {
    int m = 0; for (int i = 0; i < n; i++) if (c->site[i] == s) c->ptr[m++] = c->xq[i];
    mpfr_sum(c->S[s], c->ptr, m, R);
  }
  for (int i = 0; i < n; i++) {
    mpfr_div(c->th[i], c->xq[i], c->S[c->site[i]], R); mpfr_mul(c->th[i], c->th[i], c->tot[c->site[i]], R);
  }
}
static void residual(ctx *c) {
  for (int i = 0; i < c->n; i++) mpfr_set(c->w[c->th0 + i], c->th[i], R);
  run_tape(c->tres, c->ntres, c->w);
}
#define F(i) c->w[c->fidx[i]]
static void sqnorm(ctx *c, mpfr_t r) {              /* mp.norm(fx, 2)**2 */
  for (int i = 0; i < c->n; i++) { mpfr_sqr(c->t2[i], F(i), R); c->ptr[i] = c->t2[i]; }
  mpfr_sum(r, c->ptr, c->n, R); mpfr_sqrt(r, r, R); mpfr_sqr(r, r, R);
}
static void infnorm(ctx *c, mpfr_t r) {
  mpfr_abs(r, F(0), R);
  for (int i = 1; i < c->n; i++) if (mpfr_cmpabs(F(i), r) > 0) mpfr_abs(r, F(i), R);
}
static void conv_matrix(ctx *c, mpfr_t *x) {        /* dtheta/dx; uses xq, S of x */
  int n = c->n;
  for (int s = 0; s < c->ns; s++) mpfr_sqr(c->S2[s], c->S[s], R);
  for (int i = 0; i < n; i++) for (int k = 0; k < n; k++) {
    mpfr_ptr d = c->D[i * n + k]; int s = c->site[i];
    if (c->site[k] != s) { mpfr_set_zero(d, 1); continue; }
    if (c->expo) { mpfr_add(c->q1, x[i], x[k], R); mpfr_exp(c->q1, c->q1, R); mpfr_div(c->q1, c->q1, c->S2[s], R); }
    else { mpfr_div(c->q1, c->xq[i], c->S2[s], R); mpfr_mul_2ui(c->q1, c->q1, 1, R); mpfr_mul(c->q1, c->q1, x[k], R); }
    if (i == k) {
      if (c->expo) mpfr_div(c->q2, c->xq[i], c->S[s], R);
      else { mpfr_mul_2ui(c->q2, x[i], 1, R); mpfr_div(c->q2, c->q2, c->S[s], R); }
      mpfr_sub(c->q1, c->q2, c->q1, R);
    } else mpfr_neg(c->q1, c->q1, R);
    mpfr_mul(d, c->q1, c->tot[s], R);
  }
}
/* lu_solve_lists; returns 0 if numerically singular */
static int lu(ctx *c) {
  int n = c->n; mpfr_t *A = c->A, *b = c->b; 
#define a(i, j) A[(i) * n + (j)]
  mpfr_set_zero(c->h3, 1);
  for (int j = 0; j < n; j++) {
    for (int i = 0; i < n; i++) { mpfr_abs(c->t2[i], a(i, j), R); c->ptr[i] = c->t2[i]; }
    mpfr_sum(c->h1, c->ptr, n, R); if (mpfr_greater_p(c->h1, c->h3)) mpfr_set(c->h3, c->h1, R);
  }
  mpfr_div_2ui(c->h3, c->h3, c->P + 9, R);          /* tol = norm1 * eps */
  for (int j = 0; j < n - 1; j++) {
    int p = -1; mpfr_set_zero(c->h2, 1);
    for (int k = j; k < n; k++) {
      int m = 0; for (int l = j; l < n; l++, m++) { mpfr_abs(c->t2[m], a(k, l), R); c->ptr[m] = c->t2[m]; }
      mpfr_sum(c->h1, c->ptr, m, R); if (mpfr_lessequal_p(c->h1, c->h3)) return 0;
      mpfr_si_div(c->h1, 1, c->h1, R); mpfr_mul(c->h1, c->h1, c->t2[0], R);
      if (mpfr_greater_p(c->h1, c->h2)) { mpfr_set(c->h2, c->h1, R); p = k; }
    }
    if (p < 0) return 0;
    if (p != j) { for (int l = 0; l < n; l++) mpfr_swap(a(j, l), a(p, l)); mpfr_swap(b[j], b[p]); }
    if (mpfr_cmpabs(a(j, j), c->h3) <= 0) return 0;
    for (int i = j + 1; i < n; i++) {
      if (mpfr_zero_p(a(i, j))) continue;
      mpfr_div(a(i, j), a(i, j), a(j, j), R);
      for (int k = j + 1; k < n; k++) { mpfr_mul(c->h1, a(i, j), a(j, k), R); mpfr_sub(a(i, k), a(i, k), c->h1, R); }
    }
  }
  if (n > 1 && mpfr_cmpabs(a(n - 1, n - 1), c->h3) <= 0) return 0;
  for (int i = 1; i < n; i++) for (int j = 0; j < i; j++) { mpfr_mul(c->h1, a(i, j), b[j], R); mpfr_sub(b[i], b[i], c->h1, R); }
  for (int i = n - 1; i >= 0; i--) {
    for (int j = i + 1; j < n; j++) { mpfr_mul(c->h1, a(i, j), b[j], R); mpfr_sub(b[i], b[i], c->h1, R); }
    mpfr_div(b[i], b[i], a(i, i), R);
  }
  return 1;
}
static int newton_step(ctx *c, mpfr_t *x) {         /* step in c->b; needs w, xq, S at x */
  int n = c->n;
  run_tape(c->tjac, c->ntjac, c->w);
  conv_matrix(c, x);
  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
    int m = 0;
    for (int k = 0; k < n; k++) {
      int r = c->jidx[i * n + k];
      if (r < 0 || c->site[k] != c->site[j]) continue;
      mpfr_mul(c->t2[m], c->w[r], c->D[k * n + j], R); c->ptr[m] = c->t2[m]; m++;
    }
    mpfr_sum(c->Jx[i * n + j], c->ptr, m, R);
    mpfr_set(c->A[i * n + j], c->Jx[i * n + j], R);
  }
  for (int i = 0; i < n; i++) mpfr_neg(c->b[i], F(i), R);
  for (int s = 0; s < c->ns; s++) {                 /* gauge row: free site is last of its group */
    int r = -1; for (int i = 0; i < n; i++) if (c->site[i] == s) r = i;
    for (int j = 0; j < n; j++)
      if (c->site[j] != s) mpfr_set_zero(c->A[r * n + j], 1);
      else if (c->expo) mpfr_set_ui(c->A[r * n + j], 1, R); else mpfr_set(c->A[r * n + j], x[j], R);
    mpfr_set_zero(c->b[r], 1);
  }
  return lu(c);
}
/* append q to the text p as "mantissa(hex) exponent " */
static char *put(char *p, mpfr_ptr q, mpz_t z) {
  long e = 0; if (!q || mpfr_zero_p(q)) mpz_set_ui(z, 0); else e = mpfr_get_z_2exp(z, q);
  return p + gmp_sprintf(p, "%Zx %ld ", z, e);
}
static char *out(ctx *c) {                          /* theta, x and the residual */
  char *p = c->buf; mpz_t z; mpz_init(z);
  for (int v = 0; v < 2 * c->n + 1; v++) {
    mpfr_ptr q = v < c->n ? c->th[v] : v < 2 * c->n ? c->x0[v - c->n] : c->resid;
    p = put(p, q, z);
  }
  mpz_clear(z); return c->buf;
}
/* status: 0 converged, 1 guess already converged, 2 cancelled, 3 out of iterations,
 *         4 singular LU, 5 infinite, not a number or
 *         out of range (4 and 5: caller falls back to Python) */
static const char *solve(ctx *c, const char *in, const char *x, const char *tol, int maxiter, int *status, int *iter) {
  int n = c->n, i = 1, cancel = 0;
  rd(c->w, c->th0, in); rd(c->x0, n, x); rd(&c->tol, 1, tol);
  theta_of(c, c->x0); residual(c); infnorm(c, c->resid);
  if (!mpfr_number_p(c->resid)) { *status = 5; return out(c); }
  if (mpfr_lessequal_p(c->resid, c->tol)) { *status = 1; return out(c); }
  while (!cancel) {
    sqnorm(c, c->f0);
    if (!newton_step(c, c->x0)) { *status = 4; return out(c); }
    mpfr_set_ui(c->l, 1, R);
    for (int damp = 0;; damp++) {
      int same = 1;
      for (int k = 0; k < n; k++) {
        mpfr_mul(c->q3, c->l, c->b[k], R); mpfr_add(c->x1[k], c->x0[k], c->q3, R);
        same &= mpfr_equal_p(c->x1[k], c->x0[k]) != 0;
      }
      if (same || damp > c->damp) { cancel = 1; theta_of(c, c->x0); residual(c); break; }
      theta_of(c, c->x1); residual(c); sqnorm(c, c->fn);
      if (!mpfr_number_p(c->fn)) { *status = 5; return out(c); }
      if (mpfr_lessequal_p(c->fn, c->f0)) { for (int k = 0; k < n; k++) mpfr_swap(c->x0[k], c->x1[k]); break; }
      mpfr_div_2ui(c->l, c->l, 1, R);
    }
    infnorm(c, c->resid); *iter = ++i;
    if (mpfr_lessequal_p(c->resid, c->tol)) { *status = 0; return out(c); }
    if (i >= maxiter) { *status = 3; return out(c); }
  }
  *status = 2; return out(c);
}
/* mpmath has no limits on the exponent, MPFR has (about 2^62) */
static int out_of_range(void) { return mpfr_underflow_p() || mpfr_overflow_p(); }
const char *cm_solve(ctx *c, const char *in, const char *x, const char *tol, int maxiter, int *status, int *iter) {
  mpfr_clear_flags();
  const char *text = solve(c, in, x, tol, maxiter, status, iter);
  if (out_of_range()) *status = 5;
  return text;
}
/* residual and Jacobian at x (theta, f, J as text), for the tests; free with cm_free_text */
char *cm_fj(ctx *c, const char *in, const char *x) {
  int n = c->n; size_t cap = (size_t)(n * n + 2 * n + 1) * (c->P / 4 + 64); char *buf = malloc(cap), *p = buf;
  rd(c->w, c->th0, in); rd(c->x0, n, x);
  theta_of(c, c->x0); residual(c); run_tape(c->tjac, c->ntjac, c->w);
  mpz_t z; mpz_init(z);
  for (int v = 0; v < n * n + 2 * n; v++) {
    int r = v < 2 * n ? 0 : c->jidx[v - 2 * n];
    mpfr_ptr q = v < n ? c->th[v] : v < 2 * n ? F(v - n) : r < 0 ? NULL : c->w[r];
    p = put(p, q, z);
  }
  mpz_clear(z); return buf;
}
void cm_free_text(char *p) { free(p); }

static void unarr(mpfr_t *a, int n) { for (int i = 0; i < n; i++) mpfr_clear(a[i]); free(a); }
void cm_free(ctx *c) {
  int n = c->n, ns = c->ns;
  unarr(c->w, c->nw); unarr(c->tot, ns); unarr(c->S, ns); unarr(c->S2, ns);
  unarr(c->x0, n); unarr(c->x1, n); unarr(c->th, n); unarr(c->xq, n); unarr(c->b, n); unarr(c->t2, n);
  unarr(c->D, n * n); unarr(c->Jx, n * n); unarr(c->A, n * n);
  mpfr_clears(c->f0, c->fn, c->l, c->q1, c->q2, c->q3, c->tol, c->resid, c->h1, c->h2, c->h3, (mpfr_ptr)0);
  free(c->fidx); free(c->jidx); free(c->site); free(c->tres); free(c->tjac);
  free(c->ptr); free(c->buf); free(c);
}

/* A single recorded function: inputs -> results, without the Newton solver */
typedef struct { int nw, nin, nout, nt; mpfr_t *w; int *idx; instr *t; char *buf; } function;

function *cm_function_new(int prec, const int *bits, int nw, int nin, int nconst, const char *consts,
                          int nout, int *idx, instr *t, int nt) {
  function *c = calloc(1, sizeof *c);
  c->nw = nw; c->nin = nin; c->nout = nout; c->nt = nt;
  c->w = registers(nw, bits); rd(c->w + nin, nconst, consts);
  DUP(idx, idx, nout, int); DUP(t, t, nt, instr);
  c->buf = malloc((size_t)(nout + 1) * (prec / 4 + 64));
  return c;
}
/* the results as text, or NULL if one is infinite or not a number, or the range was exceeded */
const char *cm_function_call(function *c, const char *in) {
  char *p = c->buf; *p = 0;
  mpfr_clear_flags(); rd(c->w, c->nin, in); run_tape(c->t, c->nt, c->w);
  if (out_of_range()) return NULL;
  for (int v = 0; v < c->nout; v++) if (!mpfr_number_p(c->w[c->idx[v]])) return NULL;
  mpz_t z; mpz_init(z);
  for (int v = 0; v < c->nout; v++) p = put(p, c->w[c->idx[v]], z);
  mpz_clear(z); return c->buf;
}
void cm_function_free(function *c) { unarr(c->w, c->nw); free(c->idx); free(c->t); free(c->buf); free(c); }
