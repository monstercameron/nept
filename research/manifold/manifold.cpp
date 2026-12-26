// Specular chain solvers on analytic height fields. Single thread, no dependencies.
//
// Unknowns: (u,v) per specular vertex, p = (u, v, h(u,v)). Vertices therefore stay on their
// surface by construction and no arm pays for a reprojection ray.
// Optical path length  L = sum_j n_j |x_{j+1} - x_j|.  Fermat: dL/du = 0 is exactly the law of
// reflection / Snell's law, i.e. the un-normalised generalised half-vector constraint.
// Merit used by every safeguarded arm:  E = 1/2 |dL/du|^2.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>

#define API extern "C" __declspec(dllexport)
using real = double;
constexpr int K = 16, MV = 4, NV = 2 * MV;
constexpr int SURF = 3 + 4 * K;  // z0, curvature, wave gain, kx[K], ky[K], phase[K], amp[K]
constexpr real PI = 3.14159265358979323846;

struct Surf { real z0, c, gain, kx[K], ky[K], ph[K], a[K]; };
struct Scene {            // shared by all instances of a class
  int k, ns;              // specular vertices, surfaces
  int surf[MV], refl[MV];
  real n[MV + 1];         // refractive index per segment
  real half;              // surfaces live on [-half, half]^2
};
struct Vec { real x, y, z; };
static inline Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec operator*(real s, Vec a) { return {s * a.x, s * a.y, s * a.z}; }
static inline real dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
struct Geo { real h, hu, hv, huu, huv, hvv; };
struct Count { int64_t hess = 0, grad = 0, net = 0, iters = 0; };

template <bool HESS> static inline Geo eval(const Surf& s, real u, real v) {
  real h = 0, hu = 0, hv = 0, huu = 0, huv = 0, hvv = 0;
  for (int i = 0; i < K; i++) {
    real x = s.kx[i] * u + s.ky[i] * v + s.ph[i];
    real q = __builtin_rint(x * (2 / PI));
    real r = x - q * (PI / 2), r2 = r * r;
    real sn = r * (1 + r2 * (-1.0 / 6 + r2 * (1.0 / 120 + r2 * (-1.0 / 5040 + r2 * (1.0 / 362880 + r2 * (-1.0 / 39916800))))));
    real cs = 1 + r2 * (-0.5 + r2 * (1.0 / 24 + r2 * (-1.0 / 720 + r2 * (1.0 / 40320 + r2 * (-1.0 / 3628800 + r2 * (1.0 / 479001600))))));
    int64_t iq = (int64_t)q;
    real S = (iq & 1) ? cs : sn, C = (iq & 1) ? sn : cs;
    S = (iq & 2) ? -S : S;
    C = ((iq + 1) & 2) ? -C : C;
    real as = s.a[i] * S, ac = s.a[i] * C;
    h += as; hu += ac * s.kx[i]; hv += ac * s.ky[i];
    if (HESS) { huu -= as * s.kx[i] * s.kx[i]; huv -= as * s.kx[i] * s.ky[i]; hvv -= as * s.ky[i] * s.ky[i]; }
  }
  real g = s.gain;
  return {s.z0 + real(.5) * s.c * (u * u + v * v) + g * h, s.c * u + g * hu, s.c * v + g * hv,
          s.c + g * huu, g * huv, s.c + g * hvv};
}
static inline Geo evalMacro(const Surf& s, real u, real v) {
  return {s.z0 + real(.5) * s.c * (u * u + v * v), s.c * u, s.c * v, s.c, 0, s.c};
}

struct Sys {
  real C[NV], Jd[MV][4], Ju[MV][4], Jl[MV][4];  // diagonal, d C_i/d u_{i+1}, d C_i/d u_{i-1}
  real E;
};
struct Ctx { const Scene* sc; const Surf* s; Vec D, L; Count* ct; bool macro; };

template <bool HESS> static inline void geometry(const Ctx& c, const real* x, Geo* g, Vec* p) {
  int k = c.sc->k;
  p[0] = c.D; p[k + 1] = c.L;
  for (int i = 0; i < k; i++) {
    const Surf& s = c.s[c.sc->surf[i]];
    g[i] = c.macro ? evalMacro(s, x[2 * i], x[2 * i + 1]) : eval<HESS>(s, x[2 * i], x[2 * i + 1]);
    p[i + 1] = {x[2 * i], x[2 * i + 1], g[i].h};
  }
  if (!c.macro) (HESS ? c.ct->hess : c.ct->grad) += k;
}
template <bool HESS> static void fermat(const Ctx& c, const real* x, Sys& S) {
  Geo g[MV]; Vec p[MV + 2], w[MV + 1]; real il[MV + 1];
  geometry<HESS>(c, x, g, p);
  int k = c.sc->k; const real* n = c.sc->n;
  for (int j = 0; j <= k; j++) { Vec d = p[j + 1] - p[j]; il[j] = 1 / std::sqrt(dot(d, d)); w[j] = il[j] * d; }
  S.E = 0;
  for (int i = 0; i < k; i++) {
    Vec q = n[i] * w[i] - n[i + 1] * w[i + 1];
    real cu = q.x + q.z * g[i].hu, cv = q.y + q.z * g[i].hv;
    S.C[2 * i] = cu; S.C[2 * i + 1] = cv; S.E += real(.5) * (cu * cu + cv * cv);
    if (!HESS) continue;
    real a0 = w[i].x + w[i].z * g[i].hu, a1 = w[i].y + w[i].z * g[i].hv;
    real b0 = w[i + 1].x + w[i + 1].z * g[i].hu, b1 = w[i + 1].y + w[i + 1].z * g[i].hv;
    real s0 = n[i] * il[i], s1 = n[i + 1] * il[i + 1], st = s0 + s1;
    real hu = g[i].hu, hv = g[i].hv;
    real d01 = q.z * g[i].huv + st * hu * hv - s0 * a0 * a1 - s1 * b0 * b1;
    S.Jd[i][0] = q.z * g[i].huu + st * (1 + hu * hu) - s0 * a0 * a0 - s1 * b0 * b0;
    S.Jd[i][1] = S.Jd[i][2] = d01;
    S.Jd[i][3] = q.z * g[i].hvv + st * (1 + hv * hv) - s0 * a1 * a1 - s1 * b1 * b1;
    if (i + 1 < k) {
      real c0 = w[i + 1].x + w[i + 1].z * g[i + 1].hu, c1 = w[i + 1].y + w[i + 1].z * g[i + 1].hv;
      real ku = g[i + 1].hu, kv = g[i + 1].hv;
      real* U = S.Ju[i];
      U[0] = -s1 * (1 + hu * ku - b0 * c0); U[1] = -s1 * (hu * kv - b0 * c1);
      U[2] = -s1 * (hv * ku - b1 * c0);     U[3] = -s1 * (1 + hv * kv - b1 * c1);
      real* Lw = S.Jl[i + 1];
      Lw[0] = U[0]; Lw[1] = U[2]; Lw[2] = U[1]; Lw[3] = U[3];
    }
  }
}

// ---- Forward-mode duals for the two constraints used by published manifold walks ----------
struct Dual { real v, d[6]; };
static inline Dual cst(real v) { Dual r; r.v = v; for (int i = 0; i < 6; i++) r.d[i] = 0; return r; }
#define DLOOP for (int i = 0; i < 6; i++)
static inline Dual operator+(const Dual& a, const Dual& b) { Dual r; r.v = a.v + b.v; DLOOP r.d[i] = a.d[i] + b.d[i]; return r; }
static inline Dual operator-(const Dual& a, const Dual& b) { Dual r; r.v = a.v - b.v; DLOOP r.d[i] = a.d[i] - b.d[i]; return r; }
static inline Dual operator*(const Dual& a, const Dual& b) { Dual r; r.v = a.v * b.v; DLOOP r.d[i] = a.d[i] * b.v + a.v * b.d[i]; return r; }
static inline Dual operator*(real s, const Dual& a) { Dual r; r.v = s * a.v; DLOOP r.d[i] = s * a.d[i]; return r; }
static inline Dual fn(const Dual& a, real f, real df) { Dual r; r.v = f; DLOOP r.d[i] = df * a.d[i]; return r; }
static inline Dual dsqrt(const Dual& a) { real s = std::sqrt(a.v); return fn(a, s, real(.5) / s); }
static inline Dual inv(const Dual& a) { return fn(a, 1 / a.v, -1 / (a.v * a.v)); }
struct DV { Dual x, y, z; };
static inline DV operator-(const DV& a, const DV& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline DV operator*(const Dual& s, const DV& a) { return {s * a.x, s * a.y, s * a.z}; }
static inline Dual dot(const DV& a, const DV& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline DV norm(const DV& a) { return inv(dsqrt(dot(a, a))) * a; }
static DV point(Vec p, const Geo* g, int slot) {
  DV r{cst(p.x), cst(p.y), cst(p.z)};
  if (g) { r.x.d[slot] = 1; r.y.d[slot + 1] = 1; r.z.d[slot] = g->hu; r.z.d[slot + 1] = g->hv; }
  return r;
}
// Scatter unit direction w (pointing away from the surface); returns the outgoing direction.
static bool scatter(const DV& w, DV n, bool refl, real ni, real no, DV& out) {
  Dual ci = dot(w, n);
  if (refl) { out = (real(2) * ci) * n - w; return true; }
  if (ci.v < 0) { n = {real(-1) * n.x, real(-1) * n.y, real(-1) * n.z}; ci = real(-1) * ci; }
  real e = ni / no;
  Dual s2 = (e * e) * (cst(1) - ci * ci);
  if (s2.v >= 1) return false;
  Dual ct = dsqrt(cst(1) - s2);
  Dual f = e * ci - ct;
  out = {f * n.x - e * w.x, f * n.y - e * w.y, f * n.z - e * w.z};
  return true;
}
// kind 1: normalised half-vector on orthonormal tangents. kind 2: SMS angle difference.
// The pole of the spherical coordinates is the y axis, away from the mostly vertical paths.
static bool published(const Ctx& c, const real* x, Sys& S, int kind) {
  Geo g[MV]; Vec p[MV + 2];
  geometry<true>(c, x, g, p);
  int k = c.sc->k; const real* n = c.sc->n;
  S.E = 0;
  for (int i = 0; i < k; i++) {
    DV a = point(p[i], i ? &g[i - 1] : nullptr, 0), b = point(p[i + 1], &g[i], 2),
       e = point(p[i + 2], i + 1 < k ? &g[i + 1] : nullptr, 4);
    DV wi = norm(a - b), wo = norm(e - b);
    Dual hu = cst(g[i].hu), hv = cst(g[i].hv);
    hu.d[2] = g[i].huu; hu.d[3] = g[i].huv; hv.d[2] = g[i].huv; hv.d[3] = g[i].hvv;
    DV N = norm(DV{real(-1) * hu, real(-1) * hv, cst(1)});
    Dual c0, c1;
    if (kind == 1) {
      DV h = norm(DV{n[i] * wi.x + n[i + 1] * wo.x, n[i] * wi.y + n[i + 1] * wo.y, n[i] * wi.z + n[i + 1] * wo.z});
      DV s = norm(DV{cst(1), cst(0), hu});
      DV t = {N.y * s.z - N.z * s.y, N.z * s.x - N.x * s.z, N.x * s.y - N.y * s.x};
      c0 = dot(s, h); c1 = dot(t, h);
    } else {
      DV q; const DV* ref = &wo;
      if (!scatter(wi, N, c.sc->refl[i], n[i], n[i + 1], q)) {
        if (!scatter(wo, N, c.sc->refl[i], n[i + 1], n[i], q)) return false;
        ref = &wi;
      }
      auto theta = [](const DV& w) { real v = std::clamp(w.y.v, real(-1 + 1e-12), real(1 - 1e-12)); return fn(w.y, std::acos(v), -1 / std::sqrt(1 - v * v)); };
      auto phi = [](const DV& w) {
        real d = 1 / (w.x.v * w.x.v + w.z.v * w.z.v); Dual r; r.v = std::atan2(w.x.v, w.z.v);
        DLOOP r.d[i] = d * (w.z.v * w.x.d[i] - w.x.v * w.z.d[i]); return r; };
      c0 = theta(*ref) - theta(q); c1 = phi(*ref) - phi(q);
      c1.v -= 2 * PI * __builtin_rint(c1.v / (2 * PI));
    }
    S.C[2 * i] = c0.v; S.C[2 * i + 1] = c1.v; S.E += real(.5) * (c0.v * c0.v + c1.v * c1.v);
    for (int r = 0; r < 2; r++) {
      const Dual& q = r ? c1 : c0;
      S.Jl[i][2 * r] = q.d[0]; S.Jl[i][2 * r + 1] = q.d[1];
      S.Jd[i][2 * r] = q.d[2]; S.Jd[i][2 * r + 1] = q.d[3];
      S.Ju[i][2 * r] = q.d[4]; S.Ju[i][2 * r + 1] = q.d[5];
    }
  }
  return true;
}
static inline bool system(const Ctx& c, const real* x, Sys& S, int kind) {
  if (kind == 0) { fermat<true>(c, x, S); return true; }
  return published(c, x, S, kind);
}

// ---- Linear algebra on 2x2 blocks ---------------------------------------------------------
static inline bool inv2(const real* a, real* o) {
  real d = a[0] * a[3] - a[1] * a[2];
  if (std::fabs(d) < 1e-14) return false;
  d = 1 / d; o[0] = a[3] * d; o[1] = -a[1] * d; o[2] = -a[2] * d; o[3] = a[0] * d; return true;
}
static inline void mul(const real* a, const real* b, real* o) {
  o[0] = a[0] * b[0] + a[1] * b[2]; o[1] = a[0] * b[1] + a[1] * b[3];
  o[2] = a[2] * b[0] + a[3] * b[2]; o[3] = a[2] * b[1] + a[3] * b[3];
}
// Block Thomas solve of J dx = b (the paper's tridiagonal step).
static bool tridiagonal(int k, const Sys& S, const real* b, real* dx) {
  real I[MV][4], W[4], y[NV];
  real D[4]; std::memcpy(D, S.Jd[0], sizeof D);
  y[0] = b[0]; y[1] = b[1];
  if (!inv2(D, I[0])) return false;
  for (int i = 1; i < k; i++) {
    mul(S.Jl[i], I[i - 1], W);
    real T[4]; mul(W, S.Ju[i - 1], T);
    for (int j = 0; j < 4; j++) D[j] = S.Jd[i][j] - T[j];
    y[2 * i] = b[2 * i] - W[0] * y[2 * i - 2] - W[1] * y[2 * i - 1];
    y[2 * i + 1] = b[2 * i + 1] - W[2] * y[2 * i - 2] - W[3] * y[2 * i - 1];
    if (!inv2(D, I[i])) return false;
  }
  for (int i = k - 1; i >= 0; i--) {
    real r0 = y[2 * i], r1 = y[2 * i + 1];
    if (i + 1 < k) {
      r0 -= S.Ju[i][0] * dx[2 * i + 2] + S.Ju[i][1] * dx[2 * i + 3];
      r1 -= S.Ju[i][2] * dx[2 * i + 2] + S.Ju[i][3] * dx[2 * i + 3];
    }
    dx[2 * i] = I[i][0] * r0 + I[i][1] * r1; dx[2 * i + 1] = I[i][2] * r0 + I[i][3] * r1;
  }
  return true;
}
static void normalEq(int k, const Sys& S, real* A, real* g) {  // J^T J (dense), J^T C
  int N = 2 * k; real J[NV][NV] = {};
  for (int i = 0; i < k; i++) for (int r = 0; r < 2; r++) for (int q = 0; q < 2; q++) {
    J[2 * i + r][2 * i + q] = S.Jd[i][2 * r + q];
    if (i + 1 < k) J[2 * i + r][2 * i + 2 + q] = S.Ju[i][2 * r + q];
    if (i) J[2 * i + r][2 * i - 2 + q] = S.Jl[i][2 * r + q];
  }
  for (int a = 0; a < N; a++) {
    g[a] = 0; for (int r = 0; r < N; r++) g[a] += J[r][a] * S.C[r];
    for (int b = 0; b <= a; b++) { real t = 0; for (int r = 0; r < N; r++) t += J[r][a] * J[r][b]; A[a * NV + b] = A[b * NV + a] = t; }
  }
}
static bool cholesky(int N, const real* A, real lam, const real* g, real* dx) {  // (A + lam I) dx = -g
  real L[NV][NV], y[NV];
  for (int i = 0; i < N; i++) for (int j = 0; j <= i; j++) {
    real t = A[i * NV + j] + (i == j ? lam : 0);
    for (int m = 0; m < j; m++) t -= L[i][m] * L[j][m];
    if (i == j) { if (t <= 0) return false; L[i][i] = std::sqrt(t); } else L[i][j] = t / L[j][j];
  }
  for (int i = 0; i < N; i++) { real t = -g[i]; for (int m = 0; m < i; m++) t -= L[i][m] * y[m]; y[i] = t / L[i][i]; }
  for (int i = N - 1; i >= 0; i--) { real t = y[i]; for (int m = i + 1; m < N; m++) t -= L[m][i] * dx[m]; dx[i] = t / L[i][i]; }
  return true;
}

// ---- Learned per-vertex network -----------------------------------------------------------
// enc: F -> W -> W, message: W -> W on the mean of chain neighbours, head: W -> 2*? outputs.
// Layout is defined in model.py; parity is checked in test_manifold.py.
struct Net { int mode, F, W, O, S; real reach; const float* w; const real* stencil; };
static inline void dense(const float* w, int in, int out, const float* x, float* y) {  // w: [in][out], then bias
  const float* b = w + in * out;
  for (int o = 0; o < out; o++) y[o] = b[o];
  for (int i = 0; i < in; i++) { float t = x[i]; for (int o = 0; o < out; o++) y[o] += t * w[i * out + o]; }
}
static inline void relu(float* y, int n) { for (int i = 0; i < n; i++) y[i] = y[i] > 0 ? y[i] : 0; }
constexpr int MAXW = 128, MAXF = 64;
static void forward(const Net& N, int k, const float f[][MAXF], float out[][8]) {
  float v[MV][MAXW], a[MAXW], m[MAXW];
  const float* w = N.w; int W = N.W;
  const float *w1 = w, *w2 = w1 + (N.F + 1) * W, *w3 = w2 + (W + 1) * W, *w4 = w3 + (W + 1) * W;
  for (int i = 0; i < k; i++) { dense(w1, N.F, W, f[i], a); relu(a, W); dense(w2, W, W, a, v[i]); relu(v[i], W); }
  for (int i = 0; i < k; i++) {
    int c = 0; for (int o = 0; o < W; o++) a[o] = 0;
    if (i) { c++; for (int o = 0; o < W; o++) a[o] += v[i - 1][o]; }
    if (i + 1 < k) { c++; for (int o = 0; o < W; o++) a[o] += v[i + 1][o]; }
    if (c == 2) for (int o = 0; o < W; o++) a[o] *= .5f;
    dense(w3, W, W, a, m); relu(m, W);
    for (int o = 0; o < W; o++) m[o] += v[i][o];
    dense(w4, W, N.O, m, out[i]);
  }
}
static inline float squash(real x) { return (float)std::asinh(x); }
static inline void clipStep(int k, const real* d, real cap, real* o) {
  for (int i = 0; i < k; i++) {
    real l = std::sqrt(d[2 * i] * d[2 * i] + d[2 * i + 1] * d[2 * i + 1]), s = l > cap ? cap / l : 1;
    o[2 * i] = s * d[2 * i]; o[2 * i + 1] = s * d[2 * i + 1];
  }
}
// Proposes a step from the state x with system S (Fermat, with Hessian) already evaluated.
// Feature order must match model.features().
static void propose(const Net& N, const Ctx& c, const real* x, const Sys& S, real* dx) {
  int k = c.sc->k; float f[MV][MAXF], out[MV][8];
  real nw[NV] = {}, nc[NV], neg[NV];
  for (int i = 0; i < 2 * k; i++) neg[i] = -S.C[i];
  tridiagonal(k, S, neg, nw);
  clipStep(k, nw, N.reach, nc);
  real rho = std::sqrt(2 * S.E / (2 * k)) + 1e-12, ir = 1 / rho;
  Vec p[MV + 2]; Geo g[MV];
  if (N.S) geometry<false>(c, x, g, p);
  for (int i = 0; i < k; i++) {
    int m = 0; const real* U = S.Ju[i]; const real* Lw = S.Jl[i];
    f[i][m++] = (float)(S.C[2 * i] * ir); f[i][m++] = (float)(S.C[2 * i + 1] * ir);
    f[i][m++] = (float)(std::log(rho) * .2);
    f[i][m++] = squash(S.Jd[i][0]); f[i][m++] = squash(S.Jd[i][1]); f[i][m++] = squash(S.Jd[i][3]);
    for (int j = 0; j < 4; j++) f[i][m++] = i ? squash(Lw[j]) : 0;
    for (int j = 0; j < 4; j++) f[i][m++] = i + 1 < k ? squash(U[j]) : 0;
    f[i][m++] = (float)(nc[2 * i] / N.reach); f[i][m++] = (float)(nc[2 * i + 1] / N.reach);
    f[i][m++] = (float)c.sc->refl[i];
    f[i][m++] = (float)(c.sc->n[i + 1] - c.sc->n[i]);
    // Residual of vertex i alone at stencil offsets, neighbours held fixed.
    const Surf& s = c.s[c.sc->surf[i]];
    for (int j = 0; j < N.S; j++) {
      real u = x[2 * i] + N.stencil[2 * j], v = x[2 * i + 1] + N.stencil[2 * j + 1];
      Geo q = eval<false>(s, u, v); c.ct->grad++;
      Vec P{u, v, q.h}, a = P - p[i], b = p[i + 2] - P;
      real ia = c.sc->n[i] / std::sqrt(dot(a, a)), ib = c.sc->n[i + 1] / std::sqrt(dot(b, b));
      real rx = ia * a.x - ib * b.x, ry = ia * a.y - ib * b.y, rz = ia * a.z - ib * b.z;
      f[i][m++] = (float)(4 * (rx + rz * q.hu)); f[i][m++] = (float)(4 * (ry + rz * q.hv));
    }
  }
  forward(N, k, f, out); c.ct->net++;
  for (int i = 0; i < k; i++) {  // blend of the clipped Newton step and a free displacement
    real b = 1 / (1 + std::exp(-(real)out[i][0]));
    for (int a = 0; a < 2; a++) dx[2 * i + a] = b * nc[2 * i + a] + N.reach * std::tanh((real)out[i][1 + a]);
  }
}

// NeDO-style optimizer (Net.mode == 1): residual and history only, no curvature, no linear solve.
// Layout and arithmetic follow model.Gradient; parity is checked in test_manifold.py.
static inline float expFast(float x) {  // relative error about 1e-7 on the clamped range
  x = std::clamp(x, -80.f, 80.f);
  float q = __builtin_rintf(x * 1.44269504f), r = (x - q * 0.693359375f) + q * 2.12194440e-4f;
  float p = 1 + r * (1 + r * (.5f + r * (1.f / 6 + r * (1.f / 24 + r * (1.f / 120 + r * (1.f / 720))))));
  int32_t b = ((int32_t)q + 127) << 23; float s; std::memcpy(&s, &b, 4);
  return p * s;
}
static inline void silu(float* y, int n) { for (int i = 0; i < n; i++) y[i] = y[i] / (1 + expFast(-y[i])); }
struct History { real c[NV] = {}, d[NV] = {}; real ls = std::log(real(.05)); };
static void descend(const Net& N, int k, const real* C, History& m, real* dx) {
  float v[MV][MAXW], a[MAXW], b[MAXW], g[MAXW], pool[MAXW] = {}; int W = N.W;
  const float *e1 = N.w, *e2 = e1 + 7 * W, *ms = e2 + (W + 1) * W, *ln = ms + (W + 1) * W, *d1 = ln + 2 * W,
              *d2 = d1 + (W + 1) * W, *s1 = d2 + (W + 1) * 2, *s2 = s1 + (W + 1) * W;
  real q = 0; for (int i = 0; i < 2 * k; i++) q += C[i] * C[i];
  real ir = 1 / (std::sqrt(q / (2 * k)) + 1e-12), is = std::exp(-m.ls);
  for (int i = 0; i < k; i++) {
    float f[6];
    for (int j = 0; j < 2; j++) {
      f[j] = (float)(C[2 * i + j] * ir);
      f[2 + j] = (float)std::clamp(m.c[2 * i + j] * ir, real(-20), real(20));
      f[4 + j] = (float)(m.d[2 * i + j] * is);
    }
    dense(e1, 6, W, f, a); silu(a, W); dense(e2, W, W, a, v[i]); silu(v[i], W);
  }
  float u[MV][MAXW];
  for (int i = 0; i < k; i++) {
    for (int o = 0; o < W; o++) a[o] = .5f * ((i ? v[i - 1][o] : 0) + (i + 1 < k ? v[i + 1][o] : 0));
    dense(ms, W, W, a, u[i]); silu(u[i], W);
    for (int o = 0; o < W; o++) { u[i][o] += v[i][o]; pool[o] += u[i][o] / k; }
  }
  float t; dense(s1, W, W, pool, a); silu(a, W); dense(s2, W, 1, a, &t);
  m.ls = std::clamp(m.ls + 2 * std::tanh((real)t), real(-14), real(0));
  real s = std::exp(m.ls);
  for (int i = 0; i < k; i++) {
    float mean = 0, var = 0; for (int o = 0; o < W; o++) mean += u[i][o]; mean /= W;
    for (int o = 0; o < W; o++) var += (u[i][o] - mean) * (u[i][o] - mean);
    float il = 1 / std::sqrt(var / W + 1e-5f), out[2];
    for (int o = 0; o < W; o++) g[o] = (u[i][o] - mean) * il * ln[o] + ln[W + o];
    dense(d1, W, W, g, b); silu(b, W); dense(d2, W, 2, b, out);
    dx[2 * i] = s * out[0]; dx[2 * i + 1] = s * out[1];
  }
  for (int i = 0; i < 2 * k; i++) { m.c[i] = C[i]; m.d[i] = dx[i]; }
}

// ---- Nonlinear solvers --------------------------------------------------------------------
struct Cfg {
  int solver;       // 0 SMS Newton, 1 Newton + backtracking on E, 2 Levenberg-Marquardt
  int constraint;   // 0 Fermat, 1 half-vector, 2 angle difference
  int maxit;
  int seed;         // 0 uniform, 1 macro solution + jitter, 2 traced chain, 3 given
  int screen;       // evaluate this many seeds, start from the lowest E
  int netSteps;     // learned proposals before the classical solver
  int netGuard;     // reject proposals that do not lower E
  int pad;
  real tol, cap, jitter, lam0;
  real handover;    // NeDO-style arm: rms residual at which the classical solver takes over
};
static inline bool inside(int k, const real* x, real h) {
  for (int i = 0; i < 2 * k; i++) if (!(std::fabs(x[i]) <= h)) return false;
  return true;
}
static inline bool small(int k, const real* C, real tol) {
  for (int i = 0; i < k; i++) if (!(C[2 * i] * C[2 * i] + C[2 * i + 1] * C[2 * i + 1] < tol * tol)) return false;
  return true;
}
static bool solve(const Ctx& c, const Cfg& f, const Net* net, real* x) {
  int k = c.sc->k, N = 2 * k; real h = c.sc->half;
  Sys S, T; real dx[NV], y[NV], neg[NV];
  bool have = false; int it = 0;
  if (net && net->mode == 1) {  // unguarded, as published; every final path is still verified
    History m;
    for (int s = 0; s < f.netSteps; s++) {
      fermat<false>(c, x, S);
      if (2 * S.E < 2 * k * f.handover * f.handover) break;
      descend(*net, k, S.C, m, dx); c.ct->net++; c.ct->iters++;
      for (int i = 0; i < N; i++) x[i] = std::clamp(x[i] + dx[i], -h, h);
    }
  } else if (net && f.netSteps) {
    fermat<true>(c, x, S);
    for (int s = 0; s < f.netSteps; s++) {
      if (small(k, S.C, f.tol)) return true;
      propose(*net, c, x, S, dx);
      for (int i = 0; i < N; i++) y[i] = std::clamp(x[i] + dx[i], -h, h);
      c.ct->iters++; it++;
      fermat<true>(c, y, T);
      if (f.netGuard && !(T.E < S.E)) break;
      std::memcpy(x, y, sizeof(real) * N); S = T;
    }
    have = f.constraint == 0;
  }
  if (!have && !system(c, x, S, f.constraint)) return false;
  if (f.solver == 0) {
    real beta = 1;
    for (; it < f.maxit; it++) {
      c.ct->iters++;
      if (small(k, S.C, f.tol)) return true;
      for (int i = 0; i < N; i++) neg[i] = -S.C[i];
      if (!tridiagonal(k, S, neg, dx)) return false;
      if (f.cap > 0) clipStep(k, dx, f.cap, dx);
      for (;;) {
        for (int i = 0; i < N; i++) y[i] = x[i] + beta * dx[i];
        if (inside(k, y, h)) break;
        beta *= .5; if (++it >= f.maxit) return false;
      }
      beta = std::min(real(1), 2 * beta);
      std::memcpy(x, y, sizeof(real) * N);
      if (!system(c, x, S, f.constraint)) return false;
    }
    return small(k, S.C, f.tol);
  }
  if (f.solver == 1) {
    for (; it < f.maxit; it++) {
      c.ct->iters++;
      if (small(k, S.C, f.tol)) return true;
      for (int i = 0; i < N; i++) neg[i] = -S.C[i];
      if (!tridiagonal(k, S, neg, dx)) return false;
      if (f.cap > 0) clipStep(k, dx, f.cap, dx);
      real t = 1; bool ok = false;
      for (int b = 0; b < 6; b++, t *= .4) {
        for (int i = 0; i < N; i++) y[i] = x[i] + t * dx[i];
        if (!inside(k, y, h)) continue;
        if (!system(c, y, T, f.constraint)) continue;
        if (T.E < S.E * (1 - real(1e-4) * t)) { ok = true; break; }
      }
      if (!ok) return false;
      std::memcpy(x, y, sizeof(real) * N); S = T;
    }
    return small(k, S.C, f.tol);
  }
  real A[NV * NV], g[NV], lam = f.lam0, nu = 2;
  normalEq(k, S, A, g);
  for (; it < f.maxit; it++) {
    c.ct->iters++;
    if (small(k, S.C, f.tol)) return true;
    real gn = 0; for (int i = 0; i < N; i++) gn = std::max(gn, std::fabs(g[i]));
    if (gn < 1e-9) return false;  // stationary point of E that is not a root
    if (!cholesky(N, A, lam, g, dx)) { lam = std::max(lam * 4, real(1e-6)); continue; }
    if (f.cap > 0) clipStep(k, dx, f.cap, dx);
    for (int i = 0; i < N; i++) y[i] = x[i] + dx[i];
    real pred = 0; for (int i = 0; i < N; i++) pred += real(.5) * dx[i] * (lam * dx[i] - g[i]);
    if (inside(k, y, h) && system(c, y, T, f.constraint) && T.E < S.E) {
      real q = 2 * (S.E - T.E) / std::max(pred, real(1e-300)) - 1;  // Nielsen's gain rule
      lam *= std::max(real(1) / 3, 1 - q * q * q); nu = 2;
      std::memcpy(x, y, sizeof(real) * N); S = T; normalEq(k, S, A, g);
    } else { lam *= nu; nu *= 2; }
  }
  return small(k, S.C, f.tol);
}

// Intersect the ray o + t d, t > tmin, with height field s. Marches, then bisects/secant polishes.
static bool intersect(const Surf& s, Vec o, Vec d, real half, real step, Count* ct, bool self, Vec& hit) {
  auto F = [&](real t) { if (ct) ct->grad++; Vec p = o + t * d; return p.z - eval<false>(s, p.x, p.y).h; };
  if (std::fabs(d.z) < 1e-6) return false;
  real band = 0.35 + std::fabs(s.c) * half * half;  // |h - z0| never exceeds this in our scenes
  real t0 = (s.z0 + band - o.z) / d.z, t1 = (s.z0 - band - o.z) / d.z;
  if (t0 > t1) std::swap(t0, t1);
  t0 = std::max(t0, self ? real(1e-3) : real(0)); if (t1 <= t0) return false;
  real a = t0, fa = F(a);
  for (real b = a + step; a < t1; b += step) {
    real fb = F(b);
    if (fa * fb <= 0) {
      for (int i = 0; i < 30 && std::fabs(b - a) > 1e-12; i++) {
        real m = i % 3 == 2 ? real(.5) * (a + b) : a - fa * (b - a) / (fb - fa), fm = F(m);
        if (std::fabs(fm) < 1e-13) { a = b = m; break; }
        if (fa * fm <= 0) { b = m; fb = fm; } else { a = m; fa = fm; }
      }
      hit = o + (real(.5) * (a + b)) * d; return std::fabs(hit.x) <= half && std::fabs(hit.y) <= half;
    }
    a = b; fa = fb;
  }
  return false;
}
static bool bounce(const Surf& s, Vec p, Vec d, bool refl, real ni, real no, Vec& out) {  // d travels forward
  Geo g = eval<false>(s, p.x, p.y);
  real l = 1 / std::sqrt(1 + g.hu * g.hu + g.hv * g.hv); Vec n{-g.hu * l, -g.hv * l, l};
  real c = dot(d, n);
  if (refl) { out = d - (2 * c) * n; return true; }
  if (c > 0) { n = real(-1) * n; c = -c; }
  real e = ni / no, s2 = e * e * (1 - c * c);
  if (s2 >= 1) return false;
  out = e * d + (-e * c - std::sqrt(1 - s2)) * n; return true;
}
// SMS seed chain: pick x1, then trace the prescribed scattering events to the last vertex.
static bool traced(const Ctx& c, real* x) {
  const Scene& q = *c.sc; Vec o = c.D; const Surf& s0 = c.s[q.surf[0]];
  Geo g = eval<false>(s0, x[0], x[1]); c.ct->grad++;
  Vec p{x[0], x[1], g.h}, d = p - o; d = (1 / std::sqrt(dot(d, d))) * d;
  for (int i = 1; i < q.k; i++) {
    c.ct->grad++;
    if (!bounce(c.s[q.surf[i - 1]], p, d, q.refl[i - 1], q.n[i - 1], q.n[i], d)) return false;
    if (!intersect(c.s[q.surf[i]], p, d, q.half, .08, c.ct, true, p)) return false;
    x[2 * i] = p.x; x[2 * i + 1] = p.y;
  }
  return true;
}

// ---- Batch driver -------------------------------------------------------------------------
// rnd: [n][m][screen][2k] uniform numbers in [0,1)^2 pairs; given: [n][m][2k] for seed == 3.
API int64_t run(const Scene* sc, const double* surfs, int n, const int* geom, const double* D, const double* L,
                int m, const Cfg* cfg, const Net* net, const double* rnd, const double* given,
                double* X, uint8_t* ok, int64_t* counts) {
  int k = sc->k, N = 2 * k; Count ct;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < n; i++) {
    Ctx c{sc, (const Surf*)(surfs + (size_t)geom[i] * sc->ns * SURF), {D[3 * i], D[3 * i + 1], D[3 * i + 2]},
          {L[3 * i], L[3 * i + 1], L[3 * i + 2]}, &ct, false};
    real mid[NV] = {};
    if (cfg->seed == 1) {  // path through the smooth macro surfaces, solved once per instance
      real zd = c.D.z, tot = 0, at[MV]; real z = zd;
      for (int j = 0; j < k; j++) { real zz = c.s[sc->surf[j]].z0; tot += std::fabs(zz - z); at[j] = tot; z = zz; }
      tot += std::fabs(c.L.z - z);
      for (int j = 0; j < k; j++) { mid[2 * j] = c.D.x + (c.L.x - c.D.x) * at[j] / tot; mid[2 * j + 1] = c.D.y + (c.L.y - c.D.y) * at[j] / tot; }
      Ctx mc = c; mc.macro = true; Cfg f{}; f.solver = 2; f.maxit = 12; f.tol = 1e-3; f.lam0 = 1e-3;
      solve(mc, f, nullptr, mid);
    }
    for (int j = 0; j < m; j++) {
      size_t id = (size_t)i * m + j; real x[NV], best[NV]; real be = 1e300; bool seeded = false;
      const double* r = rnd ? rnd + id * cfg->screen * N : nullptr;
      if (cfg->seed == 3) { std::memcpy(best, given + id * N, sizeof(real) * N); seeded = true; }
      else for (int q = 0; q < cfg->screen; q++, r += N) {
        if (cfg->seed == 1) for (int a = 0; a < k; a++) {  // Box-Muller per vertex
          real s = cfg->jitter * std::sqrt(-2 * std::log(1 - r[2 * a])), t = 2 * PI * r[2 * a + 1];
          x[2 * a] = std::clamp(mid[2 * a] + s * std::cos(t), -sc->half, sc->half);
          x[2 * a + 1] = std::clamp(mid[2 * a + 1] + s * std::sin(t), -sc->half, sc->half);
        } else for (int a = 0; a < N; a++) x[a] = (2 * r[a] - 1) * sc->half;
        if (cfg->seed == 2 && !traced(c, x)) continue;
        if (cfg->screen == 1) { std::memcpy(best, x, sizeof x); seeded = true; break; }
        Sys S; fermat<false>(c, x, S);
        if (S.E < be) { be = S.E; std::memcpy(best, x, sizeof x); seeded = true; }
      }
      ok[id] = seeded && solve(c, *cfg, net, best);
      for (int a = 0; a < N; a++) X[id * N + a] = seeded ? best[a] : 0;
    }
  }
  auto t1 = std::chrono::steady_clock::now();
  counts[0] = ct.hess; counts[1] = ct.grad; counts[2] = ct.net; counts[3] = ct.iters;
  return std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
}

// Polishes in double precision and classifies: 0 valid, 1 not specular, 2 wrong branch,
// 3 occluded or wrong medium, 4 left the domain. err: largest angle between the exact
// reflected/refracted direction and the next path segment.
API void verify(const Scene* sc, const double* surfs, int n, const int* geom, const double* D, const double* L,
                double* X, uint8_t* code, double* err, double* weight) {
  int k = sc->k, N = 2 * k; Count ct;
  for (int i = 0; i < n; i++) {
    const Surf* s = (const Surf*)(surfs + (size_t)geom[i] * sc->ns * SURF);
    Ctx c{sc, s, {D[3 * i], D[3 * i + 1], D[3 * i + 2]}, {L[3 * i], L[3 * i + 1], L[3 * i + 2]}, &ct, false};
    double* x = X + (size_t)i * N; Sys S; real dx[NV], neg[NV], old[NV];
    std::memcpy(old, x, sizeof(real) * N);
    for (int it = 0; it < 4; it++) {
      fermat<true>(c, x, S); if (S.E < 1e-26) break;
      for (int a = 0; a < N; a++) neg[a] = -S.C[a];
      if (!tridiagonal(k, S, neg, dx)) break;
      for (int a = 0; a < N; a++) x[a] += dx[a];
    }
    real mv = 0; for (int a = 0; a < N; a++) mv = std::max(mv, std::fabs(x[a] - old[a]));
    err[i] = PI; weight[i] = 0;
    if (!inside(k, x, sc->half)) { code[i] = 4; continue; }
    if (!(mv < 1e-2)) { code[i] = 1; continue; }
    Vec p[MV + 2]; p[0] = c.D; p[k + 1] = c.L;
    for (int a = 0; a < k; a++) p[a + 1] = {x[2 * a], x[2 * a + 1], eval<false>(s[sc->surf[a]], x[2 * a], x[2 * a + 1]).h};
    bool branch = true, law = true; real worst = 0;
    for (int a = 0; a < k; a++) {
      Vec d = p[a + 1] - p[a], e = p[a + 2] - p[a + 1], o; d = (1 / std::sqrt(dot(d, d))) * d; e = (1 / std::sqrt(dot(e, e))) * e;
      Geo g = eval<false>(s[sc->surf[a]], p[a + 1].x, p[a + 1].y); Vec nn{-g.hu, -g.hv, 1};
      if ((dot(d, nn) * dot(e, nn) < 0) != (bool)sc->refl[a]) branch = false;
      if (!bounce(s[sc->surf[a]], p[a + 1], d, sc->refl[a], sc->n[a], sc->n[a + 1], o)) { law = false; continue; }
      Vec q = o - e; worst = std::max(worst, 2 * std::asin(std::min(real(1), real(.5) * std::sqrt(dot(q, q)))));
    }
    err[i] = worst;
    if (!branch) { code[i] = 2; continue; }
    if (!law || worst > 1e-6) { code[i] = 1; continue; }
    // Every segment must stay in its medium: constant, predicted side of every surface.
    bool clear = true; int side[MV];
    for (int q = 0; q < sc->ns; q++) side[q] = c.D.z > eval<false>(s[q], c.D.x, c.D.y).h ? 1 : -1;
    for (int j = 0; j <= k && clear; j++) {
      for (int q = 0; q < sc->ns && clear; q++) for (int t = 0; t < 400; t++) {
        real a = (t + real(.5)) / 400; Vec z = p[j] + a * (p[j + 1] - p[j]);
        if (std::fabs(z.x) > sc->half || std::fabs(z.y) > sc->half) continue;  // past the edge of the sheet
        if ((z.z - eval<false>(s[q], z.x, z.y).h) * side[q] < -1e-9) { clear = false; break; }
      }
      if (j < k && !sc->refl[j]) side[sc->surf[j]] *= -1;
    }
    code[i] = clear ? 0 : 3;
    // Relative caustic intensity of the root: |d(first direction)/d(light position)| up to constants.
    // Solve J dx = e_last coupling to the light, take the 2x2 block for the first vertex.
    if (clear) {
      Sys Q; fermat<true>(c, x, Q); real B[2][NV]; Vec w = p[k + 1] - p[k]; real il = 1 / std::sqrt(dot(w, w)); w = il * w;
      Geo g = eval<false>(s[sc->surf[k - 1]], p[k].x, p[k].y);
      Vec tu{1, 0, g.hu}, tv{0, 1, g.hv}; Vec ex{1, 0, 0}, ey{0, 1, 0};
      auto proj = [&](Vec a, Vec b) { return sc->n[k] * il * (dot(a, b) - dot(a, w) * dot(b, w)); };
      bool good = true;
      for (int a = 0; a < 2; a++) {
        real rhs[NV] = {}; rhs[N - 2] = proj(tu, a ? ey : ex); rhs[N - 1] = proj(tv, a ? ey : ex);
        good &= tridiagonal(k, Q, rhs, B[a]);
      }
      Vec d0 = p[1] - p[0]; real r2 = dot(d0, d0); Geo g0 = eval<false>(s[sc->surf[0]], p[1].x, p[1].y);
      real cosA = std::fabs(-d0.x * g0.hu - d0.y * g0.hv + d0.z) / std::sqrt(r2);
      weight[i] = good ? std::fabs(B[0][0] * B[1][1] - B[0][1] * B[1][0]) * cosA / r2 : 0;
    }
  }
}

// Diagnostics used by the tests and by Python training parity checks.
API void residual(const Scene* sc, const double* surfs, int n, const int* geom, const double* D, const double* L,
                  int kind, const double* X, double* C, double* J) {
  Count ct; int N = 2 * sc->k;
  for (int i = 0; i < n; i++) {
    Ctx c{sc, (const Surf*)(surfs + (size_t)geom[i] * sc->ns * SURF), {D[3 * i], D[3 * i + 1], D[3 * i + 2]},
          {L[3 * i], L[3 * i + 1], L[3 * i + 2]}, &ct, false};
    Sys S{}; system(c, X + (size_t)i * N, S, kind);
    for (int a = 0; a < N; a++) C[(size_t)i * N + a] = S.C[a];
    double* o = J + (size_t)i * N * N; std::fill(o, o + N * N, 0.);
    for (int v = 0; v < sc->k; v++) for (int r = 0; r < 2; r++) for (int q = 0; q < 2; q++) {
      o[(2 * v + r) * N + 2 * v + q] = S.Jd[v][2 * r + q];
      if (v + 1 < sc->k) o[(2 * v + r) * N + 2 * v + 2 + q] = S.Ju[v][2 * r + q];
      if (v) o[(2 * v + r) * N + 2 * v - 2 + q] = S.Jl[v][2 * r + q];
    }
  }
}
API void learned(const Scene* sc, const double* surfs, int n, const int* geom, const double* D, const double* L,
                 const Net* net, const double* X, double* dX) {
  Count ct; int N = 2 * sc->k;
  for (int i = 0; i < n; i++) {
    Ctx c{sc, (const Surf*)(surfs + (size_t)geom[i] * sc->ns * SURF), {D[3 * i], D[3 * i + 1], D[3 * i + 2]},
          {L[3 * i], L[3 * i + 1], L[3 * i + 2]}, &ct, false};
    Sys S; fermat<true>(c, X + (size_t)i * N, S); propose(*net, c, X + (size_t)i * N, S, dX + (size_t)i * N);
  }
}
// Cost of one surface evaluation, one full classical iteration and one network proposal, in ns.
API void microbench(const Scene* sc, const double* surfs, const double* D, const double* L, const Net* net,
                    const double* X, int reps, double* out) {
  Count ct; Ctx c{sc, (const Surf*)surfs, {D[0], D[1], D[2]}, {L[0], L[1], L[2]}, &ct, false};
  real x[NV], acc = 0; std::memcpy(x, X, sizeof(real) * 2 * sc->k); Sys S; real dx[NV], neg[NV];
  using clk = std::chrono::steady_clock; auto ns = [&](clk::time_point a) { return std::chrono::duration<double, std::nano>(clk::now() - a).count() / reps; };
  auto t = clk::now(); for (int i = 0; i < reps; i++) { Geo g = eval<false>(c.s[0], x[0] + acc * 1e-30, x[1]); acc += g.h + g.hu + g.hv; } out[0] = ns(t);
  t = clk::now(); for (int i = 0; i < reps; i++) { Geo g = eval<true>(c.s[0], x[0] + acc * 1e-30, x[1]); acc += g.h + g.huu + g.huv + g.hvv; } out[1] = ns(t);
  t = clk::now(); for (int i = 0; i < reps; i++) { x[0] = X[0] + acc * 1e-30; fermat<true>(c, x, S); for (int a = 0; a < 2 * sc->k; a++) neg[a] = -S.C[a]; tridiagonal(sc->k, S, neg, dx); acc += dx[0]; } out[2] = ns(t);
  t = clk::now(); for (int i = 0; i < reps; i++) { x[0] = X[0] + acc * 1e-30; published(c, x, S, 2); for (int a = 0; a < 2 * sc->k; a++) neg[a] = -S.C[a]; tridiagonal(sc->k, S, neg, dx); acc += dx[0]; } out[3] = ns(t);
  if (net) {
    fermat<true>(c, X, S); History m; t = clk::now();
    for (int i = 0; i < reps; i++) {
      x[0] = X[0] + acc * 1e-30;
      if (net->mode == 1) descend(*net, sc->k, S.C, m, dx); else propose(*net, c, x, S, dx);
      acc += dx[0];
    }
    out[4] = ns(t);
  }
  out[5] = acc;
}
