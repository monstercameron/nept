// Moving water caustics: photon tracing, relaxation and density estimation. Single thread, no dependencies.
//
// Vertical parallel light refracts at z = h(u,t) and lands on the receiver. Uniform emission in u is uniform in flux,
// so every photon carries the same energy. Domain is [0,1]^2 on the receiver, in units of the image width.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#define API extern "C" __declspec(dllexport)
using real = double;
constexpr int WAVES = 8, NEAR = 16, WIDE = 40;
constexpr real PI = 3.14159265358979323846, MARGIN = .35;  // emission covers [-MARGIN, 1+MARGIN]^2

struct Scene {  // mirrored in common.py
  int waves, pad;
  real kx[WAVES], ky[WAVES], om[WAVES], ph[WAVES], a[WAVES];
  real depth, depth2, edge, rough, eta;  // x > edge is a raised floor at depth2; edge > 1 disables it
};
struct Config {  // mirrored in common.py
  int n;         // photons emitted per frame
  int emission;  // 0 fixed low discrepancy, 1 fresh random every frame
  int guard;     // 0 none, 1 principal components + damping, 2 same ray sheet + footprint cap
  int iters, rebuild, neighbours;  // rebuild: iterations per neighbour search
  int splat;     // 0 fixed radius, 1 k-nearest radius, 2 photon differential
  int seed;
  real alpha;    // step size
  real scale;    // kernel radius relative to the k-nearest radius or footprint
  real px;       // fixed radius, or smallest radius, in pixels
  real guard_hi; // guard 1: normalised variance above which a photon moves freely
  real cap;      // guard 2: largest displacement in footprints
  real keep;     // share of last frame's displacement used as start
  real ema;      // weight of the new image in the temporal blend, 1 = off
};
struct Stats { real trace, relax, splat, landed, moved, outside, carried; };

static real now() {
  using namespace std::chrono;
  return duration<real>(steady_clock::now().time_since_epoch()).count();
}
static uint64_t mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
static real unit(uint64_t h) { return (h >> 11) * 0x1.0p-53; }

struct Photon { real x, y, J[4]; int id, patch; };  // J = d landing / d emission, row major

// Landing point of the ray entering at (u,v). patch -1: hit the riser between the two floors.
template <bool DIFF>
static Photon land(const Scene& s, real t, real u, real v, real r0, real r1) {
  real h = 0, gx = 0, gy = 0, hxx = 0, hxy = 0, hyy = 0;
  for (int j = 0; j < s.waves; j++) {
    real th = s.kx[j] * u + s.ky[j] * v - s.om[j] * t + s.ph[j], c = s.a[j] * std::cos(th), q = s.a[j] * std::sin(th);
    h += c;
    gx -= q * s.kx[j];
    gy -= q * s.ky[j];
    if constexpr (DIFF) {
      hxx -= c * s.kx[j] * s.kx[j];
      hxy -= c * s.kx[j] * s.ky[j];
      hyy -= c * s.ky[j] * s.ky[j];
    }
  }
  // Snell's law for direction (0,0,-1): horizontal over vertical direction = F(q) * grad h, with q = |grad h|^2.
  real q = gx * gx + gy * gy, S = std::sqrt(1 + (1 - s.eta * s.eta) * q), den = s.eta * q + S, F = (S - s.eta) / den;
  real sx = F * gx + r0, sy = F * gy + r1;
  Photon p{};
  real H = h + s.depth2;
  p.x = u + H * sx;
  p.patch = 1;
  if (!(p.x > s.edge)) {
    H = h + s.depth;
    p.x = u + H * sx;
    p.patch = p.x > s.edge ? -1 : 0;
  }
  p.y = v + H * sy;
  if constexpr (DIFF) {
    real dS = (1 - s.eta * s.eta) / (2 * S), dF = (dS * den - (S - s.eta) * (s.eta + dS)) / (den * den);
    real qx = 2 * (gx * hxx + gy * hxy), qy = 2 * (gx * hxy + gy * hyy);  // dq/du, dq/dv
    p.J[0] = 1 + sx * gx + H * (dF * gx * qx + F * hxx);
    p.J[1] = sx * gy + H * (dF * gx * qy + F * hxy);
    p.J[2] = sy * gx + H * (dF * gy * qx + F * hxy);
    p.J[3] = 1 + sy * gy + H * (dF * gy * qy + F * hyy);
  }
  return p;
}

static void emit(const Scene& s, const Config& c, int frame, int i, real& u, real& v, real& r0, real& r1) {
  const real W = 1 + 2 * MARGIN;
  uint64_t f = c.emission ? frame + 1 : 0, key = mix(mix(uint64_t(c.seed) << 32 | f) + uint64_t(i));
  if (c.emission) {
    u = unit(key);
    v = unit(mix(key ^ 1));
  } else {  // additive recurrence with the plastic number, shifted by the seed
    u = std::fmod((i + 1) * 0.7548776662466927 + unit(mix(uint64_t(c.seed) * 2 + 1)), 1.);
    v = std::fmod((i + 1) * 0.5698402909980532 + unit(mix(uint64_t(c.seed) * 2 + 2)), 1.);
  }
  u = u * W - MARGIN;
  v = v * W - MARGIN;
  r0 = r1 = 0;
  if (s.rough > 0) {
    real m = s.rough * std::sqrt(-2 * std::log(1 - unit(mix(key ^ 2)))), a = 2 * PI * unit(mix(key ^ 3));
    r0 = m * std::cos(a);
    r1 = m * std::sin(a);
  }
}

// Uniform grid with points sorted by cell.
struct Grid {
  int G = 1;
  std::vector<int> start, order;
  std::vector<real> x, y;
  std::vector<int8_t> patch;
  int cell(real v) const { return std::clamp(int(v * G), 0, G - 1); }
  void build(const std::vector<Photon>& p) {
    int n = int(p.size());
    G = std::clamp(int(std::sqrt(n / 3.)), 1, 2048);
    start.assign(G * G + 1, 0);
    order.resize(n), x.resize(n), y.resize(n), patch.resize(n);
    std::vector<int> c(n);
    for (int i = 0; i < n; i++) start[(c[i] = cell(p[i].y) * G + cell(p[i].x)) + 1]++;
    for (int i = 0; i < G * G; i++) start[i + 1] += start[i];
    std::vector<int> at(start.begin(), start.end() - 1);
    for (int i = 0; i < n; i++) {
      int k = at[c[i]]++;
      order[k] = i, x[k] = p[i].x, y[k] = p[i].y, patch[k] = int8_t(p[i].patch);
    }
  }
  // K nearest points on the same surface, nearest first. Excludes `self`. Returns how many exist.
  int nearest(real qx, real qy, int pt, int self, int K, int* id, real* d2) const {
    int cx = cell(qx), cy = cell(qy), m = 0;
    real w = 1. / G;
    for (int r = 0; r < G; r++) {
      for (int j = std::max(0, cy - r); j <= std::min(G - 1, cy + r); j++) {
        int step = (j == cy - r || j == cy + r || r == 0) ? 1 : 2 * r;
        for (int i = cx - r; i <= cx + r; i += step) {
          if (i < 0 || i >= G) continue;
          for (int k = start[j * G + i]; k < start[j * G + i + 1]; k++) {
            if (patch[k] != pt || order[k] == self) continue;
            real dx = x[k] - qx, dy = y[k] - qy, d = dx * dx + dy * dy;
            if (m == K && d >= d2[K - 1]) continue;
            int a = m < K ? m++ : K - 1;
            for (; a > 0 && d2[a - 1] > d; a--) d2[a] = d2[a - 1], id[a] = id[a - 1];
            d2[a] = d, id[a] = order[k];
          }
        }
      }
      if (m == K) {  // done once the scanned square contains the whole search circle
        real in = 1e9;
        if (cx - r > 0) in = std::min(in, qx - (cx - r) * w);
        if (cy - r > 0) in = std::min(in, qy - (cy - r) * w);
        if (cx + r < G - 1) in = std::min(in, (cx + r + 1) * w - qx);
        if (cy + r < G - 1) in = std::min(in, (cy + r + 1) * w - qy);
        if (d2[K - 1] <= in * in) break;
      }
    }
    return m;
  }
};

// Principal axes of a symmetric 2x2 matrix. (cx,cy) belongs to the larger value l1.
static void axes(real a, real b, real d, real& l1, real& l2, real& cx, real& cy) {
  real m = .5 * (a + d), r = std::hypot(.5 * (a - d), b);
  l1 = m + r, l2 = std::max(0., m - r);
  real th = .5 * std::atan2(2 * b, a - d);
  cx = std::cos(th), cy = std::sin(th);
}

static real mirror(real v, real lo, real hi) {
  if (v < lo) v = 2 * lo - v;
  if (v > hi) v = 2 * hi - v;
  return std::clamp(v, lo, hi);
}

static void relax(const Scene& s, const Config& c, std::vector<Photon>& p, const std::vector<real>& home) {
  int n = int(p.size()), K = std::clamp(c.neighbours, 1, NEAR);
  const real s0 = (1 + 2 * MARGIN) / std::sqrt(real(c.n));  // emission spacing
  std::vector<int> nb(size_t(n) * K), count(n);
  std::vector<real> next(2 * size_t(n)), ax, foot;
  if (c.guard == 1) ax.resize(3 * size_t(n));
  if (c.guard == 2) {
    foot.resize(4 * size_t(n));
    for (int i = 0; i < n; i++) {
      const real* J = p[i].J;
      real l1, l2, *f = &foot[4 * size_t(i)];
      axes(J[0] * J[0] + J[1] * J[1], J[0] * J[2] + J[1] * J[3], J[2] * J[2] + J[3] * J[3], l1, l2, f[0], f[1]);
      f[2] = c.cap * s0 * std::sqrt(l1), f[3] = c.cap * s0 * std::sqrt(l2);
    }
  }
  Grid g;
  for (int it = 0; it < c.iters; it++) {
    if (it % std::max(1, c.rebuild) == 0) {
      g.build(p);
      int want = c.guard == 1 ? WIDE : K, id[WIDE];
      real d2[WIDE];
      for (int q = 0; q < n; q++) {  // visit in grid order for cache locality
        int i = g.order[q], m = g.nearest(p[i].x, p[i].y, p[i].patch, i, want, id, d2);
        count[i] = std::min(m, K);
        std::copy(id, id + count[i], &nb[size_t(i) * K]);
        if (c.guard == 1) {
          real mx = 0, my = 0, xx = 0, xy = 0, yy = 0, l1, l2, cx = 1, cy = 0, w = 1;
          for (int k = 0; k < m; k++) {
            real dx = p[id[k]].x - p[i].x, dy = p[id[k]].y - p[i].y;
            mx += dx, my += dy, xx += dx * dx, xy += dx * dy, yy += dy * dy;
          }
          if (m > 2) {
            real f = 1. / m, r2 = std::max(d2[m - 1], 1e-30);
            mx *= f, my *= f;
            axes(xx * f - mx * mx, xy * f - mx * my, yy * f - my * my, l1, l2, cx, cy);
            const real lo = .25 - 16 / (9 * PI * PI);  // variance across the edge of a half disc, radius 1
            w = std::clamp((l2 / r2 - lo) / std::max(1e-6, c.guard_hi - lo), 0., 1.);
          }
          ax[3 * size_t(i)] = cx, ax[3 * size_t(i) + 1] = cy, ax[3 * size_t(i) + 2] = w;
        }
      }
    }
    for (int q = 0; q < n; q++) {
      int i = g.order[q], m = count[i];
      const int* id = &nb[size_t(i) * K];
      real r2 = 0, fx = 0, fy = 0, X = p[i].x, Y = p[i].y;
      bool det = p[i].J[0] * p[i].J[3] > p[i].J[1] * p[i].J[2];
      for (int k = 0; k < m; k++) {
        real dx = p[id[k]].x - X, dy = p[id[k]].y - Y;
        r2 = std::max(r2, dx * dx + dy * dy);
      }
      real r = std::sqrt(r2);
      int used = 0;
      for (int k = 0; k < m; k++) {
        const Photon& o = p[id[k]];
        if (c.guard == 2 && (o.J[0] * o.J[3] > o.J[1] * o.J[2]) != det) continue;  // other ray sheet
        real dx = X - o.x, dy = Y - o.y, w = r / (std::sqrt(dx * dx + dy * dy) + 1e-12) - 1;
        fx += dx * w, fy += dy * w, used++;
      }
      if (used) fx *= c.alpha / used, fy *= c.alpha / used;
      if (c.guard == 1) {
        const real *e = &ax[3 * size_t(i)], across = (1 - e[2]) * (-fx * e[1] + fy * e[0]);  // (-e1,e0): minor axis
        fx += across * e[1], fy -= across * e[0];
        real lim = .3 * r + 1e-30, damp = std::exp2(-(fx * fx + fy * fy) / (lim * lim));
        fx *= damp, fy *= damp;
      }
      real dx = X + fx - home[2 * size_t(i)], dy = Y + fy - home[2 * size_t(i) + 1];
      if (c.guard == 2) {
        const real* f = &foot[4 * size_t(i)];
        real a = std::clamp(dx * f[0] + dy * f[1], -f[2], f[2]), b = std::clamp(-dx * f[1] + dy * f[0], -f[3], f[3]);
        dx = a * f[0] - b * f[1], dy = a * f[1] + b * f[0];
      }
      real split = std::clamp(s.edge, 0., 1.);
      next[2 * size_t(i)] = mirror(home[2 * size_t(i)] + dx, p[i].patch ? split : 0, p[i].patch ? 1 : split);
      next[2 * size_t(i) + 1] = mirror(home[2 * size_t(i) + 1] + dy, 0, 1);
    }
    for (int i = 0; i < n; i++) p[i].x = next[2 * size_t(i)], p[i].y = next[2 * size_t(i) + 1];
  }
}

// Every photon deposits exactly its own flux, only on pixels of its own surface.
static void splat(const Scene& s, const Config& c, const std::vector<Photon>& p, int P, real* img) {
  std::fill(img, img + size_t(P) * P, 0.);
  int n = int(p.size()), col = s.edge >= 1 ? P : std::clamp(int(std::lround(s.edge * P)), 0, P);
  const real W = 1 + 2 * MARGIN, flux = W * W / c.n * P * P, s0 = W / std::sqrt(real(c.n)), rmin = c.px / P;
  Grid g;
  if (c.splat == 1) g.build(p);
  std::vector<real> w;
  for (int q = 0; q < n; q++) {
    int i = c.splat == 1 ? g.order[q] : q;
    real a = rmin, b = rmin, cx = 1, cy = 0;
    if (c.splat == 1) {
      int id[12];
      real d2[12];
      int m = g.nearest(p[i].x, p[i].y, p[i].patch, i, 12, id, d2);
      a = b = std::max(rmin, m ? c.scale * std::sqrt(d2[m - 1]) : rmin);
    } else if (c.splat == 2) {
      const real* J = p[i].J;
      real l1, l2;
      axes(J[0] * J[0] + J[1] * J[1], J[0] * J[2] + J[1] * J[3], J[2] * J[2] + J[3] * J[3], l1, l2, cx, cy);
      a = std::max(rmin, c.scale * s0 * std::sqrt(l1)), b = std::max(rmin, c.scale * s0 * std::sqrt(l2));
    }
    a = std::min(a, .15), b = std::min(b, .15);
    real ex = std::hypot(a * cx, b * cy), ey = std::hypot(a * cy, b * cx);  // half size of the bounding box
    int lo = p[i].patch ? col : 0, hi = p[i].patch ? P : col;
    int x0 = std::max(lo, int(std::ceil((p[i].x - ex) * P - .5))), x1 = std::min(hi - 1, int(std::floor((p[i].x + ex) * P - .5)));
    int y0 = std::max(0, int(std::ceil((p[i].y - ey) * P - .5))), y1 = std::min(P - 1, int(std::floor((p[i].y + ey) * P - .5)));
    real sum = 0;
    w.clear();
    for (int y = y0; y <= y1; y++)
      for (int x = x0; x <= x1; x++) {
        real dx = (x + .5) / P - p[i].x, dy = (y + .5) / P - p[i].y;
        real e = (dx * cx + dy * cy) / a, f = (dy * cx - dx * cy) / b, k = std::max(0., 1 - e * e - f * f);
        w.push_back(k), sum += k;
      }
    if (sum > 1e-9) {
      size_t k = 0;
      for (int y = y0; y <= y1; y++)
        for (int x = x0; x <= x1; x++) img[size_t(y) * P + x] += flux * w[k++] / sum;
    } else {
      int x = std::clamp(int(p[i].x * P), lo, hi - 1), y = std::clamp(int(p[i].y * P), 0, P - 1);
      img[size_t(y) * P + x] += flux;
    }
  }
}

// One frame. `shift` (n x 2) and `on` (n) carry displacements between frames; on = 1 + surface, 0 = none.
// `last` is the previous blended image. points, if given, receives x, y, home x, home y, surface per emitted photon.
API void frame(const Scene* s, const Config* c, real t, int index, int P, real* shift, int8_t* on, real* last, real* img,
               Stats* out, real* points) {
  *out = {};
  real T0 = now();
  bool diff = c->splat == 2 || (c->guard == 2 && c->iters > 0);
  std::vector<Photon> p;
  p.reserve(size_t(c->n));
  for (int i = 0; i < c->n; i++) {
    real u, v, r0, r1;
    emit(*s, *c, index, i, u, v, r0, r1);
    Photon q = diff ? land<true>(*s, t, u, v, r0, r1) : land<false>(*s, t, u, v, r0, r1);
    q.id = i;
    if (q.patch >= 0 && q.x >= 0 && q.x <= 1 && q.y >= 0 && q.y <= 1) p.push_back(q);
    else on[i] = 0;
  }
  real T1 = now();
  std::vector<real> home;
  if (c->iters > 0) {
    if (p.size() > 1) {  // put neighbours next to each other in memory once
      Grid g;
      g.build(p);
      std::vector<Photon> sorted(p.size());
      for (size_t k = 0; k < p.size(); k++) sorted[k] = p[g.order[k]];
      p.swap(sorted);
    }
    home.resize(2 * p.size());
    for (size_t k = 0; k < p.size(); k++) {
      Photon& q = p[k];
      home[2 * k] = q.x, home[2 * k + 1] = q.y;
      if (c->keep > 0 && on[q.id] == 1 + q.patch) {
        real split = std::clamp(s->edge, 0., 1.);
        q.x = mirror(q.x + c->keep * shift[2 * size_t(q.id)], q.patch ? split : 0, q.patch ? 1 : split);
        q.y = mirror(q.y + c->keep * shift[2 * size_t(q.id) + 1], 0, 1);
        out->carried++;
      }
    }
    relax(*s, *c, p, home);
    for (size_t k = 0; k < p.size(); k++) {
      size_t i = size_t(p[k].id);
      shift[2 * i] = p[k].x - home[2 * k], shift[2 * i + 1] = p[k].y - home[2 * k + 1];
      on[i] = int8_t(1 + p[k].patch);
    }
  }
  real T2 = now();
  splat(*s, *c, p, P, img);
  if (c->ema < 1) {
    for (size_t k = 0; k < size_t(P) * P; k++) img[k] = last[k] = index ? c->ema * img[k] + (1 - c->ema) * last[k] : img[k];
  }
  real T3 = now();
  out->trace = T1 - T0, out->relax = T2 - T1, out->splat = T3 - T2, out->landed = real(p.size());
  for (size_t k = 0; k < p.size(); k++) {  // checks, not timed
    if (!home.empty()) out->moved += std::hypot(p[k].x - home[2 * k], p[k].y - home[2 * k + 1]) * P / p.size();
    real split = std::clamp(s->edge, 0., 1.);
    if (p[k].x < (p[k].patch ? split : 0) || p[k].x > (p[k].patch ? 1 : split) || p[k].y < 0 || p[k].y > 1) out->outside++;
  }
  if (points) {
    std::fill(points, points + 5 * size_t(c->n), -1.);
    for (size_t k = 0; k < p.size(); k++) {
      real* q = points + 5 * size_t(p[k].id);
      q[0] = p[k].x, q[1] = p[k].y, q[2] = home.empty() ? p[k].x : home[2 * k], q[3] = home.empty() ? p[k].y : home[2 * k + 1];
      q[4] = p[k].patch;
    }
  }
}

// Pixel averages from an m x m emission grid. Every row and column is offset differently, so grid lines do not line up
// with pixels. `shift` in [0,1) moves the whole pattern.
API void reference(const Scene* s, real t, int m, real shift, int P, real* img) {
  std::fill(img, img + size_t(P) * P, 0.);
  const real W = 1 + 2 * MARGIN, flux = W * W / (real(m) * m) * P * P;
  Scene q = *s;
  Config c{};
  c.emission = 1;
  c.seed = 12345 + int(shift * 1000);
  for (int j = 0; j < m; j++)
    for (int i = 0; i < m; i++) {
      real u, v, r0 = 0, r1 = 0;
      if (s->rough > 0) emit(q, c, 0, j * m + i, u, v, r0, r1);
      Photon p = land<false>(*s, t, (i + std::fmod(shift + j * .6180339887498949, 1.)) / m * W - MARGIN,
                             (j + std::fmod(shift + i * .4142135623730951, 1.)) / m * W - MARGIN, r0, r1);
      if (p.patch < 0 || p.x < 0 || p.x >= 1 || p.y < 0 || p.y >= 1) continue;
      img[size_t(int(p.y * P)) * P + int(p.x * P)] += flux;
    }
}

// Test access: landing point, surface and derivatives for given emission points.
API void landings(const Scene* s, real t, int n, const real* uv, real* out) {
  for (int i = 0; i < n; i++) {
    Photon p = land<true>(*s, t, uv[2 * i], uv[2 * i + 1], 0, 0);
    real* o = out + 7 * i;
    o[0] = p.x, o[1] = p.y, o[2] = p.patch;
    std::copy(p.J, p.J + 4, o + 3);
  }
}

API void neighbours(int n, const real* xy, const int* patch, int K, int* id, real* d2) {
  std::vector<Photon> p(n);
  for (int i = 0; i < n; i++) p[i].x = xy[2 * i], p[i].y = xy[2 * i + 1], p[i].patch = patch[i], p[i].id = i;
  Grid g;
  g.build(p);
  for (int i = 0; i < n; i++) {
    int m = g.nearest(p[i].x, p[i].y, p[i].patch, i, K, id + size_t(i) * K, d2 + size_t(i) * K);
    for (int k = m; k < K; k++) id[size_t(i) * K + k] = -1;
  }
}
