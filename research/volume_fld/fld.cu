// Stencils for flux-limited diffusion. T is float or double, defined by the host.
// Cells are stored as x*NY*NZ + y*NZ + z.

__device__ T limiter(T R) {
  if (R < T(.3)) {
    T s = R*R;
    return T(1)/3-s*(T(1)/45-s*(T(2)/945-s/4725));
  }
  return (1/tanh(R)-1/R)/R;
}

struct Grid {
  int n[3], s[3];
  T h, wall;
  __device__ Grid(int x, int y, int z, double h_, double wall_) : h(h_), wall(wall_) {
    n[0] = x; n[1] = y; n[2] = z;
    s[0] = y*z; s[1] = z; s[2] = 1;
  }
  __device__ int size() const { return int(n[0])*s[0]; }
  __device__ void at(int i, int c[3]) const {
    c[0] = i/s[0]; c[1] = i/s[1]%n[1]; c[2] = i%n[2];
  }
  // D at a cell. Central gradient, one-sided at a wall.
  __device__ T coef(const T* phi, T st, int i, const int c[3], bool classic) const {
    if (classic) return 1/(3*st);
    T g = 0;
    for (int a = 0; a < 3; a++) {
      if (n[a] == 1) continue;
      bool lo = c[a] > 0, hi = c[a] < n[a]-1;
      T d = (phi[hi ? i+s[a] : i]-phi[lo ? i-s[a] : i])/(h*(lo+hi));
      g += d*d;
    }
    return limiter(sqrt(g)/max(st*phi[i], T(1e-20)))/st;
  }
  // A(phi) = diag*phi - off.
  __device__ void row(const T* phi, const T* D, T Di, T sa, int i, const int c[3], T& diag, T& off) const {
    diag = sa; off = 0;
    T leak = 1/(h*(wall+h/(2*max(Di, T(1e-20)))));
    for (int a = 0; a < 3; a++) for (int e = -1; e < 2; e += 2) {
      int k = c[a]+e;
      if (k < 0 || k >= n[a]) { diag += leak; continue; }
      int j = i+e*s[a];
      T f = (Di+D[j])/(2*h*h);
      diag += f; off += f*phi[j];
    }
  }
};

extern "C" __global__ void coefficient(const T* phi, const T* st, T* D, int x, int y, int z, double h, int classic) {
  Grid g(x, y, z, h, 2);
  int i = blockIdx.x*blockDim.x+threadIdx.x, c[3];
  if (i >= g.size()) return;
  g.at(i, c);
  D[i] = g.coef(phi, st[i], i, c, classic);
}

// One color in place. Its own D follows phi unless frozen. Neighbors have the other color, so nothing races.
extern "C" __global__ void relax(T* phi, T* D, const T* q, const T* st, const T* sa, int x, int y, int z, double h,
                                 double wall, int color, double omega, int frozen, int classic) {
  Grid g(x, y, z, h, wall);
  int i = blockIdx.x*blockDim.x+threadIdx.x, c[3];
  if (i >= g.size()) return;
  g.at(i, c);
  if (((c[0]+c[1]+c[2])&1) != color) return;
  if (!frozen) D[i] = g.coef(phi, st[i], i, c, classic);
  T diag, off;
  g.row(phi, D, D[i], sa[i], i, c, diag, off);
  phi[i] = max(T(omega)*(q[i]+off)/diag+T(1-omega)*phi[i], T(0));
}

// r = q - A(phi), or q = A(phi) + r for a coarse right-hand side.
extern "C" __global__ void balance(const T* phi, const T* D, T* q, const T* sa, T* r, int x, int y, int z, double h,
                                   double wall, int build) {
  Grid g(x, y, z, h, wall);
  int i = blockIdx.x*blockDim.x+threadIdx.x, c[3];
  if (i >= g.size()) return;
  g.at(i, c);
  T diag, off;
  g.row(phi, D, D[i], sa[i], i, c, diag, off);
  if (build) q[i] = diag*phi[i]-off+r[i]; else r[i] = q[i]+off-diag*phi[i];
}

// Average two fine fields onto a coarse grid of x, y, z cells. The second result is also copied to c.
extern "C" __global__ void down(const T* fa, const T* fb, T* a, T* b, T* copy, int x, int y, int z) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= x*y*z) return;
  int cx = i/(y*z), cy = i/z%y, cz = i%z;
  T u = 0, v = 0;
  for (int k = 0; k < 8; k++) {
    int j = ((2*cx+(k>>2))*2*y+2*cy+(k>>1&1))*2*z+2*cz+(k&1);
    u += fa[j]; v += fb[j];
  }
  a[i] = u/8; b[i] = v/8; copy[i] = v/8;
}

// Add damp*trilinear(a - b) to the fine grid of x, y, z cells. Keep at least a tenth of phi.
extern "C" __global__ void up(const T* a, const T* b, T* phi, int x, int y, int z, double damp) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= x*y*z) return;
  int c[3] = {int(i/(y*z)), int(i/z%y), int(i%z)}, m[3] = {int(x/2), int(y/2), int(z/2)}, p[3][2];
  for (int k = 0; k < 3; k++) {
    p[k][0] = c[k]/2;
    p[k][1] = min(max(p[k][0]+(c[k]&1 ? 1 : -1), 0), m[k]-1);
  }
  T sum = 0;
  for (int k = 0; k < 8; k++) {
    int u = k>>2, v = k>>1&1, w = k&1;
    int j = (p[0][u]*m[1]+p[1][v])*m[2]+p[2][w];
    sum += (u ? T(.25) : T(.75))*(v ? T(.25) : T(.75))*(w ? T(.25) : T(.75))*(a[j]-b[j]);
  }
  phi[i] = max(phi[i]+T(damp)*sum, T(.1)*phi[i]);
}
