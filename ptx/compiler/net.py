"""The two network kernels of the cloth solver, one warp per tile of vertices.

The captured kernels handle four vertices on 96 lanes. Every tile streams the
whole 230 KB weight set through its core and converts each half to a float
first. Here one warp handles `tile` vertices: a lane owns every 32nd output
channel, multiplies weight and input words as packed halves without any
conversion, and exchanges values with other lanes through shuffles.
"""

HELPERS = """
fn wide(x:u32)->f32{let h=unpack2x16float(x);return h.x+h.y;}
"""


NEAR = 7  # most neighbours of any vertex of the panels, itself included

class Net:
    def __init__(self, tile=16, unroll=4, ahead=False):
        self.v, self.q, self.unroll, self.ahead = tile, tile // 4, unroll, ahead
        self.out, self.n = [], 0

    def __call__(self, line):
        self.out.append("  " + line)

    def name(self):
        self.n += 1
        return f"t{self.n}_"

    def matmul(self, weights, inputs, stride, first, neurons, source):
        """Packed partial sums: neurons `first+32m` of every lane, all vertices."""
        a, w, u = self.name(), self.name(), self.unroll
        row = lambda k, m: f"weights[{weights}+({k})*{stride}u+{first + 32 * m}u+c]"
        for m in range(neurons):
            for q in range(self.q):
                self(f"var {a}{m}_{q}=vec4u(0u);")
        if self.ahead:
            for i in range(u):
                for m in range(neurons):
                    self(f"var {w}{i}_{m}={row(f'{i}u', m)};")
        self(f"for(var k=0u;k<{inputs}u;k+={u}u){{")
        for i in range(u):
            for m in range(neurons):
                self(f"  let {w}n{i}_{m}={row(f'k+{(u if self.ahead else 0) + i}u', m)};")
        for i in range(u):
            for q in range(self.q):
                self(f"  let {w}x{i}_{q}={source}[(k+{i}u)*{self.q}u+{q}u];")
            for m in range(neurons):
                for q in range(self.q):
                    self(f"  {a}{m}_{q}=fmaHalf({w}x{i}_{q},{w}{'' if self.ahead else 'n'}{i}_{m},{a}{m}_{q});")
        if self.ahead:
            for i in range(u):
                for m in range(neurons):
                    self(f"  {w}{i}_{m}={w}n{i}_{m};")
        self("}")
        return a

    def finish(self, a, neurons, bias, first):
        """Sum of both halves plus the bias, as floats."""
        y = self.name()
        for m in range(neurons):
            self(f"let {y}b{m}=bitcast<f32>(weights[{bias}+{first + 32 * m}u+c]);")
            for q in range(self.q):
                at = f"{a}{m}_{q}"
                self(f"var {y}{m}_{q}=vec4f(wide({at}.x),wide({at}.y),wide({at}.z),wide({at}.w))+{y}b{m};")
        return y

    def spread(self, y, neurons, target, first):
        """Write channel pairs to shared memory. Even lanes write one half of the vertices."""
        h = self.q // 2
        for m in range(neurons):
            for q in range(h):
                t = self.name()
                self(f"let {t}k=select({y}{m}_{q + h},{y}{m}_{q},even);")
                self(f"let {t}o=laneSwap(select({y}{m}_{q},{y}{m}_{q + h},even),1u);")
                self(f"let {t}l=select({t}o,{t}k,even);let {t}h=select({t}k,{t}o,even);")
                self(f"{target}[({(first + 32 * m) // 2}u+(c>>1u))*{self.q}u+{q}u+select({h}u,0u,even)]="
                     f"vec4u({','.join(f'pack2x16float(vec2f({t}l.{e},{t}h.{e}))' for e in 'xyzw')});")

    def collect(self, lists):
        """Sum every list entry over the warp; lane l ends with entry l>>(5-log2(tile))."""
        bit = 16
        while len(lists[0]) > 1:
            half = len(lists[0]) // 2
            low = f"((c&{bit}u)==0u)"
            new = []
            for x in lists:
                row = []
                for i in range(half):
                    t = self.name()
                    self(f"let {t}=select({x[i + half]},{x[i]},{low})+laneSwap(select({x[i]},{x[i + half]},{low}),{bit}u);")
                    row.append(t)
                new.append(row)
            lists, bit = new, bit // 2
        while bit:
            for i, x in enumerate(lists):
                t = self.name()
                self(f"let {t}={x[0]}+laneSwap({x[0]},{bit}u);")
                lists[i] = [t]
            bit //= 2
        return [x[0] for x in lists]

    def comp(self, y, m, v):
        return f"{y}{m}_{v // 4}.{'xyzw'[v % 4]}"

    def normalize(self, y, neurons=3):
        """Parameter-free layer norm of 96 channels."""
        s, z = self.name(), self.name()
        V = range(self.v)
        for v in V:
            c = [self.comp(y, m, v) for m in range(neurons)]
            self(f"let {s}a{v}={'+'.join(c)};let {s}b{v}=fma({c[0]},{c[0]},fma({c[1]},{c[1]},{c[2]}*{c[2]}));")
        a, b = self.collect([[f"{s}a{v}" for v in V], [f"{s}b{v}" for v in V]])
        self(f"let {s}m={a}*(1./96.);let {s}d=inverseSqrt(max({b}*(1./96.)-{s}m*{s}m,0.)+NORM_EPS);")
        low = 32 // self.v
        self(f"if (c&{low - 1}u)==0u{{nt_stat[c/{low}u]={s}m;nt_stat[{self.v}u+c/{low}u]={s}d;}}")
        self("workgroupBarrier();")
        for q in range(self.q):
            four = lambda at: ",".join(f"nt_stat[{at + 4 * q + i}u]" for i in range(4))
            self(f"let {s}M{q}=vec4f({four(0)});let {s}D{q}=vec4f({four(self.v)});")
            for m in range(neurons):
                self(f"var {z}{m}_{q}=({y}{m}_{q}-{s}M{q})*{s}D{q};")
        self("workgroupBarrier();")
        return z

    def each(self, y, neurons, f):
        for m in range(neurons):
            for q in range(self.q):
                self(f"{y}{m}_{q}={f(m, q)};")

    def kernel(self, entry):
        return (f"@compute @workgroup_size(32) fn {entry}(@builtin(workgroup_id) wgid:vec3u,@builtin(local_invocation_index) c:u32){{\n"
                f"  let base=wgid.x*{self.v}u;let n=params.counts.x;let even=(c&1u)==0u;\n" + "\n".join(self.out) + "\n}\n")


def words(net, target, base):
    """Copy the 48 words of each vertex out of nt_x: lane by lane, a full line at a time."""
    # Vertices two by two: 96 words in three rows of 32 lanes.
    for v in range(0, net.v, 2):
        for r in range(3):
            net(f"{{let w={32 * r}u+c;let far=w>=48u;let hc=select(w,w-48u,far);"
                f"{target}[{base}+(base+{v}u+select(0u,1u,far))*48u+hc]=nt_x[hc*{net.q}u+{v // 4}u][{v % 4}u+select(0u,1u,far)];}}")


def encode(tile=16, unroll=4, ahead=False):
    g = Net(tile, unroll, ahead)
    low = 32 // tile
    g("if wgid.x==0u{for(var m=c;m<96u;m+=32u){atomicStore(&pool_i32[m],0);}if c<3u{aux_f32[c]=aux_f32[3u+c];}}")
    g(f"if (c&{low - 1}u)==0u{{")
    g(f"  let v=c/{low}u;let vi=base+v;let inv=gradientScale();let pinned=is_pinned(vi);")
    g("  let rg=state_vec[slot_raw_grad(vi)].xyz*inv;")
    g("  let lg=select(state_vec[slot_last_grad(vi)].xyz,vec3f(0.),pinned)*inv;")
    g("  let lu=select(state_vec[slot_last_upd(vi)].xyz,vec3f(0.),pinned)/max(exp(vec3f(aux_f32[3],aux_f32[4],aux_f32[5])),vec3f(TINY));")
    f = ["rg.x", "rg.y", "rg.z", "lg.x", "lg.y", "lg.z", "lu.x", "lu.y", "lu.z"]
    for k in range(5):
        hi = f"soft_clip({f[2 * k + 1]})" if k < 4 else "0."
        g(f"  nt_x[{k * g.q}u+(v>>2u)][v&3u]=pack2x16float(vec2f(soft_clip({f[2 * k]}),{hi}));")
    g("}")
    g("workgroupBarrier();")
    first = Net(tile, 5, False)
    first.n = 1000
    a = first.matmul("OFF_W1", 5, 96, 0, 3, "nt_x")
    g.out += first.out
    y = g.finish(a, 3, "OFF_B1", 0)
    g.each(y, 3, lambda m, q: f"silu4({y}{m}_{q})")
    g("workgroupBarrier();")
    g.spread(y, 3, "nt_x", 0)
    g("workgroupBarrier();")
    h = g.finish(g.matmul("OFF_W2", 48, 96, 0, 3, "nt_x"), 3, "OFF_B2", 0)
    g("workgroupBarrier();")
    g.spread(h, 3, "nt_x", 0)
    g("workgroupBarrier();")
    words(g, "act_fp16", "0u")
    z = g.normalize(h)
    g.spread(z, 3, "nt_x", 0)
    g("workgroupBarrier();")
    words(g, "act_fp16", "n*48u")
    return g.kernel("panelEncode")


def graph(tile=16, unroll=4, ahead=False):
    g = Net(tile, unroll, ahead)
    # Mean of the neighbours, both channels of a word at once. One lane looks
    # up each table entry, so that all following loads can be in flight together.
    q = g.q
    g(f"for(var i=c;i<{tile * NEAR}u;i+=32u){{let v=i%{tile}u;let e=i/{tile}u;")
    g("  let from_=mesh_topo[params.topo1.z+base+v];let count=mesh_topo[params.topo1.z+base+v+1u]-from_;")
    g(f"  if e==0u{{nt_near[{NEAR * q}u+(v>>2u)][v&3u]=pack2x16float(vec2f(1./max(f32(count),1.)));}}")
    g(f"  nt_near[e*{q}u+(v>>2u)][v&3u]=select(0u,(n+mesh_topo[params.topo1.w+from_+min(e,count-1u)])*48u,e<count);}}")
    g("workgroupBarrier();")
    for r in range(3):
        g(f"let far{r}={32 * r}u+c>=48u;let hc{r}=select({32 * r}u+c,{32 * r}u+c-48u,far{r});")
    for v in range(0, tile, 2):
        for r in range(3):
            g(f"var s{v}_{r}=0u;")
    for e in range(NEAR):
        for k in range(q):
            g(f"let at{e}_{k}=nt_near[{e * q + k}u];")
        for v in range(0, tile, 2):
            a, b = f"at{e}_{v // 4}.{'xyzw'[v % 4]}", f"at{e}_{v // 4}.{'xyzw'[v % 4 + 1]}"
            for r in range(3):
                g(f"let p{e}_{v}_{r}={a if r == 0 else b if r == 2 else f'select({a},{b},far1)'};")
                g(f"let l{e}_{v}_{r}=act_fp16[p{e}_{v}_{r}+hc{r}]&select(0u,0xffffffffu,p{e}_{v}_{r}!=0u);")
        for v in range(0, tile, 2):
            for r in range(3):
                g(f"s{v}_{r}=addHalf(s{v}_{r},l{e}_{v}_{r});")
    for v in range(0, tile, 2):
        for r in range(3):
            g(f"nt_x[hc{r}*{q}u+{v // 4}u][{v % 4}u+select(0u,1u,far{r})]=mulHalf(s{v}_{r},nt_near[{NEAR * q + v // 4}u][{v % 4}u+select(0u,1u,far{r})]);")
    g("workgroupBarrier();")
    r = g.finish(g.matmul("OFF_P", 48, 96, 0, 3, "nt_x"), 3, "OFF_BP", 0)
    for m in range(3):
        for q in range(g.q):
            g(f"{r}{m}_{q}+=vec4f({','.join(f'residual(base+{4 * q + i}u,{32 * m}u+c)' for i in range(4))});")
    g("workgroupBarrier();")
    z = g.normalize(r)
    g.spread(z, 3, "nt_x", 0)
    g("workgroupBarrier();")
    for p in range(3):
        a = g.finish(g.matmul("OFF_W3", 48, 384, 128 * p, 4, "nt_x"), 4, "OFF_B3", 128 * p)
        g.each(a, 4, lambda m, q: f"gelu4({a}{m}_{q})")
        g.spread(a, 4, "nt_mlp", 128 * p)
    g("workgroupBarrier();")
    o = g.finish(g.matmul("OFF_W4", 192, 96, 0, 3, "nt_mlp"), 3, "OFF_B4", 0)
    g.each(o, 3, lambda m, q: f"{o}{m}_{q}+{r}{m}_{q}")
    z = g.normalize(o)
    for m in range(3):
        c = [f"clamp({z}{m}_{q},vec4f(-16.),vec4f(16.))" for q in range(g.q)]
        g(f"atomicAdd(&pool_i32[{32 * m}u+c],i32(round(dot({'+'.join(c)},vec4f(1.))*POOL_SCALE)));")
    g.spread(z, 3, "nt_x", 0)
    g("workgroupBarrier();")
    d = g.finish(g.matmul("OFF_D1", 48, 96, 0, 3, "nt_x"), 3, "OFF_BD1", 0)
    g.each(d, 3, lambda m, q: f"silu4({d}{m}_{q})")
    lists = []
    for x in range(3):
        t = g.name()
        for m in range(3):
            g(f"let {t}w{m}=bitcast<f32>(weights[OFF_D2+{96 * x + 32 * m}u+c]);")
        for v in range(tile):
            g(f"let {t}{v}=fma({g.comp(d, 0, v)},{t}w0,fma({g.comp(d, 1, v)},{t}w1,{g.comp(d, 2, v)}*{t}w2));")
        lists.append([f"{t}{v}" for v in range(tile)])
    s = g.collect(lists)
    low = 32 // tile
    g(f"if (c&{low - 1}u)==0u{{")
    g(f"  let z=vec3f({','.join(s)})+vec3f(bitcast<f32>(weights[OFF_BD2]),bitcast<f32>(weights[OFF_BD2+1u]),bitcast<f32>(weights[OFF_BD2+2u]));")
    g(f"  state_vec[slot_dir(base+c/{low}u)]=vec4f(tanh(clamp(z,vec3f(-15.),vec3f(15.))),0.);")
    g("}")
    return g.kernel("panelGraph")


def source(tile=16, unroll=4, ahead=False):
    q = tile // 4
    return (HELPERS + "fn residual(v:u32,ch:u32)->f32{let h=unpack2x16float(act_fp16[v*48u+(ch>>1u)]);return select(h.x,h.y,(ch&1u)!=0u);}\n"
            f"var<workgroup> nt_x:array<vec4u,{48 * q}>;\nvar<workgroup> nt_mlp:array<vec4u,{192 * q}>;\nvar<workgroup> nt_stat:array<f32,{2 * tile}>;\nvar<workgroup> nt_near:array<vec4u,{(NEAR + 1) * q}>;\n"
            + encode(tile, unroll, ahead) + graph(tile, unroll, ahead))
