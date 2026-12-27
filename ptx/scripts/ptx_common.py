#!/usr/bin/env python3
"""
Exact inline NVIDIA PTX device-level lighting, BVH, material, and math helpers
for the NePT Range 20 Shoothouse pipeline (1:1 match to demo/src/range/*.wgsl).

All constants match lighting.wgsl / range.wgsl / transport.wgsl / reflections.wgsl /
flashlight.wgsl / materials.wgsl / returns.wgsl / shadow-crossing.wgsl verbatim.
"""
from ptx_asm import PtxFunc, f32_hex
from scene_layout import *

# Scene-wide constants from lighting.wgsl
KEY_POWER      = 13.122195
STRIP_POWER    = 14.880000
TUBE_SIDE_GAIN = 0.628000
PRACTICAL_PWR  = 0.797219
DIFFUSE_GAIN   = 0.462416
EMITTER_POWER  = 0.746765
PAPER_POWER    = 0.755716
SCONCE_POWER   = 1.007816
NEAR_SHADOW    = 0.777714
CONTACT_WEIGHT = 0.096114
CONCRETE_GLOSS = 0.226463
METAL_LOSS     = 0.426600
METAL_LOBE     = 1.169847
SURFACE_RELIEF = 0.812843
POLISH         = 0.263060
HAZE           = 0.733083
SHAFT_GAIN     = 0.956654
SHAFT_WIDTH    = 0.640266
BLOOM_SCALE    = 0.037097
LENS_FALLOFF   = 1.453986
EXPOSURE_BIAS  = 1.176900
FILM_CONTRAST  = 1.016015
CHROMA_GAIN    = 1.018656
WHITE_POINT    = 1.139280
VM_CREASE      = 0.055
STEEL_GLINT    = 0.14
FABRIC_SHEEN   = 0.085

STRIP_ROWS = (-1.2, 5.7, 10.5, 16.35, 21.6, 26.1)
PRACTICAL_TINT = (1.0, 0.385, 0.105)


def emit_reciprocal3(fn: PtxFunc, d):
    """Exact reciprocal(d): 1 / select(d, 1e-8, abs(d) < 1e-8) using fast Blackwell rcp."""
    eps = fn.f(1e-8)
    out = []
    for c in d:
        ac = fn.absf(c)
        p = fn.p()
        fn.op(f"setp.lt.f32 {p}, {ac}, {eps};")
        safe = fn.selp(eps, c, p)
        out.append(fn.rcp(safe))
    return tuple(out)


def emit_box_hit_fast(fn: PtxFunc, lo, hi, neg_o_inv, inv_d, limit):
    """Ultra-fast AABB slab test using precomputed neg_o_inv = -origin * inv_d:
       a = fma(lo, inv_d, neg_o_inv), b = fma(hi, inv_d, neg_o_inv).
       Saves 3 subtractions per BVH node! Returns predicate reg (%p)."""
    ax = fn.fma(lo[0], inv_d[0], neg_o_inv[0])
    ay = fn.fma(lo[1], inv_d[1], neg_o_inv[1])
    az = fn.fma(lo[2], inv_d[2], neg_o_inv[2])
    bx = fn.fma(hi[0], inv_d[0], neg_o_inv[0])
    by = fn.fma(hi[1], inv_d[1], neg_o_inv[1])
    bz = fn.fma(hi[2], inv_d[2], neg_o_inv[2])
    lx = fn.minf(ax, bx); rx = fn.maxf(ax, bx)
    ly = fn.minf(ay, by); ry = fn.maxf(ay, by)
    lz = fn.minf(az, bz); rz = fn.maxf(az, bz)
    tmin = fn.maxf(fn.maxf(lx, ly), fn.maxf_c(lz, 0.0))
    tmax = fn.minf(fn.minf(rx, ry), fn.minf(rz, limit))
    tmax_eps = fn.add_c(tmax, 0.00001)
    p = fn.p()
    fn.op(f"setp.le.f32 {p}, {tmin}, {tmax_eps};")
    return p


def emit_range_hit(fn: PtxFunc, ctx, orig, d, limit_reg, any_hit=False):
    """Exact dynamic TLAS + local BLAS Möller-Trumbore BVH traversal in raw PTX!
    Returns (hit_t, id0, id1, id2, bary_u_w0, bary_u, bary_v) where id0==0 means miss.
    Uses 128-bit ld.global.nc.v4.f32 for nodes and triangles + precomputed neg_o_inv."""
    p_bounds = fn.ld_ctx_u64(ctx, CTX_TLAS_BOUNDS)
    p_nodes  = fn.ld_ctx_u64(ctx, CTX_BVH_NODES)
    p_faces  = fn.ld_ctx_u64(ctx, CTX_BVH_FACES)
    p_objs   = fn.ld_ctx_u64(ctx, CTX_OBJECTS)
    tlas_n   = fn.ld_ctx_u32(ctx, CTX_TLAS_N)

    hit_t = fn.f(limit_reg)
    id0 = fn.r(0); id1 = fn.r(0); id2 = fn.r(0)
    bw0 = fn.f(0.0); bw1 = fn.f(0.0); bw2 = fn.f(0.0)

    inv = emit_reciprocal3(fn, d)
    neg_o_inv = (fn.neg(fn.mul(orig[0], inv[0])),
                 fn.neg(fn.mul(orig[1], inv[1])),
                 fn.neg(fn.mul(orig[2], inv[2])))

    i = fn.r(0)
    lbl_tlas_loop = fn.lbl("tlas_loop")
    lbl_tlas_done = fn.lbl("tlas_done")
    lbl_tlas_miss = fn.lbl("tlas_miss")

    fn.label(lbl_tlas_loop)
    p_end = fn.p()
    fn.op(f"setp.ge.u32 {p_end}, {i}, {tlas_n};")
    fn.op(f"@{p_end} bra {lbl_tlas_done};")

    node_ptr = fn.ptr_idx(p_bounds, i, 32)
    lo0, lo1, lo2, lo3 = fn.ld_nc_v4_f32(node_ptr, 0)
    hi0, hi1, hi2, hi3 = fn.ld_nc_v4_f32(node_ptr, 16)

    p_bh = emit_box_hit_fast(fn, (lo0, lo1, lo2), (hi0, hi1, hi2), neg_o_inv, inv, hit_t)
    fn.op(f"@!{p_bh} bra {lbl_tlas_miss};")

    fn.op(f"add.u32 {i}, {i}, 1;")
    tag = fn.r()
    fn.op(f"cvt.rzi.u32.f32 {tag}, {hi3};")
    p_int = fn.p()
    fn.op(f"setp.eq.u32 {p_int}, {tag}, 0;")
    fn.op(f"@{p_int} bra {lbl_tlas_loop};")

    # Leaf object: check visibility tint.w >= 0.5
    oid = fn.r()
    fn.op(f"and.b32 {oid}, {tag}, 127;")
    obj_ptr = fn.ptr_idx(p_objs, oid, 80)
    t0, t1, t2, tw = fn.ld_nc_v4_f32(obj_ptr, 64)
    p_hid = fn.p()
    fn.op(f"setp.lt.f32 {p_hid}, {tw}, {f32_hex(0.5)};")
    fn.op(f"@{p_hid} bra {lbl_tlas_loop};")

    # Load object rigid mat4 columns (col0, col1, col2, col3)
    c0 = fn.ld_nc_v4_f32(obj_ptr, 0)
    c1 = fn.ld_nc_v4_f32(obj_ptr, 16)
    c2 = fn.ld_nc_v4_f32(obj_ptr, 32)
    c3 = fn.ld_nc_v4_f32(obj_ptr, 48)

    # Transform ray into object local space: transpose(rot3) * (orig - c3), transpose(rot3) * d
    rel = fn.v3_sub(orig, (c3[0], c3[1], c3[2]))
    lo_o = (fn.v3_dot((c0[0], c0[1], c0[2]), rel),
            fn.v3_dot((c1[0], c1[1], c1[2]), rel),
            fn.v3_dot((c2[0], c2[1], c2[2]), rel))
    lo_d = (fn.v3_dot((c0[0], c0[1], c0[2]), d),
            fn.v3_dot((c1[0], c1[1], c1[2]), d),
            fn.v3_dot((c2[0], c2[1], c2[2]), d))
    rd_loc = emit_reciprocal3(fn, lo_d)
    neg_lo_o_rd = (fn.neg(fn.mul(lo_o[0], rd_loc[0])),
                   fn.neg(fn.mul(lo_o[1], rd_loc[1])),
                   fn.neg(fn.mul(lo_o[2], rd_loc[2])))

    j = fn.r()
    fn.op(f"shr.u32 {j}, {tag}, 7;")
    root_ptr = fn.ptr_idx(p_nodes, j, 32)
    end_f = fn.ld_nc_f32(root_ptr, 12)
    j_end = fn.r()
    fn.op(f"cvt.rzi.u32.f32 {j_end}, {end_f};")

    lbl_blas_loop = fn.lbl("blas_loop")
    lbl_blas_miss = fn.lbl("blas_miss")
    lbl_tri_loop  = fn.lbl("tri_loop")
    lbl_tri_next  = fn.lbl("tri_next")

    fn.label(lbl_blas_loop)
    p_bend = fn.p()
    fn.op(f"setp.ge.u32 {p_bend}, {j}, {j_end};")
    fn.op(f"@{p_bend} bra {lbl_tlas_loop};")

    bptr = fn.ptr_idx(p_nodes, j, 32)
    blo0, blo1, blo2, blo3 = fn.ld_nc_v4_f32(bptr, 0)
    bhi0, bhi1, bhi2, bhi3 = fn.ld_nc_v4_f32(bptr, 16)

    p_bbh = emit_box_hit_fast(fn, (blo0, blo1, blo2), (bhi0, bhi1, bhi2), neg_lo_o_rd, rd_loc, hit_t)
    fn.op(f"@!{p_bbh} bra {lbl_blas_miss};")

    fn.op(f"add.u32 {j}, {j}, 1;")
    leaf = fn.r()
    fn.op(f"cvt.rzi.u32.f32 {leaf}, {bhi3};")
    p_noleaf = fn.p()
    fn.op(f"setp.eq.u32 {p_noleaf}, {leaf}, 0;")
    fn.op(f"@{p_noleaf} bra {lbl_blas_loop};")

    a_idx = fn.r(); a_end = fn.r(); cnt = fn.r()
    fn.op(f"shr.u32 {a_idx}, {leaf}, 3;")
    fn.op(f"and.b32 {cnt}, {leaf}, 7;")
    fn.op(f"add.u32 {a_end}, {a_idx}, {cnt};")

    fn.label(lbl_tri_loop)
    p_tdone = fn.p()
    fn.op(f"setp.ge.u32 {p_tdone}, {a_idx}, {a_end};")
    fn.op(f"@{p_tdone} bra {lbl_blas_loop};")

    tptr = fn.ptr_idx(p_faces, a_idx, 48)
    tp = fn.ld_nc_v4_f32(tptr, 0)
    te = fn.ld_nc_v4_f32(tptr, 16)
    th = fn.ld_nc_v4_f32(tptr, 32)

    cross_d = fn.v3_cross(lo_d, (th[0], th[1], th[2]))
    det = fn.v3_dot((te[0], te[1], te[2]), cross_d)
    p_det = fn.p()
    fn.op(f"setp.lt.f32 {p_det}, {fn.absf(det)}, {f32_hex(1e-9)};")
    fn.op(f"@{p_det} bra {lbl_tri_next};")

    inv_det = fn.rcp(det)
    delta = fn.v3_sub(lo_o, (tp[0], tp[1], tp[2]))
    u = fn.mul(fn.v3_dot(delta, cross_d), inv_det)
    p_u0 = fn.p(); p_u1 = fn.p()
    fn.op(f"setp.lt.f32 {p_u0}, {u}, {f32_hex(0.0)};")
    fn.op(f"setp.gt.f32 {p_u1}, {u}, {f32_hex(1.0)};")
    fn.op(f"or.pred {p_u0}, {p_u0}, {p_u1};")
    fn.op(f"@{p_u0} bra {lbl_tri_next};")

    wv = fn.v3_cross(delta, (te[0], te[1], te[2]))
    v = fn.mul(fn.v3_dot(lo_d, wv), inv_det)
    uv = fn.add(u, v)
    p_v0 = fn.p(); p_v1 = fn.p()
    fn.op(f"setp.lt.f32 {p_v0}, {v}, {f32_hex(0.0)};")
    fn.op(f"setp.gt.f32 {p_v1}, {uv}, {f32_hex(1.0)};")
    fn.op(f"or.pred {p_v0}, {p_v0}, {p_v1};")
    fn.op(f"@{p_v0} bra {lbl_tri_next};")

    t_val = fn.mul(fn.v3_dot((th[0], th[1], th[2]), wv), inv_det)
    p_t0 = fn.p(); p_t1 = fn.p()
    fn.op(f"setp.le.f32 {p_t0}, {t_val}, {f32_hex(0.001)};")
    fn.op(f"setp.ge.f32 {p_t1}, {t_val}, {hit_t};")
    fn.op(f"or.pred {p_t0}, {p_t0}, {p_t1};")
    fn.op(f"@{p_t0} bra {lbl_tri_next};")

    # Hit!
    fn.op(f"mov.f32 {hit_t}, {t_val};")
    fn.op(f"cvt.rzi.u32.f32 {id0}, {tp[3]};")
    fn.op(f"cvt.rzi.u32.f32 {id1}, {te[3]};")
    fn.op(f"cvt.rzi.u32.f32 {id2}, {th[3]};")
    fn.op(f"sub.f32 {bw0}, {f32_hex(1.0)}, {uv};")
    fn.op(f"mov.f32 {bw1}, {u};")
    fn.op(f"mov.f32 {bw2}, {v};")
    if any_hit:
        fn.op(f"bra {lbl_tlas_done};")

    fn.label(lbl_tri_next)
    fn.op(f"add.u32 {a_idx}, {a_idx}, 1;")
    fn.op(f"bra {lbl_tri_loop};")

    fn.label(lbl_blas_miss)
    fn.op(f"cvt.rzi.u32.f32 {j}, {blo3};")
    fn.op(f"bra {lbl_blas_loop};")

    fn.label(lbl_tlas_miss)
    fn.op(f"cvt.rzi.u32.f32 {i}, {lo3};")
    fn.op(f"bra {lbl_tlas_loop};")

    fn.label(lbl_tlas_done)
    return (hit_t, id0, id1, id2, bw0, bw1, bw2)


def emit_strip_row(fn: PtxFunc, z):
    """Exact stripRow(z) -> u32 in 0..5."""
    row = fn.r(0)
    for thresh in (2.25, 8.10, 13.425, 18.975, 23.85):
        p = fn.p()
        fn.op(f"setp.gt.f32 {p}, {z}, {f32_hex(thresh)};")
        inc = fn.selp_u32(fn.r(1), fn.r(0), p)
        fn.op(f"add.u32 {row}, {row}, {inc};")
    return row


def emit_strip_row_z(fn: PtxFunc, row_u32):
    """Lookup stripRows[row_u32] using branchless selp cascade (6 entries)."""
    z = fn.f(STRIP_ROWS[0])
    for idx in range(1, 6):
        p = fn.p()
        fn.op(f"setp.eq.u32 {p}, {row_u32}, {idx};")
        z = fn.selp(fn.f(STRIP_ROWS[idx]), z, p)
    return z


def emit_circuit(fn: PtxFunc, p):
    """Exact circuit(p) -> u32 bitmask 1 << (stripRow(p.z)*2 + (p.x > 0))."""
    row = emit_strip_row(fn, p[2])
    pr = fn.p()
    fn.op(f"setp.gt.f32 {pr}, {p[0]}, {f32_hex(0.0)};")
    side = fn.selp_u32(fn.r(1), fn.r(0), pr)
    sh = fn.r()
    fn.op(f"shl.b32 {sh}, {row}, 1;")
    fn.op(f"add.u32 {sh}, {sh}, {side};")
    mask = fn.r()
    fn.op(f"shl.b32 {mask}, 1, {sh};")
    return mask


def emit_live_strip(fn: PtxFunc, frm, p):
    """Returns predicate (%p) true if strip at p is live."""
    off_f = fn.ld_nc_f32(frm, 75 * 4)
    off = fn.r()
    fn.op(f"cvt.rzi.u32.f32 {off}, {off_f};")
    c = emit_circuit(fn, p)
    t = fn.r()
    fn.op(f"and.b32 {t}, {off}, {c};")
    pred = fn.p()
    fn.op(f"setp.eq.u32 {pred}, {t}, 0;")
    return pred


def emit_strip_changed(fn: PtxFunc, frm, p):
    """Exact stripChanged(p) -> predicate (%p)."""
    res = fn.p()
    fn.op(f"setp.ne.u32 {res}, 0, 0;")
    rw = fn.ld_nc_f32(frm, 151 * 4)  # f.reactive.w
    p_no = fn.p()
    lbl_done = fn.lbl("sc_done")
    lbl_loop = fn.lbl("sc_loop")
    fn.op(f"setp.eq.f32 {p_no}, {rw}, {f32_hex(0.0)};")
    fn.op(f"@{p_no} bra {lbl_done};")
    cur_f = fn.ld_nc_f32(frm, 75 * 4)
    prv_f = fn.ld_nc_f32(frm, 150 * 4)
    cur = fn.r(); prv = fn.r(); chg = fn.r()
    fn.op(f"cvt.rzi.u32.f32 {cur}, {cur_f};")
    fn.op(f"cvt.rzi.u32.f32 {prv}, {prv_f};")
    fn.op(f"xor.b32 {chg}, {cur}, {prv};")
    fn.label(lbl_loop)
    p_z = fn.p()
    fn.op(f"setp.eq.u32 {p_z}, {chg}, 0;")
    fn.op(f"@{p_z} bra {lbl_done};")
    # firstTrailingBit(chg) = 31 - clz(chg & -chg) -> or brev + clz!
    rev = fn.r(); idx = fn.r()
    fn.op(f"brev.b32 {rev}, {chg};")
    fn.op(f"clz.b32 {idx}, {rev};")
    bit0 = fn.r(); fn.op(f"and.b32 {bit0}, {idx}, 1;")
    p_odd = fn.p(); fn.op(f"setp.ne.u32 {p_odd}, {bit0}, 0;")
    sx = fn.selp(fn.f(3.1), fn.f(-3.1), p_odd)
    row = fn.r(); fn.op(f"shr.u32 {row}, {idx}, 1;")
    sz = emit_strip_row_z(fn, row)
    dx = fn.sub(p[0], sx); dz = fn.sub(p[2], sz)
    d2 = fn.fma(dx, dx, fn.mul(dz, dz))
    p_hit = fn.p()
    fn.op(f"setp.lt.f32 {p_hit}, {d2}, {f32_hex(121.0)};")
    fn.op(f"or.pred {res}, {res}, {p_hit};")
    fn.op(f"@{p_hit} bra {lbl_done};")
    tmp = fn.r()
    fn.op(f"sub.u32 {tmp}, {chg}, 1;")
    fn.op(f"and.b32 {chg}, {chg}, {tmp};")
    fn.op(f"bra {lbl_loop};")
    fn.label(lbl_done)
    return res


def emit_strip_center(fn: PtxFunc, frm, p):
    """Exact stripCenter(p) -> (cx, cy=2.70, cz)."""
    row = emit_strip_row(fn, p[2])
    pr = fn.p(); fn.op(f"setp.gt.f32 {pr}, {p[0]}, {f32_hex(0.0)};")
    nx = fn.selp(fn.f(3.1), fn.f(-3.1), pr)
    nz = emit_strip_row_z(fn, row)
    cx = fn.f(nx); cy = fn.f(2.70); cz = fn.f(nz)

    off_f = fn.ld_nc_f32(frm, 75 * 4)
    off = fn.r(); fn.op(f"cvt.rzi.u32.f32 {off}, {off_f};")
    side_bit = fn.selp_u32(fn.r(1), fn.r(0), pr)
    sh = fn.r(); fn.op(f"shl.b32 {sh}, {row}, 1;"); fn.op(f"add.u32 {sh}, {sh}, {side_bit};")
    cbit = fn.r(); fn.op(f"shl.b32 {cbit}, 1, {sh};")
    is_off = fn.r(); fn.op(f"and.b32 {is_off}, {off}, {cbit};")
    p_ok0 = fn.p(); p_ok1 = fn.p()
    fn.op(f"setp.eq.u32 {p_ok0}, {is_off}, 0;")
    fn.op(f"setp.eq.u32 {p_ok1}, {off}, 4095;")
    fn.op(f"or.pred {p_ok0}, {p_ok0}, {p_ok1};")
    lbl_done = fn.lbl("sc_ret")
    fn.op(f"@{p_ok0} bra {lbl_done};")

    # Search nearest active strip among all 12 live strips (clean, exact, unrolled or bit-loop)
    live = fn.r(); fn.op(f"not.b32 {live}, {off};"); fn.op(f"and.b32 {live}, {live}, 4095;")
    best = fn.f(1e6)
    lbl_lp = fn.lbl("sc_lp")
    fn.label(lbl_lp)
    pz = fn.p(); fn.op(f"setp.eq.u32 {pz}, {live}, 0;")
    fn.op(f"@{pz} bra {lbl_done};")
    rev = fn.r(); idx = fn.r()
    fn.op(f"brev.b32 {rev}, {live};")
    fn.op(f"clz.b32 {idx}, {rev};")
    b0 = fn.r(); fn.op(f"and.b32 {b0}, {idx}, 1;")
    podd = fn.p(); fn.op(f"setp.ne.u32 {podd}, {b0}, 0;")
    sx = fn.selp(fn.f(3.1), fn.f(-3.1), podd)
    rrow = fn.r(); fn.op(f"shr.u32 {rrow}, {idx}, 1;")
    sz = emit_strip_row_z(fn, rrow)
    dx = fn.sub(sx, p[0]); dz = fn.sub(sz, p[2])
    d2 = fn.fma(dx, dx, fn.mul(dz, dz))
    p_lt = fn.p(); fn.op(f"setp.lt.f32 {p_lt}, {d2}, {best};")
    fn.op(f"selp.f32 {best}, {d2}, {best}, {p_lt};")
    fn.op(f"selp.f32 {cx}, {sx}, {cx}, {p_lt};")
    fn.op(f"selp.f32 {cz}, {sz}, {cz}, {p_lt};")
    tm = fn.r(); fn.op(f"sub.u32 {tm}, {live}, 1;"); fn.op(f"and.b32 {live}, {live}, {tm};")
    fn.op(f"bra {lbl_lp};")
    fn.label(lbl_done)
    return (cx, cy, cz)


def emit_tube_tint(fn: PtxFunc, p):
    t = fn.smoothstep(4.0, 16.0, p[2])
    return (fn.mix(fn.f(1.0), fn.f(0.62), t),
            fn.mix(fn.f(0.80), fn.f(0.88), t),
            fn.mix(fn.f(0.62), fn.f(1.0), t))


def emit_tube_falloff(fn: PtxFunc, d):
    d2 = fn.v3_dot(d, d)
    f0 = fn.c_sub(1.0, fn.smoothstep(49.0, 110.0, d2))
    side = fn.clamp01(fn.mul(d[1], fn.rsqrt(fn.add_c(d2, 0.001))))
    return fn.mul(f0, fn.mix(fn.f(TUBE_SIDE_GAIN), fn.f(1.0), side))


def emit_strip_spectrum(fn: PtxFunc, p, source):
    d = fn.v3_sub(source, p)
    denom = fn.fma_c(fn.mul(d[0], d[0]), 0.08, fn.fma(d[1], d[1], fn.f(0.12)))
    t = fn.mul(fn.absf(d[2]), fn.rsqrt(denom))
    s1 = fn.c_sub(1.0, fn.smoothstep(0.23, 0.54, t))
    s2 = fn.mul(fn.smoothstep(0.37, 0.74, t), fn.c_sub(1.0, fn.smoothstep(1.12, 2.0, t)))
    inten = fn.fma_c(s2, 1.95, fn.fma_cc(s1, 1.05, 0.2))
    tint = emit_tube_tint(fn, source)
    return fn.v3_scale(tint, inten)


def emit_paint_at(fn: PtxFunc, ctx, uv, lod_reg):
    """Exact paintAt(uv, lod) using hardware bindless CUDA textures."""
    r, g, b = fn.f3(0.0, 0.0, 0.0)
    p_flat = fn.p(); p_prt = fn.p()
    fn.op(f"setp.lt.f32 {p_flat}, {uv[0]}, {f32_hex(-3.5)};")
    lbl_prt = fn.lbl("pa_prt"); lbl_alb = fn.lbl("pa_alb"); lbl_done = fn.lbl("pa_done")
    fn.op(f"@!{p_flat} bra {lbl_prt};")
    fn.op(f"mov.f32 {r}, {uv[1]}; mov.f32 {g}, {uv[1]}; mov.f32 {b}, {uv[1]};")
    fn.op(f"bra {lbl_done};")

    fn.label(lbl_prt)
    fn.op(f"setp.lt.f32 {p_prt}, {uv[0]}, {f32_hex(-1.5)};")
    fn.op(f"@!{p_prt} bra {lbl_alb};")
    t_prt = fn.ld_ctx_u64(ctx, CTX_TEX_PRINTS)
    su = fn.add_c(uv[0], 3.0)
    pr, pg, pb, _ = fn.tex_level_2d(t_prt, su, uv[1], lod_reg)
    # ink(): panelSaturation = 1.0 -> color * 0.9
    fn.op(f"mul.f32 {r}, {pr}, {f32_hex(0.9)};")
    fn.op(f"mul.f32 {g}, {pg}, {f32_hex(0.9)};")
    fn.op(f"mul.f32 {b}, {pb}, {f32_hex(0.9)};")
    fn.op(f"bra {lbl_done};")

    fn.label(lbl_alb)
    t_alb = fn.ld_ctx_u64(ctx, CTX_TEX_ALBEDO)
    ar, ag, ab, _ = fn.tex_level_2d(t_alb, uv[0], uv[1], lod_reg)
    fn.op(f"mov.f32 {r}, {ar}; mov.f32 {g}, {ag}; mov.f32 {b}, {ab};")

    fn.label(lbl_done)
    return (r, g, b)


def emit_inside_tile(fn: PtxFunc, tx, ty, ax, ay, bx, by):
    p0 = fn.p(); p1 = fn.p(); p2 = fn.p(); p3 = fn.p()
    fn.op(f"setp.ge.f32 {p0}, {tx}, {f32_hex(ax)};")
    fn.op(f"setp.ge.f32 {p1}, {ty}, {f32_hex(ay)};")
    fn.op(f"setp.lt.f32 {p2}, {tx}, {f32_hex(bx)};")
    fn.op(f"setp.lt.f32 {p3}, {ty}, {f32_hex(by)};")
    fn.op(f"and.pred {p0}, {p0}, {p1};")
    fn.op(f"and.pred {p2}, {p2}, {p3};")
    fn.op(f"and.pred {p0}, {p0}, {p2};")
    return p0


def emit_emission(fn: PtxFunc, frm, uv, base, p):
    """Exact emission(uv, base, p) -> (er, eg, eb)."""
    tx = fn.mul_c(uv[0], 2048.0); ty = fn.mul_c(uv[1], 2048.0)
    er, eg, eb = fn.f3(0.0, 0.0, 0.0)
    lbl_sconce = fn.lbl("em_sconce"); lbl_paper = fn.lbl("em_paper"); lbl_done = fn.lbl("em_done")

    p_strip = emit_inside_tile(fn, tx, ty, 896.0, 1280.0, 960.0, 1536.0)
    fn.op(f"@!{p_strip} bra {lbl_sconce};")
    dx = fn.absf(fn.sub_c(fn.absf(p[0]), 3.1))
    p_x = fn.p(); fn.op(f"setp.gt.f32 {p_x}, {dx}, {f32_hex(0.24)};")
    fn.op(f"@{p_x} bra {lbl_done};")
    p_lv = emit_live_strip(fn, frm, p)
    fn.op(f"@!{p_lv} bra {lbl_done};")
    fn.op(f"mov.f32 {er}, {f32_hex(1.72 * EMITTER_POWER)};")
    fn.op(f"mov.f32 {eg}, {f32_hex(1.28 * EMITTER_POWER)};")
    fn.op(f"mov.f32 {eb}, {f32_hex(0.76 * EMITTER_POWER)};")
    fn.op(f"bra {lbl_done};")

    fn.label(lbl_sconce)
    p_sc = emit_inside_tile(fn, tx, ty, 1408.0, 1792.0, 1440.0, 1824.0)
    fn.op(f"@!{p_sc} bra {lbl_paper};")
    fn.op(f"mov.f32 {er}, {f32_hex(3.42 * SCONCE_POWER)};")
    fn.op(f"mov.f32 {eg}, {f32_hex(1.59 * SCONCE_POWER)};")
    fn.op(f"mov.f32 {eb}, {f32_hex(0.42 * SCONCE_POWER)};")
    fn.op(f"bra {lbl_done};")

    fn.label(lbl_paper)
    p_pp = emit_inside_tile(fn, tx, ty, 1280.0, 1664.0, 1408.0, 2048.0)
    fn.op(f"@!{p_pp} bra {lbl_done};")
    sm = fn.smoothstep(0.22, 0.55, base[0])
    fn.op(f"mul.f32 {er}, {base[0]}, {fn.mul_c(sm, PAPER_POWER * 4.7)};")
    fn.op(f"mul.f32 {eg}, {base[1]}, {fn.mul_c(sm, PAPER_POWER * 2.95)};")
    fn.op(f"mul.f32 {eb}, {base[2]}, {fn.mul_c(sm, PAPER_POWER * 1.06)};")

    fn.label(lbl_done)
    return (er, eg, eb)


def emit_skin_transform(fn: PtxFunc, ctx, anim_off, p_local, n_local, skin_j_u32, skin_w_u32):
    """Exact WGSL skinAt(joints, weights, anim) applied to vec4(p,1)*m and vec4(n,0)*m.
    Note: WGSL mat3x4f(a,b,c) has 3 columns (a,b,c each vec4f); vec4(v,1)*m -> (dot(v4,a), dot(v4,b), dot(v4,c))!"""
    frm = fn.ld_ctx_u64(ctx, CTX_FRAME)
    p_bones = fn.ld_ctx_u64(ctx, CTX_BONES)
    a0_f, b0_f, t_f, _ = fn.ld_nc_v4_f32(frm, anim_off)
    base_a = fn.r(); base_b = fn.r()
    fn.op(f"cvt.rzi.u32.f32 {base_a}, {a0_f};")
    fn.op(f"cvt.rzi.u32.f32 {base_b}, {b0_f};")

    w4 = fn.unpack_4x8unorm(skin_w_u32)
    # Accumulate 3 blended vec4 rows (row0, row1, row2)
    r0 = list(fn.f4(0.0, 0.0, 0.0, 0.0))
    r1 = list(fn.f4(0.0, 0.0, 0.0, 0.0))
    r2 = list(fn.f4(0.0, 0.0, 0.0, 0.0))
    for k in range(4):
        j = fn.r()
        if k == 0:
            fn.op(f"and.b32 {j}, {skin_j_u32}, 255;")
        else:
            fn.op(f"bfe.u32 {j}, {skin_j_u32}, {k * 8}, 8;")
        ia = fn.r(); ib = fn.r()
        fn.op(f"add.u32 {ia}, {base_a}, {j};")
        fn.op(f"add.u32 {ib}, {base_b}, {j};")
        pa = fn.ptr_idx(p_bones, ia, 48)
        pb = fn.ptr_idx(p_bones, ib, 48)
        for row_idx, r_acc in enumerate((r0, r1, r2)):
            ba = fn.ld_nc_v4_f32(pa, row_idx * 16)
            bb = fn.ld_nc_v4_f32(pb, row_idx * 16)
            for c in range(4):
                m_val = fn.mix(ba[c], bb[c], t_f)
                fn.op(f"fma.rn.f32 {r_acc[c]}, {m_val}, {w4[k]}, {r_acc[c]};")

    # p_out = (dot(vec4(p,1), r0), dot(vec4(p,1), r1), dot(vec4(p,1), r2))
    p_out = []
    n_out = []
    for r_acc in (r0, r1, r2):
        tp = fn.fma(p_local[0], r_acc[0], r_acc[3])
        tp = fn.fma(p_local[1], r_acc[1], tp)
        tp = fn.fma(p_local[2], r_acc[2], tp)
        p_out.append(tp)
        if n_local is not None:
            tn = fn.mul(n_local[0], r_acc[0])
            tn = fn.fma(n_local[1], r_acc[1], tn)
            tn = fn.fma(n_local[2], r_acc[2], tn)
            n_out.append(tn)
    return tuple(p_out), (tuple(n_out) if n_local is not None else None)


def emit_beam_power(fn: PtxFunc, frm, d2, z):
    core = fn.exp(fn.mul_c(d2, -15.0))
    spill = fn.mul(fn.c_sub(1.0, fn.smoothstep(0.24, 1.0, d2)), fn.fma_cc(d2, -0.5, 1.0))
    fall = fn.c_sub(1.0, fn.smoothstep(14.0, 21.0, z))
    gain = fn.mul(fn.fma_c(core, 0.8, fn.mul_c(spill, 0.20)), fall)
    tan_h = fn.ld_nc_f32(frm, 159 * 4)  # beamAxis.w
    t2 = fn.mul(tan_h, tan_h)
    denom = fn.fma(fn.mul(z, z), fn.fma(d2, t2, fn.f(1.0)), fn.f(1.8))
    return fn.mul(fn.mul_c(gain, 44.0), fn.rcp(denom))


def emit_beam_load(fn: PtxFunc, p_beam, x_i32, y_i32):
    """Load r32float beam depth at (x_i32, y_i32) clamped to [0, 319]."""
    xc = fn.r(); yc = fn.r(); idx = fn.r()
    fn.op(f"max.s32 {xc}, {x_i32}, 0; min.s32 {xc}, {xc}, {BEAM_SIZE - 1};")
    fn.op(f"max.s32 {yc}, {y_i32}, 0; min.s32 {yc}, {yc}, {BEAM_SIZE - 1};")
    fn.op(f"mad.lo.s32 {idx}, {yc}, {BEAM_SIZE}, {xc};")
    return fn.ld_nc_f32(fn.ptr_idx(p_beam, idx, 4), 0)


def emit_beam_energy(fn: PtxFunc, ctx, frm, p, n):
    """Exact beamEnergy(p, n) from flashlight.wgsl including soft blocker penumbra + scatter!"""
    er, eg, eb = fn.f3(0.0, 0.0, 0.0)
    lbl_done = fn.lbl("be_done")
    bo0, bo1, bo2, bo3 = fn.ld_nc_v4_f32(frm, 152 * 4)
    p_off = fn.p(); fn.op(f"setp.eq.f32 {p_off}, {bo3}, {f32_hex(0.0)};")
    fn.op(f"@{p_off} bra {lbl_done};")

    ba0, ba1, ba2, ba3 = fn.ld_nc_v4_f32(frm, 156 * 4)
    br0, br1, br2, _   = fn.ld_nc_v4_f32(frm, 160 * 4)
    r = fn.v3_sub(p, (bo0, bo1, bo2))
    z = fn.v3_dot(r, (ba0, ba1, ba2))
    p_z0 = fn.p(); p_z1 = fn.p()
    fn.op(f"setp.le.f32 {p_z0}, {z}, {f32_hex(0.018)};")
    fn.op(f"setp.ge.f32 {p_z1}, {z}, {f32_hex(21.0)};")
    fn.op(f"or.pred {p_z0}, {p_z0}, {p_z1};")
    fn.op(f"@{p_z0} bra {lbl_done};")

    up = fn.v3_cross((ba0, ba1, ba2), (br0, br1, br2))
    inv_zcone = fn.rcp(fn.mul(z, ba3))
    uvx = fn.mul(fn.v3_dot(r, (br0, br1, br2)), inv_zcone)
    uvy = fn.mul(fn.v3_dot(r, up), inv_zcone)
    d2 = fn.fma(uvx, uvx, fn.mul(uvy, uvy))
    p_d2 = fn.p(); fn.op(f"setp.ge.f32 {p_d2}, {d2}, {f32_hex(1.0)};")
    fn.op(f"@{p_d2} bra {lbl_done};")

    r2 = fn.v3_dot(r, r)
    facing = fn.maxf_c(fn.mul(fn.neg(fn.v3_dot(r, n)), fn.rsqrt(fn.maxf_c(r2, 1e-12))), 0.0)
    p_fac = fn.p(); fn.op(f"setp.le.f32 {p_fac}, {facing}, {f32_hex(0.0)};")
    fn.op(f"@{p_fac} bra {lbl_done};")

    p_beam = fn.ld_ctx_u64(ctx, CTX_BEAM_DEPTH)
    sz = float(BEAM_SIZE)
    cx = fn.clamp(fn.fma_cc(uvx, 0.5 * sz, 0.5 * sz - 0.5), 1.0, sz - 2.001)
    cy = fn.clamp(fn.fma_cc(uvy, 0.5 * sz, 0.5 * sz - 0.5), 1.0, sz - 2.001)
    fx = fn.floorf(cx); fy = fn.floorf(cy)
    subx = fn.sub(cx, fx); suby = fn.sub(cy, fy)
    lx = fn.r(); ly = fn.r()
    fn.op(f"cvt.rzi.s32.f32 {lx}, {fx}; cvt.rzi.s32.f32 {ly}, {fy};")

    # bias = 0.0025 + z*(0.0007 + 0.0025*(1-facing)/max(0.12, facing))
    slope_b = fn.mul(fn.mul_c(fn.c_sub(1.0, facing), 0.0025), fn.rcp(fn.maxf_c(facing, 0.12)))
    bias = fn.fma(z, fn.add_c(slope_b, 0.0007), fn.f(0.0025))
    z_m_b = fn.sub(z, bias)
    z_m_2b = fn.sub(z, fn.mul_c(bias, 2.0))

    lx_m1 = fn.r(); lx_p1 = fn.r(); lx_p2 = fn.r()
    ly_m1 = fn.r(); ly_p1 = fn.r(); ly_p2 = fn.r()
    fn.op(f"sub.s32 {lx_m1}, {lx}, 1; add.s32 {lx_p1}, {lx}, 1; add.s32 {lx_p2}, {lx}, 2;")
    fn.op(f"sub.s32 {ly_m1}, {ly}, 1; add.s32 {ly_p1}, {ly}, 1; add.s32 {ly_p2}, {ly}, 2;")

    # 4 center + 8 neighbor depth samples
    ca = emit_beam_load(fn, p_beam, lx, ly)
    cb = emit_beam_load(fn, p_beam, lx_p1, ly)
    cc = emit_beam_load(fn, p_beam, lx, ly_p1)
    ce = emit_beam_load(fn, p_beam, lx_p1, ly_p1)
    x0 = emit_beam_load(fn, p_beam, lx_m1, ly)
    x1 = emit_beam_load(fn, p_beam, lx_p2, ly)
    x2 = emit_beam_load(fn, p_beam, lx_m1, ly_p1)
    x3 = emit_beam_load(fn, p_beam, lx_p2, ly_p1)
    y0 = emit_beam_load(fn, p_beam, lx, ly_m1)
    y1 = emit_beam_load(fn, p_beam, lx_p1, ly_m1)
    y2 = emit_beam_load(fn, p_beam, lx, ly_p2)
    y3 = emit_beam_load(fn, p_beam, lx_p1, ly_p2)

    def ge_f(val, thr):
        pr = fn.p(); fn.op(f"setp.ge.f32 {pr}, {val}, {thr};")
        return fn.selp(fn.f(1.0), fn.f(0.0), pr)

    c_arr = (ca, cb, cc, ce)
    x_arr = (x0, x1, x2, x3)
    y_arr = (y0, y1, y2, y3)
    yxwz = (cb, ca, ce, cc)
    zwxy = (cc, ce, ca, cb)
    inn = [ge_f(v, z_m_2b) for v in c_arr]
    inn_yx = (inn[1], inn[0], inn[3], inn[2])
    inn_zw = (inn[2], inn[3], inn[0], inn[1])
    inv_z = fn.rcp(z)
    rad_k = fn.mul(fn.f(0.011 * sz * 0.5), fn.rcp(ba3))

    soft = []
    for k in range(4):
        vis_k = ge_f(c_arr[k], z_m_b)
        blk = fn.minf(fn.minf(x_arr[k], y_arr[k]), fn.minf(c_arr[k], fn.minf(yxwz[k], zwxy[k])))
        rad = fn.mul(rad_k, fn.maxf_c(fn.sub(fn.rcp(fn.maxf_c(blk, 0.02)), inv_z), 0.0))
        ar = fn.mul_c(fn.add(fn.add(inn_yx[k], inn_zw[k]), fn.add(ge_f(x_arr[k], z_m_2b), ge_f(y_arr[k], z_m_2b))), 0.25)
        soft.append(fn.mix(vis_k, ar, fn.mul_c(fn.smoothstep(0.05, 1.0, rad), 0.60)))

    visibility = fn.mix(fn.mix(soft[0], soft[1], subx), fn.mix(soft[2], soft[3], subx), suby)
    energy = fn.mul(visibility, emit_beam_power(fn, frm, d2, z))

    # beamScatter when visibility < 0.25 && gap > 0.04
    gap = fn.sub(z, fn.minf(fn.minf(ca, cb), fn.minf(cc, ce)))
    p_sc0 = fn.p(); p_sc1 = fn.p()
    fn.op(f"setp.lt.f32 {p_sc0}, {visibility}, {f32_hex(0.25)};")
    fn.op(f"setp.gt.f32 {p_sc1}, {gap}, {f32_hex(0.04)};")
    fn.op(f"and.pred {p_sc0}, {p_sc0}, {p_sc1};")
    lbl_nosc = fn.lbl("be_nosc")
    fn.op(f"@!{p_sc0} bra {lbl_nosc};")

    reach = fn.minf_c(fn.mul_c(gap, 0.75), 0.4)
    w_sc = fn.mul(fn.c_sub(1.0, fn.smoothstep(0.0, 0.25, visibility)), fn.smoothstep(0.04, 0.20, gap))
    pwr_sc = fn.f(0.0)
    step_k = fn.mul_c(ba3, 2.0 / sz)
    for ox, oy in ((0.24, 0.11), (-0.11, 0.24), (-0.24, -0.11), (0.11, -0.24)):
        stx = fn.fma(fn.f(ox), inv_zcone, uvx)
        sty = fn.fma(fn.f(oy), inv_zcone, uvy)
        sd2 = fn.fma(stx, stx, fn.mul(sty, sty))
        p_ok = fn.p(); fn.op(f"setp.lt.f32 {p_ok}, {sd2}, {f32_hex(1.0)};")
        lbl_nx = fn.lbl("bsc_nx")
        fn.op(f"@!{p_ok} bra {lbl_nx};")
        qx = fn.r(); qy = fn.r()
        fn.op(f"cvt.rzi.s32.f32 {qx}, {fn.fma_cc(stx, 0.5 * sz, 0.5 * sz)};")
        fn.op(f"cvt.rzi.s32.f32 {qy}, {fn.fma_cc(sty, 0.5 * sz, 0.5 * sz)};")
        fn.op(f"max.s32 {qx}, {qx}, 0; min.s32 {qx}, {qx}, {BEAM_SIZE - 2};")
        fn.op(f"max.s32 {qy}, {qy}, 0; min.s32 {qy}, {qy}, {BEAM_SIZE - 2};")
        h0 = emit_beam_load(fn, p_beam, qx, qy)
        dz = fn.absf(fn.sub(h0, z))
        p_h0 = fn.p(); p_dz = fn.p()
        fn.op(f"setp.le.f32 {p_h0}, {h0}, {f32_hex(0.0)};")
        fn.op(f"setp.ge.f32 {p_dz}, {dz}, {reach};")
        fn.op(f"or.pred {p_h0}, {p_h0}, {p_dz};")
        fn.op(f"@{p_h0} bra {lbl_nx};")
        qx1 = fn.r(); qy1 = fn.r()
        fn.op(f"add.s32 {qx1}, {qx}, 1; add.s32 {qy1}, {qy}, 1;")
        sx_sl = fn.sub(emit_beam_load(fn, p_beam, qx1, qy), h0)
        sy_sl = fn.sub(emit_beam_load(fn, p_beam, qx, qy1), h0)
        stp = fn.mul(step_k, h0)
        inc = fn.mul(stp, fn.rsqrt(fn.fma(stp, stp, fn.fma(sx_sl, sx_sl, fn.mul(sy_sl, sy_sl)))))
        bp = emit_beam_power(fn, frm, sd2, h0)
        att = fn.c_sub(1.0, fn.smoothstep(0.0, reach, dz))
        fn.op(f"fma.rn.f32 {pwr_sc}, {fn.mul(bp, inc)}, {att}, {pwr_sc};")
        fn.label(lbl_nx)
    fn.op(f"fma.rn.f32 {energy}, {fn.mul_c(pwr_sc, 0.018 / 4.0)}, {w_sc}, {energy};")
    fn.label(lbl_nosc)

    ef = fn.mul(energy, facing)
    fn.op(f"mul.f32 {er}, {ef}, {f32_hex(0.93)};")
    fn.op(f"mul.f32 {eg}, {ef}, {f32_hex(0.97)};")
    fn.op(f"mov.f32 {eb}, {ef};")
    fn.label(lbl_done)
    return (er, eg, eb)


def emit_ray_color(fn: PtxFunc, ctx, frm, hit):
    """Exact rayColor(hit) -> (r, g, b)."""
    hit_t, id0, id1, id2, w0, w1, w2 = hit
    cr, cg, cb = fn.f3(0.0, 0.0, 0.0)
    lbl_done = fn.lbl("rc_done")
    p_miss = fn.p(); fn.op(f"setp.eq.u32 {p_miss}, {id0}, 0;")
    fn.op(f"@{p_miss} bra {lbl_done};")

    p_mesh = fn.ld_ctx_u64(ctx, CTX_VERTICES)
    va_ptr = fn.ptr_idx(p_mesh, id0, 48)
    vb_ptr = fn.ptr_idx(p_mesh, id1, 48)
    vc_ptr = fn.ptr_idx(p_mesh, id2, 48)
    au, av = fn.ld_nc_v2_f32(va_ptr, 32)
    bu, bv = fn.ld_nc_v2_f32(vb_ptr, 32)
    cu, cv = fn.ld_nc_v2_f32(vc_ptr, 32)
    u = fn.fma(au, w0, fn.fma(bu, w1, fn.mul(cu, w2)))
    v = fn.fma(av, w0, fn.fma(bv, w1, fn.mul(cv, w2)))
    rho = emit_paint_at(fn, ctx, (u, v), fn.f(1.0))

    ap = fn.ld_nc_v4_f32(va_ptr, 0)
    em = emit_emission(fn, frm, (u, v), rho, (ap[0], ap[1], ap[2]))
    p_em0 = fn.p(); p_em1 = fn.p(); p_em2 = fn.p()
    fn.op(f"setp.gt.f32 {p_em0}, {em[0]}, {f32_hex(0.0)};")
    fn.op(f"setp.gt.f32 {p_em1}, {em[1]}, {f32_hex(0.0)};")
    fn.op(f"setp.gt.f32 {p_em2}, {em[2]}, {f32_hex(0.0)};")
    fn.op(f"or.pred {p_em0}, {p_em0}, {p_em1}; or.pred {p_em0}, {p_em0}, {p_em2};")
    lbl_noem = fn.lbl("rc_noem")
    fn.op(f"@!{p_em0} bra {lbl_noem};")
    fn.op(f"mov.f32 {cr}, {em[0]}; mov.f32 {cg}, {em[1]}; mov.f32 {cb}, {em[2]};")
    fn.op(f"bra {lbl_done};")

    fn.label(lbl_noem)
    yr, yg, yb = fn.f3(0.0, 0.0, 0.0)
    step = fn.ld_nc_u32(frm, 84 * 4)
    p_gi0 = fn.p(); fn.op(f"setp.eq.u32 {p_gi0}, {step}, 0;")
    lbl_nogi = fn.lbl("rc_nogi")
    fn.op(f"@{p_gi0} bra {lbl_nogi};")
    p_res = fn.ld_ctx_u64(ctx, CTX_RESOLVED)
    ra = fn.ld_nc_v4_f32(fn.ptr_idx(p_res, id0, 16), 0)
    rb = fn.ld_nc_v4_f32(fn.ptr_idx(p_res, id1, 16), 0)
    rc = fn.ld_nc_v4_f32(fn.ptr_idx(p_res, id2, 16), 0)
    fn.op(f"mov.f32 {yr}, {fn.fma(ra[0], w0, fn.fma(rb[0], w1, fn.mul(rc[0], w2)))};")
    fn.op(f"mov.f32 {yg}, {fn.fma(ra[1], w0, fn.fma(rb[1], w1, fn.mul(rc[1], w2)))};")
    fn.op(f"mov.f32 {yb}, {fn.fma(ra[2], w0, fn.fma(rb[2], w1, fn.mul(rc[2], w2)))};")
    fn.label(lbl_nogi)

    bo3 = fn.ld_nc_f32(frm, 155 * 4)
    p_bm = fn.p(); fn.op(f"setp.le.f32 {p_bm}, {bo3}, {f32_hex(0.0)};")
    lbl_nobm = fn.lbl("rc_nobm")
    fn.op(f"@{p_bm} bra {lbl_nobm};")
    bp = fn.ld_nc_v4_f32(vb_ptr, 0); cp = fn.ld_nc_v4_f32(vc_ptr, 0)
    an = fn.ld_nc_v4_f32(va_ptr, 16); bn = fn.ld_nc_v4_f32(vb_ptr, 16); cn = fn.ld_nc_v4_f32(vc_ptr, 16)
    lp = (fn.fma(ap[0], w0, fn.fma(bp[0], w1, fn.mul(cp[0], w2))),
          fn.fma(ap[1], w0, fn.fma(bp[1], w1, fn.mul(cp[1], w2))),
          fn.fma(ap[2], w0, fn.fma(bp[2], w1, fn.mul(cp[2], w2))))
    ln = (fn.fma(an[0], w0, fn.fma(bn[0], w1, fn.mul(cn[0], w2))),
          fn.fma(an[1], w0, fn.fma(bn[1], w1, fn.mul(cn[1], w2))),
          fn.fma(an[2], w0, fn.fma(bn[2], w1, fn.mul(cn[2], w2))))
    oid = fn.r(); fn.op(f"cvt.rzi.u32.f32 {oid}, {ap[3]};")
    p_objs = fn.ld_ctx_u64(ctx, CTX_OBJECTS)
    m = fn.ld_mat4(fn.ptr_idx(p_objs, oid, 80), 0)
    wp = fn.mat4_mul_pt3(m, lp[0], lp[1], lp[2])
    wn = fn.mat4_mul_dir3(m, ln[0], ln[1], ln[2])
    be = emit_beam_energy(fn, ctx, frm, wp, wn)
    fn.op(f"add.f32 {yr}, {yr}, {be[0]}; add.f32 {yg}, {yg}, {be[1]}; add.f32 {yb}, {yb}, {be[2]};")
    fn.label(lbl_nobm)

    fn.op(f"mul.f32 {cr}, {rho[0]}, {yr}; mul.f32 {cg}, {rho[1]}, {yg}; mul.f32 {cb}, {rho[2]}, {yb};")
    fn.label(lbl_done)
    return (cr, cg, cb)


def emit_light_sample(fn: PtxFunc, ctx, p, n, delta):
    """Exact lightSample(p, n, delta) -> f32."""
    out = fn.f(0.0)
    lbl_done = fn.lbl("ls_done")
    d2 = fn.v3_dot(delta, delta)
    inv_l = fn.rsqrt(fn.add_c(d2, 0.000001))
    l = fn.v3_scale(delta, inv_l)
    nl = fn.v3_dot(n, l)
    p_nl = fn.p(); fn.op(f"setp.le.f32 {p_nl}, {nl}, {f32_hex(0.0)};")
    fn.op(f"@{p_nl} bra {lbl_done};")
    dist = fn.sub_c(fn.sqrt(d2), 0.045)
    hit = emit_range_hit(fn, ctx, p, l, dist, any_hit=True)
    p_blk = fn.p(); fn.op(f"setp.ne.u32 {p_blk}, {hit[1]}, 0;")
    val = fn.mul(nl, fn.rcp(fn.add_c(d2, 0.24)))
    fn.op(f"selp.f32 {out}, {f32_hex(0.0)}, {val}, {p_blk};")
    fn.label(lbl_done)
    return out


def emit_practical_at(fn: PtxFunc, ctx, frm, p, n, in_air=False):
    """Exact practicalAt(p, n, inAir) -> (mx, my, mz, energy)."""
    p_objs = fn.ld_ctx_u64(ctx, CTX_OBJECTS)
    l0, l1, l2, l3 = fn.ld_nc_v4_f32(frm, 80 * 4)  # f.lamps

    # 7 lamp positions & powers
    def obj_pt(gid, x, y, z):
        m = fn.ld_mat4(fn.ptr_idx(p_objs, fn.r(gid), 80), 0)
        return fn.mat4_mul_pt3(m, fn.f(x), fn.f(y), fn.f(z))

    p_xneg = fn.p(); fn.op(f"setp.lt.f32 {p_xneg}, {p[0]}, {f32_hex(0.0)};")
    sx = fn.selp(fn.f(-1.0), fn.f(1.0), p_xneg)
    p_zgt = fn.p(); fn.op(f"setp.gt.f32 {p_zgt}, {p[2]}, {f32_hex(17.7)};")
    z6 = fn.selp(fn.f(21.9), fn.f(13.50), p_zgt)

    lamps = [
        (obj_pt(4, -2.42, -0.09, 4.81), l0),
        (obj_pt(18, 2.42, -0.69, 4.61), l1),
        (obj_pt(28, -0.19, -0.53, 8.91), fn.mul_c(l2, 1.55)),
        ((fn.f(6.0), fn.f(1.48), fn.f(10.54)), fn.f(2.6)),
        ((fn.mul_c(sx, 4.39), fn.f(1.34), fn.f(5.91)), fn.f(1.45)),
        (obj_pt(46, 2.68, -0.2, 12.30), l3),
        ((fn.mul_c(sx, 7.26), fn.f(1.10), z6), fn.f(1.3)),
    ]
    energy = fn.f(0.0)
    mx, my, mz = fn.f3(0.0, 0.0, 0.0)
    for lpos, pwr in lamps:
        r = fn.v3_sub(lpos, p)
        d2 = fn.v3_dot(r, r)
        p_ok = fn.p(); p_pw = fn.p()
        fn.op(f"setp.lt.f32 {p_ok}, {d2}, {f32_hex(10.0)};")
        fn.op(f"setp.gt.f32 {p_pw}, {pwr}, {f32_hex(0.0)};")
        fn.op(f"and.pred {p_ok}, {p_ok}, {p_pw};")
        if not in_air:
            nr = fn.v3_dot(n, r)
            p_nr = fn.p(); fn.op(f"setp.gt.f32 {p_nr}, {nr}, {f32_hex(0.0)};")
            fn.op(f"and.pred {p_ok}, {p_ok}, {p_nr};")
        lbl_sk = fn.lbl("pr_sk")
        fn.op(f"@!{p_ok} bra {lbl_sk};")
        facing = fn.v3_scale(r, fn.rsqrt(fn.maxf_c(d2, 1e-8))) if in_air else n
        att = fn.c_sub(1.0, fn.smoothstep(4.0, 10.0, d2))
        ls = emit_light_sample(fn, ctx, p, facing, r)
        pw = fn.mul(fn.mul(pwr, att), ls)
        fn.op(f"add.f32 {energy}, {energy}, {pw};")
        if in_air:
            fn.op(f"fma.rn.f32 {mx}, {facing[0]}, {pw}, {mx};")
            fn.op(f"fma.rn.f32 {my}, {facing[1]}, {pw}, {my};")
            fn.op(f"fma.rn.f32 {mz}, {facing[2]}, {pw}, {mz};")
        fn.label(lbl_sk)
    return (fn.mul_c(mx, PRACTICAL_PWR), fn.mul_c(my, PRACTICAL_PWR),
            fn.mul_c(mz, PRACTICAL_PWR), fn.mul_c(energy, PRACTICAL_PWR))


def emit_strip_shadow(fn: PtxFunc, ctx, frm, p, n, off_x, off_y, share):
    """Exact stripShadow(p, n, offset, share) with firstStripBlocker=true."""
    out = fn.f(0.0)
    lbl_done = fn.lbl("ss_done")
    p_sh = fn.p(); fn.op(f"setp.le.f32 {p_sh}, {share}, {f32_hex(0.0)};")
    fn.op(f"@{p_sh} bra {lbl_done};")
    sc = emit_strip_center(fn, frm, p)
    lx = fn.fma_c(off_x, 0.18, sc[0])
    ly = sc[1]
    lz = fn.fma_c(off_y, 0.64, sc[2])
    orig = fn.v3_fma(n, 0.008, p)
    delta = fn.v3_sub((lx, ly, lz), orig)
    p_dn = fn.p(); fn.op(f"setp.le.f32 {p_dn}, {fn.v3_dot(delta, n)}, {f32_hex(0.0)};")
    fn.op(f"@{p_dn} bra {lbl_done};")
    d2 = fn.v3_dot(delta, delta)
    inv_d = fn.rsqrt(fn.maxf_c(d2, 1e-12))
    dist = fn.sub_c(fn.mul(d2, inv_d), 0.045)
    hit = emit_range_hit(fn, ctx, orig, fn.v3_scale(delta, inv_d), dist, any_hit=True)
    p_hit = fn.p(); fn.op(f"setp.ne.u32 {p_hit}, {hit[1]}, 0;")
    fn.op(f"selp.f32 {out}, {share}, {f32_hex(0.0)}, {p_hit};")
    fn.label(lbl_done)
    return out


def emit_receives_shadow(fn: PtxFunc, frm, pw, py, ny):
    """receivesShadow(p, n) -> pred (%p): p.w>1 && n.y>0.18 && p.y<2 && anim.w != 4095."""
    p0 = fn.p(); p1 = fn.p(); p2 = fn.p(); p3 = fn.p()
    fn.op(f"setp.gt.f32 {p0}, {pw}, {f32_hex(1.0)};")
    fn.op(f"setp.gt.f32 {p1}, {ny}, {f32_hex(0.18)};")
    fn.op(f"setp.lt.f32 {p2}, {py}, {f32_hex(2.0)};")
    off_f = fn.ld_nc_f32(frm, 75 * 4)
    fn.op(f"setp.ne.f32 {p3}, {off_f}, {f32_hex(4095.0)};")
    fn.op(f"and.pred {p0}, {p0}, {p1}; and.pred {p2}, {p2}, {p3}; and.pred {p0}, {p0}, {p2};")
    return p0


def emit_shadow_changed(fn: PtxFunc, frm, p):
    """Exact shadowChanged(p) -> pred."""
    res = emit_strip_changed(fn, frm, p)
    lbl_done = fn.lbl("shc_done")
    fn.op(f"@{res} bra {lbl_done};")
    lo0, lo1, lo2, lo3 = fn.ld_nc_v4_f32(frm, 104 * 4)
    p_en = fn.p(); fn.op(f"setp.eq.f32 {p_en}, {lo3}, {f32_hex(0.0)};")
    fn.op(f"@{p_en} bra {lbl_done};")
    hi0, hi1, hi2, _ = fn.ld_nc_v4_f32(frm, 108 * 4)
    t = fn.clamp01(fn.div(fn.add_c(fn.sub(hi1, p[1]), 0.01), fn.c_sub(2.70, p[1])))
    px = fn.fma_cc(t, 0.09, 0.01)
    py = fn.f(0.01)
    pz = fn.fma_cc(t, 0.32, 0.01)
    rlo = (fn.sub(lo0, px), fn.sub(lo1, py), fn.sub(lo2, pz))
    rhi = (fn.add(hi0, px), fn.add(hi1, py), fn.add(hi2, pz))
    sc = emit_strip_center(fn, frm, p)
    inv = emit_reciprocal3(fn, fn.v3_sub(sc, p))
    neg_o = (fn.neg(fn.mul(p[0], inv[0])), fn.neg(fn.mul(p[1], inv[1])), fn.neg(fn.mul(p[2], inv[2])))
    bh = emit_box_hit_fast(fn, rlo, rhi, neg_o, inv, fn.f(1.0))
    fn.op(f"or.pred {res}, {res}, {bh};")
    fn.label(lbl_done)
    return res


def emit_display_changed(fn: PtxFunc, frm, p):
    """Exact displayChanged(p) -> pred."""
    res = emit_strip_changed(fn, frm, p)
    lbl_done = fn.lbl("dc_done")
    fn.op(f"@{res} bra {lbl_done};")
    lo0, lo1, lo2, lo3 = fn.ld_nc_v4_f32(frm, 104 * 4)
    p_en = fn.p(); fn.op(f"setp.eq.f32 {p_en}, {lo3}, {f32_hex(0.0)};")
    fn.op(f"@{p_en} bra {lbl_done};")
    shc = emit_shadow_changed(fn, frm, p)
    fn.op(f"or.pred {res}, {res}, {shc};")
    fn.op(f"@{res} bra {lbl_done};")
    hi0, hi1, hi2, _ = fn.ld_nc_v4_f32(frm, 108 * 4)
    eye = fn.ld_nc_v4_f32(frm, 64 * 4)
    cam2 = fn.ld_nc_v4_f32(frm, 24 * 4)
    sx = fn.ld_nc_f32(frm, 68 * 4)
    lx = fn.ld_nc_f32(frm, 32 * 4)
    pe = fn.v3_sub(p, (eye[0], eye[1], eye[2]))
    z = fn.v3_dot(pe, (cam2[0], cam2[1], cam2[2]))
    zmax = fn.maxf_c(z, 0.1)
    span = fn.clamp(fn.mul(fn.mul_c(sx, 0.064), fn.rcp(zmax)), 3.0, 28.0)
    rad = fn.mul(fn.mul(fn.add_c(span, 2.0), z), fn.rcp(fn.mul(lx, fn.mul_c(sx, 0.5))))
    nlo = (fn.sub(lo0, rad), fn.sub(lo1, rad), fn.sub(lo2, rad))
    nhi = (fn.add(hi0, rad), fn.add(hi1, rad), fn.add(hi2, rad))
    to_e = fn.v3_sub((eye[0], eye[1], eye[2]), p)
    inv = emit_reciprocal3(fn, to_e)
    neg_o = (fn.neg(fn.mul(p[0], inv[0])), fn.neg(fn.mul(p[1], inv[1])), fn.neg(fn.mul(p[2], inv[2])))
    lim = fn.minf_c(fn.mul(fn.f(1.6), fn.rcp(zmax)), 1.0)
    bh = emit_box_hit_fast(fn, nlo, nhi, neg_o, inv, lim)
    fn.op(f"or.pred {res}, {res}, {bh};")
    fn.label(lbl_done)
    return res


def emit_display_curve(fn: PtxFunc, inp):
    """Exact displayCurve(input) from range.wgsl!"""
    r = fn.mul_c(fn.maxf_c(inp[0], 0.0), WHITE_POINT)
    g = fn.maxf_c(inp[1], 0.0)
    b = fn.mul_c(fn.maxf_c(inp[2], 0.0), 2.0 - WHITE_POINT)
    peak = fn.maxf(r, fn.maxf(g, b))
    l_rgb = fn.lum((r, g, b))
    desat = fn.mul_c(fn.smoothstep(0.18, 4.1, peak), 0.065)
    x = (fn.mix(r, l_rgb, desat), fn.mix(g, l_rgb, desat), fn.mix(b, l_rgb, desat))

    # ACES-like curve + gamma 0.455
    disp = []
    for c in x:
        num = fn.mul(c, fn.fma_cc(c, 2.46, 0.037))
        den = fn.fma(c, fn.fma_cc(c, 2.49, 0.61), fn.f(0.14))
        disp.append(fn.powf(fn.mul(num, fn.rcp(den)), 0.455))
    dr, dg, db = disp
    y = fn.lum((dr, dg, db))
    toe = fn.c_sub(1.0, fn.smoothstep(0.07, 0.45, y))
    shoulder = fn.smoothstep(0.55, 0.97, y)
    warmth = fn.smoothstep(0.012, 0.28, fn.sub(dr, db))
    cyan = fn.smoothstep(0.01, 0.18, fn.sub(db, dr))
    chr_r, chr_g, chr_b = fn.sub(dr, y), fn.sub(dg, y), fn.sub(db, y)
    middle = fn.mul(fn.smoothstep(0.01, 0.26, y), fn.c_sub(1.0, fn.smoothstep(0.56, 1.0, y)))
    density = fn.fma_cc(fn.sub_c(y, 0.34), FILM_CONTRAST + 0.061, 0.338)
    print_v = fn.mix(fn.fma_c(fn.smoothstep(0.0, 0.038, y), 0.011, fn.mul_c(y, 0.94)),
                     density, fn.smoothstep(0.022, 0.31, y))
    curve = fn.mix(print_v, fn.fma_cc(fn.c_sub(1.0, y), -0.79, 0.982), shoulder)
    sat = fn.mul_c(fn.fma_c(toe, -0.12, fn.fma_c(shoulder, -0.22, fn.fma_cc(middle, 0.058, 0.87))), CHROMA_GAIN)

    t0 = fn.mul(toe, fn.smoothstep(0.0, 0.16, y))
    t1 = fn.mul(fn.c_sub(1.0, y), fn.smoothstep(0.0, 0.039, y))
    tint_r = fn.mul_c(t0, -0.042)
    tint_g = fn.fma_c(t0, 0.017, fn.mul_c(t1, 0.009))
    tint_b = fn.fma_c(t0, 0.031, fn.mul_c(t1, 0.018))

    sp_r = fn.mix(fn.mul_c(cyan, -0.065), fn.f(0.045), warmth)
    sp_g = fn.mix(fn.mul_c(cyan, 0.029), fn.f(0.012), warmth)
    sp_b = fn.mix(fn.mul_c(cyan, 0.025), fn.f(-0.027), warmth)
    hl = fn.mul(fn.smoothstep(0.32, 0.78, y), fn.c_sub(1.0, fn.smoothstep(0.84, 1.0, y)))

    cr = fn.fma_c(hl, 0.035, fn.fma(middle, sp_r, fn.add(tint_r, fn.fma(sat, chr_r, curve))))
    cg = fn.fma_c(hl, 0.012, fn.fma(middle, sp_g, fn.add(tint_g, fn.fma(sat, chr_g, curve))))
    cb = fn.fma_c(hl, -0.029, fn.fma(middle, sp_b, fn.add(tint_b, fn.fma(sat, chr_b, curve))))

    hi = fn.maxf(cr, fn.maxf(cg, cb))
    lo = fn.minf(cr, fn.minf(cg, cb))
    g1 = fn.mul(fn.c_sub(1.0, curve), fn.rcp(fn.maxf_c(fn.sub(hi, curve), 0.0001)))
    g2 = fn.mul(curve, fn.rcp(fn.maxf_c(fn.sub(curve, lo), 0.0001)))
    gain = fn.clamp01(fn.minf(g1, g2))
    return (fn.mix(curve, cr, gain), fn.mix(curve, cg, gain), fn.mix(curve, cb, gain))


def emit_range_material(fn: PtxFunc, ctx, frm, p, n_in, uv_in, gid_u32,
                        dpdx, dpdy, duvdx, duvdy):
    """Exact rangeMaterial(s) from materials.wgsl using analytical screen-space derivatives
    and hardware anisotropic tex.grad.2d.v4.f32.f32!
    Returns (base3, props3, normal3, floorSurface_pred)."""
    tx = fn.mul_c(uv_in[0], 2048.0); ty = fn.mul_c(uv_in[1], 2048.0)
    pf0 = fn.p(); pf1 = fn.p(); pf2 = fn.p()
    fn.op(f"setp.lt.f32 {pf0}, {p[1]}, {f32_hex(-1.249)};")
    fn.op(f"setp.gt.f32 {pf1}, {tx}, {f32_hex(1536.0)};")
    fn.op(f"setp.lt.f32 {pf2}, {ty}, {f32_hex(1024.0)};")
    fn.op(f"and.pred {pf0}, {pf0}, {pf1}; and.pred {pf0}, {pf0}, {pf2};")
    floor_pred = pf0

    eye = fn.ld_nc_v4_f32(frm, 64 * 4)
    view = fn.v3_norm(fn.v3_sub((eye[0], eye[1], eye[2]), p))
    n = fn.v3_norm(n_in)
    p_flip = fn.p(); fn.op(f"setp.lt.f32 {p_flip}, {fn.v3_dot(n, view)}, {f32_hex(0.0)};")
    n = (fn.selp(fn.neg(n[0]), n[0], p_flip),
         fn.selp(fn.neg(n[1]), n[1], p_flip),
         fn.selp(fn.neg(n[2]), n[2], p_flip))

    rx = fn.v3_cross(dpdy, n)
    ry = fn.v3_cross(n, dpdx)
    tang = fn.v3_add(fn.v3_scale(rx, duvdx[0]), fn.v3_scale(ry, duvdy[0]))
    bita = fn.v3_add(fn.v3_scale(rx, duvdx[1]), fn.v3_scale(ry, duvdy[1]))
    t_scale = fn.rsqrt(fn.maxf_c(fn.maxf(fn.v3_dot(tang, tang), fn.v3_dot(bita, bita)), 1e-15))

    # stone / bench / wood check
    ps0 = fn.p(); ps1 = fn.p()
    fn.op(f"setp.ge.f32 {ps0}, {tx}, {f32_hex(1536.0)}; setp.lt.f32 {ps1}, {ty}, {f32_hex(1536.0)};")
    fn.op(f"and.pred {ps0}, {ps0}, {ps1};")
    p_bench = emit_inside_tile(fn, tx, ty, 512.0, 1024.0, 1024.0, 1280.0)
    p_w1 = emit_inside_tile(fn, tx, ty, 0.0, 1024.0, 512.0, 1536.0)
    p_wood = fn.p(); fn.op(f"or.pred {p_wood}, {p_bench}, {p_w1};")
    p_ws = fn.p(); fn.op(f"or.pred {p_ws}, {p_wood}, {ps0};")
    p_not0 = fn.p(); fn.op(f"setp.ne.u32 {p_not0}, {gid_u32}, 0;")
    fn.op(f"and.pred {p_ws}, {p_ws}, {p_not0};")

    uvx = fn.f(uv_in[0]); uvy = fn.f(uv_in[1])
    gr0, gr1, gr2 = fn.f3(0.0, 0.0, 0.0)
    area = fn.v3_dot(dpdx, rx)

    t_alb = fn.ld_ctx_u64(ctx, CTX_TEX_ALBEDO)
    t_orm = fn.ld_ctx_u64(ctx, CTX_TEX_ORM)
    t_bmp = fn.ld_ctx_u64(ctx, CTX_TEX_BUMP)

    lbl_nopar = fn.lbl("mat_nopar")
    fn.op(f"@!{p_ws} bra {lbl_nopar};")
    spx = fn.mul_c(fn.maxf(fn.absf(duvdx[0]), fn.absf(duvdy[0])), 2048.0)
    spy = fn.mul_c(fn.maxf(fn.absf(duvdx[1]), fn.absf(duvdy[1])), 2048.0)
    foot = fn.maxf(spx, spy)
    facing = fn.v3_dot(n, view)
    weight = fn.mul(fn.c_sub(1.0, fn.smoothstep(0.65, 2.0, foot)), fn.smoothstep(0.14, 0.38, facing))
    ox = fn.mul_c(fn.floorf(fn.mul_c(tx, 1.0 / 512.0)), 512.0)
    oy = fn.mul_c(fn.floorf(fn.mul_c(ty, 1.0 / 512.0)), 512.0)
    szy = fn.selp(fn.f(256.0), fn.f(512.0), p_bench)
    inx = fn.clamp(spx, 1.25, 16.0); iny = fn.clamp(spy, 1.25, 16.0)
    lox = fn.mul_c(fn.add(ox, inx), 1.0 / 2048.0); loy = fn.mul_c(fn.add(oy, iny), 1.0 / 2048.0)
    hix = fn.mul_c(fn.sub(fn.add_c(ox, 512.0), inx), 1.0 / 2048.0)
    hiy = fn.mul_c(fn.sub(fn.add(oy, szy), iny), 1.0 / 2048.0)
    fn.op(f"mov.f32 {uvx}, {fn.clamp(uvx, lox, hix)};")
    fn.op(f"mov.f32 {uvy}, {fn.clamp(uvy, loy, hiy)};")

    p_wgt = fn.p(); fn.op(f"setp.le.f32 {p_wgt}, {weight}, {f32_hex(0.0)};")
    fn.op(f"@{p_wgt} bra {lbl_nopar};")
    lod_p = fn.log2(fn.maxf_c(foot, 1.0))
    _, _, hb, _ = fn.tex_level_2d(t_bmp, uvx, uvy, fn.add_c(lod_p, 1.0))
    depth_v = fn.mul_c(fn.c_sub(1.0, hb), 0.035)
    ray_u = fn.v3_dot(tang, view); ray_v = fn.v3_dot(bita, view)
    p_aneg = fn.p(); fn.op(f"setp.lt.f32 {p_aneg}, {area}, {f32_hex(0.0)};")
    sgn_a = fn.selp(fn.f(-1.0), fn.f(1.0), p_aneg)
    sh_sc = fn.mul(fn.mul(depth_v, sgn_a), fn.rcp(fn.maxf_c(fn.mul(fn.absf(area), facing), 1e-12)))
    shx = fn.mul(ray_u, sh_sc); shy = fn.mul(ray_v, sh_sc)
    tr2 = fn.mul_c(fn.fma(shx, shx, fn.mul(shy, shy)), 4096.0 * 4096.0 / 16.0)
    off_k = fn.mul(weight, fn.rsqrt(fn.add_c(tr2, 1.0)))
    fn.op(f"mov.f32 {uvx}, {fn.clamp(fn.fma(fn.neg(shx), off_k, uvx), lox, hix)};")
    fn.op(f"mov.f32 {uvy}, {fn.clamp(fn.fma(fn.neg(shy), off_k, uvy), loy, hiy)};")

    # Micro detail grain
    loc_x = fn.fract(fn.mul_c(uvx, 32.0)); loc_y = fn.fract(fn.mul_c(uvy, 32.0))
    ed_x = fn.c_sub(0.5, fn.absf(fn.sub_c(loc_x, 0.5)))
    ed_y = fn.c_sub(0.5, fn.absf(fn.sub_c(loc_y, 0.5)))
    fade = fn.smoothstep(0.0, 0.05, fn.minf(ed_x, ed_y))
    tile_x = fn.selp(fn.f(5.0), fn.f(4.0), p_wood)
    stx = fn.mul_c(fn.add(tile_x, fn.clamp(loc_x, 0.02, 0.98)), 0.125)
    sty = fn.mul_c(fn.add_c(fn.clamp(loc_y, 0.02, 0.98), 4.0), 0.125)
    mr, mg, mb, _ = fn.tex_level_2d(t_alb, stx, sty, fn.log2(fn.maxf_c(fn.mul_c(foot, 8.0), 2.0)))
    wf = fn.mul(weight, fade)
    fn.op(f"mov.f32 {gr0}, {fn.mul(fn.sub_c(mr, 0.216), wf)};")
    fn.op(f"mov.f32 {gr1}, {fn.mul(fn.sub_c(mg, 0.216), wf)};")
    fn.op(f"mov.f32 {gr2}, {fn.mul(fn.sub_c(mb, 0.216), wf)};")
    fn.label(lbl_nopar)

    # Coverage-biased anisotropic texture sampling via tex.grad.2d (scale grads by 2^bias!)
    # coverageSamples == 2 -> detail=1: albedo bias=-0.72 (*0.6071), orm bias=-0.5 (*0.7071), bump bias=-0.25 (*0.8409)
    a_r, a_g, a_b, _ = fn.tex_grad_2d(t_alb, uvx, uvy,
        fn.mul_c(duvdx[0], 0.607097), fn.mul_c(duvdx[1], 0.607097),
        fn.mul_c(duvdy[0], 0.607097), fn.mul_c(duvdy[1], 0.607097))
    o_r, o_g, o_b, _ = fn.tex_grad_2d(t_orm, uvx, uvy,
        fn.mul_c(duvdx[0], 0.707107), fn.mul_c(duvdx[1], 0.707107),
        fn.mul_c(duvdy[0], 0.707107), fn.mul_c(duvdy[1], 0.707107))
    b_r, b_g, _, _ = fn.tex_grad_2d(t_bmp, uvx, uvy,
        fn.mul_c(duvdx[0], 0.840896), fn.mul_c(duvdx[1], 0.840896),
        fn.mul_c(duvdy[0], 0.840896), fn.mul_c(duvdy[1], 0.840896))

    base_r, base_g, base_b = fn.f(a_r), fn.f(a_g), fn.f(a_b)
    prop_r, prop_g, prop_b = fn.f(o_r), fn.f(o_g), fn.f(o_b)
    xy_x = fn.fma_cc(b_r, 2.0, -1.0)
    xy_y = fn.fma_cc(b_g, 2.0, -1.0)

    # Special negative-UV materials (panels, matte epoxy floor, flashlight body)
    p_neg15 = fn.p(); fn.op(f"setp.lt.f32 {p_neg15}, {uv_in[0]}, {f32_hex(-1.5)};")
    lbl_not_neg15 = fn.lbl("mat_n15")
    fn.op(f"@!{p_neg15} bra {lbl_not_neg15};")
    fn.op(f"mov.f32 {prop_r}, {f32_hex(1.0)}; mov.f32 {prop_g}, {f32_hex(0.72)}; mov.f32 {prop_b}, {f32_hex(0.0)};")
    fn.op(f"mov.f32 {xy_x}, {f32_hex(0.0)}; mov.f32 {xy_y}, {f32_hex(0.0)};")
    fn.op(f"mov.f32 {base_r}, {uv_in[1]}; mov.f32 {base_g}, {uv_in[1]}; mov.f32 {base_b}, {uv_in[1]};")

    # Floor paint check (uv.x < -3.5 && p.y < -1.23 && n.y > 0.98)
    p_fp0 = fn.p(); p_fp1 = fn.p(); p_fp2 = fn.p()
    fn.op(f"setp.lt.f32 {p_fp0}, {uv_in[0]}, {f32_hex(-3.5)};")
    fn.op(f"setp.lt.f32 {p_fp1}, {p[1]}, {f32_hex(-1.23)};")
    fn.op(f"setp.gt.f32 {p_fp2}, {n[1]}, {f32_hex(0.98)};")
    fn.op(f"and.pred {p_fp0}, {p_fp0}, {p_fp1}; and.pred {p_fp0}, {p_fp0}, {p_fp2};")
    lbl_chk_prt = fn.lbl("mat_chk_prt")
    fn.op(f"@!{p_fp0} bra {lbl_chk_prt};")
    st_x = fn.fma_cc(fn.fract(fn.mul_c(fn.add_c(p[2], 4.81), 0.4)), 0.246, 0.752)
    st_y = fn.fma_cc(fn.fract(fn.mul_c(fn.add_c(p[0], 8.45), 0.4)), 0.246, 0.252)
    tr, tg, tb, _ = fn.tex_grad_2d(t_alb, st_x, st_y,
        fn.mul_c(dpdx[2], 0.0984), fn.mul_c(dpdx[0], 0.0984),
        fn.mul_c(dpdy[2], 0.0984), fn.mul_c(dpdy[0], 0.0984))
    agg = fn.clamp(fn.mul_c(fn.sub_c(fn.lum((tr, tg, tb)), 0.15), 1.8), -0.3, 0.16)
    f_mul = fn.add_c(agg, 1.0)
    br_f, bg_f, _, _ = fn.tex_grad_2d(t_bmp, st_x, st_y,
        fn.mul_c(dpdx[2], 0.0984), fn.mul_c(dpdx[0], 0.0984),
        fn.mul_c(dpdy[2], 0.0984), fn.mul_c(dpdy[0], 0.0984))
    fn.op(f"sub.f32 {xy_x}, {br_f}, {f32_hex(0.5)}; sub.f32 {xy_y}, {bg_f}, {f32_hex(0.5)};")
    rim = fn.maxf(fn.sub_c(fn.absf(p[0]), 2.78), fn.add_c(p[2], 1.382))
    rim_mul = fn.mix(fn.f(0.24), fn.f(1.0), fn.c_sub(1.0, fn.smoothstep(-0.006, 0.006, rim)))
    fm = fn.mul(f_mul, rim_mul)
    fn.op(f"mul.f32 {base_r}, {base_r}, {fm}; mul.f32 {base_g}, {base_g}, {fm}; mul.f32 {base_b}, {base_b}, {fm};")

    fn.label(lbl_chk_prt)
    p_pr = fn.p(); fn.op(f"setp.gt.f32 {p_pr}, {uv_in[0]}, {f32_hex(-3.5)};")
    fn.op(f"@!{p_pr} bra {lbl_not_neg15};")
    t_prt = fn.ld_ctx_u64(ctx, CTX_TEX_PRINTS)
    pr_r, pr_g, pr_b, _ = fn.tex_grad_2d(t_prt, fn.add_c(uv_in[0], 3.0), uv_in[1],
        duvdx[0], duvdx[1], duvdy[0], duvdy[1])
    fn.op(f"mul.f32 {base_r}, {pr_r}, {f32_hex(0.9)};")
    fn.op(f"mul.f32 {base_g}, {pr_g}, {f32_hex(0.9)};")
    fn.op(f"mul.f32 {base_b}, {pr_b}, {f32_hex(0.9)};")
    fn.op(f"mov.f32 {prop_g}, {f32_hex(0.54)};")

    fn.label(lbl_not_neg15)
    # Flashlight body (uv.x < 0 && id == 0)
    p_fl0 = fn.p(); p_fl1 = fn.p()
    fn.op(f"setp.lt.f32 {p_fl0}, {uv_in[0]}, {f32_hex(0.0)}; setp.eq.u32 {p_fl1}, {gid_u32}, 0;")
    fn.op(f"and.pred {p_fl0}, {p_fl0}, {p_fl1};")
    lbl_nofl = fn.lbl("mat_nofl")
    fn.op(f"@!{p_fl0} bra {lbl_nofl};")
    fn.op(f"mul.f32 {base_r}, {uv_in[1]}, {f32_hex(0.89)};")
    fn.op(f"mul.f32 {base_g}, {uv_in[1]}, {f32_hex(0.95)};")
    fn.op(f"mov.f32 {base_b}, {uv_in[1]};")
    fn.op(f"mov.f32 {prop_r}, {f32_hex(0.94)}; mov.f32 {prop_g}, {f32_hex(0.46)}; mov.f32 {prop_b}, {f32_hex(0.63)};")
    fn.op(f"mov.f32 {xy_x}, {f32_hex(0.0)}; mov.f32 {xy_y}, {f32_hex(0.0)};")
    fn.label(lbl_nofl)

    # Apply grain and normal map
    gm = fn.fma_cc(gr0, 1.15, 1.0)
    base = (fn.mul(base_r, gm), fn.mul(base_g, gm), fn.mul(base_b, gm))
    xy_x = fn.fma_c(gr1, 2.0, xy_x)
    xy_y = fn.fma_c(gr2, 2.0, xy_y)
    mapped = fn.v3_scale(fn.v3_add(fn.v3_scale(tang, xy_x), fn.v3_scale(bita, xy_y)), t_scale)
    rel_k = fn.selp(fn.f(POLISH), fn.f(SURFACE_RELIEF), floor_pred)
    n_out = fn.v3_norm(fn.v3_fma(mapped, rel_k, n))
    return base, (prop_r, prop_g, prop_b), n_out, floor_pred
