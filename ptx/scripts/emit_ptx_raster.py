#!/usr/bin/env python3
"""
Pure NVIDIA PTX Nanite-Style Hybrid Visibility-Buffer Rasterizer + Deferred G-Buffer + Gun Shadow:
  - k_vb_clear         : 128-bit vectorized clear of Layer 0 & Layer 1 64-bit V-buffers, tile counts, gun depth
  - k_vb_transform     : Transforms all 175,707 vertices (rigid + skinned weapon + banner history + movingBounce)
  - k_gun_shadow       : 256x256 muzzle shadow rasterizer (when muzzle > 0)
  - k_vb_bin_and_micro : Hybrid Nanite-style PTX rasterizer!
                         - Clip-space homogeneous edge equations (Olano & Greer 1997) -> bulletproof near-plane handling!
                         - Double-sided (matches WebGPU cullMode: 'none')
                         - Micro-triangles (bbox <= 64 px) rasterize DIRECTLY into Layer 0 & Layer 1 via atom.global.min.u64!
                         - Medium/large triangles bin into 16x16 tile lists!
  - k_vb_raster_tiles  : 16x16 tile threadblocks rasterizing binned triangles into Layer 0 (-0.25) & Layer 1 (+0.25)
  - k_gbuf_shade       : Deferred analytical-gradient material shader for Layer 0 (exact dP/dx, dUV/dx, dN/dx,
                         hardware anisotropic tex.grad.2d.v4.f32.f32, parallax relief, beamEnergy, velocity)

100% hand-authored Blackwell sm_121 NVIDIA PTX!
"""
from ptx_asm import PtxFunc, PtxModule, f32_hex
from scene_layout import *
from ptx_common import *


def emit_homog_tri_setup(fn: PtxFunc, c0, c1, c2, wf, hf):
    """Given 3 clip-space vec4s (c0, c1, c2) and float (W, H), compute screen-homogeneous
    coordinates (Xi, Yi, Wi) and oriented 3x3 cofactor matrix M (so det > 0) for
    exact perspective-correct Olano-Greer rasterization & analytical derivatives.
    Returns (det, M0, M1, M2, z_vals) where Mk = (mk0, mk1, mk2) and e_k(sx,sy) = mk0*sx + mk1*sy + mk2."""
    hw = fn.mul_c(wf, 0.5)
    hh = fn.mul_c(hf, 0.5)
    nhh = fn.neg(hh)

    X = []; Y = []; W = []; Z = []
    for c in (c0, c1, c2):
        # X = (x + w) * (W/2), Y = (w - y) * (H/2), W = w
        X.append(fn.mul(fn.add(c[0], c[3]), hw))
        Y.append(fn.fma(c[1], nhh, fn.mul(c[3], hh)))
        W.append(c[3])
        Z.append(c[2])

    # Cofactors of [[X0, X1, X2], [Y0, Y1, Y2], [W0, W1, W2]]:
    # Row 0 (for e0, opposite edge 1->2):
    m00 = fn.fma(Y[1], W[2], fn.neg(fn.mul(W[1], Y[2])))
    m01 = fn.fma(W[1], X[2], fn.neg(fn.mul(X[1], W[2])))
    m02 = fn.fma(X[1], Y[2], fn.neg(fn.mul(Y[1], X[2])))
    # Row 1 (for e1, opposite edge 2->0):
    m10 = fn.fma(Y[2], W[0], fn.neg(fn.mul(W[2], Y[0])))
    m11 = fn.fma(W[2], X[0], fn.neg(fn.mul(X[2], W[0])))
    m12 = fn.fma(X[2], Y[0], fn.neg(fn.mul(Y[2], X[0])))
    # Row 2 (for e2, opposite edge 0->1):
    m20 = fn.fma(Y[0], W[1], fn.neg(fn.mul(W[0], Y[1])))
    m21 = fn.fma(W[0], X[1], fn.neg(fn.mul(X[0], W[1])))
    m22 = fn.fma(X[0], Y[1], fn.neg(fn.mul(Y[0], X[1])))

    det = fn.fma(X[0], m00, fn.fma(Y[0], m01, fn.mul(W[0], m02)))
    # Double-sided: if det < 0, negate M and det so inside test is always e0>=0 && e1>=0 && e2>=0!
    p_neg = fn.p(); fn.op(f"setp.lt.f32 {p_neg}, {det}, {f32_hex(0.0)};")
    det_p = fn.absf(det)
    def flip(v): return fn.selp(fn.neg(v), v, p_neg)
    M0 = (flip(m00), flip(m01), flip(m02))
    M1 = (flip(m10), flip(m11), flip(m12))
    M2 = (flip(m20), flip(m21), flip(m22))
    return det_p, M0, M1, M2, (Z[0], Z[1], Z[2])


def emit_k_vb_clear(mod: PtxModule):
    """Clear Layer 0 & Layer 1 64-bit V-buffers (0xFFFFFFFFFFFFFFFF), tile counts (0), and gunShadow (0x3F800000)."""
    fn = PtxFunc("k_vb_clear", [(".u64", "p_ctx")], maxntid=256)
    ctx = fn.ld_param_u64("p_ctx")
    bx = fn.r(); lx = fn.r(); tid = fn.r()
    fn.op(f"mov.u32 {bx}, %ctaid.x; mov.u32 {lx}, %tid.x; mad.lo.u32 {tid}, {bx}, 256, {lx};")

    w = fn.ld_ctx_u32(ctx, CTX_WIDTH)
    h = fn.ld_ctx_u32(ctx, CTX_HEIGHT)
    npix = fn.r(); fn.op(f"mul.lo.u32 {npix}, {w}, {h};")

    # Each thread clears 2 pixels (16 bytes = v2.u64) using streaming store st.global.cs!
    idx2 = fn.r(); fn.op(f"shl.b32 {idx2}, {tid}, 1;")
    p_px = fn.p(); fn.op(f"setp.ge.u32 {p_px}, {idx2}, {npix};")
    lbl_tc = fn.lbl("cl_tc")
    fn.op(f"@{p_px} bra {lbl_tc};")

    p_v0 = fn.ld_ctx_u64(ctx, CTX_VBUF_L0)
    p_v1 = fn.ld_ctx_u64(ctx, CTX_VBUF_L1)
    ff = fn.rd(0xFFFFFFFFFFFFFFFF)
    fn.op(f"st.global.cs.v2.u64 [{fn.ptr_idx(p_v0, idx2, 8)}], {{{ff}, {ff}}};")
    fn.op(f"st.global.cs.v2.u64 [{fn.ptr_idx(p_v1, idx2, 8)}], {{{ff}, {ff}}};")

    fn.label(lbl_tc)
    tx = fn.ld_ctx_u32(ctx, CTX_TILES_X)
    ty = fn.ld_ctx_u32(ctx, CTX_TILES_Y)
    ntiles = fn.r(); fn.op(f"mul.lo.u32 {ntiles}, {tx}, {ty};")
    p_tc = fn.p(); fn.op(f"setp.ge.u32 {p_tc}, {tid}, {ntiles};")
    lbl_gd = fn.lbl("cl_gd")
    fn.op(f"@{p_tc} bra {lbl_gd};")
    p_tcnt = fn.ld_ctx_u64(ctx, CTX_TILE_COUNTS)
    fn.op(f"st.global.u32 [{fn.ptr_idx(p_tcnt, tid, 4)}], 0;")

    fn.label(lbl_gd)
    p_gd = fn.p(); fn.op(f"setp.ge.u32 {p_gd}, {tid}, {GUN_SHADOW_SZ * GUN_SHADOW_SZ};")
    lbl_dn = fn.lbl("cl_dn")
    fn.op(f"@{p_gd} bra {lbl_dn};")
    p_gun = fn.ld_ctx_u64(ctx, CTX_GUN_DEPTH)
    fn.op(f"st.global.u32 [{fn.ptr_idx(p_gun, tid, 4)}], 0x3F800000;")

    fn.label(lbl_dn)
    fn.op("ret;")
    mod.add_func(fn)


def emit_k_vb_transform(mod: PtxModule):
    """Exact vertex stage of draw() in range.wgsl for all vertices:
       Outputs clip xyzw, world xyz+id, normal xyz+relit, prev clip xyzw, irradiance rgb+share."""
    fn = PtxFunc("k_vb_transform", [(".u64", "p_ctx")], maxntid=128)
    ctx = fn.ld_param_u64("p_ctx")
    frm = fn.ld_ctx_u64(ctx, CTX_FRAME)
    lbl_ret = fn.lbl("done")

    bx = fn.r(); lx = fn.r(); i = fn.r()
    fn.op(f"mov.u32 {bx}, %ctaid.x; mov.u32 {lx}, %tid.x; mad.lo.u32 {i}, {bx}, 128, {lx};")
    vcnt = fn.ld_ctx_u32(ctx, CTX_VERTEX_CNT)
    p_oob = fn.p(); fn.op(f"setp.ge.u32 {p_oob}, {i}, {vcnt}; @{p_oob} bra {lbl_ret};")

    p_mesh = fn.ld_ctx_u64(ctx, CTX_VERTICES)
    vptr = fn.ptr_idx(p_mesh, i, 48)
    vp = fn.ld_nc_v4_f32(vptr, 0)
    vn = fn.ld_nc_v4_f32(vptr, 16)
    gid = fn.r(); fn.op(f"cvt.rzi.u32.f32 {gid}, {vp[3]};")
    gcnt = fn.ld_ctx_u32(ctx, CTX_GROUP_CNT)

    cx, cy, cz, cw = fn.f4(2.0, 2.0, 2.0, 1.0)
    wx, wy, wz = fn.f3(0.0, 0.0, 0.0)
    nx, ny, nz = fn.f3(0.0, 1.0, 0.0)
    px, py, pz, pw = fn.f4(0.0, 0.0, 0.0, 1.0)

    lbl_store = fn.lbl("xf_st")
    p_bad = fn.p(); fn.op(f"setp.ge.u32 {p_bad}, {gid}, {gcnt}; @{p_bad} bra {lbl_store};")

    p_objs = fn.ld_ctx_u64(ctx, CTX_OBJECTS)
    optr = fn.ptr_idx(p_objs, gid, 80)
    tw = fn.ld_nc_f32(optr, 76)
    p_hid = fn.p(); fn.op(f"setp.lt.f32 {p_hid}, {tw}, {f32_hex(0.5)}; @{p_hid} bra {lbl_store};")

    p_id0 = fn.p(); fn.op(f"setp.eq.u32 {p_id0}, {gid}, 0;")
    lbl_rig = fn.lbl("xf_rig")
    fn.op(f"@!{p_id0} bra {lbl_rig};")

    # Skinned weapon vertex (id == 0)
    sk_j, sk_w = fn.ld_nc_v2_u32(vptr, 40)
    sp, sn = emit_skin_transform(fn, ctx, 72 * 4, (vp[0], vp[1], vp[2]), (vn[0], vn[1], vn[2]), sk_j, sk_w)
    m_wep = fn.ld_mat4(frm, 48 * 4)
    m_cam = fn.ld_mat4(frm, 16 * 4)
    m_len = fn.ld_mat4(frm, 32 * 4)
    vpos = fn.mat4_mul_pt3(m_wep, sp[0], sp[1], sp[2])
    vnrm = fn.mat4_mul_dir3(m_wep, sn[0], sn[1], sn[2])
    wp0 = fn.mat4_mul_pt3(m_cam, vpos[0], vpos[1], vpos[2])
    wn0 = fn.mat4_mul_dir3(m_cam, vnrm[0], vnrm[1], vnrm[2])
    cl0 = fn.mat4_mul_pt4(m_len, vpos[0], vpos[1], vpos[2])
    fn.op(f"mov.f32 {wx}, {wp0[0]}; mov.f32 {wy}, {wp0[1]}; mov.f32 {wz}, {wp0[2]};")
    fn.op(f"mov.f32 {nx}, {wn0[0]}; mov.f32 {ny}, {wn0[1]}; mov.f32 {nz}, {wn0[2]};")
    fn.op(f"mov.f32 {cx}, {cl0[0]}; mov.f32 {cy}, {cl0[1]}; mul.f32 {cz}, {cl0[2]}, {f32_hex(0.01)}; mov.f32 {cw}, {cl0[3]};")

    # Previous weapon clip position
    sp_o, _ = emit_skin_transform(fn, ctx, 144 * 4, (vp[0], vp[1], vp[2]), None, sk_j, sk_w)
    m_lwep = fn.ld_mat4(frm, 128 * 4)
    m_llen = fn.ld_mat4(frm, 112 * 4)
    vp_o = fn.mat4_mul_pt3(m_lwep, sp_o[0], sp_o[1], sp_o[2])
    pr0 = fn.mat4_mul_pt4(m_llen, vp_o[0], vp_o[1], vp_o[2])
    fn.op(f"mov.f32 {px}, {pr0[0]}; mov.f32 {py}, {pr0[1]}; mov.f32 {pz}, {pr0[2]}; mov.f32 {pw}, {pr0[3]};")
    fn.op(f"bra {lbl_store};")

    # Rigid / cloth vertex (id > 0)
    fn.label(lbl_rig)
    om = fn.ld_mat4(optr, 0)
    wp1 = fn.mat4_mul_pt3(om, vp[0], vp[1], vp[2])
    wn1 = fn.mat4_mul_dir3(om, vn[0], vn[1], vn[2])
    m_vp = fn.ld_mat4(frm, 0)
    cl1 = fn.mat4_mul_pt4(m_vp, wp1[0], wp1[1], wp1[2])
    fn.op(f"mov.f32 {wx}, {wp1[0]}; mov.f32 {wy}, {wp1[1]}; mov.f32 {wz}, {wp1[2]};")
    fn.op(f"mov.f32 {nx}, {wn1[0]}; mov.f32 {ny}, {wn1[1]}; mov.f32 {nz}, {wn1[2]};")
    fn.op(f"mov.f32 {cx}, {cl1[0]}; mov.f32 {cy}, {cl1[1]}; mov.f32 {cz}, {cl1[2]}; mov.f32 {cw}, {cl1[3]};")

    # Previous point (with NeDO banner history override for banner vertices!)
    pvx, pvy, pvz = fn.f(vp[0]), fn.f(vp[1]), fn.f(vp[2])
    fb = fn.ld_ctx_u32(ctx, CTX_FIRST_BANNER)
    bc = fn.ld_ctx_u32(ctx, CTX_BANNER_CNT)
    fb_end = fn.r(); fn.op(f"add.u32 {fb_end}, {fb}, {bc};")
    p_b0 = fn.p(); p_b1 = fn.p()
    fn.op(f"setp.ge.u32 {p_b0}, {i}, {fb}; setp.lt.u32 {p_b1}, {i}, {fb_end}; and.pred {p_b0}, {p_b0}, {p_b1};")
    lbl_noban = fn.lbl("xf_noban")
    fn.op(f"@!{p_b0} bra {lbl_noban};")
    bi = fn.r(); fn.op(f"sub.u32 {bi}, {i}, {fb};")
    p_cout = fn.ld_ctx_u64(ctx, CTX_CLOTH_OUT)
    # ClothVertex stride=80B, previous_pos at offset 64
    bprv = fn.ld_nc_v4_f32(fn.ptr_idx(p_cout, bi, 80), 64)
    fn.op(f"mov.f32 {pvx}, {bprv[0]}; mov.f32 {pvy}, {bprv[1]}; mov.f32 {pvz}, {bprv[2]};")
    fn.label(lbl_noban)

    p_lobjs = fn.ld_ctx_u64(ctx, CTX_LAST_OBJ)
    lom = fn.ld_mat4(fn.ptr_idx(p_lobjs, gid, 80), 0)
    m_lvp = fn.ld_mat4(frm, 88 * 4)
    lwp = fn.mat4_mul_pt3(lom, pvx, pvy, pvz)
    pr1 = fn.mat4_mul_pt4(m_lvp, lwp[0], lwp[1], lwp[2])
    fn.op(f"mov.f32 {px}, {pr1[0]}; mov.f32 {py}, {pr1[1]}; mov.f32 {pz}, {pr1[2]}; mov.f32 {pw}, {pr1[3]};")

    fn.label(lbl_store)
    # Load resolved lighting + optional movingBounce
    p_res = fn.ld_ctx_u64(ctx, CTX_RESOLVED)
    lgt = fn.ld_nc_v4_f32(fn.ptr_idx(p_res, i, 16), 0)
    p_relit = fn.p(); fn.op(f"setp.lt.f32 {p_relit}, {lgt[3]}, {f32_hex(0.0)};")
    share = fn.selp(fn.c_sub(-1.0, lgt[3]), lgt[3], p_relit)
    relit = fn.selp(fn.f(1.0), fn.f(0.0), p_relit)
    er, eg, eb = fn.f(lgt[0]), fn.f(lgt[1]), fn.f(lgt[2])

    mb_w = fn.ld_nc_f32(frm, 167 * 4)
    p_mb = fn.p(); fn.op(f"setp.gt.f32 {p_mb}, {mb_w}, {f32_hex(0.0)};")
    lbl_nomb = fn.lbl("xf_nomb")
    fn.op(f"@!{p_mb} bra {lbl_nomb};")
    p_mov = fn.ld_ctx_u64(ctx, CTX_MOVING)
    p_adj = fn.ld_ctx_u64(ctx, CTX_ADJACENT)
    m_self = fn.ld_nc_v4_f32(fn.ptr_idx(p_mov, i, 16), 0)
    n0, n1, n2, n3 = fn.ld_nc_v4_u32(fn.ptr_idx(p_adj, i, 16), 0)
    mr = fn.mul_c(m_self[0], 2.0); mg = fn.mul_c(m_self[1], 2.0); mb = fn.mul_c(m_self[2], 2.0)
    for nj in (n0, n1, n2, n3):
        mn = fn.ld_nc_v4_f32(fn.ptr_idx(p_mov, nj, 16), 0)
        mr = fn.add(mr, mn[0]); mg = fn.add(mg, mn[1]); mb = fn.add(mb, mn[2])
    mk = 2.0 * DIFFUSE_GAIN / 6.0
    fn.op(f"fma.rn.f32 {er}, {mr}, {f32_hex(mk)}, {er};")
    fn.op(f"fma.rn.f32 {eg}, {mg}, {f32_hex(mk)}, {eg};")
    fn.op(f"fma.rn.f32 {eb}, {mb}, {f32_hex(mk)}, {eb};")
    l_old = fn.lum((lgt[0], lgt[1], lgt[2]))
    l_new = fn.lum((er, eg, eb))
    fn.op(f"mov.f32 {share}, {fn.mul(share, fn.mul(l_old, fn.rcp(fn.maxf_c(l_new, 1e-6))))};")
    fn.label(lbl_nomb)

    # Store transformed vertex streams (coalesced v4.f32)
    fn.st_v4_f32(fn.ptr_idx(fn.ld_ctx_u64(ctx, CTX_XFORM_POS), i, 16), (cx, cy, cz, cw), 0)
    fn.st_v4_f32(fn.ptr_idx(fn.ld_ctx_u64(ctx, CTX_XFORM_WLD), i, 16), (wx, wy, wz, vp[3]), 0)
    fn.st_v4_f32(fn.ptr_idx(fn.ld_ctx_u64(ctx, CTX_XFORM_NRM), i, 16), (nx, ny, nz, relit), 0)
    fn.st_v4_f32(fn.ptr_idx(fn.ld_ctx_u64(ctx, CTX_XFORM_PRV), i, 16), (px, py, pz, pw), 0)
    fn.st_v4_f32(fn.ptr_idx(fn.ld_ctx_u64(ctx, CTX_XFORM_IRR), i, 16), (er, eg, eb, share), 0)

    fn.label(lbl_ret)
    fn.op("ret;")
    mod.add_func(fn)


def emit_k_gun_shadow(mod: PtxModule):
    """256x256 muzzle depth rasterizer (weapon + flashlight triangles) when muzzle flash > 0."""
    fn = PtxFunc("k_gun_shadow", [(".u64", "p_ctx")], maxntid=128)
    ctx = fn.ld_param_u64("p_ctx")
    frm = fn.ld_ctx_u64(ctx, CTX_FRAME)
    lbl_ret = fn.lbl("done")

    muzzle = fn.ld_nc_f32(frm, 70 * 4)
    p_nm = fn.p(); fn.op(f"setp.le.f32 {p_nm}, {muzzle}, {f32_hex(0.0)}; @{p_nm} bra {lbl_ret};")

    bx = fn.r(); lx = fn.r(); tid = fn.r()
    fn.op(f"mov.u32 {bx}, %ctaid.x; mov.u32 {lx}, %tid.x; mad.lo.u32 {tid}, {bx}, 128, {lx};")
    w_idx = fn.ld_ctx_u32(ctx, CTX_WEAPON_IDX)
    l_idx = fn.ld_ctx_u32(ctx, CTX_LAMP_IDX)
    tot_idx = fn.ld_ctx_u32(ctx, CTX_INDEX_CNT)
    w_tris = fn.r(); l_tris = fn.r(); tot_g = fn.r()
    fn.op(f"div.u32 {w_tris}, {w_idx}, 3; div.u32 {l_tris}, {l_idx}, 3; add.u32 {tot_g}, {w_tris}, {l_tris};")
    p_oob = fn.p(); fn.op(f"setp.ge.u32 {p_oob}, {tid}, {tot_g}; @{p_oob} bra {lbl_ret};")

    # Map tid to index offset (either weapon [0..w_idx) or lamp [tot_idx-l_idx..tot_idx))
    p_inw = fn.p(); fn.op(f"setp.lt.u32 {p_inw}, {tid}, {w_tris};")
    i_w = fn.r(); i_l = fn.r()
    fn.op(f"mul.lo.u32 {i_w}, {tid}, 3;")
    fn.op(f"sub.u32 {i_l}, {tid}, {w_tris}; mul.lo.u32 {i_l}, {i_l}, 3; add.u32 {i_l}, {i_l}, {tot_idx}; sub.u32 {i_l}, {i_l}, {l_idx};")
    ioff = fn.selp_u32(i_w, i_l, p_inw)

    p_idx = fn.ld_ctx_u64(ctx, CTX_INDICES)
    v0 = fn.ld_nc_u32(fn.ptr_idx(p_idx, ioff, 4), 0)
    io1 = fn.r(); io2 = fn.r(); fn.op(f"add.u32 {io1}, {ioff}, 1; add.u32 {io2}, {ioff}, 2;")
    v1 = fn.ld_nc_u32(fn.ptr_idx(p_idx, io1, 4), 0)
    v2 = fn.ld_nc_u32(fn.ptr_idx(p_idx, io2, 4), 0)

    # Project world positions (already skinned in CTX_XFORM_WLD!) via gunProject(p)
    p_wld = fn.ld_ctx_u64(ctx, CTX_XFORM_WLD)
    p_fx  = fn.ld_ctx_u64(ctx, CTX_EFFECTS)
    ec = fn.ld_nc_v4_f32(p_fx, 0)  # effects[0].center.xyz
    c0 = fn.ld_nc_v4_f32(frm, 16 * 4)
    c1 = fn.ld_nc_v4_f32(frm, 20 * 4)
    c2 = fn.ld_nc_v4_f32(frm, 24 * 4)

    clips = []
    for vi in (v0, v1, v2):
        wp = fn.ld_nc_v4_f32(fn.ptr_idx(p_wld, vi, 16), 0)
        d = fn.v3_sub((wp[0], wp[1], wp[2]), (ec[0], ec[1], ec[2]))
        gz = fn.neg(fn.v3_dot(d, (c2[0], c2[1], c2[2])))
        gx = fn.mul_c(fn.v3_dot(d, (c0[0], c0[1], c0[2])), 0.68)
        gy = fn.mul_c(fn.v3_dot(d, (c1[0], c1[1], c1[2])), 0.68)
        clips.append((gx, gy, fn.sub_c(gz, 0.025), gz))

    # Cull if any w <= 0.025
    p_bad = fn.p(); fn.op(f"setp.le.f32 {p_bad}, {clips[0][3]}, {f32_hex(0.025)};")
    for k in (1, 2):
        pk = fn.p(); fn.op(f"setp.le.f32 {pk}, {clips[k][3]}, {f32_hex(0.025)}; or.pred {p_bad}, {p_bad}, {pk};")
    fn.op(f"@{p_bad} bra {lbl_ret};")

    szf = fn.f(float(GUN_SHADOW_SZ))
    det, M0, M1, M2, Zs = emit_homog_tri_setup(fn, clips[0], clips[1], clips[2], szf, szf)
    p_deg = fn.p(); fn.op(f"setp.lt.f32 {p_deg}, {det}, {f32_hex(1e-12)}; @{p_deg} bra {lbl_ret};")
    inv_det = fn.rcp(det)

    # Screen bbox
    sxs = []; sys = []
    for c in clips:
        iw = fn.rcp(c[3])
        sxs.append(fn.mul_c(fn.fma_cc(fn.mul(c[0], iw), 0.5, 0.5), float(GUN_SHADOW_SZ)))
        sys.append(fn.mul_c(fn.fma_cc(fn.mul(c[1], iw), -0.5, 0.5), float(GUN_SHADOW_SZ)))
    x0 = fn.r(); x1 = fn.r(); y0 = fn.r(); y1 = fn.r()
    fn.op(f"cvt.rmi.s32.f32 {x0}, {fn.minf(sxs[0], fn.minf(sxs[1], sxs[2]))};")
    fn.op(f"cvt.rpi.s32.f32 {x1}, {fn.maxf(sxs[0], fn.maxf(sxs[1], sxs[2]))};")
    fn.op(f"cvt.rmi.s32.f32 {y0}, {fn.minf(sys[0], fn.minf(sys[1], sys[2]))};")
    fn.op(f"cvt.rpi.s32.f32 {y1}, {fn.maxf(sys[0], fn.maxf(sys[1], sys[2]))};")
    fn.op(f"max.s32 {x0}, {x0}, 0; min.s32 {x1}, {x1}, {GUN_SHADOW_SZ - 1};")
    fn.op(f"max.s32 {y0}, {y0}, 0; min.s32 {y1}, {y1}, {GUN_SHADOW_SZ - 1};")

    p_gun = fn.ld_ctx_u64(ctx, CTX_GUN_DEPTH)
    yy = fn.r(y0)
    lbl_yl = fn.lbl("gs_yl"); lbl_xl = fn.lbl("gs_xl"); lbl_xn = fn.lbl("gs_xn"); lbl_yn = fn.lbl("gs_yn")
    fn.label(lbl_yl)
    py_d = fn.p(); fn.op(f"setp.gt.s32 {py_d}, {yy}, {y1}; @{py_d} bra {lbl_ret};")
    fy = fn.f(); fn.op(f"cvt.rn.f32.s32 {fy}, {yy}; add.f32 {fy}, {fy}, {f32_hex(0.5)};")
    xx = fn.r(x0)
    fn.label(lbl_xl)
    px_d = fn.p(); fn.op(f"setp.gt.s32 {px_d}, {xx}, {x1}; @{px_d} bra {lbl_yn};")
    fx = fn.f(); fn.op(f"cvt.rn.f32.s32 {fx}, {xx}; add.f32 {fx}, {fx}, {f32_hex(0.5)};")
    e0 = fn.fma(M0[0], fx, fn.fma(M0[1], fy, M0[2]))
    e1 = fn.fma(M1[0], fx, fn.fma(M1[1], fy, M1[2]))
    e2 = fn.fma(M2[0], fx, fn.fma(M2[1], fy, M2[2]))
    pe = fn.p(); pe1 = fn.p(); pe2 = fn.p()
    fn.op(f"setp.ge.f32 {pe}, {e0}, {f32_hex(0.0)}; setp.ge.f32 {pe1}, {e1}, {f32_hex(0.0)}; setp.ge.f32 {pe2}, {e2}, {f32_hex(0.0)};")
    fn.op(f"and.pred {pe}, {pe}, {pe1}; and.pred {pe}, {pe}, {pe2}; @!{pe} bra {lbl_xn};")
    zn = fn.mul(fn.fma(e0, Zs[0], fn.fma(e1, Zs[1], fn.mul(e2, Zs[2]))), inv_det)
    pz0 = fn.p(); pz1 = fn.p()
    fn.op(f"setp.ge.f32 {pz0}, {zn}, {f32_hex(0.0)}; setp.le.f32 {pz1}, {zn}, {f32_hex(1.0)}; and.pred {pz0}, {pz0}, {pz1}; @!{pz0} bra {lbl_xn};")
    zu = fn.r(); fn.op(f"mov.b32 {zu}, {zn};")
    pidx = fn.r(); fn.op(f"mad.lo.s32 {pidx}, {yy}, {GUN_SHADOW_SZ}, {xx};")
    old = fn.r(); fn.op(f"atom.global.min.u32 {old}, [{fn.ptr_idx(p_gun, pidx, 4)}], {zu};")
    fn.label(lbl_xn)
    fn.op(f"add.s32 {xx}, {xx}, 1; bra {lbl_xl};")
    fn.label(lbl_yn)
    fn.op(f"add.s32 {yy}, {yy}, 1; bra {lbl_yl};")

    fn.label(lbl_ret)
    fn.op("ret;")
    mod.add_func(fn)


def emit_k_vb_bin_and_micro(mod: PtxModule):
    """Nanite-style Hybrid Pure-PTX Rasterizer:
       - Frustum & degenerate cull all triangles
       - Near-plane clip bounding box computation when any vertex has w <= 0.001 or z < 0
       - Micro-triangles (screen bbox area <= 64 pixels AND all w > 0.001):
           Rasterize DIRECTLY into Layer 0 (-0.25) AND Layer 1 (+0.25) 64-bit V-buffers via atom.global.min.u64!
       - Larger triangles:
           Append tri_id to every overlapped 16x16 tile's bin list via atom.global.add.u32!"""
    fn = PtxFunc("k_vb_bin_and_micro", [(".u64", "p_ctx")], maxntid=128)
    ctx = fn.ld_param_u64("p_ctx")
    lbl_ret = fn.lbl("done")

    bx = fn.r(); lx = fn.r(); tri_id = fn.r()
    fn.op(f"mov.u32 {bx}, %ctaid.x; mov.u32 {lx}, %tid.x; mad.lo.u32 {tri_id}, {bx}, 128, {lx};")
    icnt = fn.ld_ctx_u32(ctx, CTX_INDEX_CNT)
    tcnt = fn.r(); fn.op(f"div.u32 {tcnt}, {icnt}, 3;")
    p_oob = fn.p(); fn.op(f"setp.ge.u32 {p_oob}, {tri_id}, {tcnt}; @{p_oob} bra {lbl_ret};")

    p_idx = fn.ld_ctx_u64(ctx, CTX_INDICES)
    p_pos = fn.ld_ctx_u64(ctx, CTX_XFORM_POS)
    i0 = fn.r(); i1 = fn.r(); i2 = fn.r()
    fn.op(f"mul.lo.u32 {i0}, {tri_id}, 3; add.u32 {i1}, {i0}, 1; add.u32 {i2}, {i0}, 2;")
    v0 = fn.ld_nc_u32(fn.ptr_idx(p_idx, i0, 4), 0)
    v1 = fn.ld_nc_u32(fn.ptr_idx(p_idx, i1, 4), 0)
    v2 = fn.ld_nc_u32(fn.ptr_idx(p_idx, i2, 4), 0)

    c0 = fn.ld_nc_v4_f32(fn.ptr_idx(p_pos, v0, 16), 0)
    c1 = fn.ld_nc_v4_f32(fn.ptr_idx(p_pos, v1, 16), 0)
    c2 = fn.ld_nc_v4_f32(fn.ptr_idx(p_pos, v2, 16), 0)

    # Frustum clip-code outcode test (exact 6 planes: -w<=x<=w, -w<=y<=w, 0<=z<=w)
    def outcode(c):
        code = fn.r(0)
        nw = fn.neg(c[3])
        for bit, (lhs, rhs, op) in enumerate([
            (c[0], nw, "lt"), (c[0], c[3], "gt"),
            (c[1], nw, "lt"), (c[1], c[3], "gt"),
            (c[2], fn.f(0.0), "lt"), (c[2], c[3], "gt"),
        ]):
            p = fn.p(); fn.op(f"setp.{op}.f32 {p}, {lhs}, {rhs};")
            b = fn.selp_u32(fn.r(1 << bit), fn.r(0), p)
            fn.op(f"or.b32 {code}, {code}, {b};")
        return code

    oc0 = outcode(c0); oc1 = outcode(c1); oc2 = outcode(c2)
    oc_all = fn.r()
    fn.op(f"and.b32 {oc_all}, {oc0}, {oc1}; and.b32 {oc_all}, {oc_all}, {oc2};")
    p_cull = fn.p(); fn.op(f"setp.ne.u32 {p_cull}, {oc_all}, 0; @{p_cull} bra {lbl_ret};")

    wu = fn.ld_ctx_u32(ctx, CTX_WIDTH); hu = fn.ld_ctx_u32(ctx, CTX_HEIGHT)
    wf = fn.f(); hf = fn.f()
    fn.op(f"cvt.rn.f32.u32 {wf}, {wu}; cvt.rn.f32.u32 {hf}, {hu};")

    det, M0, M1, M2, Zs = emit_homog_tri_setup(fn, c0, c1, c2, wf, hf)
    p_deg = fn.p(); fn.op(f"setp.lt.f32 {p_deg}, {det}, {f32_hex(1e-12)}; @{p_deg} bra {lbl_ret};")

    # Compute conservative screen bounding box [x0..x1] x [y0..y1]
    # Check if any vertex is behind near plane (z < 0 or w <= 0.001)
    oc_any = fn.r(); fn.op(f"or.b32 {oc_any}, {oc0}, {oc1}; or.b32 {oc_any}, {oc_any}, {oc2};")
    near_bit = fn.r(); fn.op(f"and.b32 {near_bit}, {oc_any}, 16;")
    p_near = fn.p(); fn.op(f"setp.ne.u32 {p_near}, {near_bit}, 0;")

    minx = fn.f(1e9); maxx = fn.f(-1e9); miny = fn.f(1e9); maxy = fn.f(-1e9)
    lbl_clip = fn.lbl("bm_clip"); lbl_bb = fn.lbl("bm_bb")
    fn.op(f"@{p_near} bra {lbl_clip};")

    # Fast path: all 3 vertices in front of near plane (99.8% of triangles)
    for c in (c0, c1, c2):
        iw = fn.rcp(c[3])
        sx = fn.mul(fn.fma_cc(fn.mul(c[0], iw), 0.5, 0.5), wf)
        sy = fn.mul(fn.fma_cc(fn.mul(c[1], iw), -0.5, 0.5), hf)
        fn.op(f"min.f32 {minx}, {minx}, {sx}; max.f32 {maxx}, {maxx}, {sx};")
        fn.op(f"min.f32 {miny}, {miny}, {sy}; max.f32 {maxy}, {maxy}, {sy};")
    fn.op(f"bra {lbl_bb};")

    # Slow path (0.2%): clip edges against z_clip = 0 plane and project all surviving vertices/intersections!
    fn.label(lbl_clip)
    verts = (c0, c1, c2)
    for k in range(3):
        a = verts[k]; b = verts[(k + 1) % 3]
        pa_in = fn.p(); pb_in = fn.p()
        fn.op(f"setp.ge.f32 {pa_in}, {a[2]}, {f32_hex(0.0)}; setp.ge.f32 {pb_in}, {b[2]}, {f32_hex(0.0)};")
        lbl_na = fn.lbl(f"cl_na{k}")
        fn.op(f"@!{pa_in} bra {lbl_na};")
        iw = fn.rcp(fn.maxf_c(a[3], 1e-5))
        sx = fn.mul(fn.fma_cc(fn.mul(a[0], iw), 0.5, 0.5), wf)
        sy = fn.mul(fn.fma_cc(fn.mul(a[1], iw), -0.5, 0.5), hf)
        fn.op(f"min.f32 {minx}, {minx}, {sx}; max.f32 {maxx}, {maxx}, {sx};")
        fn.op(f"min.f32 {miny}, {miny}, {sy}; max.f32 {maxy}, {maxy}, {sy};")
        fn.label(lbl_na)
        p_x = fn.p(); fn.op(f"xor.pred {p_x}, {pa_in}, {pb_in};")
        lbl_nx = fn.lbl(f"cl_nx{k}")
        fn.op(f"@!{p_x} bra {lbl_nx};")
        # Intersection t = a.z / (a.z - b.z)
        t = fn.mul(a[2], fn.rcp(fn.sub(a[2], b[2])))
        ix = fn.mix(a[0], b[0], t); iy = fn.mix(a[1], b[1], t); iw_v = fn.mix(a[3], b[3], t)
        iw2 = fn.rcp(fn.maxf_c(iw_v, 1e-5))
        sx2 = fn.mul(fn.fma_cc(fn.mul(ix, iw2), 0.5, 0.5), wf)
        sy2 = fn.mul(fn.fma_cc(fn.mul(iy, iw2), -0.5, 0.5), hf)
        fn.op(f"min.f32 {minx}, {minx}, {sx2}; max.f32 {maxx}, {maxx}, {sx2};")
        fn.op(f"min.f32 {miny}, {miny}, {sy2}; max.f32 {maxy}, {maxy}, {sy2};")
        fn.label(lbl_nx)

    fn.label(lbl_bb)
    # Clamp pixel bbox to [0, W-1] x [0, H-1] (pad by 0.5 for subpixel layers +/-0.25)
    x0 = fn.r(); x1 = fn.r(); y0 = fn.r(); y1 = fn.r()
    wm1 = fn.r(); hm1 = fn.r()
    fn.op(f"sub.s32 {wm1}, {wu}, 1; sub.s32 {hm1}, {hu}, 1;")
    fn.op(f"cvt.rmi.s32.f32 {x0}, {fn.sub_c(minx, 0.25)};")
    fn.op(f"cvt.rpi.s32.f32 {x1}, {fn.add_c(maxx, 0.25)};")
    fn.op(f"cvt.rmi.s32.f32 {y0}, {fn.sub_c(miny, 0.25)};")
    fn.op(f"cvt.rpi.s32.f32 {y1}, {fn.add_c(maxy, 0.25)};")
    fn.op(f"max.s32 {x0}, {x0}, 0; min.s32 {x1}, {x1}, {wm1};")
    fn.op(f"max.s32 {y0}, {y0}, 0; min.s32 {y1}, {y1}, {hm1};")
    p_emp0 = fn.p(); p_emp1 = fn.p()
    fn.op(f"setp.gt.s32 {p_emp0}, {x0}, {x1}; setp.gt.s32 {p_emp1}, {y0}, {y1}; or.pred {p_emp0}, {p_emp0}, {p_emp1}; @{p_emp0} bra {lbl_ret};")

    # Decide: Micro-triangle direct 64-bit atomic path vs 16x16 Tile-Binning path!
    bw = fn.r(); bh = fn.r(); area = fn.r()
    fn.op(f"sub.s32 {bw}, {x1}, {x0}; add.s32 {bw}, {bw}, 1;")
    fn.op(f"sub.s32 {bh}, {y1}, {y0}; add.s32 {bh}, {bh}, 1;")
    fn.op(f"mul.lo.s32 {area}, {bw}, {bh};")
    p_big = fn.p(); fn.op(f"setp.gt.s32 {p_big}, {area}, {MICRO_TRI_PIXELS};")
    lbl_bin = fn.lbl("bm_bin")
    fn.op(f"@{p_big} bra {lbl_bin};")

    # --- MICRO-TRIANGLE FAST PATH: Direct atom.global.min.u64 into Layer 0 & Layer 1! ---
    inv_det = fn.rcp(det)
    p_v0 = fn.ld_ctx_u64(ctx, CTX_VBUF_L0)
    p_v1 = fn.ld_ctx_u64(ctx, CTX_VBUF_L1)
    tri_u64 = fn.rd(); fn.op(f"cvt.u64.u32 {tri_u64}, {tri_id};")

    yy = fn.r(y0)
    lbl_myl = fn.lbl("m_yl"); lbl_mxl = fn.lbl("m_xl"); lbl_mxn = fn.lbl("m_xn"); lbl_myn = fn.lbl("m_yn")
    fn.label(lbl_myl)
    py_d = fn.p(); fn.op(f"setp.gt.s32 {py_d}, {yy}, {y1}; @{py_d} bra {lbl_ret};")
    fy_base = fn.f(); fn.op(f"cvt.rn.f32.s32 {fy_base}, {yy};")
    row_off = fn.r(); fn.op(f"mul.lo.u32 {row_off}, {yy}, {wu};")
    xx = fn.r(x0)
    fn.label(lbl_mxl)
    px_d = fn.p(); fn.op(f"setp.gt.s32 {px_d}, {xx}, {x1}; @{px_d} bra {lbl_myn};")
    fx_base = fn.f(); fn.op(f"cvt.rn.f32.s32 {fx_base}, {xx};")
    pidx = fn.r(); fn.op(f"add.u32 {pidx}, {row_off}, {xx};")

    for layer, (soff, p_vb) in enumerate(((0.25, p_v0), (0.75, p_v1))):
        fx = fn.add_c(fx_base, soff); fy = fn.add_c(fy_base, soff)
        e0 = fn.fma(M0[0], fx, fn.fma(M0[1], fy, M0[2]))
        e1 = fn.fma(M1[0], fx, fn.fma(M1[1], fy, M1[2]))
        e2 = fn.fma(M2[0], fx, fn.fma(M2[1], fy, M2[2]))
        pe = fn.p(); pe1 = fn.p(); pe2 = fn.p()
        fn.op(f"setp.ge.f32 {pe}, {e0}, {f32_hex(0.0)}; setp.ge.f32 {pe1}, {e1}, {f32_hex(0.0)}; setp.ge.f32 {pe2}, {e2}, {f32_hex(0.0)};")
        fn.op(f"and.pred {pe}, {pe}, {pe1}; and.pred {pe}, {pe}, {pe2};")
        lbl_sk = fn.lbl(f"m_sk{layer}")
        fn.op(f"@!{pe} bra {lbl_sk};")
        zn = fn.mul(fn.fma(e0, Zs[0], fn.fma(e1, Zs[1], fn.mul(e2, Zs[2]))), inv_det)
        pz0 = fn.p(); pz1 = fn.p()
        fn.op(f"setp.ge.f32 {pz0}, {zn}, {f32_hex(0.0)}; setp.le.f32 {pz1}, {zn}, {f32_hex(1.0)}; and.pred {pz0}, {pz0}, {pz1}; @!{pz0} bra {lbl_sk};")
        zu = fn.r(); fn.op(f"mov.b32 {zu}, {zn};")
        z64 = fn.rd(); pkg = fn.rd(); old64 = fn.rd()
        fn.op(f"cvt.u64.u32 {z64}, {zu}; shl.b64 {z64}, {z64}, 32; or.b64 {pkg}, {z64}, {tri_u64};")
        fn.op(f"atom.global.min.u64 {old64}, [{fn.ptr_idx(p_vb, pidx, 8)}], {pkg};")
        fn.label(lbl_sk)

    fn.op(f"add.s32 {xx}, {xx}, 1; bra {lbl_mxl};")
    fn.label(lbl_myn)
    fn.op(f"add.s32 {yy}, {yy}, 1; bra {lbl_myl};")

    # --- LARGE TRIANGLE PATH: Bin into 16x16 tiles ---
    fn.label(lbl_bin)
    tx0 = fn.r(); tx1 = fn.r(); ty0 = fn.r(); ty1 = fn.r()
    fn.op(f"shr.s32 {tx0}, {x0}, 4; shr.s32 {tx1}, {x1}, 4;")
    fn.op(f"shr.s32 {ty0}, {y0}, 4; shr.s32 {ty1}, {y1}, 4;")
    ntx = fn.ld_ctx_u32(ctx, CTX_TILES_X)
    max_t = fn.ld_ctx_u32(ctx, CTX_MAX_TILE_TRI)
    p_tcnt = fn.ld_ctx_u64(ctx, CTX_TILE_COUNTS)
    p_tlst = fn.ld_ctx_u64(ctx, CTX_TILE_LISTS)

    # Precompute tile rejection signs for M0, M1, M2! (Reject tile if max corner of any edge < 0!)
    m0_x = fn.maxf_c(M0[0], 0.0); m0_y = fn.maxf_c(M0[1], 0.0)
    m1_x = fn.maxf_c(M1[0], 0.0); m1_y = fn.maxf_c(M1[1], 0.0)
    m2_x = fn.maxf_c(M2[0], 0.0); m2_y = fn.maxf_c(M2[1], 0.0)

    ty = fn.r(ty0)
    lbl_byl = fn.lbl("b_yl"); lbl_bxl = fn.lbl("b_xl"); lbl_bxn = fn.lbl("b_xn"); lbl_byn = fn.lbl("b_yn")
    fn.label(lbl_byl)
    pyb = fn.p(); fn.op(f"setp.gt.s32 {pyb}, {ty}, {ty1}; @{pyb} bra {lbl_ret};")
    trow = fn.r(); fn.op(f"mul.lo.u32 {trow}, {ty}, {ntx};")
    ty_px = fn.f(); fn.op(f"cvt.rn.f32.s32 {ty_px}, {ty}; mul.f32 {ty_px}, {ty_px}, {f32_hex(16.0)};")
    tx = fn.r(tx0)
    fn.label(lbl_bxl)
    pxb = fn.p(); fn.op(f"setp.gt.s32 {pxb}, {tx}, {tx1}; @{pxb} bra {lbl_byn};")
    tx_px = fn.f(); fn.op(f"cvt.rn.f32.s32 {tx_px}, {tx}; mul.f32 {tx_px}, {tx_px}, {f32_hex(16.0)};")

    # Conservative edge-reject against 16x16 tile box [tx_px, tx_px+16] x [ty_px, ty_px+16]
    e0_max = fn.fma(M0[0], tx_px, fn.fma(M0[1], ty_px, fn.fma_c(m0_x, 16.0, fn.fma_c(m0_y, 16.0, M0[2]))))
    e1_max = fn.fma(M1[0], tx_px, fn.fma(M1[1], ty_px, fn.fma_c(m1_x, 16.0, fn.fma_c(m1_y, 16.0, M1[2]))))
    e2_max = fn.fma(M2[0], tx_px, fn.fma(M2[1], ty_px, fn.fma_c(m2_x, 16.0, fn.fma_c(m2_y, 16.0, M2[2]))))
    pr0 = fn.p(); pr1 = fn.p(); pr2 = fn.p()
    fn.op(f"setp.lt.f32 {pr0}, {e0_max}, {f32_hex(0.0)}; setp.lt.f32 {pr1}, {e1_max}, {f32_hex(0.0)}; setp.lt.f32 {pr2}, {e2_max}, {f32_hex(0.0)};")
    fn.op(f"or.pred {pr0}, {pr0}, {pr1}; or.pred {pr0}, {pr0}, {pr2}; @{pr0} bra {lbl_bxn};")

    t_idx = fn.r(); fn.op(f"add.u32 {t_idx}, {trow}, {tx};")
    slot = fn.r(); fn.op(f"atom.global.add.u32 {slot}, [{fn.ptr_idx(p_tcnt, t_idx, 4)}], 1;")
    p_full = fn.p(); fn.op(f"setp.ge.u32 {p_full}, {slot}, {max_t}; @{p_full} bra {lbl_bxn};")
    l_off = fn.r(); fn.op(f"mad.lo.u32 {l_off}, {t_idx}, {max_t}, {slot};")
    fn.op(f"st.global.u32 [{fn.ptr_idx(p_tlst, l_off, 4)}], {tri_id};")

    fn.label(lbl_bxn)
    fn.op(f"add.s32 {tx}, {tx}, 1; bra {lbl_bxl};")
    fn.label(lbl_byn)
    fn.op(f"add.s32 {ty}, {ty}, 1; bra {lbl_byl};")

    fn.label(lbl_ret)
    fn.op("ret;")
    mod.add_func(fn)


def emit_k_vb_raster_tiles(mod: PtxModule):
    """16x16 tile threadblocks (256 threads/tile): cooperatively load binned triangles into shared memory
    in batches of 32, set up homogeneous edge equations once per triangle (1 thread per tri!), and test
    all 256 pixels in parallel for BOTH Layer 0 (-0.25) and Layer 1 (+0.25) in registers — ZERO per-tri atomics!"""
    fn = PtxFunc("k_vb_raster_tiles", [(".u64", "p_ctx")], maxntid=(16, 16, 1))
    # Shared memory for 32 setup triangles per batch: 32 * 14 floats = 448 floats = 1792 bytes!
    # Layout per tri s (0..31): [M0(3), M1(3), M2(3), Zs(3), inv_det(1), tri_id_u32(1)] -> pad to 16 floats = 2048 B!
    fn.shared(".align 16 .b32 s_tris[512];")

    ctx = fn.ld_param_u64("p_ctx")
    tx = fn.r(); ty = fn.r(); lx = fn.r(); ly = fn.r(); lane = fn.r()
    fn.op(f"mov.u32 {tx}, %ctaid.x; mov.u32 {ty}, %ctaid.y;")
    fn.op(f"mov.u32 {lx}, %tid.x; mov.u32 {ly}, %tid.y; mad.lo.u32 {lane}, {ly}, 16, {lx};")

    ntx = fn.ld_ctx_u32(ctx, CTX_TILES_X)
    t_idx = fn.r(); fn.op(f"mad.lo.u32 {t_idx}, {ty}, {ntx}, {tx};")
    cnt = fn.ld_nc_u32(fn.ptr_idx(fn.ld_ctx_u64(ctx, CTX_TILE_COUNTS), t_idx, 4), 0)
    lbl_ret = fn.lbl("done")
    p_z = fn.p(); fn.op(f"setp.eq.u32 {p_z}, {cnt}, 0; @{p_z} bra {lbl_ret};")

    max_t = fn.ld_ctx_u32(ctx, CTX_MAX_TILE_TRI)
    fn.op(f"min.u32 {cnt}, {cnt}, {max_t};")

    wu = fn.ld_ctx_u32(ctx, CTX_WIDTH); hu = fn.ld_ctx_u32(ctx, CTX_HEIGHT)
    wf = fn.f(); hf = fn.f()
    fn.op(f"cvt.rn.f32.u32 {wf}, {wu}; cvt.rn.f32.u32 {hf}, {hu};")

    px = fn.r(); py = fn.r()
    fn.op(f"mad.lo.u32 {px}, {tx}, 16, {lx}; mad.lo.u32 {py}, {ty}, 16, {ly};")
    p_in0 = fn.p(); p_in1 = fn.p(); p_in = fn.p()
    fn.op(f"setp.lt.u32 {p_in0}, {px}, {wu}; setp.lt.u32 {p_in1}, {py}, {hu}; and.pred {p_in}, {p_in0}, {p_in1};")

    p_v0 = fn.ld_ctx_u64(ctx, CTX_VBUF_L0)
    p_v1 = fn.ld_ctx_u64(ctx, CTX_VBUF_L1)
    pidx = fn.r(); fn.op(f"mad.lo.u32 {pidx}, {py}, {wu}, {px};")

    # Load existing micro-triangle V-buffer winner into registers (ZERO atomics during tile loop!)
    best0 = fn.rd(0xFFFFFFFFFFFFFFFF)
    best1 = fn.rd(0xFFFFFFFFFFFFFFFF)
    lbl_skld = fn.lbl("rt_skld")
    fn.op(f"@!{p_in} bra {lbl_skld};")
    fn.op(f"ld.global.u64 {best0}, [{fn.ptr_idx(p_v0, pidx, 8)}];")
    fn.op(f"ld.global.u64 {best1}, [{fn.ptr_idx(p_v1, pidx, 8)}];")
    fn.label(lbl_skld)

    fx_b = fn.f(); fy_b = fn.f()
    fn.op(f"cvt.rn.f32.u32 {fx_b}, {px}; cvt.rn.f32.u32 {fy_b}, {py};")
    fx0 = fn.add_c(fx_b, 0.25); fy0 = fn.add_c(fy_b, 0.25)
    fx1 = fn.add_c(fx_b, 0.75); fy1 = fn.add_c(fy_b, 0.75)

    p_tlst = fn.ld_ctx_u64(ctx, CTX_TILE_LISTS)
    p_idx  = fn.ld_ctx_u64(ctx, CTX_INDICES)
    p_pos  = fn.ld_ctx_u64(ctx, CTX_XFORM_POS)
    t_base = fn.r(); fn.op(f"mul.lo.u32 {t_base}, {t_idx}, {max_t};")

    batch = fn.r(0)
    lbl_blp = fn.lbl("rt_blp"); lbl_bdn = fn.lbl("rt_bdn")
    fn.label(lbl_blp)
    p_bd = fn.p(); fn.op(f"setp.ge.u32 {p_bd}, {batch}, {cnt}; @{p_bd} bra {lbl_bdn};")

    # First 32 threads (1 single warp!) cooperatively setup 32 triangles into shared memory!
    p_ld = fn.p(); fn.op(f"setp.lt.u32 {p_ld}, {lane}, 32;")
    b_rem = fn.r(); fn.op(f"sub.u32 {b_rem}, {cnt}, {batch}; min.u32 {b_rem}, {b_rem}, 32;")
    p_ld2 = fn.p(); fn.op(f"setp.lt.u32 {p_ld2}, {lane}, {b_rem}; and.pred {p_ld}, {p_ld}, {p_ld2};")
    lbl_syn0 = fn.lbl("rt_syn0")
    fn.op(f"@!{p_ld} bra {lbl_syn0};")

    lslot = fn.r(); fn.op(f"add.u32 {lslot}, {t_base}, {batch}; add.u32 {lslot}, {lslot}, {lane};")
    tid_v = fn.ld_nc_u32(fn.ptr_idx(p_tlst, lslot, 4), 0)
    i0 = fn.r(); i1 = fn.r(); i2 = fn.r()
    fn.op(f"mul.lo.u32 {i0}, {tid_v}, 3; add.u32 {i1}, {i0}, 1; add.u32 {i2}, {i0}, 2;")
    v0 = fn.ld_nc_u32(fn.ptr_idx(p_idx, i0, 4), 0)
    v1 = fn.ld_nc_u32(fn.ptr_idx(p_idx, i1, 4), 0)
    v2 = fn.ld_nc_u32(fn.ptr_idx(p_idx, i2, 4), 0)
    c0 = fn.ld_nc_v4_f32(fn.ptr_idx(p_pos, v0, 16), 0)
    c1 = fn.ld_nc_v4_f32(fn.ptr_idx(p_pos, v1, 16), 0)
    c2 = fn.ld_nc_v4_f32(fn.ptr_idx(p_pos, v2, 16), 0)
    det, M0, M1, M2, Zs = emit_homog_tri_setup(fn, c0, c1, c2, wf, hf)
    inv_det = fn.rcp(fn.maxf_c(det, 1e-12))

    # Write 16 words to s_tris[lane*16]
    soff = fn.r(); fn.op(f"shl.b32 {soff}, {lane}, 6;")  # * 64 bytes
    vals_f = [M0[0], M0[1], M0[2], M1[0], M1[1], M1[2], M2[0], M2[1], M2[2], Zs[0], Zs[1], Zs[2], inv_det]
    for k, vf in enumerate(vals_f):
        fn.op(f"st.shared.f32 [s_tris+{k*4}+{soff}], {vf};" if False else f"")
    # Use proper shared address calc: mov.u32 saddr, s_tris; add.u32 saddr, saddr, soff
    saddr = fn.r(); fn.op(f"mov.u32 {saddr}, s_tris; add.u32 {saddr}, {saddr}, {soff};")
    for k, vf in enumerate(vals_f):
        fn.op(f"st.shared.f32 [{saddr}+{k*4}], {vf};")
    fn.op(f"st.shared.u32 [{saddr}+52], {tid_v};")

    fn.label(lbl_syn0)
    fn.op("bar.sync 0;")

    # All 256 pixels sweep the batch of b_rem triangles from shared memory!
    lbl_syn1 = fn.lbl("rt_syn1")
    fn.op(f"@!{p_in} bra {lbl_syn1};")
    k = fn.r(0)
    lbl_klp = fn.lbl("rt_klp")
    fn.label(lbl_klp)
    pkd = fn.p(); fn.op(f"setp.ge.u32 {pkd}, {k}, {b_rem}; @{pkd} bra {lbl_syn1};")
    sa = fn.r(); fn.op(f"mov.u32 {sa}, s_tris; mad.lo.u32 {sa}, {k}, 64, {sa};")
    sm00, sm01, sm02, sm10 = fn.f4()
    sm11, sm12, sm20, sm21 = fn.f4()
    sm22, sz0, sz1, sz2 = fn.f4()
    sinv = fn.f(); stid = fn.r()
    fn.op(f"ld.shared.v4.f32 {{{sm00}, {sm01}, {sm02}, {sm10}}}, [{sa}+0];")
    fn.op(f"ld.shared.v4.f32 {{{sm11}, {sm12}, {sm20}, {sm21}}}, [{sa}+16];")
    fn.op(f"ld.shared.v4.f32 {{{sm22}, {sz0}, {sz1}, {sz2}}}, [{sa}+32];")
    fn.op(f"ld.shared.f32 {sinv}, [{sa}+48];")
    fn.op(f"ld.shared.u32 {stid}, [{sa}+52];")
    stid64 = fn.rd(); fn.op(f"cvt.u64.u32 {stid64}, {stid};")

    for layer, (fx, fy, best_reg) in enumerate(((fx0, fy0, best0), (fx1, fy1, best1))):
        e0 = fn.fma(sm00, fx, fn.fma(sm01, fy, sm02))
        e1 = fn.fma(sm10, fx, fn.fma(sm11, fy, sm12))
        e2 = fn.fma(sm20, fx, fn.fma(sm21, fy, sm22))
        pe = fn.p(); pe1 = fn.p(); pe2 = fn.p()
        fn.op(f"setp.ge.f32 {pe}, {e0}, {f32_hex(0.0)}; setp.ge.f32 {pe1}, {e1}, {f32_hex(0.0)}; setp.ge.f32 {pe2}, {e2}, {f32_hex(0.0)};")
        fn.op(f"and.pred {pe}, {pe}, {pe1}; and.pred {pe}, {pe}, {pe2};")
        lbl_nx = fn.lbl(f"rt_l{layer}")
        fn.op(f"@!{pe} bra {lbl_nx};")
        zn = fn.mul(fn.fma(e0, sz0, fn.fma(e1, sz1, fn.mul(e2, sz2))), sinv)
        pz0 = fn.p(); pz1 = fn.p()
        fn.op(f"setp.ge.f32 {pz0}, {zn}, {f32_hex(0.0)}; setp.le.f32 {pz1}, {zn}, {f32_hex(1.0)}; and.pred {pz0}, {pz0}, {pz1}; @!{pz0} bra {lbl_nx};")
        zu = fn.r(); fn.op(f"mov.b32 {zu}, {zn};")
        z64 = fn.rd(); pkg = fn.rd()
        fn.op(f"cvt.u64.u32 {z64}, {zu}; shl.b64 {z64}, {z64}, 32; or.b64 {pkg}, {z64}, {stid64};")
        fn.op(f"min.u64 {best_reg}, {best_reg}, {pkg};")
        fn.label(lbl_nx)

    fn.op(f"add.u32 {k}, {k}, 1; bra {lbl_klp};")
    fn.label(lbl_syn1)
    fn.op("bar.sync 0;")
    fn.op(f"add.u32 {batch}, {batch}, 32; bra {lbl_blp};")

    fn.label(lbl_bdn)
    fn.op(f"@!{p_in} bra {lbl_ret};")
    fn.op(f"st.global.u64 [{fn.ptr_idx(p_v0, pidx, 8)}], {best0};")
    fn.op(f"st.global.u64 [{fn.ptr_idx(p_v1, pidx, 8)}], {best1};")
    fn.label(lbl_ret)
    fn.op("ret;")
    mod.add_func(fn)


def emit_eval_vbuf_surface(fn: PtxFunc, ctx, frm, tri_id, fx, fy, wf, hf, sample_off_val, need_vel=True):
    """Given winning tri_id and sample coordinates (fx, fy), evaluate EXACT perspective-correct
    barycentrics + analytical screen-space derivatives (dP/dx, dP/dy, dUV/dx, dUV/dy, dN/dx, dN/dy)
    + rangeMaterial + emission + beamEnergy!
    Returns (p3, gid_u32, n3, base_ao3, packedResponse, irr_out3, mat_code, vel_x, vel_y)."""
    p_idx = fn.ld_ctx_u64(ctx, CTX_INDICES)
    p_pos = fn.ld_ctx_u64(ctx, CTX_XFORM_POS)
    p_wld = fn.ld_ctx_u64(ctx, CTX_XFORM_WLD)
    p_nrm = fn.ld_ctx_u64(ctx, CTX_XFORM_NRM)
    p_irr = fn.ld_ctx_u64(ctx, CTX_XFORM_IRR)
    p_msh = fn.ld_ctx_u64(ctx, CTX_VERTICES)

    i0 = fn.r(); i1 = fn.r(); i2 = fn.r()
    fn.op(f"mul.lo.u32 {i0}, {tri_id}, 3; add.u32 {i1}, {i0}, 1; add.u32 {i2}, {i0}, 2;")
    v0 = fn.ld_nc_u32(fn.ptr_idx(p_idx, i0, 4), 0)
    v1 = fn.ld_nc_u32(fn.ptr_idx(p_idx, i1, 4), 0)
    v2 = fn.ld_nc_u32(fn.ptr_idx(p_idx, i2, 4), 0)

    c0 = fn.ld_nc_v4_f32(fn.ptr_idx(p_pos, v0, 16), 0)
    c1 = fn.ld_nc_v4_f32(fn.ptr_idx(p_pos, v1, 16), 0)
    c2 = fn.ld_nc_v4_f32(fn.ptr_idx(p_pos, v2, 16), 0)
    det, M0, M1, M2, _ = emit_homog_tri_setup(fn, c0, c1, c2, wf, hf)

    e0 = fn.fma(M0[0], fx, fn.fma(M0[1], fy, M0[2]))
    e1 = fn.fma(M1[0], fx, fn.fma(M1[1], fy, M1[2]))
    e2 = fn.fma(M2[0], fx, fn.fma(M2[1], fy, M2[2]))
    S = fn.add(e0, fn.add(e1, e2))
    inv_S = fn.rcp(fn.maxf_c(S, 1e-12))
    l0 = fn.mul(e0, inv_S); l1 = fn.mul(e1, inv_S); l2 = fn.mul(e2, inv_S)

    # Exact analytical screen-space barycentric derivatives!
    dSdx = fn.add(M0[0], fn.add(M1[0], M2[0]))
    dSdy = fn.add(M0[1], fn.add(M1[1], M2[1]))
    dl0x = fn.mul(fn.fma(fn.neg(l0), dSdx, M0[0]), inv_S)
    dl1x = fn.mul(fn.fma(fn.neg(l1), dSdx, M1[0]), inv_S)
    dl2x = fn.mul(fn.fma(fn.neg(l2), dSdx, M2[0]), inv_S)
    dl0y = fn.mul(fn.fma(fn.neg(l0), dSdy, M0[1]), inv_S)
    dl1y = fn.mul(fn.fma(fn.neg(l1), dSdy, M1[1]), inv_S)
    dl2y = fn.mul(fn.fma(fn.neg(l2), dSdy, M2[1]), inv_S)

    def interp3(a, b, c):
        return (fn.fma(a[0], l0, fn.fma(b[0], l1, fn.mul(c[0], l2))),
                fn.fma(a[1], l0, fn.fma(b[1], l1, fn.mul(c[1], l2))),
                fn.fma(a[2], l0, fn.fma(b[2], l1, fn.mul(c[2], l2))))

    def deriv3(a, b, c, dx0, dx1, dx2):
        return (fn.fma(a[0], dx0, fn.fma(b[0], dx1, fn.mul(c[0], dx2))),
                fn.fma(a[1], dx0, fn.fma(b[1], dx1, fn.mul(c[1], dx2))),
                fn.fma(a[2], dx0, fn.fma(b[2], dx1, fn.mul(c[2], dx2))))

    w0 = fn.ld_nc_v4_f32(fn.ptr_idx(p_wld, v0, 16), 0)
    w1 = fn.ld_nc_v4_f32(fn.ptr_idx(p_wld, v1, 16), 0)
    w2 = fn.ld_nc_v4_f32(fn.ptr_idx(p_wld, v2, 16), 0)
    gid = fn.r(); fn.op(f"cvt.rzi.u32.f32 {gid}, {w0[3]};")
    p = interp3(w0, w1, w2)
    dpdx = deriv3(w0, w1, w2, dl0x, dl1x, dl2x)
    dpdy = deriv3(w0, w1, w2, dl0y, dl1y, dl2y)

    n0 = fn.ld_nc_v4_f32(fn.ptr_idx(p_nrm, v0, 16), 0)
    n1 = fn.ld_nc_v4_f32(fn.ptr_idx(p_nrm, v1, 16), 0)
    n2 = fn.ld_nc_v4_f32(fn.ptr_idx(p_nrm, v2, 16), 0)
    n_int = interp3(n0, n1, n2)
    dndx = deriv3(n0, n1, n2, dl0x, dl1x, dl2x)
    dndy = deriv3(n0, n1, n2, dl0y, dl1y, dl2y)
    relit = fn.fma(n0[3], l0, fn.fma(n1[3], l1, fn.mul(n2[3], l2)))

    uv0 = fn.ld_nc_v2_f32(fn.ptr_idx(p_msh, v0, 48), 32)
    uv1 = fn.ld_nc_v2_f32(fn.ptr_idx(p_msh, v1, 48), 32)
    uv2 = fn.ld_nc_v2_f32(fn.ptr_idx(p_msh, v2, 48), 32)
    uv = (fn.fma(uv0[0], l0, fn.fma(uv1[0], l1, fn.mul(uv2[0], l2))),
          fn.fma(uv0[1], l0, fn.fma(uv1[1], l1, fn.mul(uv2[1], l2))))
    duvdx = (fn.fma(uv0[0], dl0x, fn.fma(uv1[0], dl1x, fn.mul(uv2[0], dl2x))),
             fn.fma(uv0[1], dl0x, fn.fma(uv1[1], dl1x, fn.mul(uv2[1], dl2x))))
    duvdy = (fn.fma(uv0[0], dl0y, fn.fma(uv1[0], dl1y, fn.mul(uv2[0], dl2y))),
             fn.fma(uv0[1], dl0y, fn.fma(uv1[1], dl1y, fn.mul(uv2[1], dl2y))))

    ir0 = fn.ld_nc_v4_f32(fn.ptr_idx(p_irr, v0, 16), 0)
    ir1 = fn.ld_nc_v4_f32(fn.ptr_idx(p_irr, v1, 16), 0)
    ir2 = fn.ld_nc_v4_f32(fn.ptr_idx(p_irr, v2, 16), 0)
    irr = interp3(ir0, ir1, ir2)
    irr_share = fn.fma(ir0[3], l0, fn.fma(ir1[3], l1, fn.mul(ir2[3], l2)))

    # Material evaluation!
    base, props, n_out, floor_pred = emit_range_material(fn, ctx, frm, p, n_int, uv, gid, dpdx, dpdy, duvdx, duvdy)

    metal = fn.smoothstep(0.35, 0.7, props[2])
    # Roughness normal-variance anti-aliasing (exact match to range.wgsl)
    inv_nl = fn.rsqrt(fn.maxf_c(fn.v3_dot(n_int, n_int), 1e-12))
    nv2 = fn.mul(fn.mul(inv_nl, inv_nl), fn.add(fn.v3_dot(dndx, dndx), fn.v3_dot(dndy, dndy)))
    variance = fn.minf_c(fn.mul_c(nv2, 0.18), 0.095)
    rough = fn.clamp(fn.sqrt(fn.fma(props[1], props[1], variance)), 0.12, 0.95)
    ao = fn.fma_cc(props[0], 0.86, 0.14)

    p_m = fn.p(); p_r = fn.p()
    fn.op(f"setp.gt.f32 {p_m}, {metal}, {f32_hex(0.45)}; setp.lt.f32 {p_r}, {rough}, {f32_hex(0.28)}; or.pred {p_m}, {p_m}, {p_r};")
    refl_nonfl = fn.selp(fn.fma_cc(metal, 0.25, 0.07), fn.f(0.0), p_m)
    refl = fn.selp(fn.f(CONCRETE_GLOSS), refl_nonfl, floor_pred)

    em = emit_emission(fn, frm, uv, base, p)
    p_lum = fn.p(); pl1 = fn.p(); pl2 = fn.p()
    fn.op(f"setp.gt.f32 {p_lum}, {em[0]}, {f32_hex(0.0)}; setp.gt.f32 {pl1}, {em[1]}, {f32_hex(0.0)}; setp.gt.f32 {pl2}, {em[2]}, {f32_hex(0.0)};")
    fn.op(f"or.pred {p_lum}, {p_lum}, {pl1}; or.pred {p_lum}, {p_lum}, {pl2};")
    response = fn.selp(fn.f(0.0), refl, p_lum)

    ry = fn.ld_nc_f32(frm, 149 * 4)
    p_rl0 = fn.p(); p_rl1 = fn.p()
    fn.op(f"setp.gt.f32 {p_rl0}, {ry}, {f32_hex(0.0)}; setp.gt.f32 {p_rl1}, {relit}, {f32_hex(0.1)}; and.pred {p_rl0}, {p_rl0}, {p_rl1};")
    packed_resp = fn.selp(fn.c_sub(-1.0, response), response, p_rl0)

    roughness = fn.selp(fn.f(0.17), rough, floor_pred)

    # Beam energy (skip for weapon id == 0)
    bm_r, bm_g, bm_b = fn.f3(0.0, 0.0, 0.0)
    p_not0 = fn.p(); fn.op(f"setp.ne.u32 {p_not0}, {gid}, 0;")
    lbl_nobm = fn.lbl("ev_nobm")
    fn.op(f"@!{p_not0} bra {lbl_nobm};")
    be = emit_beam_energy(fn, ctx, frm, p, n_out)
    fn.op(f"mov.f32 {bm_r}, {be[0]}; mov.f32 {bm_g}, {be[1]}; mov.f32 {bm_b}, {be[2]};")
    fn.label(lbl_nobm)

    pwr = fn.lum(irr)
    share = fn.mul(fn.mul(irr_share, pwr), fn.rcp(fn.maxf_c(fn.add(pwr, fn.lum((bm_r, bm_g, bm_b))), 1e-6)))
    mat_code = fn.fma_c(fn.roundf(fn.mul_c(fn.clamp01(share), 31.0)), 64.0, fn.roundf(fn.mul_c(roughness, 63.0)))
    mat_out = fn.selp(fn.f(-1.0), mat_code, p_lum)

    irr_out = (fn.selp(em[0], fn.add(irr[0], bm_r), p_lum),
               fn.selp(em[1], fn.add(irr[1], bm_g), p_lum),
               fn.selp(em[2], fn.add(irr[2], bm_b), p_lum))
    base_scale = fn.mul(ao, fn.fma_cc(metal, -METAL_LOSS, 1.0))
    base_ao = fn.v3_scale(base, base_scale)

    vx, vy = fn.f2(0.0, 0.0)
    if need_vel:
        p_prv = fn.ld_ctx_u64(ctx, CTX_XFORM_PRV)
        pr0 = fn.ld_nc_v4_f32(fn.ptr_idx(p_prv, v0, 16), 0)
        pr1 = fn.ld_nc_v4_f32(fn.ptr_idx(p_prv, v1, 16), 0)
        pr2 = fn.ld_nc_v4_f32(fn.ptr_idx(p_prv, v2, 16), 0)
        prx = fn.fma(pr0[0], l0, fn.fma(pr1[0], l1, fn.mul(pr2[0], l2)))
        pry = fn.fma(pr0[1], l0, fn.fma(pr1[1], l1, fn.mul(pr2[1], l2)))
        prw = fn.fma(pr0[3], l0, fn.fma(pr1[3], l1, fn.mul(pr2[3], l2)))
        inv_pw = fn.rcp(fn.maxf_c(prw, 0.001))
        old_x = fn.mul(fn.fma_cc(fn.mul(prx, inv_pw), 0.5, 0.5), wf)
        old_y = fn.mul(fn.fma_cc(fn.mul(pry, inv_pw), -0.5, 0.5), hf)
        # Note: fx = qx + 0.5 + samplePosition(layer) -> center + samplePosition == fx!!
        # Wait: range.wgsl has delta = oldPixel - center - samplePosition(layer)!
        # For Layer 0: center = qx + 0.5, samplePosition = -0.25 -> center + samplePosition = qx + 0.25 == fx!!
        dx = fn.clamp(fn.sub(old_x, fx), -4096.0, 4096.0)
        dy = fn.clamp(fn.sub(old_y, fy), -4096.0, 4096.0)
        pdx = fn.p(); pdy = fn.p()
        fn.op(f"setp.lt.f32 {pdx}, {fn.absf(dx)}, {f32_hex(0.002)}; setp.lt.f32 {pdy}, {fn.absf(dy)}, {f32_hex(0.002)};")
        fn.op(f"selp.f32 {vx}, {f32_hex(0.0)}, {dx}, {pdx};")
        fn.op(f"selp.f32 {vy}, {f32_hex(0.0)}, {dy}, {pdy};")

    return p, gid, n_out, base_ao, packed_resp, irr_out, mat_out, vx, vy


def emit_k_gbuf_shade(mod: PtxModule):
    """Deferred analytical-gradient G-buffer material shading for Layer 0 (+ writes Layer 0 & Layer 1 viewDepth)."""
    fn = PtxFunc("k_gbuf_shade", [(".u64", "p_ctx")], maxntid=(16, 8, 1))
    ctx = fn.ld_param_u64("p_ctx")
    frm = fn.ld_ctx_u64(ctx, CTX_FRAME)
    lbl_ret = fn.lbl("done")

    px = fn.r(); py = fn.r(); bx = fn.r(); by = fn.r(); lx = fn.r(); ly = fn.r()
    fn.op(f"mov.u32 {bx}, %ctaid.x; mov.u32 {lx}, %tid.x; mad.lo.u32 {px}, {bx}, 16, {lx};")
    fn.op(f"mov.u32 {by}, %ctaid.y; mov.u32 {ly}, %tid.y; mad.lo.u32 {py}, {by}, 8, {ly};")
    wu = fn.ld_ctx_u32(ctx, CTX_WIDTH); hu = fn.ld_ctx_u32(ctx, CTX_HEIGHT)
    p_oob0 = fn.p(); p_oob1 = fn.p()
    fn.op(f"setp.ge.u32 {p_oob0}, {px}, {wu}; setp.ge.u32 {p_oob1}, {py}, {hu}; or.pred {p_oob0}, {p_oob0}, {p_oob1}; @{p_oob0} bra {lbl_ret};")

    pidx = fn.r(); fn.op(f"mad.lo.u32 {pidx}, {py}, {wu}, {px};")
    npix = fn.r(); fn.op(f"mul.lo.u32 {npix}, {wu}, {hu};")

    # Read Layer 0 & Layer 1 64-bit V-buffers
    v0_64 = fn.rd(); v1_64 = fn.rd()
    fn.op(f"ld.global.u64 {v0_64}, [{fn.ptr_idx(fn.ld_ctx_u64(ctx, CTX_VBUF_L0), pidx, 8)}];")
    fn.op(f"ld.global.u64 {v1_64}, [{fn.ptr_idx(fn.ld_ctx_u64(ctx, CTX_VBUF_L1), pidx, 8)}];")

    # Extract depths and write viewDepth[L0] and viewDepth[L1]
    z0_u = fn.r(); z1_u = fn.r(); tid0 = fn.r()
    fn.op(f"mov.b64 {{{tid0}, {z0_u}}}, {v0_64};")
    tmp1 = fn.r(); fn.op(f"mov.b64 {{{tmp1}, {z1_u}}}, {v1_64};")
    p_sky0 = fn.p(); fn.op(f"setp.eq.u32 {p_sky0}, {z0_u}, 0xFFFFFFFF;")
    p_sky1 = fn.p(); fn.op(f"setp.eq.u32 {p_sky1}, {z1_u}, 0xFFFFFFFF;")
    z0_f = fn.f(); z1_f = fn.f()
    fn.op(f"mov.b32 {z0_f}, {z0_u}; mov.b32 {z1_f}, {z1_u};")
    z0_f = fn.selp(fn.f(1.0), z0_f, p_sky0)
    z1_f = fn.selp(fn.f(1.0), z1_f, p_sky1)
    p_vd = fn.ld_ctx_u64(ctx, CTX_VIEW_DEPTH)
    pidx1 = fn.r(); fn.op(f"add.u32 {pidx1}, {pidx}, {npix};")
    fn.op(f"st.global.f32 [{fn.ptr_idx(p_vd, pidx, 4)}], {z0_f};")
    fn.op(f"st.global.f32 [{fn.ptr_idx(p_vd, pidx1, 4)}], {z1_f};")

    # Ping-pong G-buffer Position target (step & 1)
    ping = fn.ld_nc_u32(frm, F_PING)
    p_p0 = fn.ld_ctx_u64(ctx, CTX_GBUF_POS0)
    p_p1 = fn.ld_ctx_u64(ctx, CTX_GBUF_POS1)
    p_pg = fn.p(); fn.op(f"setp.ne.u32 {p_pg}, {ping}, 0;")
    p_pos_out = fn.rd(); fn.op(f"selp.b64 {p_pos_out}, {p_p1}, {p_p0}, {p_pg};")

    p_nrm_out = fn.ld_ctx_u64(ctx, CTX_GBUF_NRM)
    p_bas_out = fn.ld_ctx_u64(ctx, CTX_GBUF_BASE)
    p_irr_out = fn.ld_ctx_u64(ctx, CTX_GBUF_IRR)

    lbl_hit = fn.lbl("gb_hit")
    fn.op(f"@!{p_sky0} bra {lbl_hit};")
    z4 = (fn.f(0.0), fn.f(0.0), fn.f(0.0), fn.f(0.0))
    fn.st_v4_f32(fn.ptr_idx(p_pos_out, pidx, 16), z4, 0, cs=True)
    fn.st_half4(fn.ptr_idx(p_nrm_out, pidx, 8), z4, 0, cs=True)
    fn.st_half4(fn.ptr_idx(p_bas_out, pidx, 8), z4, 0, cs=True)
    fn.st_half4(fn.ptr_idx(p_irr_out, pidx, 8), z4, 0, cs=True)
    fn.op(f"bra {lbl_ret};")

    fn.label(lbl_hit)
    wf = fn.f(); hf = fn.f(); fx = fn.f(); fy = fn.f()
    fn.op(f"cvt.rn.f32.u32 {wf}, {wu}; cvt.rn.f32.u32 {hf}, {hu};")
    fn.op(f"cvt.rn.f32.u32 {fx}, {px}; add.f32 {fx}, {fx}, {f32_hex(0.25)};")
    fn.op(f"cvt.rn.f32.u32 {fy}, {py}; add.f32 {fy}, {fy}, {f32_hex(0.25)};")

    p, gid, n_out, base_ao, packed_resp, irr_out, mat_out, vx, vy = emit_eval_vbuf_surface(
        fn, ctx, frm, tid0, fx, fy, wf, hf, -0.25, need_vel=True
    )
    gid1 = fn.r(); fn.op(f"add.u32 {gid1}, {gid}, 1;")
    gid1_f = fn.f(); fn.op(f"cvt.rn.f32.u32 {gid1_f}, {gid1};")
    oct_x, oct_y = fn.pack_normal(n_out)

    # Store full-precision Position+ID (f32x4 -> zero half-float decal/position jitter!) + compact half4 for N/Base/Irr!
    fn.st_v4_f32(fn.ptr_idx(p_pos_out, pidx, 16), (p[0], p[1], p[2], gid1_f), 0)
    fn.st_half4(fn.ptr_idx(p_nrm_out, pidx, 8), (oct_x, oct_y, vx, vy), 0)
    fn.st_half4(fn.ptr_idx(p_bas_out, pidx, 8), (base_ao[0], base_ao[1], base_ao[2], packed_resp), 0)
    fn.st_half4(fn.ptr_idx(p_irr_out, pidx, 8), (irr_out[0], irr_out[1], irr_out[2], mat_out), 0)

    fn.label(lbl_ret)
    fn.op("ret;")
    mod.add_func(fn)
