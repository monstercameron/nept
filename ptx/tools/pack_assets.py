#!/usr/bin/env python3
"""
Pack NePT Range 20 assets into a single aligned, mmap-ready binary bundle (`build/range_pack.bin`)
with 100% EXACT bit-for-bit geometry, SAH BVH, compressed BVH4/BVH2, gather schedule,
direction+first traversal order, 6-level mipmapped textures, NeDO cloth topology/geometry/weights,
neural network weights, and physics/mechanism metadata.

Matches NePT-WebGPU/demo/src/range/{chains,panels,patches,transport,flashlight,schedule,gather-order,banner-mesh}.js!
"""
import json, math, os, struct, sys, time
import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEMO = os.path.join(REPO, "demo")
RANGE_PUB = os.path.join(DEMO, "public", "range")
RANGE_SRC = os.path.join(DEMO, "src", "range")
BUILD = os.path.join(REPO, "ptx", "build")
os.makedirs(BUILD, exist_ok=True)


def chain_mesh(data, verts_f32, idx_u32):
    """Exact port of chains.js: split each chain group (kind==17) into articulated ring-pair groups."""
    verts = verts_f32.copy()
    groups = [dict(g) for g in data["groups"]]
    pair = 8 * 4 * 6
    for gid, g in enumerate(list(groups)):
        if g["kind"] != 17:
            continue
        n = math.ceil((g["count"] - 10 * 24) / pair)
        spans = []
        for j in range(n):
            first = g["first"] + j * pair
            cnt = (g["first"] + g["count"] - first) if j == n - 1 else pair
            part = gid if j == 0 else len(groups)
            assert part < 128, "Chain sections exceed packed BVH object range"
            sub = idx_u32[first:first + cnt]
            ys = verts[sub, 1]
            top = float(ys.max())
            bottom = float(ys.min())
            verts[sub, 3] = float(part)
            entry = dict(g, first=first, count=cnt, chainId=gid, top=top, bottom=bottom)
            if part == len(groups):
                groups.append(entry)
            else:
                groups[part] = entry
            spans.append(part)
        groups[gid]["spans"] = spans
    out_data = dict(data, groups=groups, articulated=True)
    return out_data, verts, idx_u32


def range_panels(data, verts_f32, idx_u32):
    """Exact port of panels.js: add printed steel panels + frame + epoxy slab to static shell."""
    bay_width = 1.32
    panel_z = -2.895
    floor_y = -1.244
    bay_x = lambda i: (1.5 - i) * bay_width

    added_v = []
    added_i = []
    colliders = [list(c) for c in data["colliders"]]
    base_v = data["vertices"]

    def box(x, y, z, w, h, d, paint, art=-1):
        center = [x, y, z]
        size = [w, h, d]
        for k in range(3):
            for sign in (1, -1):
                n = [0.0, 0.0, 0.0]
                n[k] = float(sign)
                a = (k + 1) % 3
                b = (k + 2) % 3
                start = base_v + len(added_v) // 12
                front = (k == 2 and sign == 1 and art >= 0)
                for t in (-1, 1):
                    for s in (-1, 1):
                        p = list(center)
                        p[k] += sign * size[k] * 0.5
                        p[a] += sign * s * size[a] * 0.5
                        p[b] += t * size[b] * 0.5
                        u = (-3.0 + (art * 800 + 16 + (1 - s) * 384) / 3200.0) if front else -4.0
                        v = ((16 + (1 - t) * 768) / 1568.0) if front else float(paint)
                        added_v.extend([p[0], p[1], p[2], 1.0, n[0], n[1], n[2], 0.0, u, v, 0.0, 0.0])
                added_i.extend([start, start + 1, start + 3, start, start + 3, start + 2])

    wall = -3.0
    height = 2.53
    y = floor_y + height * 0.5
    frame = 0.56
    width = 4.0 * bay_width
    reach = 0.49
    for i in range(4):
        x = bay_x(i)
        box(x, y, wall + 0.04, 1.28, height, 0.08, 0.034)
        box(x, y, panel_z - 0.015, 1.236, 2.48, 0.03, 0.165, i)
    for i in range(-2, 3):
        x = i * bay_width
        box(x, y, wall + reach * 0.5, 0.052, height, reach, frame)
        colliders.append([x, y, wall + reach * 0.5, 0.026, height * 0.5, reach * 0.5])
    box(0.0, floor_y - 0.003, wall + 0.824, width + 0.34, 0.006, 1.648, 0.54)
    box(0.0, floor_y + height + 0.037, wall + 0.095, width + 0.12, 0.074, 0.19, frame)
    colliders.append([0.0, y, wall + 0.0525, width * 0.5, height * 0.5, 0.0525])

    added_v_arr = np.array(added_v, dtype=np.float32).reshape(-1, 12)
    added_i_arr = np.array(added_i, dtype=np.uint32)
    new_verts = np.vstack([verts_f32, added_v_arr])
    end = data["groups"][1]["first"] + data["groups"][1]["count"]
    new_idx = np.concatenate([idx_u32[:end], added_i_arr, idx_u32[end:]])
    groups = []
    for i, g in enumerate(data["groups"]):
        ng = dict(g)
        if i == 1:
            ng["count"] += len(added_i_arr)
        elif i > 1:
            ng["first"] += len(added_i_arr)
        groups.append(ng)
    out_data = dict(data, groups=groups, vertices=len(new_verts), colliders=colliders,
                    panels=True, originalVertices=data["vertices"])
    return out_data, new_verts, new_idx


def refine_planes(data, verts_f32, idx_u32, spacing=0.28):
    """Exact port of patches.js: subdivide flat affine shell quads to metric grid."""
    v = verts_f32.reshape(-1)
    f = idx_u32
    shell = data["groups"][1]
    end = shell["first"] + shell["count"]
    n_orig = data["vertices"]

    added = []
    indices = []
    adj_added = []
    overrides = []

    def norm3(p):
        return math.hypot(v[p], v[p + 1], v[p + 2])

    def dist3(a, b):
        return math.hypot(v[a] - v[b], v[a + 1] - v[b + 1], v[a + 2] - v[b + 2])

    def split(a, b, c, d):
        pa, pb, pc, pd = a * 12, b * 12, c * 12, d * 12
        width = dist3(pa, pb)
        height = dist3(pa, pd)
        if max(width, height) < spacing or min(width, height) < 0.036:
            return False
        for k in (0, 1, 2, 8, 9):
            if abs(v[pa + k] + v[pc + k] - v[pb + k] - v[pd + k]) > 2e-5:
                return False
        if norm3(pa + 4) < 0.95:
            return False
        for pp in (pb, pc, pd):
            if dist3(pa + 4, pp + 4) > 0.0001:
                return False
        step = max(spacing * 0.55, min(spacing, min(width, height) * 0.5))
        cols = math.ceil(width / step)
        rows = math.ceil(height / step)
        if cols * rows <= 1:
            return False
        line = cols + 1
        ids = [0] * ((rows + 1) * line)
        for j in range(rows + 1):
            for i in range(cols + 1):
                k = j * line + i
                if (i == 0 or i == cols) and (j == 0 or j == rows):
                    ids[k] = (c if i else d) if j else (b if i else a)
                else:
                    ids[k] = n_orig + len(added) // 12
                    u = i / cols
                    t = j / rows
                    for lane in range(12):
                        if lane >= 10:
                            added.append(0.0)
                        else:
                            base = v[pa + lane]
                            added.append(base + u * (v[pb + lane] - base) + t * (v[pd + lane] - base))
                if i and j:
                    indices.extend([ids[k - line - 1], ids[k - line], ids[k],
                                    ids[k - line - 1], ids[k], ids[k - 1]])
        for j in range(rows + 1):
            for i in range(cols + 1):
                k = j * line + i
                vid = ids[k]
                vals = [
                    ids[k - (1 if i else 0)],
                    ids[k + (1 if i < cols else 0)],
                    ids[k - (line if j else 0)],
                    ids[k + (line if j < rows else 0)],
                ]
                if vid < n_orig:
                    overrides.append((vid, vals))
                else:
                    adj_added.extend(vals)
        return True

    k = shell["first"]
    while k < end:
        if (k + 5 < end and f[k] == f[k + 3] and f[k + 2] == f[k + 4]
                and split(int(f[k]), int(f[k + 1]), int(f[k + 2]), int(f[k + 5]))):
            k += 6
        else:
            indices.extend([int(f[k]), int(f[k + 1]), int(f[k + 2])])
            k += 3

    added_arr = np.array(added, dtype=np.float32).reshape(-1, 12) if added else np.zeros((0, 12), dtype=np.float32)
    new_verts = np.vstack([verts_f32, added_arr])
    idx_shell = np.array(indices, dtype=np.uint32)
    new_idx = np.concatenate([f[:shell["first"]], idx_shell, f[end:]])
    delta = len(idx_shell) - shell["count"]
    groups = []
    for i, g in enumerate(data["groups"]):
        ng = dict(g)
        if i == 1:
            ng["count"] = len(idx_shell)
        elif i > 1:
            ng["first"] += delta
        groups.append(ng)
    out_data = dict(data, groups=groups, vertices=len(new_verts),
                    originalVertices=data.get("originalVertices", data["vertices"]))
    return out_data, new_verts, new_idx, n_orig, adj_added, overrides


def build_bvh_and_adjacency(data, verts_f32, idx_u32, first_banner, banner_count, banner_travel):
    """Exact port of transport.js + mesh.js + banner-mesh.js bannerBounds."""
    n_verts = data["vertices"]
    pos = verts_f32[:, :3]
    adjacent = np.repeat(np.arange(n_verts, dtype=np.uint32)[:, None], 4, axis=1)

    # Compute vertex 1-ring adjacency and per-group triangle lists (vectorized for speed)
    sets = []
    for gid, g in enumerate(data["groups"]):
        g_idx = idx_u32[g["first"]:g["first"] + g["count"]].reshape(-1, 3)
        # Update adjacency
        for tri in g_idx:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for src, n1, n2 in ((a, b, c), (b, c, a), (c, a, b)):
                row = adjacent[src]
                for nb in (n1, n2):
                    for slot in range(4):
                        if row[slot] == nb:
                            break
                        if row[slot] == src:
                            row[slot] = nb
                            break
        if gid > 0:
            pa = pos[g_idx[:, 0]]
            pb = pos[g_idx[:, 1]]
            pc = pos[g_idx[:, 2]]
            cen = (pa + pb + pc) / 3.0
            tlo = np.minimum(np.minimum(pa, pb), pc)
            thi = np.maximum(np.maximum(pa, pb), pc)
            sets.append((g_idx, cen, tlo, thi, gid))

    # Build SAH preorder BVH per rigid object (exact match to buildTree + surfacePartition)
    nodes = []
    tris = []
    bins = 12

    def build_subtree(g_idx, cen, tlo, thi, gid, order):
        slot = len(nodes)
        nodes.append(None)
        sub_tlo = tlo[order]
        sub_thi = thi[order]
        bmin = sub_tlo.min(axis=0)
        bmax = sub_thi.max(axis=0)
        count = len(order)
        offset = len(tris)
        if count > 5:
            sub_cen = cen[order]
            clo = sub_cen.min(axis=0)
            chi = sub_cen.max(axis=0)
            best_cost = float("inf")
            best_axis = -1
            best_plane = 0.0
            for k in range(3):
                span = float(chi[k] - clo[k])
                if span <= 0.0:
                    continue
                scale = bins / span
                bidx = np.minimum(bins - 1, np.floor((sub_cen[:, k] - clo[k]) * scale).astype(np.int32))
                counts = np.bincount(bidx, minlength=bins)
                box_lo = np.full((bins, 3), np.inf, dtype=np.float64)
                box_hi = np.full((bins, 3), -np.inf, dtype=np.float64)
                np.minimum.at(box_lo, bidx, sub_tlo)
                np.maximum.at(box_hi, bidx, sub_thi)
                # Left sweep
                costs = np.zeros(bins, dtype=np.float64)
                lx, ly, lz = np.inf, np.inf, np.inf
                hx, hy, hz = -np.inf, -np.inf, -np.inf
                cnt = 0
                for i in range(bins - 1):
                    cnt += int(counts[i])
                    if counts[i]:
                        lx = min(lx, box_lo[i, 0]); ly = min(ly, box_lo[i, 1]); lz = min(lz, box_lo[i, 2])
                        hx = max(hx, box_hi[i, 0]); hy = max(hy, box_hi[i, 1]); hz = max(hz, box_hi[i, 2])
                    if cnt:
                        a, b, c = hx - lx, hy - ly, hz - lz
                        costs[i] = cnt * (a * b + a * c + b * c)
                    else:
                        costs[i] = float("inf")
                # Right sweep
                lx, ly, lz = np.inf, np.inf, np.inf
                hx, hy, hz = -np.inf, -np.inf, -np.inf
                cnt = 0
                for i in range(bins - 1, 0, -1):
                    cnt += int(counts[i])
                    if counts[i]:
                        lx = min(lx, box_lo[i, 0]); ly = min(ly, box_lo[i, 1]); lz = min(lz, box_lo[i, 2])
                        hx = max(hx, box_hi[i, 0]); hy = max(hy, box_hi[i, 1]); hz = max(hz, box_hi[i, 2])
                    if cnt:
                        a, b, c = hx - lx, hy - ly, hz - lz
                        rc = cnt * (a * b + a * c + b * c)
                    else:
                        rc = float("inf")
                    total = costs[i - 1] + rc
                    if total < best_cost:
                        best_cost = total
                        best_axis = k
                        best_plane = float(clo[k]) + i / scale

            left_order = None
            if best_axis >= 0:
                mask = sub_cen[:, best_axis] < best_plane
                n_left = int(mask.sum())
                if 0 < n_left < count:
                    left_order = order[mask]
                    right_order = order[~mask]
            if left_order is None:
                spans = chi - clo
                ax = int(np.argmax(spans))
                s_idx = np.argsort(sub_cen[:, ax], kind="mergesort")
                mid = count >> 1
                left_order = order[s_idx[:mid]]
                right_order = order[s_idx[mid:]]
            build_subtree(g_idx, cen, tlo, thi, gid, left_order)
            build_subtree(g_idx, cen, tlo, thi, gid, right_order)
            leaf_code = 0
        else:
            for oi in order:
                a, b, c = int(g_idx[oi, 0]), int(g_idx[oi, 1]), int(g_idx[oi, 2])
                tris.append((a, b, c, gid))
            leaf_code = offset * 8 + count
        nodes[slot] = [float(bmin[0]), float(bmin[1]), float(bmin[2]), float(len(nodes)),
                       float(bmax[0]), float(bmax[1]), float(bmax[2]), float(leaf_code)]

    for g_idx, cen, tlo, thi, gid in sets:
        if len(g_idx) > 0:
            build_subtree(g_idx, cen, tlo, thi, gid, np.arange(len(g_idx), dtype=np.int32))

    nodes_arr = np.array(nodes, dtype=np.float32)  # [N_nodes, 8]
    tris_arr = np.array(tris, dtype=np.uint32)      # [N_tris, 4]

    # Build packed Triangle array: p(xyz, a), e(xyz, b), h(xyz, c) = 12 floats per tri
    triangles = np.zeros((len(tris_arr), 12), dtype=np.float32)
    a_ids = tris_arr[:, 0]
    b_ids = tris_arr[:, 1]
    c_ids = tris_arr[:, 2]
    triangles[:, 0:3] = pos[a_ids]
    triangles[:, 3] = a_ids.astype(np.float32)
    triangles[:, 4:7] = pos[b_ids] - pos[a_ids]
    triangles[:, 7] = b_ids.astype(np.float32)
    triangles[:, 8:11] = pos[c_ids] - pos[a_ids]
    triangles[:, 11] = c_ids.astype(np.float32)

    # Expand banner BVH bounds + collect clothJobs (exact port of bannerBounds)
    cloth_jobs = []
    for j in range(len(nodes_arr) - 1, -1, -1):
        leaf = int(nodes_arr[j, 7])
        if leaf:
            cloth = False
            first_t = leaf >> 3
            cnt_t = leaf & 7
            for ti in range(first_t, first_t + cnt_t):
                v0 = int(tris_arr[ti, 0])
                if first_banner <= v0 < first_banner + banner_count:
                    cloth_jobs.append(ti)
                    cloth = True
            if cloth:
                nodes_arr[j, 0:3] -= banner_travel
                nodes_arr[j, 4:7] += banner_travel
        else:
            left = j + 1
            right = int(nodes_arr[left, 3])
            nodes_arr[j, 0:3] = np.minimum(nodes_arr[left, 0:3], nodes_arr[right, 0:3])
            nodes_arr[j, 4:7] = np.maximum(nodes_arr[left, 4:7], nodes_arr[right, 4:7])

    # Build TLAS (top-level object hierarchy template matching transport.js)
    leaves = []
    start = 0
    for gid in range(1, len(data["groups"])):
        a = nodes_arr[start, 0:3]
        b = nodes_arr[start, 4:7]
        leaves.append({
            "id": gid,
            "start": start,
            "center": ((a + b) * 0.5).tolist(),
            "extent": ((b - a) * 0.5).tolist(),
        })
        start = int(nodes_arr[start, 3])

    tree = []
    def split_tlas(lst):
        idx = len(tree)
        node = {}
        tree.append(node)
        if len(lst) == 1:
            node.update(lst[0])
        else:
            spans = [max(x["center"][k] for x in lst) - min(x["center"][k] for x in lst) for k in range(3)]
            ax = spans.index(max(spans))
            lst_sorted = sorted(lst, key=lambda x: x["center"][ax])
            mid = len(lst_sorted) >> 1
            node["left"] = split_tlas(lst_sorted[:mid])
            node["right"] = split_tlas(lst_sorted[mid:])
        node["escape"] = len(tree)
        return idx

    split_tlas(leaves[:1])
    split_tlas(leaves[1:])

    # Pack TLAS descriptor for ARM64 fast refit: 12 floats/ints per node (48 bytes):
    # center[3], extent[3], id(i32), start(u32), left(i32), right(i32), escape(u32), tag(u32)
    tlas_desc = bytearray()
    for n in tree:
        gid = n.get("id", 0)
        st = n.get("start", 0)
        cen = n.get("center", [0.0, 0.0, 0.0])
        ext = n.get("extent", [0.0, 0.0, 0.0])
        lft = n.get("left", -1)
        rgt = n.get("right", -1)
        esc = n["escape"]
        tag = (st * 128 + gid) if gid else 0
        tlas_desc.extend(struct.pack("<6fiiiiII",
                                     cen[0], cen[1], cen[2], ext[0], ext[1], ext[2],
                                     gid, st, lft, rgt, esc, tag))

    return nodes_arr, triangles, np.array(cloth_jobs, dtype=np.uint32), adjacent, len(tree), bytes(tlas_desc)


def add_flashlight(verts_f32, idx_u32, adjacent):
    """Exact port of flashlight.js addFlashlight."""
    vcount = len(verts_f32)
    verts = []
    indices = []
    lens_x, lens_y = 5.94, -0.79

    def vertex(p, n, shade):
        vid = vcount + len(verts) // 12
        verts.extend([p[0], p[1], p[2], 0.0, n[0], n[1], n[2], 0.0, -1.0, float(shade), 0.0, 0.0])
        return vid

    def quad(a, b, c, d):
        indices.extend([a, b, c, a, c, d])

    def box(x, y, z, w, h, d, shade):
        p = [x, y, z]
        r = [w * 0.5, h * 0.5, d * 0.5]
        for axis in range(3):
            for side in (1, -1):
                normal = [0.0, 0.0, 0.0]
                normal[axis] = float(side)
                corners = []
                for u, vv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    pos = list(p)
                    j = (axis + 1) % 3
                    k = (axis + 2) % 3
                    pos[axis] += side * r[axis]
                    pos[j] += side * u * r[j]
                    pos[k] += vv * r[k]
                    corners.append(vertex(pos, normal, shade))
                quad(*corners)

    def ring(x0, r0, x1, r1, shade):
        sides = 24
        den = math.hypot(x1 - x0, r1 - r0)
        old = None
        first_p = None
        for i in range(sides):
            a = 2.0 * math.pi * i / sides
            u, vv = math.cos(a), math.sin(a)
            n = [(r0 - r1) / den, (x1 - x0) * u / den, (x1 - x0) * vv / den]
            pair = (vertex([x0, lens_y + u * r0, vv * r0], n, shade),
                    vertex([x1, lens_y + u * r1, vv * r1], n, shade))
            if i:
                quad(old[0], pair[0], pair[1], old[1])
            else:
                first_p = pair
            old = pair
        quad(old[0], first_p[0], first_p[1], old[1])

    box(4.44, -0.35, 0, 1.86, 0.28, 0.82, 0.055)
    box(4.29, -0.724, 0, 1.61, 0.74, 0.81, 0.026)
    for sign in (-1, 1):
        box(4.44, -0.25, 0.413 * sign, 1.7, 0.16, 0.105, 0.082)
        box(3.53, -0.68, 0.41 * sign, 0.32, 0.34, 0.11, 0.044)
        for i in range(5):
            box(4.31 + i * 0.14, -0.72, 0.415 * sign, 0.063, 0.48, 0.05, 0.054)
    ring(4.99, 0.382, 5.24, 0.493, 0.046)
    ring(5.24, 0.493, 5.89, 0.493, 0.039)
    for x in (5.27, 5.47, 5.78):
        ring(x, 0.514, x + 0.05, 0.514, 0.08)
    ring(5.89, 0.493, lens_x, 0.45, 0.082)
    ring(lens_x, 0.45, lens_x, 0.376, 0.055)
    ring(lens_x, 0.376, lens_x - 0.054, 0.362, 0.15)
    ring(lens_x - 0.054, 0.362, lens_x - 0.054, 0.0001, 0.61)

    added_v = np.array(verts, dtype=np.float32).reshape(-1, 12)
    # Set bone weight byte 44 = 255 (joint 0 weight = 1.0)
    raw = added_v.view(np.uint8)
    raw[:, 44] = 255
    new_verts = np.vstack([verts_f32, added_v])
    new_idx = np.concatenate([idx_u32, np.array(indices, dtype=np.uint32)])
    new_adj = np.zeros((len(new_verts), 4), dtype=np.uint32)
    new_adj[:vcount] = adjacent
    for i in range(vcount, len(new_verts)):
        new_adj[i] = i
    return new_verts, new_idx, new_adj, len(indices)


def build_gather_schedule(verts_f32, groups, periods=(4, 3, 12)):
    """Exact port of schedule.js + gather-order.js (direction+first)."""
    count = len(verts_f32)
    by_type = [0 if i == 0 else (1 if 14 <= g["kind"] <= 22 else 2) for i, g in enumerate(groups)]
    lists = [[], [], []]
    ids = verts_f32[:, 3].astype(np.int32)
    for i in range(count):
        gid = int(ids[i])
        if 0 <= gid < len(groups):
            lists[by_type[gid]].append(i)
    bands = []
    jobs = 0
    total = 0
    for k in range(3):
        lst = lists[k]
        period = periods[k]
        if not lst:
            continue
        for i, vi in enumerate(lst):
            verts_f32[total + i, 7] = float(vi)
        bands.append({"start": total, "base": jobs, "size": len(lst), "period": period})
        jobs += math.ceil(len(lst) / period)
        total += len(lst)

    # Direction+first permutation within each phase (exact port of gather-order.js)
    def spread(x):
        x = min(1023, max(0, int(math.floor(x))))
        x = (x | (x << 16)) & 0x030000FF
        x = (x | (x << 8)) & 0x0300F00F
        x = (x | (x << 4)) & 0x030C30C3
        return (x | (x << 2)) & 0x09249249

    def sector(index):
        h = ((index * 29 + 4) * 747796405 + 2891336453) & 0xFFFFFFFF
        h = (((h >> ((h >> 28) + 4)) ^ h) * 277803737) & 0xFFFFFFFF
        return h >> 29

    keys = np.zeros(count, dtype=np.uint64)
    for i in range(count):
        x, y, z, gid = float(verts_f32[i, 0]), float(verts_f32[i, 1]), float(verts_f32[i, 2]), int(verts_f32[i, 3])
        nx, ny, nz = float(verts_f32[i, 4]), float(verts_f32[i, 5]), float(verts_f32[i, 6])
        position = spread((x + 8.0) * 32.0) | (spread((y + 2.0) * 32.0) << 1) | (spread((z + 3.0) * 32.0) << 2)
        dom = max(abs(nx), abs(ny), abs(nz))
        if abs(ny) == dom:
            face = 1 if ny < 0 else 0
        elif abs(nx) == dom:
            face = 2 + (1 if nx < 0 else 0)
        else:
            face = 4 + (1 if nz < 0 else 0)
        zone = 0 if gid == 0 else (1 + (position >> 21))
        grp = (zone * 6 + face) * 8 + sector(i)
        keys[i] = grp * 65536 + ((position >> 5) & 65535)

    for b in bands:
        st, sz, per = b["start"], b["size"], b["period"]
        for phase in range(per):
            lst = [int(verts_f32[st + j, 7]) for j in range(phase, sz, per)]
            lst.sort(key=lambda vi: int(keys[vi]))
            for j, vi in enumerate(lst):
                verts_f32[st + phase + j * per, 7] = float(vi)

    return jobs, total, bands


def build_banner_mesh(phys_data, verts_orig, idx_orig):
    """Exact port of banner-mesh.js."""
    first = phys_data["firstBanner"]
    banners = phys_data["banners"]
    count = len(banners) * 384
    state = np.zeros((count * 10, 4), dtype=np.float32)
    geom = []
    topo = []
    uv = []
    pins = []
    materials = []
    weights = []
    dm = []
    faces = []
    hinges = []
    incidence = [[] for _ in range(count)]
    bend = [[] for _ in range(count)]
    neighbors = [[] for _ in range(count)]
    edges = {}
    positions = []

    for bid, b in enumerate(banners):
        h = b["header"]
        mass = b["mass"]
        mu, bulk = h[12], h[14]
        materials.extend([mu, bulk, (bulk * (1e-10 - 1.0) - mu) / 2e-10, 0.55, 0.0, h[28], 0.0, h[8] if h[9] > -1 else 0.0])
        for j in range(384):
            i = bid * 384 + j
            pin = 1 if j < 16 else 0
            v = verts_orig[first + i]
            p = [float(v[0]), float(v[1]), float(v[2])]
            positions.append(p)
            for slot in (0, 2, 3, 4, 5, 9):
                state[slot * count + i] = [p[0], p[1], p[2], h[5] - p[1]]
            geom.append(float(mass[j]))
            uv.extend([float(v[8]), float(v[9]), float(bid), float(pin)])
            pins.append((bid << 8) | pin)
            neighbors[i].append(i)

    for t in range(0, len(idx_orig), 3):
        t0, t1, t2 = int(idx_orig[t]), int(idx_orig[t + 1]), int(idx_orig[t + 2])
        if t0 < first or t0 >= first + count:
            continue
        tri = (t0 - first, t1 - first, t2 - first)
        fidx = len(faces) // 3
        faces.extend(tri)
        a, b_p, c = positions[tri[0]], positions[tri[1]], positions[tri[2]]
        u = [b_p[k] - a[k] for k in range(3)]
        vv = [c[k] - a[k] for k in range(3)]
        ulen = math.sqrt(sum(x * x for x in u))
        x = sum(u[k] * vv[k] for k in range(3)) / ulen
        y = math.sqrt(sum(vv[k] * vv[k] for k in range(3)) - x * x)
        dm.extend([1.0 / ulen, 0.0, -x / (ulen * y), 1.0 / y, ulen * y * 0.5])
        for k in range(3):
            i, j, opp = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
            incidence[i].append((fidx << 2) | k)
            lo, hi = (i, j) if i < j else (j, i)
            ek = lo * count + hi
            if ek not in edges:
                edges[ek] = opp
                neighbors[i].append(j)
                neighbors[j].append(i)
            else:
                h = banners[i // 384]["header"]
                delta = [positions[i][d] - positions[j][d] for d in range(3)]
                hinge = [edges[ek], opp, lo, hi]
                hid = len(weights)
                for corner, idx_h in enumerate(hinge):
                    bend[idx_h].append((hid << 2) | corner)
                hinges.extend(hinge)
                weights.append(((h[18] * h[10]) / (6.0 * h[11])) * math.sqrt(sum(d * d for d in delta)))

    def append(arr, vals):
        off = len(arr)
        arr.extend(vals)
        return off

    def csr(rows):
        lst = []
        ptr = [0]
        for row in rows:
            lst.extend(row)
            ptr.append(len(lst))
        return append(topo, ptr), append(topo, lst)

    t0x, t0y = csr(incidence)
    t0z = append(topo, faces)
    t0w, t1x = csr(bend)
    t1y = append(topo, hinges)
    t1z, t1w = csr(neighbors)
    t2x = append(topo, pins)
    t2y = append(geom, dm)
    t2z = append(geom, weights)
    t2w = append(geom, uv)
    t3x = append(geom, materials)
    constants = [count, len(faces) // 3, len(weights), math.ceil(count / 64),
                 t0x, t0y, t0z, t0w, t1x, t1y, t1z, t1w, t2x, t2y, t2z, t2w, t3x]
    return first, count, state, np.array(constants, dtype=np.uint32), np.array(topo, dtype=np.uint32), np.array(geom, dtype=np.float32)


def build_mip_chain_rgba8(path, is_srgb, levels=6):
    """Build exact 6-level RGBA8 mipmap chain (box downsample in linear space for sRGB, direct for linear)."""
    im = Image.open(path).convert("RGBA")
    w, h = im.size
    mips = []
    cur = np.array(im, dtype=np.uint8)
    mips.append(cur.tobytes())
    # Downsample iteratively in linear space for sRGB (matching WebGPU rgba8unorm-srgb render pass)
    if is_srgb:
        # sRGB -> linear LUT
        lut = np.array([((i / 255.0) / 12.92 if (i / 255.0) <= 0.04045 else (((i / 255.0) + 0.055) / 1.055) ** 2.4) for i in range(256)], dtype=np.float32)
        f = lut[cur[:, :, :3]]
        a = cur[:, :, 3:4].astype(np.float32) / 255.0
        for lv in range(1, levels):
            nh, nw = max(1, f.shape[0] // 2), max(1, f.shape[1] // 2)
            f = 0.25 * (f[0:nh*2:2, 0:nw*2:2] + f[0:nh*2:2, 1:nw*2:2] + f[1:nh*2:2, 0:nw*2:2] + f[1:nh*2:2, 1:nw*2:2])
            a = 0.25 * (a[0:nh*2:2, 0:nw*2:2] + a[0:nh*2:2, 1:nw*2:2] + a[1:nh*2:2, 0:nw*2:2] + a[1:nh*2:2, 1:nw*2:2])
            # linear -> sRGB
            sr = np.where(f <= 0.0031308, f * 12.92, 1.055 * np.power(np.maximum(f, 0.0), 1.0 / 2.4) - 0.055)
            out = np.empty((nh, nw, 4), dtype=np.uint8)
            out[:, :, :3] = np.clip(np.round(sr * 255.0), 0, 255).astype(np.uint8)
            out[:, :, 3] = np.clip(np.round(a[:, :, 0] * 255.0), 0, 255).astype(np.uint8)
            mips.append(out.tobytes())
    else:
        f = cur.astype(np.float32)
        for lv in range(1, levels):
            nh, nw = max(1, f.shape[0] // 2), max(1, f.shape[1] // 2)
            f = 0.25 * (f[0:nh*2:2, 0:nw*2:2] + f[0:nh*2:2, 1:nw*2:2] + f[1:nh*2:2, 0:nw*2:2] + f[1:nh*2:2, 1:nw*2:2])
            mips.append(np.clip(np.round(f), 0, 255).astype(np.uint8).tobytes())
    return w, h, mips


def main():
    t0 = time.perf_counter()
    scene = json.load(open(os.path.join(RANGE_PUB, "scene.json")))
    phys_data = json.load(open(os.path.join(RANGE_SRC, "physics-data.json")))
    mesh_bytes = open(os.path.join(RANGE_PUB, "mesh.bin"), "rb").read()
    poses_bytes = open(os.path.join(RANGE_PUB, "poses.bin"), "rb").read()
    nedo_bytes = open(os.path.join(RANGE_PUB, "nedo", "nedo-2026-12-08.bin"), "rb").read()
    assert len(nedo_bytes) == 229312 and struct.unpack_from("<I", nedo_bytes, 0)[0] == 0x4F44454E
    nedo_weights = nedo_bytes[32:]

    v0_count = scene["vertices"]
    verts0 = np.frombuffer(mesh_bytes, dtype=np.float32, count=v0_count * 12).reshape(v0_count, 12).copy()
    idx0 = np.frombuffer(mesh_bytes, dtype=np.uint32, offset=v0_count * 48).copy()

    # Exact chain -> panels -> banner_mesh -> refine_planes -> transport_geometry -> add_flashlight -> schedule!
    data1, verts1, idx1 = chain_mesh(scene, verts0, idx0)
    data2, verts2, idx2 = range_panels(data1, verts1, idx1)
    first_banner, banner_count, banner_state, banner_consts, banner_topo, banner_geom = build_banner_mesh(phys_data, verts2, idx2)
    data3, verts3, idx3, n_before_refine, adj_added, overrides = refine_planes(data2, verts2, idx2, spacing=0.28)
    nodes, triangles, cloth_jobs, adj3, tlas_count, tlas_desc = build_bvh_and_adjacency(
        data3, verts3, idx3, first_banner, banner_count, 0.32
    )
    # Apply refinePlanes adjacency overrides!
    if adj_added:
        adj_add_arr = np.array(adj_added, dtype=np.uint32).reshape(-1, 4)
        adj3[n_before_refine:n_before_refine + len(adj_add_arr)] = adj_add_arr
    for vid, vals in overrides:
        adj3[vid] = vals

    verts4, idx4, adj4, lamp_idx_count = add_flashlight(verts3, idx3, adj3)
    jobs, total_sched, bands = build_gather_schedule(verts4, data3["groups"])

    print(f"Mesh built in {time.perf_counter()-t0:.2f}s:")
    print(f"  vertices={len(verts4)}, indices={len(idx4)} ({len(idx4)//3} tris), weapon_idx={data3['groups'][0]['count']}, lamp_idx={lamp_idx_count}")
    print(f"  groups={len(data3['groups'])}, BVH nodes={len(nodes)}, BVH tris={len(triangles)}, TLAS nodes={tlas_count}")
    print(f"  gather jobs={jobs}, total={total_sched}, bands={bands}")
    print(f"  banners: first={first_banner}, count={banner_count}, cloth_jobs={len(cloth_jobs)}")

    # Build 6-level mipmapped RGBA8 textures
    print("Building 6-level mipmapped textures (color, orm, normal, panels)...")
    t1 = time.perf_counter()
    tex_specs = [
        ("color", os.path.join(RANGE_PUB, "color.jpg"), True),
        ("orm", os.path.join(RANGE_PUB, "orm.jpg"), False),
        ("normal", os.path.join(RANGE_PUB, "normal.jpg"), False),
        ("panels", os.path.join(RANGE_PUB, "panels.jpg"), True),
    ]
    tex_blobs = []
    tex_meta = []
    for name, path, is_srgb in tex_specs:
        w, h, mips = build_mip_chain_rgba8(path, is_srgb, levels=6)
        blob = b"".join(mips)
        tex_blobs.append(blob)
        tex_meta.append((w, h, 6, 1 if is_srgb else 0, len(blob)))
        print(f"  {name}: {w}x{h} x6 mips ({len(blob)/(1024*1024):.1f} MiB)")
    print(f"Textures built in {time.perf_counter()-t1:.2f}s")

    # Pack neural networks metadata JSON for PTX emitter (weights baked into PTX!)
    nets_all = json.load(open(os.path.join(DEMO, "public", "models", "networks.json")))
    meta_out = {
        "vertex_count": len(verts4),
        "index_count": len(idx4),
        "weapon_index_count": data3["groups"][0]["count"],
        "lamp_index_count": lamp_idx_count,
        "group_count": len(data3["groups"]),
        "bvh_node_count": len(nodes),
        "bvh_tri_count": len(triangles),
        "tlas_node_count": tlas_count,
        "gather_jobs": jobs,
        "gather_total": total_sched,
        "bands": bands,
        "first_banner": first_banner,
        "banner_count": banner_count,
        "cloth_job_count": len(cloth_jobs),
        "joints": scene["joints"],
        "clips": scene["clips"],
        "textures": tex_meta,
        "groups": data3["groups"],
        "colliders": data3["colliders"],
    }
    with open(os.path.join(BUILD, "range_meta.json"), "w") as f:
        json.dump(meta_out, f, indent=2)

    # Pack binary bundle: build/range_pack.bin
    # Layout: 256-byte aligned header + directory of (offset_u64, size_u64) for 16 chunks:
    #  0: vertices (vertex_count * 48 B)
    #  1: indices (index_count * 4 B)
    #  2: bvh_nodes (bvh_node_count * 32 B)
    #  3: bvh_tris (bvh_tri_count * 48 B)
    #  4: adjacent (vertex_count * 16 B)
    #  5: tlas_desc (tlas_node_count * 48 B)
    #  6: poses (poses.bin)
    #  7: cloth_state (banner_count * 10 * 16 B)
    #  8: cloth_consts (17 * 4 B)
    #  9: cloth_topo
    # 10: cloth_geom
    # 11: cloth_weights (nedo weights, 229280 B)
    # 12: cloth_jobs (len(cloth_jobs) * 4 B)
    # 13: tex_color (6 mips)
    # 14: tex_orm (6 mips)
    # 15: tex_normal (6 mips)
    # 16: tex_panels (6 mips)
    # 17: groups_info (group_count * 64 B for ARM64 simulation: home[3], half[3], rot[4], kind(i32), chainId(i32), first(u32), count(u32), mass(f32), motion(i32))
    # 18: colliders (len(colliders) * 24 B)
    # 19: clips (len(clips) * 12 B: start, len, fps as f32)
    grp_buf = bytearray()
    bodies_info = phys_data["bodies"]
    for gid, g in enumerate(data3["groups"]):
        home = g.get("pos", [0.0, 0.0, 0.0])
        half = g.get("half", [0.0, 0.0, 0.0])
        rot = g.get("rot", [0.0, 0.0, 0.0, 1.0])
        binfo = (bodies_info[g.get("chainId", gid)] if g.get("chainId", gid) < len(bodies_info) else None) or {}
        grp_buf.extend(struct.pack("<10fiiIIfi",
                                   home[0], home[1], home[2],
                                   half[0], half[1], half[2],
                                   rot[0], rot[1], rot[2], rot[3],
                                   int(g["kind"]), int(g.get("chainId", -1)),
                                   int(g["first"]), int(g["count"]),
                                   float(binfo.get("mass", 1.0)), int(binfo.get("motion", 0))))
    col_buf = bytearray()
    for c in data3["colliders"]:
        col_buf.extend(struct.pack("<6f", *[float(x) for x in c]))
    clip_buf = bytearray()
    for cl in scene["clips"]:
        clip_buf.extend(struct.pack("<3f", float(cl[0]), float(cl[1]), float(cl[2])))

    chunks = [
        verts4.tobytes(),
        idx4.tobytes(),
        nodes.tobytes(),
        triangles.tobytes(),
        adj4.tobytes(),
        tlas_desc,
        poses_bytes,
        banner_state.tobytes(),
        banner_consts.tobytes(),
        banner_topo.tobytes(),
        banner_geom.tobytes(),
        nedo_weights,
        cloth_jobs.tobytes(),
        tex_blobs[0],
        tex_blobs[1],
        tex_blobs[2],
        tex_blobs[3],
        bytes(grp_buf),
        bytes(col_buf),
        bytes(clip_buf),
    ]

    # Header: 512 bytes:
    #   magic 'NPRK' (4), version=1 (4), counts[16] (64), bands[3*4] (48), tex_meta[4*5] (80), dir[20*16] (320) -> 520 -> use 1024 bytes!
    HDR_SIZE = 1024
    pack_path = os.path.join(BUILD, "range_pack.bin")
    offsets_sizes = []
    cur = HDR_SIZE
    for ch in chunks:
        cur = (cur + 255) & ~255
        offsets_sizes.append((cur, len(ch)))
        cur += len(ch)

    hdr = bytearray(HDR_SIZE)
    struct.pack_into("<4sI", hdr, 0, b"NPRK", 1)
    struct.pack_into("<16I", hdr, 8,
                     len(verts4), len(idx4), data3["groups"][0]["count"], lamp_idx_count,
                     len(data3["groups"]), len(nodes), len(triangles), tlas_count,
                     jobs, total_sched, first_banner, banner_count,
                     len(cloth_jobs), scene["joints"], len(data3["colliders"]), len(scene["clips"]))
    for bi in range(3):
        b = bands[bi]
        struct.pack_into("<4I", hdr, 72 + bi * 16, b["start"], b["base"], b["size"], b["period"])
    for ti in range(4):
        struct.pack_into("<5I", hdr, 120 + ti * 20, *tex_meta[ti])
    for ci, (off, sz) in enumerate(offsets_sizes):
        struct.pack_into("<QQ", hdr, 200 + ci * 16, off, sz)

    with open(pack_path, "wb") as f:
        f.write(hdr)
        for (off, sz), ch in zip(offsets_sizes, chunks):
            pad = off - f.tell()
            if pad:
                f.write(b"\x00" * pad)
            f.write(ch)
    print(f"Wrote {pack_path} ({cur / (1024*1024):.2f} MiB) in {time.perf_counter()-t0:.2f}s total!")


if __name__ == "__main__":
    main()
