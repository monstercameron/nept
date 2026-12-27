#!/usr/bin/env python3
"""
Shared exact memory layout contract between:
  - Direct NVIDIA PTX kernels (ptx/src/ptx/*.ptx)
  - Pure-ZeroLang ARM64 PE32+ Shoothouse executable (ptx/src/aarch64/nept_ptx_pe.hex)
  - Verification harness (ptx/tools/verify_ptx.py)

Every byte offset is fixed, 16-byte aligned, and verified at build time.
"""

# ---------------------------------------------------------------------------
# GpuCtx (512 bytes, 8-byte slots, read-only device memory, L1/L2 cached)
# Passed as .param .u64 p_ctx to every PTX kernel.
# ---------------------------------------------------------------------------
CTX_FRAME       = 0x000  # u64: FrameUniforms* (zero-copy mapped host mem, ping-pong or active)
CTX_OBJECTS     = 0x008  # u64: ObjectState[128] (80 B each = mat4 + tint4, zero-copy)
CTX_LAST_OBJ    = 0x010  # u64: ObjectState[128] (previous frame, zero-copy)
CTX_BONES       = 0x018  # u64: Bone[] (48 B each, VRAM)
CTX_VERTICES    = 0x020  # u64: RayVertex[vertex_count] (48 B each, VRAM L2-pinned)
CTX_INDICES     = 0x028  # u64: u32[index_count] (VRAM)
CTX_BVH_FACES   = 0x030  # u64: Triangle[bvh_tri_count] (48 B each, VRAM L2-pinned)
CTX_BVH_NODES   = 0x038  # u64: BoxNode[bvh_node_count] (32 B each, VRAM L2-pinned)
CTX_TLAS_BOUNDS = 0x040  # u64: BoxNode[tlas_node_count] (32 B each, zero-copy)
CTX_SWEPT       = 0x048  # u64: BoxNode[128] (32 B each, zero-copy)
CTX_OBS         = 0x050  # u64: Observation[vertex_count] (64 B each, VRAM)
CTX_RESOLVED    = 0x058  # u64: float4[vertex_count] (16 B each, VRAM)
CTX_ADJACENT    = 0x060  # u64: uint4[vertex_count] (16 B each, VRAM)
CTX_LINKS       = 0x068  # u64: uint4[vertex_count * 12] (VRAM)
CTX_INDIRECT    = 0x070  # u64: float4[vertex_count] (VRAM)
CTX_LAST_INDIR  = 0x078  # u64: float4[vertex_count] (VRAM)
CTX_EFFECTS     = 0x080  # u64: Transient[512] (64 B each, zero-copy)
CTX_RETURNS     = 0x088  # u64: ReturnSample[(maxLights+1)*128] (48 B each, VRAM)
CTX_MOVING      = 0x090  # u64: float4[vertex_count] (16 B each, VRAM)

# Shadow & depth maps (VRAM)
CTX_BEAM_DEPTH  = 0x098  # u64: f32[320 * 320]
CTX_PULSE_DEPTH = 0x0A0  # u64: f32[96 * 96 * 15]
CTX_GUN_DEPTH   = 0x0A8  # u64: u32[256 * 256] (atomic min depth)

# Rasterizer / V-Buffer / G-Buffer / Screen Targets (VRAM, ping-pong [0] and [1])
CTX_XFORM_POS   = 0x0B0  # u64: float4[vertex_count] (clip xyzw)
CTX_XFORM_WLD   = 0x0B8  # u64: float4[vertex_count] (world xyz + id)
CTX_XFORM_NRM   = 0x0C0  # u64: float4[vertex_count] (world normal xyz + relit)
CTX_XFORM_PRV   = 0x0C8  # u64: float4[vertex_count] (prev clip xyzw)
CTX_XFORM_IRR   = 0x0D0  # u64: float4[vertex_count] (resolved rgb + share)
CTX_VBUF_L0     = 0x0D8  # u64: u64[W * H] ((depth_u32 << 32) | tri_id)
CTX_VBUF_L1     = 0x0E0  # u64: u64[W * H]
CTX_TILE_COUNTS = 0x0E8  # u64: u32[nTiles]
CTX_TILE_LISTS  = 0x0F0  # u64: u32[nTiles * MAX_TRIS_PER_TILE]
CTX_LARGE_LIST  = 0x0F8  # u64: u32[MAX_LARGE_TRIS] (optional overflow/large list)

# Layer 0 G-Buffer (VRAM, ping-pong pos for lastPosition)
CTX_GBUF_POS0   = 0x100  # u64: float4[W * H] (or half4[W*H] -> let's use float4/half4!)
CTX_GBUF_POS1   = 0x108  # u64: float4[W * H] (ping-pong)
CTX_GBUF_NRM    = 0x110  # u64: half4[W * H] (oct xy + vel zw)
CTX_GBUF_BASE   = 0x118  # u64: half4[W * H] (base rgb + packedResponse)
CTX_GBUF_IRR    = 0x120  # u64: half4[W * H] (irrad rgb + packedMat)
CTX_VIEW_DEPTH  = 0x128  # u64: f32[W * H * 2] (L0 then L1 depth in [0, 1])

# Sparse Ray Trace + Reconstructed Reflections + HDR Scene + Bloom + Display History (VRAM)
CTX_RAY_MAP     = 0x130  # u64: half4[(W/2) * (H/2)]
CTX_REFL0       = 0x138  # u64: half4[W * H] (ping-pong)
CTX_REFL1       = 0x140  # u64: half4[W * H]
CTX_SCENE_L0    = 0x148  # u64: half4[W * H] (HDR linear + trans alpha)
CTX_SCENE_L1    = 0x150  # u64: half4[W * H]
CTX_GLOW        = 0x158  # u64: half4[(W/4) * (H/4)]
CTX_DISP_NOW    = 0x160  # u64: half4[W * H]
CTX_DISP_HIST0  = 0x168  # u64: half4[W * H] (ping-pong)
CTX_DISP_HIST1  = 0x170  # u64: half4[W * H]
CTX_FB_BGRA     = 0x178  # u64: u32[W * H] (final BGRA8 in zero-copy unified host mem!)

# Hardware Bindless CUDA Texture Objects (u64 CUtexObject handles)
CTX_TEX_ALBEDO  = 0x180  # u64: color.jpg (sRGB -> linear HW conversion, 6 mips, aniso 4x)
CTX_TEX_ORM     = 0x188  # u64: orm.jpg (linear, 6 mips, aniso 4x)
CTX_TEX_BUMP    = 0x190  # u64: normal.jpg (linear, 6 mips, aniso 4x)
CTX_TEX_PRINTS  = 0x198  # u64: panels.jpg (sRGB -> linear HW conversion, 6 mips, aniso 4x)

# NeDO Cloth Buffers (VRAM + zero-copy params)
CTX_CLOTH_PARAMS = 0x1A0  # u64: SimParams (2624 B, zero-copy)
CTX_CLOTH_TOPO   = 0x1A8  # u64: u32[]
CTX_CLOTH_GEOM   = 0x1B0  # u64: f32[]
CTX_CLOTH_WGTS   = 0x1B8  # u64: u32[57320] (NeDO v2 packed weights)
CTX_CLOTH_STATE  = 0x1C0  # u64: float4[banner_count * 10]
CTX_CLOTH_ACT    = 0x1C8  # u64: u32[banner_count * 96] (fp16 pairs)
CTX_CLOTH_AUX    = 0x1D0  # u64: f32[8 + 3*256]
CTX_CLOTH_POOL   = 0x1D8  # u64: i32[96]
CTX_CLOTH_OUT    = 0x1E0  # u64: ClothVertex[banner_count] (80 B each)
CTX_CLOTH_JOBS   = 0x1E8  # u64: u32[cloth_job_count]

# Static scene counts (packed into u32 slots starting at 0x1F0)
CTX_WIDTH        = 0x1F0  # u32
CTX_HEIGHT       = 0x1F4  # u32
CTX_VERTEX_CNT   = 0x1F8  # u32
CTX_INDEX_CNT    = 0x1FC  # u32
CTX_WEAPON_IDX   = 0x200  # u32
CTX_LAMP_IDX     = 0x204  # u32
CTX_GROUP_CNT    = 0x208  # u32
CTX_BVH_NODES_N  = 0x20C  # u32
CTX_BVH_TRIS_N   = 0x210  # u32
CTX_TLAS_N       = 0x214  # u32
CTX_FIRST_BANNER = 0x218  # u32
CTX_BANNER_CNT   = 0x21C  # u32
CTX_CLOTH_JOBS_N = 0x220  # u32
CTX_TILES_X      = 0x224  # u32
CTX_TILES_Y      = 0x228  # u32
CTX_MAX_TILE_TRI = 0x22C  # u32

# Gather schedule bands (3 bands x 4 u32: start, base, size, period) at 0x230..0x25F
CTX_BANDS        = 0x230  # 48 bytes
CTX_GATHER_JOBS  = 0x260  # u32
CTX_GATHER_TOTAL = 0x264  # u32
CTX_FLAGS        = 0x268  # u32: bit0=use_learned, bit1=use_nedo, bit2=use_motion_blur, bit3=use_crossings
CTX_PAD          = 0x26C  # u32

CTX_SIZE         = 0x280  # 640 bytes total

# ---------------------------------------------------------------------------
# FrameUniforms (768 bytes, 16-byte aligned, exact 1:1 match to range.wgsl Frame!)
# ---------------------------------------------------------------------------
# float[0..15]   : vp (mat4x4f, column-major)
# float[16..31]  : camera (mat4x4f, column-major)
# float[32..47]  : lens (mat4x4f, column-major)
# float[48..63]  : weapon (mat4x4f, column-major)
# float[64..67]  : eye (xyz, w=time)
# float[68..71]  : size (width, height, muzzle, exposure)
# float[72..75]  : anim (baseBone, nextBone, interp, disconnectedStripMask)
# float[76..79]  : controls (weaponLight, pressureFronts, ADS_zoom, shutterScale)
# float[80..83]  : lamps (4 practical lamp enable flags)
# uint[84..87]   : gi (step, hasHistory, samples, variant)
# float[88..103] : lastVP (mat4x4f)
# float[104..107]: changedLo (xyz, w=enableReject)
# float[108..111]: changedHi (xyz, w=changedFlag)
# float[112..127]: lastLens (mat4x4f)
# float[128..143]: lastWeapon (mat4x4f)
# float[144..147]: lastAnim
# float[148..151]: reactive (x=flashActive, y=switchOrLampChanged, z=prevStripMask, w=stripMaskChanged)
# float[152..155]: beamOrigin (xyz, w=beamOn)
# float[156..159]: beamAxis (xyz, w=tanHalfCone=0.34)
# float[160..163]: beamRight (xyz, w=0)
# float[164..167]: transportMode (x=indirectOn, y=colorBounceOn, z=fxLights, w=movingBounceActive)
# --- Extended PTX Control Tail (offset 672..767, uint32 / float32) ---
F_FX_COUNT       = 672   # u32: number of active Transient items
F_FX_LIGHTS      = 676   # u32: number of leading point lights
F_MOVING_LIGHTS  = 680   # u32: fxLights + beamOn
F_COMPACT_GATHER = 684   # u32: 1 if compact gather schedule active
F_GATHER_COUNT   = 688   # u32: compact ? jobs : total
F_PING           = 692   # u32: step & 1
F_CLOTH_SUBSTEPS = 696   # u32: number of cloth substeps this frame
F_CLOTH_ITERS    = 700   # u32: 2 (learned) or 0 (analytic)
F_USE_LEARNED    = 704   # u32: 1 (4 neural nets) or 0 (analytic)
F_MOTION_BLUR    = 708   # u32: 1 if shutterPresent active
F_CROSSINGS      = 712   # u32: 1 if moving-caster shadow crossings active
F_SHARPEN        = 716   # u32: 1 if sharpResolve
FRAME_SIZE       = 768

# Constants
BEAM_SIZE        = 320
PULSE_SHADOW_SZ  = 96
MAX_PULSE_LIGHTS = 15   # 1 muzzle + 4 blasts + 4 sparks + 6 jets
GUN_SHADOW_SZ    = 256
TILE_SIZE        = 16
MAX_TRIS_PER_TILE = 1024  # 16x16 tile list capacity (120*68*1024*4 = 33.4 MiB)
MICRO_TRI_PIXELS = 64     # Triangles with bbox area <= 64 px go straight to 64-bit direct atomics!
