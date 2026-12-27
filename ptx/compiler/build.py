"""Compile the captured range shaders to PTX, one file per pass."""
import json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
import net
from ptxgen import (LaunchLayout, Module, Options, compute_kernel, fragment_kernel, quad_read, raygen,
                    or_nothing, rt_depth, rt_nearest, rt_range_hit, rt_sight)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CAP = os.path.join(ROOT, "build", "cap")
OUT = os.path.join(ROOT, "build", "ptx")
# Register limits that measured faster than the assembler's own choice.
CAPS = dict(panelPublish=128, skin=64, vertexStage=56, light=128, glare=96, resolveTile=128)
FORMATS = {
    "albedo": "sampled", "orm": "sampled", "bump": "sampled", "prints": "sampled",
    "beamRead": "f32", "beamWrite": "f32", "impulseRead": "f32", "impulseWrite": "f32",
    "viewDepth": "f32", "gunDepth": "f32", "outDepth": "f32", "outGun": "f32",
}
COMPUTE = ["beamDepth", "gather", "exchange", "estimate", "impulseDepth", "seedReturns", "spreadReturns"]
PIXEL = ["trace", "reconstruct", "composite", "bloom", "finish", "learnedTemporal"]
PRIMARY = ["skin", "transform", "instances", "shade", "effectBins", "effectBlend"]
PANEL = ["panelPredict", "panelEncode", "panelGraph", "panelApply", "panelFinish", "panelPublish"]
FUSED = ["exchangeSome", "vertexStage", "surface", "light", "glare", "halo", "resolveTile", "shutter"]
RAYS = ["primary", "gunMap", "effectSetup", "gather", "trace", "beamDepth", "impulseDepth", "seedReturns", "spreadReturns"]
CLOTH = ["cs_predict", "cs_energy_and_reduce", "cs_nedo_gradient_scale", "cs_nedo_encode", "cs_nedo_graph_update",
         "cs_nedo_scale_and_apply", "cs_red", "cs_black", "cs_advance", "cs_finalize_normals"]


def modules():
    layout = json.load(open(os.path.join(CAP, "layout.json")))
    out = {}
    for p in layout["pipelines"]:
        out.setdefault(p["entry"], p)
    return out


def source(pipes, entry):
    with open(os.path.join(CAP, "modules", f"{pipes[entry]['module']}.wgsl"), encoding="utf8") as f:
        return f.read()


def range_source(pipes, shaders=("primary", "effects")):
    extra = ""
    for name in shaders:
        with open(os.path.join(ROOT, "shaders", name + ".wgsl"), encoding="utf8") as f:
            extra += "\n" + f.read()
    text = source(pipes, "gather")
    # The shading kernel knows the exact footprint of its triangle.
    for a, b in (("fn rangeMaterial(s:Surface)", "fn rangeMaterial(s:Surface,g:Footprint)"),
                 ("rangeMaterial(s);", "rangeMaterial(s,g);"), ("fn geometry(s:Surface)", "fn geometry(s:Surface,g:Footprint)"),
                 ("dpdx(s.p)", "g.px"), ("dpdy(s.p)", "g.py"), ("dpdx(s.uv)", "g.ux"), ("dpdy(s.uv)", "g.uy")):
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    text = text.replace("  let detail=f32(coverageSamples-1);",
                        "  let du=g.ux+dpdx(uv-s.uv);let dv=g.uy+dpdy(uv-s.uv);\n  let detail=f32(coverageSamples-1);")
    text = re.sub(r"textureSampleBias\((\w+),linear,uv,(.*?)\*detail\)", r"textureSampleBiasGrad(\1,linear,uv,\2*detail,du,dv)", text)
    assert text.count("textureSampleBiasGrad(") == 3
    # Only the first corner of an effect needs its lighting.
    for a, b in (("index:u32)->EffectVertex", "index:u32,lit:bool)->EffectVertex"),
                 ("if (kind==3u||kind==10u||solid)&&", "if lit&&(kind==3u||kind==10u||solid)&&")):
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    return text + extra


def cut(text, start, end):
    i = text.index(start)
    return i, text.index(end, i)


def fused_source(pipes):
    """The frame of shaders/frame.wgsl: captured shading over packed buffers."""
    text = range_source(pipes, ("primary", "effects", "frame"))

    def swap(a, b, n=1):
        nonlocal text
        assert text.count(a) == n, (text.count(a), a)
        text = text.replace(a, b)

    # One sample is lit and blended in registers.
    fields = dict(positionMap="point", normalMap="normal", baseMap="surface", irradianceMap="irradiance")
    for start in ("fn scar(", "fn pulseShading(", "@fragment fn transientColor(", "@fragment fn composite("):
        i, j = cut(text, start, "\n}\n")
        body = text[i:j]
        for k, v in fields.items():
            body = body.replace(f"textureLoad({k},q,0)", "g." + v)
        assert "textureLoad(" not in body.replace("textureLoad(reflections,", ""), start
        text = text[:i] + body + text[j:]
    swap("q:vec2i)->vec4f{\n  if point.w!=item.tint.x", "q:vec2i,g:Texel)->vec4f{\n  if point.w!=item.tint.x")
    # Painted, printed and flat surfaces discard the three atlas fetches.
    i, j = cut(text, "  var base=textureSampleBiasGrad(", "  if s.uv.x < -1.5 {\n    props")
    fetch = text[i:j].replace("var ", "")
    text = text[:i] + "  var base=vec3f(0);var props=vec3f(0);var xy=vec2f(0);\n  if s.uv.x>=0.||(s.uv.x>=-1.5&&s.id!=0u) {\n" + fetch + "  }\n" + text[j:]
    for axis, k in (("dpdx", "x"), ("dpdy", "y")):
        swap(f"{axis}(depth)", f"select(0.,{axis}(depth),g.mate.{k}!=0u)")
        swap(f"{axis}(uv-s.uv)", f"select(vec2f(0),{axis}(uv-s.uv),g.mate.{k}!=0u)")
        swap(f"{axis}(n);", f"select(vec3f(0),{axis}(n),g.mate.{k}!=0u);")
    swap("source:Transient,index:u32)->vec3f{", "source:Transient,index:u32,g:Texel)->vec3f{")
    swap("fn transientColor(s:EffectVertex)", "fn transientColor(s:EffectVertex,g:Texel)")
    swap("pulseShading(q,point,item,s.index)", "pulseShading(q,point,item,s.index,g)")
    swap("scar(item,point,s.center,s.normal,q)", "scar(item,point,s.center,s.normal,q,g)")
    swap("fn quadColor(s:EffectVertex)", "fn quadColor(s:EffectVertex,g:Texel)")
    swap("@fragment fn composite(@builtin(position) pixel:vec4f)->@location(0) vec4f{\n  let q=vec2i(pixel.xy);",
         "fn compositeAt(q:vec2i,g:Texel,rays:vec4f,ao:f32)->vec4f{\n  ")
    swap("  var ao=1.;\n  if id==0u{ao=viewmodelContact(q,layerOffset);}else{ao=contact(q);}\n", "")
    swap("  let rays=textureLoad(reflections,q-vec2i(0,layerOffset),0);\n", "")
    # The old single-pass effects are not part of this module.
    i, j = cut(text, "fn effectsAt(", "// The fused frame.")
    text = text[:i] + text[j:]
    for name in ("depthAt", "viewmodelDepth"):
        i = text.index(f"fn {name}(")
        text = text[:i] + text[text.index("\n}\n", i) + 3:]
    # Temporal filter over the shared tile.
    swap("@fragment fn learnedTemporal(@builtin(position) pixel:vec4f)->@location(0) vec4f{", "fn learnedTemporal(pixel:vec4f,tile:vec2i)->vec4f{")
    swap("shadowHistoryValid(q) &&", "historyKept(q) &&")
    swap("distance(p.xyz,prev.xyz)", "lastGap(cell,p.xyz)")
    swap("distance(last.xyz,p.xyz)", "lastGap(cell,p.xyz)")
    for a in ("textureLoad(baseMap,q,0).w<0.", "response=textureLoad(baseMap,q,0).w", "textureLoad(baseMap,uv,0).w",
              "reflectivity(textureLoad(baseMap,q,0).w)>0."):
        swap(a, a.replace("textureLoad(baseMap,", "loadGloss(").replace("0).w", "0)"), text.count(a) or 1)
    text = text.replace("textureLoad(displayNow,", "loadTone(tile,")
    swap("receivesShadow(p,unpackNormal(normal.xy))", "receiverAt(q)")
    swap("let receiver=receivesShadow(p,n);\n  if p.w==0.", "let receiver=receiverAt(q);\n  if p.w==0.")
    # Motion blur compares depths, which the packed surface stores directly.
    swap("let neighbor=textureLoad(positionMap,vec2i(at),0);", "let neighbor=loadSurface(vec2i(at));")
    swap("if neighbor.w==0. || (neighbor.w==1.)!=(point.w==1.)", "if neighbor.y==0. || (neighbor.y==1.)!=(point.w==1.)")
    swap("let z=dot(neighbor.xyz-point.xyz,f.camera[2].xyz);", "let z=neighbor.x-depth;")
    swap("point.w==neighbor.w", "point.w==neighbor.y")
    # The haze integral becomes a function that both samples can share.
    i, j = cut(text, "  let vm=id==0u;\n  if !vm {", "    c=c*(1.-fog)+mist;\n  }\n")
    haze = text[i:j].replace("  let vm=id==0u;\n  if !vm {", "")
    text = text[:i] + text[j + len("    c=c*(1.-fog)+mist;\n  }\n"):]
    text += ("fn hazeAt(point:vec4f)->vec4f{\n  if point.w<=1.{return vec4f(0);}\n  let p=point.xyz;let eye=f.eye.xyz;let v=normalize(eye-p);\n"
             + haze + "    return vec4f(mist,fog);\n}\n")
    swap("fn shutterPresent(@builtin(position) pixel:vec4f)", "fn shutterPresent(pixel:vec4f,pace:vec4i)")
    # Taps that provably move with the pixel need no surface test.
    swap("  for(var i=-halfSteps;i<=halfSteps;i++){\n    if i==0{continue;}\n    var at=pixel.xy+f32(i)*step;",
         "  if moving&&!defocus&&paceSpread(motion/f.controls.w,point.w,pace)*f.controls.w<=.65+.08*span{\n"
         "    for(var i=-halfSteps;i<=halfSteps;i++){\n      let at=pixel.xy+f32(i)*step;\n"
         "      if i==0||any(at<vec2f(.5))||any(at>f.size.xy-.5){continue;}\n"
         "      let color=sampleImage(at);sum+=color*color;total+=1.;\n    }\n    return vec4f(sqrt(sum/total),1.);\n  }\n"
         "  for(var i=-halfSteps;i<=halfSteps;i++){\n    if i==0{continue;}\n    var at=pixel.xy+f32(i)*step;")
    # Taps of the reflection filter come from the block's shared cells.
    i, j = cut(text, "@fragment fn reconstruct(", "\n}\n")
    body = text[i:j]
    for a, b in (("    if !inside(uv){continue;}\n    let item=textureLoad(rayMap,uv/2,0);", "    let k=rayCell(uv,q);\n    let item=cellRay[k];"),
                 ("let other=textureLoad(positionMap,uv,0);", "let other=cellPoint[k];"),
                 ("unpackNormal(textureLoad(normalMap,uv,0).xy)", "cellNormal[k].xyz"),
                 ("reflectivity(loadGloss(uv,0))<=0.", "cellNormal[k].w<=0.")):
        assert body.count(a) == 1, a
        body = body.replace(a, b)
    text = text[:i] + body + text[j:]
    # Vertex passes as functions of the vertex.
    for entry, name in (("exchange", "exchangeVertex"), ("estimate", "estimateVertex"), ("transform", "transformVertex")):
        text, n = re.subn(r"@compute @workgroup_size\(64\)\s*fn " + entry + r"\(@builtin\(global_invocation_id\) tid:vec3u\)\{\n  let i=tid.x;",
                          f"fn {name}(i:u32){{", text)
        assert n == 1, entry
    swap("let diffuse=incoming[i];historyOut[i]=diffuse;",
         "let diffuse=indirectAt(i,obs);\n  if arrayLength(&everyone)>0u||obs.powers==0u||age==0.{historyOut[i]=diffuse;}")
    swap("+incoming[near[j]].rgb)", "+indirectAt(near[j],observations[near[j]]).rgb)")
    for a, b in dict(positionMap="loadPoint", lastPosition="loadLastPoint", normalMap="loadNormal", baseMap="loadBase",
                     irradianceMap="loadIrradiance").items():
        text = text.replace(f"textureLoad({a},", b + "(")
    return text


def cloth_source(pipes):
    """Per-vertex bodies of the captured solver plus the panel kernels."""
    text = source(pipes, "cs_predict")

    def swap(a, b):
        nonlocal text
        assert text.count(a) == 1, (text.count(a), a)
        text = text.replace(a, b)

    for entry, name in (("cs_predict", "predictVertex"), ("cs_advance", "advanceVertex"), ("cs_finalize_normals", "normalVertex")):
        text, n = re.subn(r"@compute @workgroup_size\(64\)\nfn " + entry + r"\([^{]*\{\n    let i = gid.x;", f"fn {name}(i:u32) {{", text)
        assert n == 1, entry
    i, j = cut(text, "@compute @workgroup_size(64)\nfn cs_energy_and_reduce(", "    var raw = vec3f(0.0);")
    text = text[:i] + "fn gradientVertex(i:u32) {\n    let n = params.counts.x;\n" + text[j:]
    i, j = cut(text, "    // Workgroup reduction for free_rms", "\n}\n")
    text = text[:i] + text[j:]
    i, j = cut(text, "@compute @workgroup_size(96)\nfn cs_nedo_scale_and_apply(", "    let current = state_vec[slot_cand(i)].xyz;")
    text = text[:i] + "fn applyVertex(i:u32) {\n" + text[j:]
    with open(os.path.join(ROOT, "shaders", "cloth.wgsl"), encoding="utf8") as f:
        return text + "\n" + f.read() + "\n" + net.source()


def fused_module(hooks):
    return Module(fused_source(modules()), Options(formats=FORMATS, overrides={"firstStripBlocker": True}, hooks=hooks, fine=True))


def kernels():
    pipes = modules()
    main = Module(range_source(pipes), Options(formats=FORMATS, overrides={"firstStripBlocker": True},
                                               hooks={"quadRead": quad_read, "quadColor": or_nothing("transientColor")}, fine=bool(int(os.environ.get("FINE", "1")))))
    for k in PRIMARY:
        yield k, lambda k=k: compute_kernel(main, k)
    for k in COMPUTE:
        yield k, lambda k=k: compute_kernel(main, k)
    for k in PIXEL:
        yield k, lambda k=k: fragment_kernel(main, k)
    yield "shutterPresent", lambda: fragment_kernel(main, "shutterPresent", target="bgra8")
    fused = fused_module({"quadRead": quad_read, "quadColor": or_nothing("transientColor")})
    for k in FUSED:
        yield k, lambda k=k: compute_kernel(fused, k)
    cloth = Module(source(pipes, "cs_predict"), Options())
    for k in CLOTH:
        yield k, lambda k=k: compute_kernel(cloth, k)
    panel = Module(cloth_source(pipes), Options())
    for k in PANEL:
        yield k, lambda k=k: compute_kernel(panel, k)
    pub = Module(source(pipes, "publish"), Options(overrides={"first": int(pipes["publish"]["constants"]["first"])}))
    yield "publish", lambda: compute_kernel(pub, "publish")


def rays():
    """All ray generation programs as (name, text) plus the shared launch layout."""
    layout = LaunchLayout()
    hooks = {"rangeHit": rt_range_hit, "worldHit": rt_nearest("sceneBvh"), "weaponHit": rt_nearest("weaponBvh", False),
             "weaponDepth": rt_depth("weaponBvh")}
    mod = Module(range_source(modules()), Options(formats=FORMATS, overrides={"firstStripBlocker": True}, hooks=hooks, outline=set()))
    fused = fused_module({**hooks, "allSight": rt_sight})
    fused.opt.outline = set()
    return [(k, raygen(mod, k, layout)) for k in RAYS] + [
        (k, raygen(fused, k, layout)) for k in ("sightCoarse", "sightFine")] + [("rays", raygen(fused, "trace", layout, "rays"))], layout


def assemble(path):
    name = os.path.basename(path)[:-4]
    cap = ["--maxrregcount", str(CAPS[name])] if name in CAPS else []
    r = subprocess.run(["ptxas", "-arch=sm_121", "-O3", "-v", *cap, path, "-o", path[:-4] + ".cubin"], capture_output=True, text=True)
    return r.returncode, r.stderr + r.stdout


def main(only=None):
    os.makedirs(OUT, exist_ok=True)
    paths, meta = {}, {}
    failed = 0
    for name, make in kernels():
        if only and name not in only:
            continue
        t = time.time()
        try:
            k = make()
        except Exception as e:
            import traceback
            tb = traceback.extract_tb(e.__traceback__)[-1]
            print(f"{name:26s} CODEGEN {type(e).__name__}: {e}  ({os.path.basename(tb.filename)}:{tb.lineno})")
            failed += 1
            continue
        path = os.path.join(OUT, name + ".ptx")
        open(path, "w", newline="\n").write(k.text)
        paths[name] = path
        meta[name] = dict(params=k.params, block=k.block, lines=k.text.count("\n"), seconds=round(time.time() - t, 2))
    with ThreadPoolExecutor(6) as ex:
        for name, (code, log) in zip(paths, ex.map(assemble, paths.values())):
            if code:
                failed += 1
                print(f"{name:26s} PTXAS {log.strip().splitlines()[:3]}")
            else:
                use = [x for x in log.splitlines() if "registers" in x]
                meta[name]["use"] = use[-1].strip() if use else ""
                print(f"{name:26s} {meta[name]['lines']:6d} lines  {use[-1].split('info    :')[-1].strip() if use else ''}")
    if not only:
        programs, layout = rays()
        for name, k in programs:
            open(os.path.join(OUT, f"rt_{name}.ptx"), "w", newline="\n").write(k.text)
            print(f"rt_{name:23s} {k.text.count(chr(10)):6d} lines  {k.text.count('_optix_hitobject_traverse')} traversals")
        json.dump(dict(programs=[n for n, _ in programs], offsets=layout.offsets, kinds=layout.kinds),
                  open(os.path.join(OUT, "rays.json"), "w"), indent=1)
        json.dump(meta, open(os.path.join(OUT, "kernels.json"), "w"), indent=1)
    return failed


if __name__ == "__main__":
    sys.exit(main(set(sys.argv[1:]) or None))
