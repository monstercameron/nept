import * as T from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export const scenes = [
  'Cornell studio',
  'Orbital bay',
  'Stanford Dragon',
  'Sponza atrium',
  'Sunlit loft',
  'Turbine hall',
];
export async function makeScene(id) {
  const root = new T.Scene();
  const config = {
    root,
    eye: [0, 2.5, 7.6],
    target: [0, 1.98, 0],
    light: [-0.5, 4.55, 0.45],
    power: 24,
    span: 1.15,
    motion: [0.38, 0, 0],
    sky: 0,
    focus: [0, 1.5, 0],
  };
  const mat = (color, roughness = 0.7, metalness = 0, intensity = 0) =>
    new T.MeshStandardMaterial({
      color,
      roughness,
      metalness,
      emissive: intensity ? color : 0,
      emissiveIntensity: intensity,
    });
  const white = mat(0xe4ded3),
    clay = mat(0xc54a35),
    slate = mat(0x283241),
    tile = mat(0x576473),
    brass = mat(0xf7b45d, 0.19, 0.94),
    silver = mat(0xe5effd, 0.035, 0.97),
    steel = mat(0xabbed2, 0.25, 0.82),
    mint = mat(0x259989),
    blue = mat(0x2651a4),
    gold = mat(0xffb15c, 0.5, 0, 5),
    glow = mat(0xfff1d2, 0.5, 0, 7),
    ice = mat(0x77deff, 0.4, 0, 5),
    dark = mat(0x151c29, 0.32, 0.5);
  function add(g, m, x, y, z, moving = false) {
    const o = new T.Mesh(g, m);
    o.position.set(x, y, z);
    o.userData.moving = moving;
    root.add(o);
    return o;
  }
  function box(m, x, y, z, w, h, d, step = 0.28) {
    const sub = (v) => Math.max(1, Math.ceil(v / step));
    return add(new T.BoxGeometry(w, h, d, sub(w), sub(h), sub(d)), m, x, y, z);
  }
  const ball = (m, x, y, z, r, move = false) => add(new T.SphereGeometry(r, 48, 28), m, x, y, z, move);
  const cyl = (m, x, y, z, r, h, move = false) =>
    add(new T.CylinderGeometry(r, r, h, 48, 3), m, x, y, z, move);
  const round = (m, x, y, z, w, h, d, r = 0.08) => add(new RoundedBoxGeometry(w, h, d, 3, r), m, x, y, z);
  function studio(left, right, back = white, floor = white) {
    box(floor, 0, -0.1, 0, 9, 0.2, 9, 0.16);
    box(back, 0, 2.5, -3.6, 9, 5, 0.2, 0.2);
    box(left, -4.1, 2.5, 0.1, 0.2, 5, 7.4, 0.23);
    box(right, 4.1, 2.5, 0.1, 0.2, 5, 7.4, 0.23);
    box(white, 0, 5, 0, 8.2, 0.2, 7.2, 0.35);
    box(glow, 0, 4.86, 0, 3.1, 0.04, 2.05, 1);
  }
  if (id === 0) {
    studio(clay, mint);
    const chalk = mat(0xf3eee3);
    round(chalk, -1.38, 0.76, -0.55, 1.66, 1.52, 1.65, 0.065).rotation.y = 0.36;
    ball(silver, -1.38, 2.39, -0.55, 0.87);
    cyl(chalk, 1.17, 0.27, 0.12, 1.13, 0.54);
    cyl(brass, 1.17, 0.55, 0.12, 1.14, 0.035);
    const sculpture = add(new T.TorusKnotGeometry(0.78, 0.24, 160, 20, 2, 3), brass, 1.17, 1.94, 0.1);
    sculpture.rotation.set(0.34, 0.24, 0.55);
    ball(blue, -0.62, 0.51, 1.27, 0.51, true);
    ball(mat(0xf3c393, 0.24, 0.1), -2.4, 0.37, 0.88, 0.37);
    ball(steel, 2.32, 0.4, 1.22, 0.4);
    config.focus = [-0.62, 0.51, 1.27];
    config.motion = [0.38, 0, 0.09];
    config.eye = [0, 2.42, 7.35];
    config.target = [0, 1.98, -0.15];
  }
  if (id === 1) {
    Object.assign(config, {
      sky: 1,
      eye: [0, 2.7, 7],
      target: [0, 2.6, 0],
      light: [-1, 5, 1],
      power: 37,
      focus: [0, 1.65, 0.25],
      motion: [0.63, 0.15, 0.33],
    });
    box(slate, 0, -0.1, -1, 12, 0.2, 12, 0.2);
    for (let j = -5; j <= 5; j++) box(dark, j, 0.008, -1, 0.021, 0.02, 12, 1);
    for (let i = 0; i < 10; i++) {
      const z = 4 - i * 1.02;
      box(tile, 0, 0.014, z, 10, 0.016, 0.025, 1);
      for (const s of [-1, 1]) {
        box(ice, s * 2.37, 0.032, z, 0.064, 0.03, 0.78, 1);
        box(gold, s * 0.24, 0.034, z, 0.49, 0.035, 0.075, 1).rotation.y = s * 0.57;
      }
    }
    for (const s of [-1, 1]) {
      box(dark, s * 4.43, 3, -1, 0.42, 6, 11);
      for (let j = 0; j < 6; j++) {
        const z = 3.6 - j * 1.66;
        box(tile, s * 4, 2.9, z, 0.6, 5.8, 0.36);
        box(ice, s * 3.68, 3.98, z, 0.045, 1.96, 0.12);
        box(slate, s * 3.97, 1.04, z, 0.84, 1.98, 1.25);
        box(gold, s * 3.51, 1.82, z, 0.04, 0.086, 1.2);
        box(steel, s * 3.45, 5.11, z, 1.48, 0.35, 0.38).rotation.z = s * -0.6;
      }
    }
    box(slate, 0, 5.74, -1, 9, 0.35, 11);
    for (let i = -2; i <= 2; i++) box(glow, 0, 5.52, i * 1.8, 4.2, 0.04, 0.25);
    function ship(x, y, z, r, m, motion) {
      ball(m, x, y, z, r, motion).scale.set(1, 0.24, 0.82);
      ball(silver, x, y + 0.19 * r, z, r * 0.57, motion).scale.set(1, 0.55, 0.91);
      for (const [j, material] of [dark, ice, dark, brass].entries()) {
        const band = add(
          new T.TorusGeometry((0.99 - j * 0.017) * r, 0.019 * r, 8, 80),
          material,
          x,
          y + (0.04 - j * 0.032) * r,
          z,
          motion,
        );
        band.rotation.x = Math.PI / 2;
        band.scale.y = 0.82;
      }
      cyl(dark, x, y - 0.224 * r, z, 0.47 * r, 0.08 * r, motion);
      cyl(ice, x, y - 0.27 * r, z, 0.4 * r, 0.025 * r, motion);
    }
    ship(0, 1.65, 0.25, 1.46, steel, true);
    ship(-2.12, 3.12, -2.65, 0.82, brass, false);
    ship(2.35, 3.39, -3.7, 0.71, white, false);
  }
  if (id === 2) {
    Object.assign(config, {
      eye: [0.6, 2.05, 6],
      target: [0, 1.51, 0],
      light: [-1.4, 4.3, 1.4],
      power: 28,
      motion: [0, 0, 0],
    });
    box(slate, 0, -0.09, 0, 14, 0.18, 14, 0.2);
    box(dark, 0, 3, -3, 13, 7, 0.12, 0.35);
    for (let i = -9; i <= 9; i++) box(i % 5 === 0 ? gold : tile, i * 0.53, 2.7, -2.84, 0.04, 5.4, 0.07);
    cyl(dark, 0, 0.24, 0, 1.8, 0.48);
    cyl(brass, 0, 0.49, 0, 1.81, 0.045);
    cyl(tile, 0, 0.55, 0, 1.75, 0.08);
    const g = await new PLYLoader().loadAsync('./models/dragon_recon/dragon_vrip_res3.ply');
    g.center();
    g.computeVertexNormals();
    g.computeBoundingBox();
    const size = g.boundingBox.getSize(new T.Vector3()),
      scale = 3.42 / size.x;
    const dragon = add(g, mat(0x4abda8, 0.28, 0.46), 0, 0.59 + (scale * size.y) / 2, 0);
    dragon.scale.setScalar(scale);
    dragon.rotation.y = 0.12;
  }
  if (id === 3) {
    Object.assign(config, {
      eye: [6.5, 1.65, 0],
      target: [-5, 3.4, 0],
      light: [0.2, 12, 0],
      power: 155,
      span: 2.5,
      sky: 2,
      motion: [0, 0, 0],
    });
    const desc = await (await fetch('./models/Sponza.gltf')).json();
    const tex = new Uint8Array(await (await fetch('./models/sponza.rgb')).arrayBuffer());
    for (const [i, m] of desc.materials.entries()) {
      desc.materials[i] = {
        name: 'stone' + i,
        pbrMetallicRoughness: { metallicFactor: 0, roughnessFactor: 0.82 },
      };
    }
    delete desc.images;
    delete desc.textures;
    delete desc.samplers;
    const gltf = await new GLTFLoader().parseAsync(desc, './models/');
    gltf.scene.traverse((o) => {
      if (o.isMesh) o.userData = { texture: tex, layer: Number(o.material.name.slice(5)) };
    });
    root.userData.atlas = tex;
    root.add(gltf.scene);
  }
  if (id === 4) {
    Object.assign(config, {
      eye: [3.1, 2.32, 5.5],
      target: [0, 1.38, -0.69],
      light: [-3.3, 3.9, 0.51],
      power: 32,
      span: 0.87,
      sky: 2,
      focus: [0.76, 0.89, 0.65],
      motion: [0.22, 0, 0.12],
    });
    const wood = mat(0xb97543),
      linen = mat(0xdba75d),
      fern = mat(0x427b4c);
    box(white, 0, 2.55, -3, 11, 5.1, 0.14);
    box(white, 5.2, 2.5, 0, 0.16, 5, 10);
    for (let i = 0; i < 23; i++) box(i % 2 ? wood : mat(0xbb8357), 0, 0, -3 + i * 0.36, 11, 0.1, 0.352);
    for (let j = 0; j < 13; j++) box(wood, -4.55, 2.4, -3 + j * 0.56, 0.2, 5, 0.068).rotation.y = 0.48;
    for (let i = 0; i < 3; i++) {
      box(wood, -1.4 + i * 1.4, 2.63, -2.87, 1.21, 1.78, 0.08);
      box([clay, mint, slate][i], -1.4 + i * 1.4, 2.63, -2.8, 1.1, 1.68, 0.07);
      cyl(i == 2 ? brass : white, -1.4 + i * 1.4, 2.66, -2.73, 0.36, 0.04).rotation.x = 1.571;
      round(linen, -1.45 + i * 1.4, 0.53, -1.52, 1.38, 0.42, 1.28, 0.15);
      round(linen, -1.45 + i * 1.4, 1.02, -2.08, 1.38, 1.14, 0.43, 0.18).rotation.x = -0.18;
    }
    for (let s of [-1, 1]) round(linen, 2.24 * s, 0.71, -1.57, 0.4, 0.92, 1.54, 0.16);
    round(wood, 0, 0.27, -1.52, 4.72, 0.22, 1.46);
    round(mint, -1.36, 1.04, -1.5, 0.76, 0.74, 0.27, 0.12).rotation.z = -0.24;
    box(white, 0, 0.081, 0.22, 5.6, 0.05, 3.02);
    for (let s of [-1, 1]) box(clay, 2.51 * s, 0.111, 0.22, 0.1, 0.015, 3);
    cyl(wood, 0.06, 0.54, 0.48, 1.15, 0.13);
    cyl(dark, 0.06, 0.31, 0.48, 0.65, 0.47);
    ball(brass, 0.76, 0.89, 0.65, 0.28, true);
    for (let j = 0; j < 3; j++)
      box([clay, white, blue][j], -0.32, 0.65 + 0.074 * j, 0.45, 0.72, 0.07, 0.51).rotation.y = j * 0.2;
    cyl(white, -3, 0.55, -1, 0.48, 0.94);
    for (let j = 0; j < 17; j++) {
      const t = j * 2.4;
      const leaf = ball(fern, -3 + 0.48 * Math.cos(t), 1.55 + j * 0.042, -1 + 0.45 * Math.sin(t), 0.52);
      leaf.scale.set(0.34, 1.62, 0.15);
      leaf.rotation.z = Math.cos(t) * 0.74;
      leaf.rotation.x = -Math.sin(t) * 0.74;
    }
    cyl(dark, 2.3, 4.17, -0.4, 0.023, 1.9);
    cyl(brass, 2.3, 3.21, -0.4, 0.45, 0.32);
    cyl(glow, 2.3, 3.02, -0.4, 0.44, 0.06);
  }
  if (id === 5) {
    Object.assign(config, {
      eye: [4.3, 2.8, 6.8],
      target: [0, 2.2, 0],
      light: [1, 5.9, 1.8],
      power: 45,
      focus: [0, 2, 0],
      motion: [0, 0.64, 0],
    });
    box(tile, 0, -0.1, 0, 15, 0.2, 14, 0.25);
    box(dark, 0, 3, -4.8, 16, 6.5, 0.2);
    for (let i = -3; i <= 3; i++) {
      box(steel, 2 * i, 3, -4.6, 0.25, 6, 0.22);
      box(ice, 2 * i, 4.2, -4.4, 0.08, 3, 0.06);
      box(slate, 2 * i, 5.95, 0, 0.36, 0.3, 10);
    }
    for (const x of [-3.25, 0, 3.25]) {
      cyl(dark, x, 0.44, 0, 1.34, 0.88);
      cyl(brass, x, 0.93, 0, 1.26, 0.14);
      cyl(silver, x, 1.42, 0, 0.62, 1.68);
      for (const s of [-1, 1]) cyl(steel, x + s * 1.14, 2.86, 0, 0.12, 4.21);
      const move = x === 0;
      cyl(clay, x, 2.3, 0, 0.99, 1.27, move);
      for (let j = -2; j <= 2; j++) cyl(j === 0 ? gold : dark, x, 2.3 + j * 0.26, 0, 1.02, 0.105, move);
      cyl(silver, x, 3.8, 0, 0.65, 2.12, move);
      cyl(dark, x, 5, 0, 1.39, 0.64);
    }
    for (let j = 0; j < 16; j++) box(brass, -6 + j * 0.73, 0.013, 1.89, 0.28, 0.02, 0.51).rotation.y = 0.37;
  }
  return config;
}
