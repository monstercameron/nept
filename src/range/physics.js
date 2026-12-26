import initJolt from 'jolt-physics';
import { Matrix4, Quaternion } from 'three';
import data from './physics-data.json' with { type: 'json' };

const fixed = 0,
  loose = 1;
let modulePromise;
export async function createRangePhysics(game) {
  const J = await (modulePromise ??= initJolt());
  const settings = new J.JoltSettings();
  const layers = new J.BroadPhaseLayerInterfaceTable(2, 2);
  for (const i of [fixed, loose]) {
    const layer = new J.BroadPhaseLayer(i);
    layers.MapObjectToBroadPhaseLayer(i, layer);
    J.destroy(layer);
  }
  const pairs = new J.ObjectLayerPairFilterTable(2);
  pairs.EnableCollision(fixed, loose);
  pairs.EnableCollision(loose, loose);
  settings.mMaxBodies = 512;
  settings.mMaxBodyPairs = 4096;
  settings.mMaxContactConstraints = 2048;
  settings.mBroadPhaseLayerInterface = layers;
  settings.mObjectLayerPairFilter = pairs;
  settings.mObjectVsBroadPhaseLayerFilter = new J.ObjectVsBroadPhaseLayerFilterTable(layers, 2, pairs, 2);
  const world = new J.JoltInterface(settings);
  J.destroy(settings);
  const system = world.GetPhysicsSystem(),
    bodies = system.GetBodyInterface();
  const pos = new J.RVec3(),
    rot = new J.Quat(),
    vec = new J.Vec3(),
    zero = new J.Vec3(0, 0, 0);
  const quat = new Quaternion(),
    matrix = new Matrix4();
  const records = [],
    indexed = new Map();
  const sleep = J.EActivation_DontActivate,
    wake = J.EActivation_Activate;
  const identity = [0, 0, 0, 1];
  function create(position, half, rotation, info, group) {
    const [x, y, z] = half;
    const dynamic = info.motion === 1,
      kinematic = info.motion === 3;
    const type = dynamic ? J.EMotionType_Dynamic : kinematic ? J.EMotionType_Kinematic : J.EMotionType_Static;
    const rounding = Math.min(0.009, x * 0.22, y * 0.22, z * 0.22);
    vec.Set(x, y, z);
    const shape = info.cylinder ? new J.CylinderShape(y, x, rounding) : new J.BoxShape(vec, rounding);
    pos.Set(...position);
    rot.Set(...rotation);
    const config = new J.BodyCreationSettings(shape, pos, rot, type, dynamic ? loose : fixed);
    config.mFriction = info.friction;
    config.mRestitution = info.restitution ?? 0.2;
    if (dynamic) {
      config.mOverrideMassProperties = J.EOverrideMassProperties_CalculateInertia;
      config.mMassPropertiesOverride.mMass = info.mass;
      config.mMotionQuality = J.EMotionQuality_LinearCast;
      config.mAngularDamping = 0.16;
    }
    const body = bodies.CreateBody(config);
    J.destroy(config);
    const id = body.GetID();
    bodies.AddBody(id, sleep);
    const entry = { group, body, id, position, rotation, dynamic, kinematic, present: true };
    records.push(entry);
    if (group) indexed.set(group.id, entry);
  }
  create([0, -1.5, 14], [9, 0.25, 19], identity, { friction: 0.7 });
  for (const [i, box] of game.data.colliders.entries()) {
    if (box[1] < -4 || box.slice(3).some((x) => x <= 0)) continue;
    create(box.slice(0, 3), box.slice(3), identity, { friction: data.surfaces[i] });
  }
  for (const g of game.groups.slice(2)) {
    const info = data.bodies[g.id];
    if (!info.ghost) create(g.pos, g.half, g.rot, info, g);
  }
  system.OptimizeBroadPhase();
  function place(r, x, y, z) {
    pos.Set(x, y, z);
    rot.Set(...r.rotation);
    bodies.SetPositionAndRotation(r.id, pos, rot, sleep);
    bodies.SetLinearAndAngularVelocity(r.id, zero, zero);
    if (!r.present) {
      bodies.AddBody(r.id, sleep);
      r.present = true;
    }
    if (r.body.IsActive()) bodies.DeactivateBody(r.id);
    r.speed = 0;
  }
  function restore(group) {
    const r = indexed.get(group.id);
    if (!r) return;
    place(r, ...r.position);
    r.free = false;
  }
  function reset() {
    for (const r of indexed.values()) restore(r.group);
  }
  function impact(_game, group, point, direction, strength = 2.9) {
    const r = indexed.get(group.id);
    if (!r?.dynamic || !r.present || group.broken) return;
    r.free = true;
    pos.Set(point.x, point.y, point.z);
    vec.Set(direction.x * strength, direction.y * strength, direction.z * strength);
    bodies.AddImpulse(r.id, vec, pos);
  }
  function step(game, dt) {
    vec.Set(0, -(game.gravity ?? 9.81), 0);
    system.SetGravity(vec);
    for (const r of indexed.values()) {
      const g = r.group;
      if (g.broken) {
        if (r.present) {
          bodies.RemoveBody(r.id);
          r.present = false;
        }
        continue;
      }
      if (!r.present) {
        place(r, ...r.position);
        r.free = false;
      }
      if (r.kinematic) {
        quat.setFromRotationMatrix(g.node.matrixWorld).normalize();
        rot.Set(quat.x, quat.y, quat.z, quat.w);
        pos.Set(g.center.x, g.center.y, g.center.z);
        if (dt > 0) bodies.MoveKinematic(r.id, pos, rot, dt);
        else bodies.SetPositionAndRotationWhenChanged(r.id, pos, rot, sleep);
      } else if (r.dynamic) {
        if (g.belt && !r.free && dt > 0) {
          const p = r.body.GetPosition();
          if (p.GetX() > -3.63) place(r, -6.68, r.position[1], r.position[2]);
          const v = r.body.GetLinearVelocity();
          vec.Set(0.42, v.GetY(), v.GetZ());
          bodies.SetLinearVelocity(r.id, vec);
        }
        r.speed = r.body.GetLinearVelocity().Length();
      }
    }
    if (dt > 0) world.Step(dt, Math.min(24, Math.max(1, Math.ceil(dt * 240))));
    for (const r of indexed.values()) {
      if (!r.dynamic || !r.present) continue;
      const g = r.group;
      const p = r.body.GetPosition(),
        q = r.body.GetRotation();
      g.center.set(p.GetX(), p.GetY(), p.GetZ());
      quat.set(q.GetX(), q.GetY(), q.GetZ(), q.GetW()).normalize();
      matrix.makeRotationFromQuaternion(quat).setPosition(g.center).multiply(g.unpivot);
      g.node.matrixWorld.copy(matrix);
      game.transforms.set(matrix.elements, g.id * 20);
      // Ignore impulses applied after this step. Only loss of speed across
      // the collision solve can trigger a secondary break on the ground.
      if (dt > 0 && r.speed > 2.5) game.collision?.(g, r.speed - r.body.GetLinearVelocity().Length());
    }
  }
  let disposed = false;
  function dispose() {
    if (disposed) return;
    disposed = true;
    for (const r of records) {
      if (r.present) bodies.RemoveBody(r.id);
      bodies.DestroyBody(r.id);
    }
    for (const item of [zero, vec, rot, pos, world]) J.destroy(item);
  }
  reset();
  return {
    reset,
    restore,
    step,
    impact,
    dispose,
    bodyCount: records.length,
    dynamicCount: records.filter((r) => r.dynamic).length,
  };
}
