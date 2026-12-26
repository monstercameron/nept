import initJolt from 'jolt-physics';
import { Matrix4, Quaternion, Vector3 } from 'three';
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
    return entry;
  }
  create([0, -1.5, 14], [9, 0.25, 19], identity, { friction: 0.7 });
  for (const [i, box] of game.data.colliders.entries()) {
    if (box[1] < -4 || box.slice(3).some((x) => x <= 0)) continue;
    create(box.slice(0, 3), box.slice(3), identity, { friction: data.surfaces[i] ?? 0.54 });
  }
  for (const g of game.groups.slice(2)) {
    if (g.chainId !== undefined) continue; // Ghost links are constrained by the hanger solver.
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
  // Recycle short-lived bodies so intense bursts don't leave WASM shapes
  // allocated. They share the floor, props, machinery and gravity in Jolt.
  const extras = new Map(),
    idle = new Map();
  const angular = new J.Vec3();
  function release(item, r) {
    bodies.RemoveBody(r.id);
    r.present = false;
    if (item.shard) item.expired = true;
    extras.delete(item);
    idle.get(r.type).push(r);
  }
  function attach(item) {
    const type = item.shard ? 'shard' : item.kind;
    if (!idle.has(type)) idle.set(type, []);
    let r = idle.get(type).pop();
    const p = item.p,
      v = item.v;
    if (!r) {
      const grenade = type === 30,
        brass = type === 48,
        shard = type === 'shard';
      const half = grenade
        ? [0.046, 0.053, 0.046]
        : shard
          ? [0.009, 0.014, 0.004]
          : brass
            ? [0.005, 0.009, 0.005]
            : [0.006, 0.004, 0.006];
      r = create(p.toArray(), half, identity, {
        motion: 1,
        mass: grenade ? 0.38 : shard ? 0.011 : brass ? 0.005 : 0.008,
        cylinder: !shard,
        friction: shard ? 0.72 : 0.52,
        restitution: grenade ? 0.32 : brass ? 0.44 : 0.3,
      });
      r.type = type;
    } else place(r, p.x, p.y, p.z);
    item.axis = new Vector3(0, 1, 0);
    bodies.ActivateBody(r.id);
    vec.Set(v.x, v.y, v.z);
    const spin = type === 30 ? 6 : 24;
    angular.Set(spin * (0.45 + Math.sin(p.x * 35)), spin * 0.47, spin * Math.cos(p.z * 35));
    bodies.SetLinearAndAngularVelocity(r.id, vec, angular);
    extras.set(item, r);
  }
  function prepareExtras(game) {
    if (!game.bodies) return;
    const live = new Set(game.bodies);
    let shards = 0;
    for (let i = game.fx.length - 1; i >= 0 && shards < 64; i--) {
      const bit = game.fx[i];
      if (bit.shard) {
        live.add(bit);
        shards++;
      }
    }
    for (const [item, r] of extras) if (!live.has(item)) release(item, r);
    for (const item of live) {
      if (!extras.has(item)) attach(item);
      extras.get(item).speed = item.v.length();
    }
  }
  function readExtras(game) {
    for (const [item, r] of extras) {
      const p = r.body.GetPosition(),
        v = r.body.GetLinearVelocity(),
        q = r.body.GetRotation();
      item.p.set(p.GetX(), p.GetY(), p.GetZ());
      item.v.set(v.GetX(), v.GetY(), v.GetZ());
      quat.set(q.GetX(), q.GetY(), q.GetZ(), q.GetW()).normalize();
      item.axis.set(0, 1, 0).applyQuaternion(quat);
      item.asleep = !r.body.IsActive();
      const loss = r.speed - item.v.length();
      if (!item.shard && loss > 0.48 && game.clock > (item.quietUntil ?? -1)) {
        game.play?.(item.kind === 30 ? 'hit_steel' : 'shell_ping', Math.min(0.41, 0.09 * loss), 1, item.p);
        item.quietUntil = game.clock + 0.07;
      }
    }
  }
  // Removing a support must wake the sleeping prop above it.
  function wakeNeighbors(g) {
    const radius = Math.hypot(...g.half) + 0.035;
    for (const r of indexed.values()) {
      if (!r.dynamic || !r.present || r.group.broken) continue;
      if (g.center.distanceTo(r.group.center) < radius + Math.hypot(...r.group.half))
        bodies.ActivateBody(r.id);
    }
  }
  function reset() {
    for (const [item, r] of extras) release(item, r);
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
          wakeNeighbors(g);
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
    if (dt > 0) {
      prepareExtras(game);
      world.Step(dt, Math.min(24, Math.max(1, Math.ceil(dt * 240))));
      readExtras(game);
    }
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
    for (const item of [angular, zero, vec, rot, pos, world]) J.destroy(item);
  }
  reset();
  return {
    reset,
    restore,
    step,
    impact,
    dispose,
    simulatesExtras: true,
    velocityOf(group) {
      const v = indexed.get(group.id)?.body.GetLinearVelocity();
      return v ? new Vector3(v.GetX(), v.GetY(), v.GetZ()) : new Vector3();
    },
    get extraCount() {
      return extras.size;
    },
    bodyCount: records.length,
    dynamicCount: records.filter((r) => r.dynamic).length,
  };
}
