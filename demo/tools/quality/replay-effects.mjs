// A comparison renders the same block twice after physics has advanced.
// Copy mutable poses as well as the times used to detect a muzzle peak.
export function replayEffects(game) {
  return {
    clock: game.clock,
    lastShot: game.lastShot,
    zoom: game.zoom,
    groups: game.groups
      .filter((o) => o.jet && !o.broken)
      .map(({ id, igniteAt, jet }) => ({
        id,
        igniteAt,
        jet: { start: jet.start, origin: jet.origin.clone(), direction: jet.direction.clone() },
      })),
    fx: game.fx.map((b) => (b.shard ? { ...b, p: b.p.clone(), v: b.v.clone(), axis: b.axis?.clone() } : b)),
    blasts: game.blasts.map((b) => ({ ...b, p: b.p.clone() })),
    marks: game.marks.slice(),
    bodies: game.bodies.map((b) => ({ ...b, p: b.p.clone(), axis: b.axis?.clone() })),
  };
}
