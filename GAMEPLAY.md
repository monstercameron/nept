# Range 20 gameplay

The Windows neon-3d launcher loads bytecode built from `scripts/range_game.lua`. That script and the exported entity materials drive the WebGPU port. The older `range_game_v2.lua` uses different entity flags.

The muted 60-second tour uses the live range. Click **Enter range** or press a movement key for a fresh session. Esc pauses play and offers **Resume** or **Watch tour**. The play clock starts with the first shot and counts up without a time limit.

| Input | Action |
| --- | --- |
| WASD, Shift, Ctrl or C, Space | Move, sprint forward, crouch, jump |
| Mouse or arrows, left click, hold right click, R | Look, fire, aim, reload |
| G, T, V | Throw a grenade, push, toggle moon gravity |
| X or F5, [ and ], K or M | Reset, adjust mouse speed, mute |
| F, H, L | Fullscreen, toggle frame monitor, toggle weapon light |

## Ported behavior

- Movement uses ground and air acceleration, collision, buffered jumps and travel-based sway. Aiming takes 0.19 s and returning to the hip takes 0.15 s. Shots add spread, view recoil and spring motion.
- A 15-round magazine and 60 spare rounds support tactical and empty reloads, automatic reload and resupply behind the firing line. The score multiplier caps at 8× and expires after 3.5 s.
- Swept shots travel at 365 m/s. Material absorption controls penetration and impulse. Chain grazes, suspended discs, rack plates, rail targets, silhouettes, a reversible wheel and conveyor props react independently. Crates take multiple hits. Propane and grenades launch expanding blast waves.
- The live `InteractiveRange` returns an in-flight shot from `shoot()`. Its first contact supplies `group`, `kind`, `point` and `valid`. Native QA still uses `Shoothouse` with synchronous hits, a timed round, the 84-float frame and 20 floats per group.

## Integration and limits

Physics receives `reset(game)`, one `step(game, dt)` after animation per update, and `impact(game, group, point, direction, impulse)`. The live adapter also restores individual props and reports impact speeds to `game.collision`. The optional renderer cloth interface receives `reset()`, `shoot(point, direction, power)` and `push(point, reach, power)`. Banner hits use the exported triangle positions.

NePT handles light from the twelve overhead circuits, modeled lamps, muzzle flashes and gun flashlight. During a tour each overhead circuit goes dark once and stays off until reset. The flashlight comes on at 18.66 seconds unless manually overridden. Blasts affect props without adding a light. Marks, smoke, fragments, grenades and spent ammunition are projected sprites. Cover rejection uses boxes. Grenades and spent ammunition bounce against static colliders. The exported sound set has no music and lacks several native cues, so footsteps and landings reuse the concrete sample. Native depth of field, full debris meshes and spatial mixing remain outside this port.

Run `node --test test/range-gameplay.test.js test/range-motion.test.js test/range.test.js` from the project root.
