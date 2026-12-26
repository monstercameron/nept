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
| I, B | Hold or resume tour, cycle diffuse lighting controls |
| −, +, 0 | Darken, brighten, reset exposure |

## Ported behavior

- Movement uses ground and air acceleration, collision, buffered jumps and travel-based sway. Aiming takes 0.19 s and returning to the hip takes 0.15 s. Shots add spread, view recoil and spring motion.
- A 15-round magazine and 60 spare rounds support tactical and empty reloads, automatic reload and resupply behind the firing line. The score multiplier caps at 8× and expires after 3.5 s.
- The simulation launches an 8 g projectile at 365 m/s, then integrates gravity and drag with swept collision tests. Material absorption controls penetration and impulse. Chain grazes, suspended discs, rack plates, rail targets, silhouettes, a reversible wheel and conveyor props react independently. Crates take multiple hits. Propane and grenades launch expanding blast waves.
- The live `InteractiveRange` returns an in-flight shot from `shoot()`. Its first contact supplies `group`, `kind`, `point` and `valid`. Native QA still uses `Shoothouse` with synchronous hits, a timed round, the 84-float frame and 20 floats per group.

## Integration and limits

Jolt simulates loose props, flying debris, grenades and ejected brass. Hanging discs transfer impulses to articulated chain sections. The segmented swing and twist are an approximation of linked rings. The GPU updates seven cloth panels with NeDO. The game uses the latest completed copy of the deformed mesh for hit tests, which can lag a frame. Impacts and expanding pressure fronts drive the cloth.

During the tour each of the twelve overhead circuits goes dark once and stays off until reset. Local lamps, muzzle flashes, sparks, fire and the flashlight remain independent. The flashlight comes on at 18.66 seconds unless manually overridden. Press I during the tour to freeze the camera and simulation while the renderer keeps sampling. Press B to compare full bounce, neutral secondary reflectance and diffuse bounce off. Both controls leave direct lights and glossy tracing enabled. Allow the new diffuse estimate to settle after changing modes.

The browser targets 30 Hz and a 180° shutter. Aiming focuses at the center of the view. The renderer shades particles in linear HDR before bloom and display mapping. Marks follow rigid objects or cloth triangles. Smoke, fragments, brass and blast fronts use depth-tested image effects. The first-person weapon receives light and casts a separate muzzle shadow but stays outside the hall ray hierarchy. The effect bank contains 22 NEON-3D clips with spatial playback and no music.

Run `npm test` from the project root.
