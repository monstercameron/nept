# Range 20 credits

The range uses [NEON-3D](https://github.com/monstercameron/neon-3d) as its source. Cameron (monstercameron) created the environment and gameplay under the [MIT license](LICENSE). Geometry and animation were unpacked from the original scene, converted to binary vertex and pose arrays, and adapted to WebGPU. The atlases were decoded and compressed to JPEG.

## Viewmodel and surfaces

The pistol, first-person rig, animation and associated textures are derived from the pistol asset in [OpenFPS by Imran Yousif (IMYdev)](https://github.com/IMYdev/OpenFPS). OpenFPS licenses its assets under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The converted, retextured and repacked material is present in the shared mesh, poses and texture atlases and in screenshots. The rail flashlight is an addition to this version.

The generated room and prop textures incorporate [ambientCG](https://ambientcg.com/) scans under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). See the [scan list](https://github.com/monstercameron/neon-3d/blob/main/scripts/fetch_scans.py).

## Cloth

The [NeDO](https://github.com/zhojyu/nedo) weights from Jingyu Zhou and colleagues were converted from the 2026-12-08 checkpoint to the packed half-precision format described in [the manifest](nedo/manifest.json). See [Apache 2.0](nedo/LICENSE). The adapted WGSL solver derives from [DungeonFlux](https://github.com/dungeonfluxgame/dungeonfluxGame) under its [MIT license](nedo/DungeonFlux-LICENSE).

## Sound effects

The clips glass_break, gong, pot_break, dry_fire and explosion come from the [NEON-3D sound bank](https://github.com/monstercameron/neon-3d/blob/main/scripts/build_audio_bank.py). They were cut and mixed from CC0 recordings by rubberduck on OpenGameArt, including [breaking and falling](https://opengameart.org/content/75-cc0-breaking-falling-hit-sfx), [fireworks](https://opengameart.org/content/25-cc0-bang-firework-sfx), [general effects](https://opengameart.org/content/100-cc0-sfx) and [metal and wood](https://opengameart.org/content/100-cc0-metal-and-wood-sfx).

The clips gunshot, steel_ding, hit_steel, hit_can, hit_card, hit_concrete, hit_wood, reload_mag_in, reload_mag_out, reload_rack and shell_ping came from the [NEON-3D effects generator](https://github.com/monstercameron/neon-3d/blob/main/scripts/gen_elevenlabs_sfx.py). They remain subject to the applicable [ElevenLabs terms](https://elevenlabs.io/terms-of-use). Review those terms for redistribution and commercial use.
