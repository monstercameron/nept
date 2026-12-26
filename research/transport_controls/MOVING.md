# Moving occluder control

How much work changes when geometry moves? A cached transport operator couples
two costs. The renderer must update visibility, then solve for the changed
illumination. This experiment measures those parts separately.

## Setup

A diffuse cube of width 0.28 moves through a unit room along a straight rail.
Its minimum x coordinate increases from 0.07 to 0.38 in 12 steps, jumps to
0.64, then returns to 0.18 in 12 steps. It sits between a ceiling emitter
and the floor for part of the sequence. There are 384 static patches and 54
on the cube. Each samples 1,024 cosine-weighted directions from uniform
locations. Seeds 10138, 80722 and 190271 give 72 ordinary frames and 3 jumps.
We use a single color channel. Albedo varies by face.

### Visibility

Cache the endpoints of the static wall rays in an empty room. Clip each
segment against the rail's y-z rectangle once and store the x interval
it covers inside that rectangle. At runtime only segments overlapping
the cube's new x range need a new cube intersection. Remap their original
wall hits to the corresponding cube patches, starting from the empty room
counts each time. Retrace every ray originating on the moving cube.

Every transport matrix is compared for exact equality to one constructed
by retesting all static rays against the cube. Both keep the original
wall hits. Both include moving-origin rays, binning and normalization.
The rail is a strong geometric restriction. Arbitrary rotation, multiple
moving objects, deformation, material changes and simultaneous light motion
would require further work. The benchmark excludes initial precomputation.

### Lighting

For each frame let T = R F, with reflectance R and current transport F.
The unknown reflected light solves A x = b, with A = I − T and b = T e
for fixed emission e. Each method starts from its own previous answer.
The reference is a fresh double-precision dense solve on the very same rays.
All methods begin with the exact solution at the first position.

Reuse the inverse of the first frame for the entire sequence. Compute a
direction from the current residual, constrain it so that a full step stays
nonnegative, then minimize the squared residual along this direction over
the unit interval. The resulting residual cannot increase in exact arithmetic.
A lower residual need not imply less image error.

One such step uses three dense matrix-vector products. Three and six plain
bounce iterations are included for the same matrix-vector count as one and
two constrained steps. A plain bounce computes b + T x. These are analytic
controls for a learned update. There is no neural network here.

## First check

On the 75 moving frames, every matrix agreed exactly with the full visibility
check. About 7.8% of wall rays hit the cube on average. These counts are
specific to the chosen scene. Timing samples from the first pass were
discarded because other processes were running.

The frozen inverse struggled when the occluder moved far from its first
position. With a budget of six matrix-vector products, two constrained
updates averaged 0.281% relative patch error on smooth frames and 5.43%
at the jump. Six plain bounces averaged 0.035% and 0.073%, respectively.
These values measure the RGB-independent scalar lighting field on all
patches, with no camera or tone curve. Do not infer a frame rate from them.

## Reproduce

From the repository root, use NumPy with one BLAS thread. On PowerShell run

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python research/transport_controls/rail.py
python -m unittest discover -s research/transport_controls -v
```

## Related work

Revalidating paths against moving geometry has precedent in photon reuse.
[Path Verification for Dynamic Indirect Illumination](https://arxiv.org/abs/2111.06906)

Another approach estimates changes in the rendered image through a difference
of light-transport integrals. [Residual Path Integrals for Re-rendering](https://diglib.eg.org/items/d907a262-2b38-4e97-bf7e-2c0b38e8e02f)
Here we update a finite transport matrix and solve for reflected light directly.
