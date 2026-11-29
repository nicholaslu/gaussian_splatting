# 2D Gaussian splats: rendering specification

Status:

- The message semantics are settled (see "Decisions").
- The publisher loads 2DGS PLYs.
- The CPU reference, `projectSurfel()` and `surfelAlpha()` in `splat_view.hpp`,
  matches the reference rasteriser (see "Verification").
- The display draws discs on every path: OpenGL 4.3 and Metal GPU
  preparation project them as the CPU reference does, and the CPU fallback
  projects them with the CPU reference itself.
- Minimum Contribution applies to discs, on every path (see "How it fits
  this display").

This specifies how the display will draw 2D Gaussian splats (2DGS, Huang et
al., SIGGRAPH 2024) so that they match the reference renderer. It was written
from the reference source:

- [hbb1/2d-gaussian-splatting](https://github.com/hbb1/2d-gaussian-splatting)
  at `f3e3b9f` (2026-08-25): training, the PLY layout and the Python side of
  the renderer;
- its submodule `diff-surfel-rasterization` at `e0ed020` (2024-11-10):
  `cuda_rasterizer/forward.cu` and `auxiliary.h`, the forward pass.

Both are under the Gaussian-Splatting License (Inria), which allows
non-commercial research and evaluation use only. The implementation will be
written from the mathematics below. No code from those repositories will be
copied into this one.

## What the reference stores

The PLY has the vertex properties of a 3DGS file with one fewer scale:

```
x y z  nx ny nz  f_dc_0..2  f_rest_*  opacity  scale_0 scale_1  rot_0..3
```

- The activations are the same as for 3DGS: `exp` for the scales, `sigmoid`
  for the opacity, and a normalised `(w, x, y, z)` quaternion.
- `nx ny nz` are written as zeros.
- A loader can tell the two formats apart by counting the `scale_*`
  properties.

`GaussianSplats.msg` already fits this layout:

- `scales` holds 2 values per splat for `TYPE_2DGS`.
- The tangent vectors are the first two columns of the rotation matrix,
  scaled by `scales`.
- The disc normal is the third column.

## What the reference draws

Notation:

- `R` is the rotation from the quaternion, `c` the splat centre and
  `s0, s1` its scales.
- The tangent vectors are `t_u = s0 R[:,0]` and `t_v = s1 R[:,1]`.
- A point on the disc is `c + u t_u + v t_v`, so `(u, v)` is measured in
  standard deviations.

### Per splat

1. **Near culling.** A splat whose centre lies at view depth `<= 0.2` is
   dropped. This is a fixed constant.
2. **Mapping from disc to pixels.** The reference forms a 3x3 matrix with
   rows `T_u, T_v, T_w` such that for any `(u, v)`:

   ```
   (x_h, y_h, w_h) = (T_u . (u, v, 1),  T_v . (u, v, 1),  T_w . (u, v, 1))
   ```

   These are the homogeneous pixel coordinates of the disc point. The matrix
   is `[t_u, t_v, c]^T` multiplied by the world-to-clip matrix (rows x, y, w)
   and by the clip-to-pixel map. The pixel convention is
   `x_pix = (x_ndc + 1) W / 2 - 0.5`, so pixel centres fall on integers.
   `T_w . (u, v, 1)` is the view depth of the disc point.
3. **Bounding box.** The box is computed from the matrix with a cutoff of
   `k = 3` standard deviations. `TIGHTBBOX` is 0, so the opacity is not taken
   into account. With `t = (k^2, k^2, -1)`, `d = t . (T_w * T_w)` and
   `f = t / d`, where `*` is the element-wise product:

   ```
   centre      p   = (f . (T_u * T_w),  f . (T_v * T_w))
   half-extent h   = sqrt(max(p^2 - (f . (T_u * T_u), f . (T_v * T_v)), 1e-4))
   radius          = ceil(max(h.x, h.y, k * sqrt(2) / 2))
   ```

   If `d == 0` the splat is dropped. `p` is the centre of the box, not the
   projection of `c`. Under perspective the two differ slightly, and `p` is
   also the point the low-pass filter below is centred on.
4. **Colour, opacity and depth.**
   - The colour comes from the spherical harmonics, evaluated as for 3DGS:
     along the direction from the camera to `c`, plus 0.5, clamped below at
     0.
   - The opacity gets no antialiasing compensation; 2DGS has only one mode.
   - The draw order is the view depth of `c`, as for 3DGS.
   - Both faces of the disc are drawn. `DUAL_VISIABLE` only flips the normal
     for the auxiliary outputs, which the display does not need.

### Per pixel

The reference evaluates every pixel centre `(x, y)` of the 16x16 tiles that
the box touches, front to back:

```
k = x T_w - T_u
l = y T_w - T_v
q = k x l                      (cross product; skip the splat if q.z == 0)
(u, v) = (q.x / q.z, q.y / q.z)          the ray's intersection with the disc
rho3d  = u^2 + v^2
rho2d  = 2 |(x, y) - p|^2                 FilterInvSquare = 2
rho    = min(rho3d, rho2d)
depth  = u T_w.x + v T_w.y + T_w.z        skip if depth < 0.2
alpha  = min(0.99, opacity exp(-rho / 2)) skip if alpha < 1/255
```

Blending is front to back and stops once transmittance falls below 1e-4, as
in 3DGS.

The `min` with `rho2d` is a screen-space low-pass filter. Within about a
pixel of `p`, every disc is at least a Gaussian of variance 0.5 px². This
keeps a disc that is seen edge-on, or that is smaller than a pixel, from
vanishing. A trained scene relies on it, so leaving it out would leave holes.

The footprint is cut off at the edges of the tiles the box touches, not at
exactly 3 standard deviations. Like the 3DGS reference, the drawn footprint
therefore depends on where the splat falls on the tile grid.

## How it fits this display

**Unchanged.** These stages carry over as they are:

- culling against the bounding sphere of the larger scale, with the third
  scale stored as 0;
- the depth key, compaction, spherical-harmonic shading and the radix sort;
- draw orders, incremental preparation and Colour Refresh.

`SplatRecord` and `DrawnSplat` already have room for three scales.

**New: projection, instance and shaders.** Per splat, preparation builds the
matrix `T_u, T_v, T_w`, the filter centre `p` and a screen-aligned box. The
instance then carries:

- the box;
- the nine matrix values;
- `p`;
- the colour and opacity.

That is about 80 bytes per splat, against 48 today: about 190 MB more for a
scene the size of Garden.

The vertex shader (`gsplat_surfel.vert`, and `gsplat_surfel_vp` in
`gsplat.metal`) places the box's corners and hands the fragment shader each
fragment's position in the reference's pixel convention as an interpolated
value, so the render target's origin and Ogre's flip of render textures never
enter the formula. The fragment shader (`gsplat_surfel.frag`,
`gsplat_surfel_fp`) then runs the per-pixel formula. A box with a quad in
screen space, rather than the disc's own 3D quad, is what makes the low-pass
filter possible.

**Footprint.** The box covers both regions where `alpha >= 1/255` can hold:

- the disc's ellipse out to the visible radius
  `r = min(Sigma Radius, sqrt(2 ln(opacity * 255)))`, computed as in step 3
  with `k = r`;
- the filter's circle of radius `r / sqrt(2)` px around `p`, with `p` still
  computed with `k = 3` so that it matches the reference.

This draws every pixel the reference could, and none where alpha is below
the cutoff. It is the same rule the 3DGS path uses.

**Minimum Contribution.** A disc is left out when its opacity integrated
over its footprint, in fully opaque pixels, is below Minimum Contribution, as
a 3D splat is. Linearised at the disc's centre, its own Gaussian integrates
to `alpha 2 pi |det J|`, `J` being the Jacobian from `(u, v)` to pixels
there, and the filter's to `alpha 2 pi eps2d`. The display takes the larger,
so a disc seen edge-on keeps the filter's share rather than counting as
nothing. `surfelContribution()` in `splat_view.hpp` is the reference.
On Garden 2DGS on Shannon's RTX 4090, 0.25 leaves no visible holes but gains
nothing either: about 950 fps still and 670 to 730 orbiting, with or without
it, since blending is not what limits that scene there.

**Backends:**

1. A CPU reference in `splat_view.hpp`.
2. OpenGL 4.3 GPU preparation, checked by `verify_gl_preparation` on Shannon.
3. Metal GPU preparation, checked by `verify_gpu_preparation`.
4. The CPU fallback. Unlike 3D splats, which it hands to the vertex program
   as an index into a data texture, it projects each visible disc with
   `projectSurfel()` and uploads the same `ProjectedSurfel` stream GPU
   preparation writes. The same material draws both, and the box is solved
   once per disc rather than at each corner.

## Decisions

Settled 2026-11-29.

1. **`eps2d` for 2DGS is the filter's variance in px²**, with 0.5 as the
   reference value. `GaussianSplats.msg` says so. Its default is still the
   3DGS value, 0.3, so 2DGS data must set it; `publish_gaussian_ply.py` sets
   0.5. Only the comments changed; no field was added.
2. **`RASTERIZE_MODE_ANTIALIASED` with `TYPE_2DGS` is an error**, since the
   reference has no antialiased mode. The message says so.
3. **The near distance is the RViz camera's near clip distance**, not the
   reference's fixed 0.2. It applies both to culling centres and to the
   per-pixel depth test. Under an orthographic camera `T_w` gives no depth, so
   the per-pixel test is skipped there.

Two further departures from the reference concern only footprints the
reference itself gets wrong:

- The box reaches as far as alpha can, out to Sigma Radius, instead of to
  three standard deviations rounded out to 16-pixel tiles.
- A disc whose ellipse reaches the plane through the camera is drawn over
  the whole viewport. The reference collapses that box to almost nothing.

## Verification

`tools/render_2dgs_reference.py` renders a synthetic scene with the
reference's own CUDA rasteriser, which it imports rather than copies. The
scene has 400 random discs plus discs seen edge-on, nearly edge-on and
smaller than a pixel, under a tilted camera. `tools/compare_2dgs_reference.cpp`
renders the same scene through `splat_view.hpp`, converting the camera to
Ogre's conventions (y up, looking down -z).

On Shannon (RTX 4090), evaluating each disc over the tiles the reference
visits:

- For seeds 1-4 the same discs are drawn.
- No colour channel of the 518,400 differs by more than 1/255. The largest
  difference is 2e-4 to 3.5e-3, from floating-point order.

Negative controls show the comparison can fail:

| Run | Channels off by more than 1/255 | Largest difference |
| --- | ---: | ---: |
| Filter variance 0.3 instead of 0.5 | 3,695 | 0.14 |
| No filter | 3,897 | 0.46 |

With the display's own boxes, at most 0.011 and below 0.13% of channels
differ. These are the faint edges of large discs beyond where the reference
cuts them off at tile edges.

### OpenGL 4.3 against the CPU reference

`verify_gl_preparation` compares every disc OpenGL 4.3 prepares with
`projectSurfel()`:

- the transform, filter centre, box, depth and colour;
- `surfelAlpha()` from both, on a 5x5 grid over the box.

Its 2DGS scenes are random discs plus six special discs: one seen edge-on,
one nearly edge-on, two smaller than a pixel, one face-on close up, and one
crossing the plane through the camera. They run full, with a narrower view,
incrementally, with Colour Refresh, without the filter, with Minimum
Contribution 20, under an orthographic camera and without culling.
The full run adds a scene of Garden's size, 2,500,261 discs.

On Shannon all 57 checks of the full run pass, 3DGS ones included. Moving
the pixel centres half a pixel in the shader, as a negative control, fails 23
checks.

Two tolerances follow from float arithmetic rather than from the code:

- **Nearly edge-on discs.** There the two planes whose crossing is the
  pixel's ray meet the disc in almost the same line, and `(u, v)` moves by
  percent when `T` is rounded once differently. One disc had `rho` 5.74 and
  6.11 from transforms a last digit apart. The verifier skips alpha samples
  where the sine between those lines is below 1e-3 and reports how many it
  skipped: 563 of about 24 million on the Garden-sized scene. The reference
  rasteriser is as sensitive there.
- **Boxes reaching far off screen.** Each box edge is the conic's centre
  plus or minus its half-extent. For a disc that nearly reaches the plane
  through the camera, both can be millions of pixels. One box reached from
  -2.7e6 px to 65 px, and its near edge was rounded to 1/8 px. The box
  tolerance grows by 1e-6 of the box's largest coordinate.

At Garden's size, with 953,334 discs visible, a full preparation takes
3.2 ms on the RTX 4090. An incremental frame takes 0.8 ms on the GPU.

### Metal against the CPU reference

`verify_gpu_preparation` runs the same 2DGS scenes through Metal. On an
Apple M3 all 57 checks of the full run pass, and the same half-pixel error
fails 23. At Garden's size a full preparation takes 11.1 ms on the GPU, and
an incremental frame 4.1 ms.

### In RViz

The trained Garden model (see "Test data") was published with
`publish_gaussian_ply.py --align-ground --latch` and drawn in RViz on Shannon
at 1920x1040. It shows no holes or seams. It ran at about 940 fps with the
camera still and 660-730 fps orbiting, with the GPU about half busy. The 3DGS
model of the same scene, with 5.8 million splats, runs at 250-290 fps
orbiting.

It draws the same on the Mac through Metal, at RViz's 60 fps cap.

With GPU preparation disabled (`GSPLAT_DISABLE_GPU_PREPARATION=1`), the CPU
fallback draws the same image on both. Against the GPU path's image from the
same view, 17 of 2.9 million pixels on the Mac and 6 of 1.2 million on
Shannon differ by more than 2/255, and none by more than 9/255. Orbiting on
the CPU fallback runs at 12-14 fps on Shannon, since every frame culls,
shades, sorts and projects all 2.5 million discs on the CPU.

## Test data

- Shannon's `/lab/Lu/Dataset/360_v2.zip` holds the Mip-NeRF 360 images.
  Garden's `images_4` and `sparse` are extracted to
  `~/gsplat-2dgs/data/garden`.
- The scene is trained with the reference's own settings for outdoor
  Mip-NeRF 360 scenes:

  ```
  train.py -s data/garden -i images_4 --eval
  ```

  These are the settings the 3DGS Garden model was trained with.
- Training took 19 minutes on the RTX 4090 and gave 2,500,261 splats, at
  `~/gsplat-2dgs/output/garden/point_cloud/iteration_30000/point_cloud.ply`.
  The model stays on Shannon and is not added to this repository.
