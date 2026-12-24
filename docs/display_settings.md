# Display settings

What the settings of `GaussianSplatting` and `GaussianSplattingChunks` do beyond
their help text in RViz, with what was measured for them. "M3" is a MacBook Air
with an Apple M3; Garden is the full scene of 5.8 million splats.

Settings that do nothing for the splats shown are hidden, and keep their value:
the HDR group while the colors are sRGB, Upscaling without the Metal render
system or in the iOS Simulator, which has no MetalFX, and Color Precision where
the colors need 16 bits (see [below](#color-precision)). HDR Output is only in
builds for an RViz that can give its window extended range.

Smooth Camera Motion, Update Colors and, for 3D splats, Skip Faint Splats need
GPU preparation, and do nothing on the CPU path.

## Render Scale

The resolution the splats are drawn at, relative to the window. The fill cost
goes with its square, so 0.5 costs a quarter of the fragments, but not the cost
of the geometry, which on the M3 is the larger one at a training camera (see the
[README](../README.md#performance)). Every other display stays sharp. At 1 the
splats are composited pixel for pixel, and nothing is lost.

Below 1 the depth that other displays occlude the splats with is as coarse as
the splats.

**Upscaling.** MetalFX is Apple's spatial upscaler. It keeps edges and fine
detail sharper than a bilinear filter, for about 1.5 ms a frame on the M3
enlarging to 2876x1524. Linear colors are enlarged bilinearly, since MetalFX is
set up for encoded ones.

## Training Focal Length

See [`render_scale.md`](render_scale.md).

## HDR

These apply to splats whose `color_encoding` is PQ, HLG or linear.

**Exposure.** At 0 the message's reference white is shown as the window's white.
Lower it to see into highlights, raise it to see into shadows.

**Tone Mapping.** Smooth leaves light below 80% of the window's maximum alone,
and rolls off what is above it, fading bright colors towards white. Clip cuts
each channel off at the maximum.

**HDR Output.** Switches the window to extended dynamic range while HDR splats
are shown. How much brighter than white they get depends on the screen, and falls
as its brightness is turned up. Without it, or on a screen that cannot, they are
tone mapped to white.

## Splat Cutoff

The extent of the quad drawn for a splat, in standard deviations. The fill cost
goes with its square. 3 matches the reference rasterizer; 2.5 cuts the Gaussian
off at 4% of its peak; 2 at 13%, for 2.25 times fewer fragments than 3.

## Skip Unseen Splats

Leaves out splats whose conservative 3D extent is wholly outside the view, which
also leaves fewer to sort each time the camera moves.

**Skip Small Splats.** The limit is on a conservative estimate of the visible
radius. Values around 0.5 to 1 take away distant detail and overdraw in large
scenes.

**Skip Faint Splats.** Leaves out splats whose whole footprint adds up to less
than this many fully opaque pixels: opacity integrated over the projected
Gaussian, ignoring what covers it. It is checked every frame against the current
projection. Many splats of a trained scene are faint and a few pixels across. On
Garden at 2940x1905 the M3 drew the splats about 10% faster at 0.1, with 1% of
pixels more than two steps off, and about 18% faster at 0.25, with 4%. Higher
values thin fine detail and darken the image slightly. Close views gain little,
since their cost is in large splats. More in
[`gpu_sorting_plan.md`](gpu_sorting_plan.md).

## Smooth Camera Motion

While the camera moves, every frame is drawn from the last complete draw order,
projected for the current camera, and the next order is built over five frames:
culling, each half of the color, and each half of the depth sort. The order lags
the camera by four to eight frames. Splats just beyond the edge of the view are
kept, so that turning does not uncover gaps, and the first frame the camera
stands still is prepared exactly. On Garden, preparation fell from 27-29 ms to at
most 10 ms a frame on the M3, and from 5.9 ms to at most 2.5 ms on an RTX 4090,
without updating colors.

**Update Colors.** How the view-dependent color of the splats follows the camera
meanwhile.

- *Every Frame* evaluates the spherical harmonics of every visible splat again
  for each frame. On the M3 with Garden that costs about as much as the color
  step of a build.
- *Every Other Frame* does half of the splats in one frame and the other half in
  the next, so a color is at most a frame old, for half the cost.
- *After Sorting* keeps the colors an order was built with. They lag with the
  order and change in a step when a new one takes over, most visibly on specular
  highlights.

## Antialiasing

Multisampling for the target the splats are drawn into. It changes nothing
inside a splat or at its soft edge, which is not a geometric one. It smooths the
boundary where another display, such as a robot model, a marker or the grid,
occludes the splats, which is otherwise as jagged as the target's pixels. It
multiplies the fill cost of the splats by about the number of samples.

## Color Precision

A pixel blends dozens of splats. An 8-bit target rounds after each of them, so
layers too faint to move the value by half a step are lost, and highlights
brighter than white are clipped before the splats in front dim them, where the
reference rasterizer clips once at the end. 16-bit (half float) keeps both. On
Garden it matches float accumulation to within 0.01% of pixels, against 1-40% of
pixels more than two steps off at 8 bits.

It doubles the memory of the target. Apple GPUs blend in tile memory, and it
measured no slower on the M3; on an RTX 4090 it added 0.3-2.7 ms a frame.

Colors that are not sRGB with BT.709 primaries are converted after blending,
which 8 bits are too few for, so they are always blended at 16.

## Idle Update Interval

While the camera, the splats and the settings stay as they are, the image of the
splats is used again rather than drawn again. That leaves the GPU nearly idle,
and keeps a fanless machine from throttling. Any change draws it again in the
same frame. Other displays moving in front of or behind the splats cannot be
detected, so what they cover is only brought up to date at this interval.

## Drawing offscreen

The splats are drawn into a target of their own, which is composited over the
scene. RViz sets its window up for 4x MSAA, which costs four samples per fragment
and does nothing for a Gaussian, which has no geometric edge; without it the
target measured about three times faster than the window. The other displays are
still drawn into the window with its MSAA. They are drawn into the target once
beforehand too, to lay down depth, so that they occlude the splats as they would
in the window.

This was a setting, Offscreen Rendering, until December 2026. It is always on
now, because Render Scale, Antialiasing, Color Precision and Idle Update
Interval depend on it. If the composite's material does not load, the splats are
drawn into the window, with an error in the status.
`GSPLAT_DIRECT_RENDERING` asks for that, to compare the two or to trace a
problem, and has no effect while colors have to be converted or the window has
extended range.

## Older configurations

Files saved before the settings were renamed and regrouped load with their
values. A file with a value under both names uses the new one. Saving writes the
new names only.

| Now | Before December 2026 |
| --- | --- |
| Render Scale | Offscreen Rendering / Render Scale |
| Render Scale / Upscaling | Offscreen Rendering / Upscaling |
| HDR / Exposure, Tone Mapping, HDR Output | Exposure, Tone Mapping, HDR Output |
| Tone Mapping: Smooth | Shoulder |
| Advanced / Splat Cutoff | Sigma Radius |
| Advanced / Skip Unseen Splats | Visibility Culling |
| ↳ Skip Small Splats | Minimum Screen Radius |
| ↳ Skip Faint Splats | Minimum Contribution |
| Advanced / Smooth Camera Motion | Incremental Preparation |
| ↳ Update Colors | Colour Refresh |
| Update Colors: Every Frame, Every Other Frame, After Sorting | Every frame, Half per frame, Off |
| Advanced / Antialiasing | Offscreen Rendering / Antialiasing |
| Advanced / Color Precision: 8-bit, 16-bit | Offscreen Rendering / Precision: 8-bit, Half float |
| Advanced / Idle Update Interval | Offscreen Rendering / Static Refresh Interval |
