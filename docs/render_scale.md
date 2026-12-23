# Drawing splats at another resolution than they were trained at

The display's `Training Focal Length` property, what it corrects, what it
cannot, and the measurements behind it (2026-12-24).

## When to set it

| Model | Advice |
|---|---|
| Trained antialiased | Fine without. Set it when the window has finer pixels than the training images: it gains 1 to 3 dB there. Publish it with `--rasterize-mode antialiased`, or it is drawn as a classic one |
| Classic 3DGS | At 0 it looks as in other viewers. Set it when the picture looks thin and dark (finer pixels) or smeared and heavy (coarser pixels, often a window smaller than the training images) |
| Mip-Splatting | Leave it at 0; it gains little and softens the picture |

The value is `fy` for the images **as they were trained on**:

    Training Focal Length = fy * training image height / height fy was given for

- COLMAP gives `fy` and the height in `cameras.txt` (or `cameras.bin`), for the
  images COLMAP was run on. Trained on images shrunk to a quarter, divide by 4.
- The 3DGS reference writes `cameras.json` beside the model, with an `fy` and
  the `height` it was given for, which can be the original photograph's: the
  pretrained Garden has 3852.4 for 3361 pixels and was trained at 840, so its
  value is 3852.4 * 840 / 3361 = 962.8.
- The reference shrinks images by `-r`, and on its own when they are wider than
  1600 pixels.

The property is saved in the `.rviz` file with the display, so it is entered
once per scene; it has to be changed when the display's topic brings another.

## What goes wrong

Training widens every projected splat by a fixed variance, `eps2d` (0.3 px² in
the reference rasteriser), measured in *training* pixels, and fits the splats
with that widening in place. The display adds the same number in *its own*
pixels. With `s` the display's focal length over the training one:

- **Finer pixels (`s > 1`)**, which a high-density screen or a zoomed-in view
  gives: the filter is `s²` times too small. Splats fitted to be thinner than a
  training pixel are drawn as thin as they are stored, so surfaces break into
  needles, lines into dots, and the picture darkens.
- **Coarser pixels (`s < 1`)**: the filter is too large. In the classic mode it
  widens splats without lowering their opacity, so they grow over each other.
  The antialiased mode compensates and does not have this problem.

## What the property does

It takes the focal length of the training images in their own pixels: `fy` of
COLMAP's cameras or of `cameras.json`, divided by the factor the images were
shrunk by. Then, for a splat with the projected covariance `Σ`:

    t      = eps2d · s²                 the training filter in these pixels
    eps    = max(eps2d, t)              the filter to draw with
    fitted = t (classic), 0 (antialiased)
    alpha *= sqrt(det(Σ + fitted) / det(Σ + eps))     where fitted < eps

At `s = 1`, and with the property at 0, this is exactly what was drawn before.
`trainedFilter()` in `splat_view.hpp` computes the two numbers; the CPU path and
all shaders share them. The focal length is that of the raster target, so with
`Render Scale` below 1 the filter follows the smaller target.

## Measurements

Through the plug-in itself, on Metal, with models trained on images shrunk to a
quarter and scored on 12 held-out views against the real photographs at each
resolution. PSNR in dB:

| Model | Scale | As before | With the property | Render Scale 1/s, MetalFX |
|---|---|---|---|---|
| Garden, classic | 0.5 | 23.53 | 27.88 | |
| | 1 | 30.02 | 30.02 | |
| | 2 | 21.10 | 26.17 | 24.89 |
| | 4 | 17.28 | 23.77 | 23.00 |
| Garden, antialiased | 0.5 | 28.88 | 28.88 | |
| | 1 | 30.07 | 30.07 | |
| | 2 | 24.50 | 26.10 | 24.97 |
| | 4 | 21.13 | 23.72 | 23.03 |
| Garden, Mip-Splatting | 0.5 | 28.68 | 28.68 | |
| | 1 | 29.52 | 29.52 | |
| | 2 | 25.15 | 25.64 | |
| | 4 | 22.63 | 23.41 | |
| MatrixCity block, classic | 0.5 | 23.48 | 26.26 | |
| | 1 | 27.17 | 27.17 | |
| | 2 | 23.26 | 25.99 | 25.26 |
| | 4 | 20.61 | 25.21 | 24.69 |
| MatrixCity block, antialiased | 0.5 | 26.60 | 26.60 | |
| | 1 | 27.30 | 27.30 | |
| | 2 | 25.01 | 26.04 | 25.37 |
| | 4 | 23.19 | 25.24 | 24.76 |
| MatrixCity block, Mip-Splatting | 0.5 | 26.39 | 26.39 | |
| | 1 | 26.81 | 26.81 | |
| | 2 | 25.27 | 25.55 | |
| | 4 | 24.27 | 24.80 | |

SSIM agrees except where the model was already smooth: on the Mip-Splatting
models it falls (Garden 0.762 to 0.734 at scale 2 and 0.581 to 0.537 at 4,
MatrixCity 0.820 to 0.811 and 0.770 to 0.766) while PSNR rises, and on Garden's
antialiased model it hardly moves. Those already have a filter of their own, and
the property is of little use to them.

A quarter-size training set shows the problem at its worst. The pretrained
Garden, trained at 1297 x 840 and drawn at twice that, has no photograph to be
scored against; shrunk back it goes from 22.91 to 26.01 dB (25.89 when rendered
at the training resolution). By eye the unfiltered picture is darker and
crisper, the filtered one has the training images' brightness and softness.

The other direction matters as much in RViz, where a window is often smaller
than the photographs a model was trained on. The same scenes trained on the
full-size photographs, in the classic mode, scale counted from the full size:

| Model | Scale | As before | With the property |
|---|---|---|---|
| Garden | 1/8 | 17.61 | 25.87 |
| | 1/4 | 19.72 | 27.15 |
| | 1/2 | 23.38 | 27.57 |
| | 1 | 26.72 | 26.72 |
| MatrixCity block | 1/8 | 20.35 | 24.94 |
| | 1/4 | 22.48 | 25.71 |
| | 1/2 | 25.22 | 26.58 |
| | 1 | 26.57 | 26.57 |

### What rendering can and cannot give back

Shrinking the render back to the training resolution leaves only the error of
splats drawn too thin. For the classic Garden model that score is 22.44 dB at
scale 2 and 18.71 at 4 as before, and 29.84 and 29.74 with the property,
against 30.02 when rendered at the training resolution: this part is repaired
almost completely.

What remains is detail the training images never had. Enlarging the *real*
quarter-size photograph scores 27.03 dB at scale 2 and 24.23 at 4 on Garden
(31.98 and 29.88 on MatrixCity), which bounds what a picture without added
detail can reach. The filtered render has the training images' sharpness and no
more: it looks soft beside a photograph. Only training on larger images helps
there: at the full size, the Garden model trained on full-size photographs
scores 26.72 dB, the one trained on quarter-size ones 23.77 with the property
and 17.28 without.

### Other approaches tried

- **Drawing at the training resolution and enlarging** (`Render Scale` with
  MetalFX) avoids the needles too and is cheaper at large windows, but scored
  0.4 to 1.3 dB lower than the filter, and MetalFX is Metal only.
- **Widening each splat in 3D** by the training filter of its nearest training
  camera, as Mip-Splatting's 3D filter does, needs no focal length at display
  time and would also cover a camera closer than any training one. Applied to
  models not trained with it, it came within about 0.5 dB of the screen filter
  at scales 2 and 4 on the classic models, but cost 0.1 to 2.6 dB at the
  training resolution, and it does not work on the antialiased model (24.52 to
  19.97 dB at scale 2). It belongs in training.

## Decisions

Made by the package's owner on 2026-12-24, after seeing the comparisons:

- The filter went into `master` as a display property.
- **No training focal length in the message for now.** It would save entering
  the value by hand, but changes the message for every publisher, subscriber
  and recorded bag. It can be reconsidered when the message has to change for
  another reason.
- **Off by default.** At 0 the display uses the fixed 0.3 px², as other viewers
  do.

## Limits

- One focal length for the whole message. Images of several cameras or sizes
  have no single right value; the most common one is a reasonable choice.
- Moving the camera closer than the training cameras magnifies splats just as
  finer pixels do, but the focal length does not change, so this is not
  corrected.
- No effect in an orthographic view.
- 2D Gaussian splats get the wider filter for finer pixels, but no opacity
  correction for coarser ones.
- The filter makes splats cover more pixels: on the 5.8 M splat Garden, 2 to 12 %
  more frame time at 2592 x 1680 on an M3, and none measurable at 648 x 420.
