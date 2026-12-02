# Streaming from feed-forward models

Status (2026-11-29): measured with a synthetic stream, and with ReSplat
streaming a posed sequence into RViz on Shannon (see "ReSplat, measured").

A feed-forward model (pixelSplat, MVSplat, DepthSplat, ReSplat, Depth Anything
3's Gaussian head, ...) turns a few posed images into Gaussians in one forward
pass, in tens to hundreds of milliseconds, so a robot can publish a fresh
reconstruction many times a second. This page measures how often the display
can take such a stream, and how late each reconstruction appears.

## How it was measured

`tools/stream_synthetic_splats.py` publishes messages shaped like a pixel-aligned
model's output: one Gaussian per input pixel, V views of H x W pixels, SH
degree 2 as DepthSplat has it, 152 bytes a splat. Every message is a new
surface and is stamped just before it is published. `--probe` subscribes
instead and reports the time from `header.stamp` to its callback.

The display reports the same stream as the "Message timing" status, and
`GSPLAT_TIMING_LOG=<file.csv>` writes a row per message:

- `arrival_ms`: `header.stamp` to `processMessage()`. This covers the
  transport, deserialization, and the wait for RViz's executor, which runs
  between frames on the render thread.
- `processing_ms`: `processMessage()` itself, also on the render thread.
  That is validation, record packing, and the upload to GPU preparation.
- `drawn_ms`: `header.stamp` to the end of encoding the first frame that
  draws the message. GPU completion is not included.
- A message replaced before any frame drew it is logged with `drawn_ms` -1.

Each setting ran for 8 s, on one machine, with the default Fast DDS
configuration. The subscription was Reliable, Keep Last 1, Volatile.

## Results

Mac (M3, Metal, Jazzy, 60 fps cap):

| splats | MB | sent/s | drawn/s | arrival p50/p95 ms | processing p50 ms | drawn p50/p95 ms |
|---|---|---|---|---|---|---|
| 2x256x256 | 19.9 | 9.4 | 10.1 | 21 / 42 | 1.8 | 35 / 56 |
| 2x256x256 | 19.9 | 26.8 | 25.4 | 22 / 35 | 1.7 | 37 / 48 |
| 2x256x448 | 34.9 | 9.2 | 10.0 | 39 / 60 | 2.5 | 53 / 73 |
| 2x256x448 | 34.9 | 18.2 | 16.1 | 39 / 53 | 2.3 | 54 / 67 |
| 6x256x448 | 104.6 | 5.0 | 5.0 | 110 / 127 | 5.4 | 120 / 137 |
| 6x256x448 | 104.6 | 9.1 | 3.9 | 99 / 112 | 6.1 | 111 / 123 |

Shannon (RTX 4090, OpenGL 4.3, Humble, uncapped):

| splats | MB | sent/s | drawn/s | arrival p50/p95 ms | processing p50 ms | drawn p50/p95 ms | RViz fps |
|---|---|---|---|---|---|---|---|
| idle | | | | | | | 997 |
| 2x256x256 | 19.9 | 9.4 | 10.0 | 15 / 68 | 7.9 | 23 / 76 | 836 |
| 2x256x256 | 19.9 | 26.8 | 30.0 | 8 / 17 | 7.9 | 16 / 25 | 582 |
| 2x256x448 | 34.9 | 9.1 | 9.9 | 13 / 63 | 13.7 | 27 / 83 | 761 |
| 2x256x448 | 34.9 | 17.9 | 19.8 | 14 / 20 | 13.7 | 28 / 34 | 523 |
| 6x256x448 | 104.6 | 5.1 | 5.1 | 73 / 114 | 41.5 | 116 / 159 | 575 |
| 6x256x448 | 104.6 | 9.2 | 9.5 | 102 / 123 | 42.0 | 146 / 168 | 261 |
| 6x448x768 | 313.8 | 2.0 | 2.0 | 214 / 362 | 139.5 | 359 / 548 | 492 |

"sent/s" undercounts by about a message per second: the publisher's last
partial second is not reported.

The Python probe, which deserializes into Python, measured stamp-to-callback
medians as follows:

| Machine | 20 MB | 35 MB | 105 MB | 314 MB |
|---|---|---|---|---|
| Shannon | 27 ms | 39 ms | 128 ms | 370 ms |
| Mac | 12 ms | 25 ms | 100 ms | |

On the Mac the probe received 8 to 9 of the 10 105 MB messages each second.

## What this says

- **Up to about 35 MB a message, the display keeps up locally at 20 to 30
  updates a second.** Each update appears about 25 to 55 ms after it was
  published. A model's inference time, typically 50 to 150 ms, is the larger
  part of the end-to-end delay.
- **Most of the delay is the transport, not the display.** On the same
  machine, Fast DDS carries roughly 1 GB/s, about 1 ms a megabyte.
  - Processing on Metal costs 2 to 6 ms whatever the size.
  - On OpenGL, processing grows at about 0.4 ms a megabyte: 8 ms at 20 MB,
    42 ms at 105 MB, 140 ms at 314 MB. It runs on the render thread, and so
    does deserialization, so large messages cost frames: 997 fps idle falls
    to 261 at 105 MB x 10 Hz. That figure is an average, so the hitches
    themselves are longer than it suggests.
- **Across a network it does not fit without making messages smaller.** At
  10 Hz:

  | Message | Per second | Fits |
  |---|---|---|
  | 2 x 256 x 448 at SH degree 2 (35 MB) | 2.8 Gbit/s | not gigabit Ethernet, much less Wi-Fi |
  | Same, SH degree 0 (13 MB) | 1.0 Gbit/s | |
  | Same, half-precision floats (6 MB) | 0.5 Gbit/s | |
  | 16x fewer Gaussians, as ReSplat predicts (3.4 MB at SH degree 3) | 0.27 Gbit/s | |

  These are computed from the message sizes, not measured.

## Does the message need incremental updates?

It depends on what the model does with its output from one inference to the
next. None of the cases needs a change for a first test with one model.

1. **A fresh reconstruction each inference** (pixelSplat, MVSplat, DepthSplat,
   Depth Anything 3).
   - The Gaussians are tied to pixels of the current input views. Nothing
     about them survives into the next inference, so there is nothing for a
     delta to refer to; a delta would be as large as the message.
   - The message needs no change. What helps is making messages smaller:
     lower SH degree, dropping near-transparent Gaussians, half-precision.
   - Dropping Gaussians makes the count vary, and the display then
     reallocates on every message (`allocateMesh` on any count change). It
     should keep a capacity and grow it instead. That is a display change,
     not a message change.
2. **Refinement of the same Gaussians** (ReSplat's recurrent steps).
   - The count and identity stay fixed while parameters change. Each step is
     a whole message today.
   - A partial update would need per-field or per-range writes, but the
     refined parameters (positions, scales, colours) all change on every
     step. Streaming whole messages is the honest baseline.
3. **Accumulation over time** (a sliding window of keyframes, or streaming
   reconstructions with a spatial cache).
   - New keyframes add Gaussians and old ones are retired. Here chunks pay
     off: an update carries one keyframe's Gaussians instead of the whole
     window.
   - This does need a message change: a chunk id and an operation (replace
     chunk, remove chunk, clear), either as fields of `GaussianSplats` or as
     a wrapper message.
   - The display would need a chunk-to-range allocator over its GPU buffers,
     with culling and sorting over every chunk.

`chunked_splat_streaming.md` designs that change for a map streamed across a
network: one message per chunk, grouped into revisions.
`splat_compression.md` specifies the compression, at 27 to 29 bytes per
Gaussian. A transport plugin carries it for both messages, so a feed-forward
model's `GaussianSplats` can reach a remote viewer compressed without
chunks.

## Which model

All were checked at their repositories on 2026-11-29.

| Model | Code / weights licence | Input | Gaussians | SH | Rasteriser | Fits the message |
|---|---|---|---|---|---|---|
| **ReSplat** (cvg/resplat, ECCV 2026) | MIT / MIT | posed, 2 to 32 views | 16x fewer than pixels | 3 | gsplat, antialiased, eps2d 0.1 | as is (`RASTERIZE_MODE_ANTIALIASED`, eps2d 0.1) |
| DepthSplat (cvg/depthsplat, CVPR 2025) | MIT / MIT | posed, 2 to 12 views | one per pixel | 2 | Inria-derived fork, classic | as is; per-camera rotations composed with the camera-to-world rotation |
| MVSplat (donydchen/mvsplat) | MIT / MIT | posed, 2 views | one per pixel | 4 | Inria-derived fork | needs SH truncated to degree 3 |
| AnySplat (InternRobotics/AnySplat) | MIT / weights distilled from VGGT | unposed | voxelised, varies | 4 | gsplat | SH truncation, own scale and frame |
| Depth Anything 3 (ByteDance-Seed) | Apache-2.0 / CC BY-NC 4.0 for every Gaussian-capable checkpoint | unposed or posed | one per pixel | | gsplat | non-commercial weights, 1.1B+ parameters |

The recommendation is ReSplat, with DepthSplat as the per-pixel comparison.

- A robot has posed cameras: tf gives the extrinsics and CameraInfo the
  intrinsics. A posed model's output then lands in a ROS frame at the poses'
  scale. A pose-free model's output is in a frame and scale of its own.
- ReSplat's output fits the message exactly: degree 3 SH, and gsplat's
  antialiased mode with eps2d 0.1.
- It predicts 16x fewer Gaussians than one per pixel, which is what makes a
  network stream plausible.
- It depends on gsplat (Apache-2.0) rather than a fork of the Inria
  rasteriser.
- Its recurrent refinement is a natural test of fast successive updates.
- DepthSplat is the stress case for size: one Gaussian per pixel.
- Training data: both models were trained on RealEstate10K and/or DL3DV.
  DL3DV's own terms restrict commercial use, which may matter for weights
  trained on it even though the weights are MIT-licensed.

## ReSplat, measured

`tools/resplat_stream.py` runs ReSplat, imported at run time from a checkout
of cvg/resplat, over a window sliding along a COLMAP sequence. Each step
publishes the reconstruction and a transform stamped with it.

**Setup**
- Model: the small 8-view model (`resplat-small-dl3dv-256x448-view8`).
- Scene: ReSplat's DL3DV demo (357 frames). The frames are decoded up front,
  as a camera would deliver them in memory.
- Views: 8, spread over 60 frames; the window advances 3 frames a step.
- Resolution: 192 x 448. The 954 x 537 frames are scaled to 448 wide and
  rounded down to multiples of 64.

**What is published**
- Each message holds 43,008 Gaussians (8 x 192 x 448 / 16) at SH degree 3,
  10.2 MB.
- The Gaussians are what ReSplat's gsplat decoder draws: world covariances,
  decomposed into scales and a rotation; harmonics unrotated (`no_rotate_sh`);
  `RASTERIZE_MODE_ANTIALIASED`, eps2d 0.1. The decomposition reproduces the
  covariances to 6e-4 relative.
- They are published in the middle context camera's frame. The transform
  with the same stamp places that frame in the COLMAP world, so the harmonics
  never need rotating.

**Timing.** Every message was drawn, none dropped, in all three runs.

| | refinement steps | rate | encoder | refinement | convert + message + publish | display: stamp to drawn, p50 / p95 | images to drawn |
|---|---|---|---|---|---|---|---|
| headless | 4 | 5.9 Hz | 60 ms | 103 ms | 4 ms | | |
| with RViz | 4 | 4.8 Hz | 72 ms | 129 ms | 4 ms | 6 / 21 ms | about 215 ms |
| with RViz | 0 | 12.3 Hz | 72 ms | | 4 ms | 18 / 37 ms | about 100 ms |

- RViz's processing took 1.4 ms per message.
- RViz drew at about 500 fps meanwhile; its frame rate was uncapped.

**Findings**
- At this size the display and the transport are a few percent of the
  end-to-end delay. The model is the rest.
- On one GPU, RViz competes with the model. Uncapped, RViz slowed the
  encoder by a fifth and refinement by a quarter. Capping RViz's frame rate
  is the first thing to try when both share a GPU.
- Without refinement the rate more than doubles. The images do not show
  what that costs in quality: the screenshots of the two runs were taken at
  different points of the sequence. That needs the same window rendered both
  ways.
- The 10 MB a message is the compact model's: 16x fewer Gaussians than
  pixels. At 4.8 Hz that is 49 MB/s, still too much for Wi-Fi, but within
  reach of gigabit Ethernet. At SH degree 0 it would be 2.4 MB a message.

## ReSplat on Garden

How well does ReSplat do outside its training data? This runs the same small
8-view model on Mip-NeRF 360's Garden. Garden was captured inward-facing,
circling a table, and is mostly foliage, grass and paving: unlike DL3DV's
walk-through videos.

**Setup**
- `images_4`, 1297 x 840, PINHOLE cameras.
- Reconstructed at 256 x 448, except where noted. ReSplat's own
  `infer_colmap.py` chose the 8 views by farthest-point sampling.
- Scored on every other frame in the range, at the same resolution.

| context | frames | refinement | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|
| arc of 40 frames (about 78 degrees) | 0-39 | 4 | 20.08 | 0.505 | 0.375 |
| arc of 40 frames | 60-99 | 4 | 21.83 | 0.545 | 0.354 |
| arc of 40 frames | 120-159 | 4 | 21.73 | 0.501 | 0.376 |
| arc of 40 frames | 0-39 | 0 | 19.62 | 0.488 | 0.392 |
| 8 views spread over 60 frames (about 117 degrees) | 0-59 | 4 | 19.88 | 0.486 | 0.390 |
| arc, at 576 x 960 | 0-39 | 4 | 17.73 | 0.314 | 0.558 |

For comparison, on its own DL3DV demo scene the same model reached PSNR 26.6,
SSIM 0.891, LPIPS 0.107, at 192 x 448.

**What the images show**
- The layout is right: the table, the pot and the garden around them are in
  place and in proportion.
- Fine texture is gone: grass, leaves and the joints between paving stones.
  Parts that few context views saw are smeared.
- Away from the input cameras, depth errors show as streaks, and as a table
  drawn nearer and larger than the trained model draws it from the same
  viewpoint.
- At 960 wide, double the resolution it was trained at, the small model
  ghosts and blurs.
- Refinement is worth 0.5 dB and 0.017 LPIPS on the first arc, for 105 ms on
  Shannon.

**Comparison with a trained model.** The trained 2DGS model, optimised for
30,000 iterations over every view, is far sharper. Seen from the same RViz
viewpoint, its paving joints, leaves and the pot are all crisp. It was not
scored on the same frames: its training views include them.

**More views.** `infer_colmap.py` only uses frames
`[start_frame, start_frame + frame_distance)`, and `frame_distance` defaults
to 60. The runs above without an explicit range therefore saw frames 0-59
only. Over all 185 frames, with the same small model, the views chosen by
farthest-point sampling and the rest scored:

| views | refinement | Gaussians | peak GPU memory | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|---|
| 8 | 4 | 57,344 | 7.9 GB | 19.71 | 0.384 | 0.464 |
| 16 | 4 | 114,688 | 11.8 GB | 21.97 | 0.559 | 0.318 |
| 32 | 4 | 229,376 | 18.0 GB | 22.71 | 0.670 | 0.232 |
| 32 | 0 | 229,376 | 17.9 GB | 21.88 | 0.618 | 0.282 |
| 40 | 0 | 286,720 | 21.9 GB | 21.84 | 0.621 | 0.282 |
| 40 | 4 | | out of memory in refinement | | | |
| 48 | | | out of memory in the encoder | | | |

- The model takes any number of views. On a 24 GB RTX 4090, at 256 x 448,
  the limit is memory. The encoder's multi-view matching
  (`mv_unimatch.py`) asks for 10.5 GB more at 48 views, and refinement
  renders every input view.
- Most of the gain is from 8 to 32 views. Beyond 32 there is none, at least
  without refinement.
- So using all 185 images in one pass is out of reach on this GPU.
- A 32-view reconstruction is 54 MB as a message.

**Larger models.** Same protocol: all 185 frames, farthest-point views, the
rest scored. Peak memory includes about 2 GB held by an RViz running on the
same GPU. The large model was trained without the refinement stage, so it
runs without it; the others refine four times.

| model (trained views, parameters) | 8 views | 16 views | 32 views | peak GPU memory at 32 |
|---|---|---|---|---|
| small (8, 76M) | 19.71 / 0.384 / 0.464 | 21.97 / 0.559 / 0.318 | 22.71 / 0.670 / 0.232 | 18.0 GB |
| base (8, 223M) | 19.78 / 0.391 / 0.445 | 21.77 / 0.550 / 0.320 | 22.86 / 0.670 / 0.236 | 20.0 GB |
| large (8, 559M), no refinement | 19.58 / 0.381 / 0.463 | 21.26 / 0.522 / 0.344 | 21.99 / 0.616 / 0.289 | 22.0 GB |
| **base (32, 223M)** | 20.50 / 0.414 / 0.443 | 23.09 / 0.617 / 0.298 | **25.30 / 0.767 / 0.183** | 20.0 GB |

Each entry is PSNR / SSIM / LPIPS.

Inference time on Shannon, the median of three, with an idle RViz on the
same GPU:

| model | views | encoder | refinement | total |
|---|---|---|---|---|
| small | 8 | 80 ms | 137 ms | 225 ms |
| small | 16 | 208 ms | 389 ms | 612 ms |
| small | 32 | 374 ms | 787 ms | 1.21 s |
| base (8) | 8 | 134 ms | 138 ms | 280 ms |
| base (8) | 16 | 351 ms | 389 ms | 758 ms |
| base (8) | 32 | 597 ms | 785 ms | 1.43 s |
| large | 8 | 209 ms | | 216 ms |
| large | 16 | 541 ms | | 557 ms |
| large | 32 | 900 ms | | 951 ms |
| base (32) | 8 | 169 ms | 175 ms | 354 ms |
| base (32) | 16 | 354 ms | 396 ms | 770 ms |
| base (32) | 32 | 597 ms | 790 ms | 1.44 s |

- Training for the view count matters more than model size. The base model
  trained with 32 views gains 2.5 dB over the same-sized model trained with
  8, at the same cost. Its renders are visibly sharper: table legs, the pot,
  the edge of the tabletop.
- Among the 8-view models, base is barely ahead of small. Large, without
  refinement, is behind both: refinement is worth more than the larger
  backbone.
- Refinement costs the same for every model: it scales with the number of
  views and Gaussians, not with the backbone.
- Thirty-two views take 1.2 to 1.4 s whichever model. That is about one
  reconstruction a second: fine for building a map, too slow to follow a
  moving camera.

## Feed-forward initialisation plus optimisation, on Garden

A robot that keeps sending images wants a map that keeps getting better, which
a feed-forward model alone does not give: its quality is fixed by the network
and by how many views one pass can take. `tools/online_splat_map.py` tries the
combination. The frames of Garden arrive in order at a set rate, and one gsplat
optimisation loop runs the whole time over every frame received so far. New
parts of the scene enter the map either from ReSplat (base, trained with 32
views, run on the latest 8 frames every 4 or 8 new frames; each new view's
Gaussians are added where the map, drawn from that view, is mostly
transparent or more than 0.1 off in colour), or from the COLMAP points each
frame observes, as a SLAM system's landmarks would. Every 8th frame is held
out and scored at the full `images_4` resolution, 1297x840; the clock pauses
while it is scored. Densification is gsplat's 3DGS strategy, stopped at 2 M
Gaussians: without a cap the map reached 6.2 M Gaussians in 200 s and
optimisation slowed from 140 to 15 steps a second.

PSNR of all held-out views (2 Hz: of those inside the stretch received so
far), at moments of the stream:

| stream | init | 2 s | 10 s | 20 s | 40 s | 80 s | 200 s | 600 s | final SSIM / LPIPS |
|---|---|---|---|---|---|---|---|---|---|
| offline: all 161 frames at once | ReSplat, 32 views spread | **21.98** | | 22.78 | 24.41 | 24.72 | 25.30 | 25.73 | 0.791 / 0.222 |
| | SfM points | 16.2 (0.6 s) | | **23.51** | 24.27 | 24.80 | 25.32 | 25.61 | 0.796 / 0.219 |
| 10 Hz: 16 s of frames, then 60 s | ReSplat | 17.1 | 21.7 | 22.8 | 23.84 | | | | 0.715 / 0.312 (76 s) |
| | SfM points | 18.2 | 21.6 | 22.7 | 24.03 | | | | 0.734 / 0.287 (76 s) |
| 2 Hz: 80 s of frames, then 120 s | ReSplat | | 20.88 | 21.87 | 22.96 | 23.75 | 24.64 | | 0.725 / 0.288 |
| | SfM points | | 21.23 | 21.82 | 22.70 | 24.10 | 24.63 | | 0.742 / 0.271 |

The newest held-out view passed so far (the "frontier", where the robot has
just been) follows the same pattern: at 10 Hz ReSplat is 1.3 dB ahead at 4 s
(22.5 against 21.2) and 1.1 dB ahead at 8 s, and 1.1 dB behind at 12 s.

- ReSplat's value is the first seconds. It turns 32 views into a 22 dB map in
  2 s, where SfM points alone render at 16 dB. But optimising from the points
  reaches 23.5 dB by 20 s, while optimising from ReSplat's Gaussians gains
  only 0.8 dB in the same time: a pixel-aligned, partly transparent layer of
  Gaussians is a worse start for gradient descent than sparse points, which
  densification grows into surfaces quickly. From 40 s on the two are the
  same, to the end.
- Streamed, the same holds region by region. At 2 Hz each new stretch of
  Garden has seconds of optimisation before the next arrives, enough for
  points to catch up, and the ReSplat calls (0.3 s each, 40 of them) cost
  steps. At 10 Hz ReSplat is sometimes ahead at the frontier, by about 1 dB,
  and not consistently.
- After the first call, few cells pass the alpha test: the map drawn from a
  new view is rarely transparent, because Gaussians densified from the views
  so far already cover it, rightly or not. The colour test brings in 300 to
  5,000 Gaussians a call, against 57,344 for the first.
- ReSplat's 25.30 dB with 32 views (above) is at its own 448x256. Drawn at
  1297x840, the same reconstruction scores 21.98 dB. At the resolution a
  map is usually judged at, a minute of optimisation passes it.
- The comparison flatters the points: COLMAP's come from a bundle adjustment
  over all 185 frames, and a robot's SLAM landmarks would be noisier and
  sparser, which is where a feed-forward start should matter more. Without
  any points, a map would have to start from ReSplat or from depth.
- The 3DGS paper reports about 27.4 dB on Garden at this resolution, with
  no cap and 30,000 steps. Capped at 2 M Gaussians, 25,000 steps in 600 s give
  25.61 to 25.73 dB.

So on a scene like Garden, with good poses and points, the feed-forward model
is worth running for an immediate preview of a new region, not for the final
map; the map's quality comes from optimisation, and the budget that matters
is steps per second.

### Under a robot's conditions

The comparison above gives the points every advantage: COLMAP's, all of
them, from a bundle adjustment over every frame, with exact poses. Three
harsher settings, all with the same script:

- fewer, noisier points: 20 % of the SfM points (27,791 of 138,766), each
  moved by 2 % of the scene scale (0.099 units, 1 sigma per axis), as a SLAM
  system's landmarks might be (`--sparse-keep 0.2 --sparse-noise 0.02`);
- no points: each frame scatters 2,000 points through its view at random
  depths, coloured from the image (`--init random`);
- pose jitter: every pose, held-out ones included, rotated and moved by an
  independent error (`--pose-noise-deg`, `--pose-noise-trans`). The scene
  scale is 4.94 COLMAP units, whose size in metres is unknown.

PSNR of all held-out views at 10 Hz (16 s of frames, then 60 s more), and
offline (all frames at once):

| init | poses | 4 s | 8 s | 20 s | 40 s | 76 s | final SSIM / LPIPS |
|---|---|---|---|---|---|---|---|
| ReSplat | exact | **20.45** | **21.73** | **22.83** | 23.84 | 24.33 | 0.715 / 0.312 |
| SfM points, all | exact | 19.83 | 20.98 | 22.71 | 24.03 | 24.38 | 0.734 / 0.287 |
| SfM points, 20 % + noise | exact | 18.65 | 20.48 | 21.97 | 22.99 | 23.97 | 0.686 / 0.338 |
| random points | exact | 13.48 | 13.82 | 14.54 | 14.25 | 13.88 | 0.339 / 0.665 |
| ReSplat | 0.1 deg, 0.005 units | 19.22 | 20.22 | 20.58 | 20.55 | 20.42 | 0.375 / 0.501 |
| SfM points, 20 % + noise | 0.1 deg, 0.005 units | 18.53 | 19.77 | 20.45 | 20.29 | 20.45 | 0.378 / 0.508 |
| ReSplat | 0.5 deg, 0.025 units | 17.16 | 17.88 | 18.30 | 18.35 | 18.12 | 0.285 / 0.611 |
| SfM points, 20 % + noise | 0.5 deg, 0.025 units | 17.72 | 18.47 | 18.57 | 18.37 | 18.26 | 0.296 / 0.634 |
| random points | 0.5 deg, 0.025 units | 13.25 | 12.90 | 13.31 | 12.58 | 12.32 | 0.252 / 0.814 |

| offline, 200 s | 0 s | 20 s | 40 s | 100 s | 200 s | SSIM / LPIPS at 200 s |
|---|---|---|---|---|---|---|
| ReSplat, 32 views | 21.98 | 22.78 | 24.41 | 24.97 | 25.30 | |
| SfM points, all | 16.22 | 23.51 | 24.27 | 24.80 | 25.32 | |
| SfM points, 20 % + noise | 15.78 | 22.95 | 23.27 | 24.63 | 24.75 | 0.745 / 0.285 |
| random points | 13.65 | 16.70 | 16.86 | 17.27 | 18.53 | 0.554 / 0.476 |

- With no points, ReSplat is what makes the map at all. Random points stay
  near 14 dB streamed and reach 18.5 dB after 200 s offline; densification
  does not find the surfaces from there in this budget. ReSplat's map is at
  20 dB within 4 s and 24.3 dB by the end.
- Against realistic points, ReSplat leads throughout the stream: 1.8 dB at
  4 s, 1.3 dB at 8 s, 0.9 dB at 20 s and 40 s, 0.4 dB at the end. Offline it
  ends 0.55 dB ahead at 200 s. The better the points, the smaller the lead;
  with all of COLMAP's it is gone after 20 s.
- Pose error dominates everything else. A tenth of a degree costs 4 dB,
  half a degree 6 dB, with either initialisation, and the two end within
  0.15 dB of each other. Half a degree is about 8 pixels at this
  resolution (fx = 961), a tenth about 1.7. Part of the loss is in the
  scoring: each held-out view is drawn from its own jittered pose, so even
  a perfect map would score below its true quality. Separating the two needs
  each held-out pose aligned to the map before scoring.

So a feed-forward start is worth having on a robot: it is the only thing
that makes a usable map without a point cloud, and it stays ahead of a
sparse, noisy one. But the map is only as good as the poses. A tracker's
jitter of a tenth of a degree costs more than all of the initialisation
differences combined, so the next step is to optimise the poses together
with the map, as 3DGS SLAM systems do, rather than trust the tracker's.

### Optimising the poses with the map

`--pose-opt` gives every received frame but the first a correction, a
rotation and a translation in its camera frame, optimised by Adam (rate
1e-3) with the map from the photometric loss, with a weak pull back to the
tracker's pose; the first frame fixes the gauge. `--align-test` fits each
held-out pose to the frozen map (100 steps at half resolution the first
time, 25 after) before it is scored, so the score is the map's and not the
held-out pose's. Pose error is the mean over the received frames, after
the one rigid motion that best maps the true poses onto them; the
tracker's jitter alone is 0.80 deg at 0.5 deg per axis, 0.16 deg at 0.1.

All held-out views at 10 Hz, every run scored with aligned held-out poses
(the 20 % noisy SfM points throughout):

| jitter | init | poses | 4 s | 8 s | 16 s | 40 s | 76 s | final SSIM / LPIPS | rotation error at 76 s |
|---|---|---|---|---|---|---|---|---|---|
| none | SfM points | exact | 18.66 | 20.30 | 22.01 | 22.80 | 23.95 | 0.679 / 0.340 | |
| none | ReSplat | exact | 20.41 | 21.77 | 22.33 | 23.73 | 24.18 | 0.704 / 0.314 | |
| 0.1 deg | SfM points | tracker's | 18.47 | 19.93 | 21.04 | 21.19 | 21.42 | 0.446 / 0.490 | 0.159 deg |
| 0.1 deg | SfM points | optimised | 18.43 | 20.24 | 21.61 | 22.57 | 23.61 | 0.666 / 0.350 | 0.036 deg |
| 0.1 deg | ReSplat | optimised | **19.46** | **20.80** | 21.39 | 22.75 | 23.51 | 0.654 / 0.354 | 0.038 deg |
| 0.5 deg | SfM points | tracker's | 17.70 | 18.97 | 19.50 | 19.21 | 19.16 | 0.320 / 0.617 | 0.798 deg |
| 0.5 deg | SfM points | optimised | 17.94 | 19.30 | 20.64 | 21.62 | **22.63** | 0.581 / 0.405 | 0.181 deg |
| 0.5 deg | ReSplat | tracker's | 17.43 | 18.32 | 19.20 | 19.13 | 19.04 | 0.311 / 0.597 | 0.798 deg |
| 0.5 deg | ReSplat | optimised | 17.38 | 18.40 | 19.43 | 19.76 | 19.93 | 0.355 / 0.554 | 0.529 deg |

(The 76 s column is the last periodic evaluation; the final SSIM and LPIPS
come from a separate final scoring, with one more alignment pass.)

- About 1 dB of the earlier loss was the scoring. Aligned, jitter of 0.1 deg
  still costs 2.5 dB and 0.5 deg 4.8 dB: the rest is real damage to the
  map, which is fitted to images it sees from slightly wrong places.
- Optimising the poses removes it at 0.1 deg: the rotation error falls from
  0.16 to 0.04 deg and the map ends within 0.35 dB of exact poses. At 0.5
  deg, from SfM points, the error falls from 0.80 to 0.18 deg and the map
  recovers 3.5 of the 4.8 dB lost, still rising when the run ends.
- Translation is barely corrected: at 0.5 deg it falls from 0.038 to 0.023
  units, and at 0.1 deg from SfM points it gets slightly worse (0.008 to
  0.013) while the rotation improves. A frame's small sideways shift and a
  small rotation change its image nearly the same way, and the photometric
  loss settles the pair by rotation.
- ReSplat helps at 0.1 deg early (1 dB ahead at 4 s, 0.6 at 8 s, as with
  exact poses) and ends level. At 0.5 deg it hinders: the rotation error
  only falls to 0.53 deg and the map to 19.9 dB. A likely reason: ReSplat
  matches views using the poses it is given, so with wrong poses it builds
  geometry that agrees with the wrong poses, and the map then gives the
  poses little reason to move. SfM points come from the images alone and
  pull the poses toward the truth. The ReSplat runs also take fewer steps
  (3,892 against 5,258), and so fewer pose updates.

So pose optimisation belongs in the loop: with it, a tracker accurate to a
tenth of a degree is as good as exact poses within a minute. With a
feed-forward start the order matters: its Gaussians should come from poses
that have already been corrected, for instance by inserting a frame's
Gaussians only after its pose has settled, or by re-running ReSplat on the
corrected poses; a pose-free model such as AnySplat would avoid baking the
tracker's error in at all.

### Building from corrected poses

If ReSplat builds geometry that agrees with the tracker's wrong poses, it
should help to correct a frame's pose before ReSplat sees it. Two ways were
tried, at 10 Hz with 0.5 deg jitter and pose optimisation on:

- tracking (`--track-steps 10`): each frame, as it arrives, gets 10
  pose-only steps against the map as it stands, at a quarter of the
  resolution, before anything is built from it;
- refreshing (`--ff-refresh`): each ReSplat call is redone once all its
  views have had `--settle-updates` joint pose updates, and its Gaussians,
  with everything densification grew from them, are replaced.

A control gives ReSplat the true poses (`--ff-oracle-poses`), as a bound on
what correcting them can achieve.

| init | ReSplat's poses | 8 s | 16 s | 40 s | 76 s | rotation error at 76 s | steps |
|---|---|---|---|---|---|---|---|
| SfM points | | 19.30 | 20.64 | 21.62 | **22.63** | 0.181 deg | 5,258 |
| SfM points, tracked | | 18.98 | 21.01 | 22.08 | **23.08** | 0.162 deg | 4,881 |
| ReSplat | tracker's | 18.40 | 19.43 | 19.76 | 19.93 | 0.529 deg | 3,892 |
| ReSplat | tracked | 18.61 | 19.53 | 20.49 | 20.89 | 0.398 deg | 3,686 |
| ReSplat | true (control) | 19.38 | 20.09 | 20.92 | 21.45 | 0.398 deg | 3,985 |
| ReSplat | tracked, then refreshed | 18.57 | 19.51 | 20.26 | 18.56 | 0.404 deg | 3,705 |

- Tracking first gets as far as the control. The rotation error ends at
  0.40 deg either way, against 0.53 without, and the map gains 1.0 dB. So
  part of the trouble was indeed ReSplat building from the tracker's
  poses, and tracking removes that part.
- The rest of the gap to SfM points (0.40 against 0.18 deg, 21.5 against
  22.6 dB even with true poses) is mostly time. At 10 Hz a ReSplat call
  every 8 frames takes 0.3 s of every 0.8 s, so the ReSplat runs take 25
  to 30 % fewer steps, and poses start moving (after 300 map steps) at
  8.3 s instead of 4 s, when half of the frames have already arrived.
  Running ReSplat beside the optimisation instead of in its way looked
  like the remedy; tried below, it closes little of the gap, so time is
  not the main reason.
- Refreshing does harm in this form. Only two calls settled, both in the
  last second, because each frame gets few joint updates once it is no
  longer among the newest. And by then nearly everything descends from the
  early calls: redoing calls 0 and 1 removed 494,000 and 351,000 Gaussians
  and added 22,000 each, and the map fell 1.7 dB. A refresh would have to
  replace only what the call itself inserted, early, and leave densified
  Gaussians to the optimisation.
- Tracking helps SfM points too, by 0.45 dB, though their translation error
  rises (0.023 to 0.031 units): again rotation absorbs what translation
  should explain.

So build ReSplat's Gaussians from tracked poses, and do not replace them
wholesale afterwards.

### More steps a second

One optimisation step at about 2 M Gaussians took 23.6 ms on the RTX 4090:
3 ms to draw the view, about 10 ms for the backward pass, 2.5 to 3 ms of
SSIM and 9.3 ms of Adam over every Gaussian. Three changes, as options:

- `--selective-adam`: gsplat's SelectiveAdam, which updates only the
  Gaussians the view drew (a third of them here): Adam takes 1.7 ms.
- `--packed`: gsplat's packed rasterisation, which keeps gradients for the
  visible Gaussians only: forward and backward take 10.0 ms instead of
  12.9. With a gradient for the camera pose, though, its backward is several
  times slower (a pose-only tracking step takes 7 ms instead of 1.4), so
  steps that move a pose stay unpacked.
- `--ff-async`: ReSplat in a process of its own, fed (frames, poses) and
  returning Gaussians through queues. Two simpler forms failed: on a second
  CUDA stream in the same process, ReSplat's point operations (which launch
  on the default stream regardless) read memory still being written and
  crashed; in a thread, ReSplat's many small launches hold Python's lock
  while the GPU queue is full, and the optimisation stalled at 1 to 2 steps
  a second.

Without ReSplat, offline from SfM points, the first two take the rate at
2 M Gaussians from 40 to 69 steps a second (packed alone 46, SelectiveAdam
alone 57), and the map at 50 s from 24.33 to 24.67 dB.

At 10 Hz, with held-out poses aligned before scoring (SfM points are the
20 % noisy ones):

| init | poses | 8 s | 16 s | 40 s | 76 s | steps by 76 s | rotation error at 76 s |
|---|---|---|---|---|---|---|---|
| ReSplat | exact, before | 21.77 | 22.33 | 23.73 | 24.18 | 3,817 | |
| ReSplat | exact, faster + async | 20.09 | 21.95 | 23.79 | **24.69** | 6,447 | |
| SfM points | exact, before | 20.30 | 22.01 | 22.80 | 23.95 | 5,030 | |
| SfM points | exact, faster | 20.59 | 22.10 | 23.46 | 24.08 | 7,306 | |
| ReSplat | 0.5 deg, tracked, before | 18.61 | 19.53 | 20.49 | 20.89 | 3,686 | 0.398 deg |
| ReSplat | 0.5 deg, tracked, faster | 18.54 | 19.86 | 20.36 | 21.18 | 4,784 | 0.371 deg |
| ReSplat | 0.5 deg, tracked, faster + async | 18.82 | 19.77 | 20.59 | 21.35 | 4,980 | 0.332 deg |
| SfM points | 0.5 deg, tracked, before | 18.98 | 21.01 | 22.08 | 23.08 | 4,881 | 0.162 deg |
| SfM points | 0.5 deg, tracked, faster | 19.32 | 21.18 | 21.98 | **23.14** | 5,977 | 0.103 deg |

- With exact poses the speed-ups give ReSplat's runs 69 % more steps and
  0.5 dB, and ReSplat now ends 0.6 dB ahead of the noisy points, where it
  was level. In the first 10 s the asynchronous runs are behind (20.1
  against 21.8 dB at 8 s): ReSplat's Gaussians arrive a call later than
  when it ran in line.
- Running ReSplat beside the optimisation adds only 4 % more steps than
  the same run in line (16 % during the 16 s of frames): the GPU is
  shared, and each ReSplat call takes 0.6 s instead of 0.3. It hides
  ReSplat's launch and CPU time, not its GPU time.
- Under 0.5 deg jitter, ReSplat's map gains 0.46 dB and its rotation error
  falls from 0.40 to 0.33 deg, but the gap to SfM points stays: 1.8 dB and
  0.33 against 0.10 deg, with 17 % fewer steps where it was 24 %. So time
  explains little of it. One guess was that ReSplat gives every view its
  own layer of pixel-aligned Gaussians, so the map can absorb a view's
  misalignment in that view's own Gaussians instead of passing it to the
  pose. The next section tests it: every map absorbs, and the gap is set
  in the first seconds.

### Does the map absorb pose error?

Two tests check the guess above. Neither script is in the repository.

**Maps trained on exact poses.** The test takes maps saved at 16 s and 76 s from runs with exact poses (ReSplat, and the noisy SfM points). It turns one training view's pose by 0.5 deg about a random axis, then optimises a correction back over 100 steps on that view:

- **pose only:** the map is frozen;
- **joint:** the map moves too, with steps on other views at their true poses in between;
- **all views:** every training view is turned at once, and map and poses are optimised together for 2,000 steps.

The table gives the share of the 0.5 deg left afterwards, over 20 views:

| map | pose only | joint | joint, 10 newest views | all views |
|---|---|---|---|---|
| ReSplat, 16 s | 0.4 % | 7.2 % | 9.8 % | 21.8 % |
| SfM points, 16 s | 0.6 % | 4.7 % | 9.8 % | 21.8 % |
| ReSplat, 76 s | 0.4 % | 11.5 % | | 20.3 % |
| SfM points, 76 s | 0.3 % | 9.2 % | | 20.1 % |

Once trained, a map built from ReSplat's Gaussians holds a pose as firmly as one grown from points. That holds at the frontier too, where the map is young.

**Maps built under jitter.** These are maps saved from the 0.5 deg runs, together with the poses estimated for every frame. The true poses are moved into the map's frame by the rigid motion that best fits them to the estimates. Then, for 24 received views, the test:

- compares the map's PSNR at the estimate and at the truth;
- fits the pose to the frozen map (200 steps, half size) from each of the two;
- notes how far from the truth each fit ends.

| map | estimate off the truth | PSNR at estimate / truth | fit from the truth ends | fit from the estimate ends |
|---|---|---|---|---|
| ReSplat, 8 s | 0.764 deg | 18.96 / 18.66 | 0.436 deg off | 0.487 deg off |
| ReSplat on true poses, 8 s | 0.676 deg | 19.23 / 19.48 | 0.260 deg off | 0.275 deg off |
| SfM points, 8 s | 0.278 deg | 19.98 / 19.86 | 0.155 deg off | 0.154 deg off |
| ReSplat, 16 s | 0.431 deg | 20.27 / 19.71 | 0.279 deg off | 0.307 deg off |
| ReSplat on true poses, 16 s | 0.403 deg | 20.59 / 20.14 | 0.237 deg off | 0.237 deg off |
| SfM points, 16 s | 0.180 deg | 21.48 / 20.94 | 0.123 deg off | 0.123 deg off |
| ReSplat, 76 s | 0.290 deg | 22.67 / 20.08 | 0.197 deg off | 0.233 deg off |
| ReSplat on true poses, 76 s | 0.219 deg | 23.12 / 20.95 | 0.137 deg off | 0.137 deg off |
| SfM points, 76 s | 0.088 deg | 24.05 / 20.92 | 0.074 deg off | 0.073 deg off |

At 76 s these runs ended at 21.69, 22.78 and 23.50 dB, and rotation errors of 0.320, 0.231 and 0.100 deg over all received frames.

- **Every map absorbs the error, ReSplat's or not.** By 76 s each map is 2 to 3 dB better at the estimated poses than at the true ones. A fit started at the truth walks most of the way back to the estimate. The map has been built around the poses it was given. This is not specific to ReSplat's per-view Gaussians.
- **The gap is set in the first seconds.** It does not open up later. At 8 s the ReSplat map's best pose for a view is about 0.44 deg from the truth, while the points' is 0.155 deg. After that, all three maps improve their poses at much the same rate and lock them in.
- **Part of the early gap is the noisy poses.** ReSplat's Gaussians are placed with those poses. When ReSplat saw the true poses, the 8 s bias was 0.26 deg, not 0.44.
- **The rest is ReSplat's geometry.** Placed with the true poses, it is a weaker reference for the pose than the points.
- **The SfM points are not a fair rival.** COLMAP triangulated them with the true poses, from all 185 frames, including frames not yet received. Even with 20 % kept and noise added, they anchor the map to the true frame. A robot's points would come from its own estimated poses. Some of the points' lead may be that anchor. A fair control would re-triangulate COLMAP's tracks from the jittered poses.

So for a stream the poses have to be right in the first few seconds, before anything is built on them. Later refinement mostly settles the map around what it already has. That argues for tracking that does not lean on the young map, from feature matches or a pose-predicting model, ahead of ReSplat's insertion. It argues less for changing how ReSplat's Gaussians are optimised.

## AnySplat, without poses

The previous section says the poses have to be right before anything is built on them. AnySplat (https://github.com/OpenRobotLab/AnySplat, MIT; one file in it, `src/utils/image.py`, carries Naver's CC BY-NC-SA 4.0 header) predicts poses, intrinsics and Gaussians from images alone. It uses a VGGT backbone and a 2.94 GB checkpoint. It was tried on Garden on Shannon's RTX 4090, in an environment of its own (torch 2.7, xformers 0.0.30, gsplat 1.5.3).

The input images were resized to 448 rows. They were either centre-cropped to 448 x 448, as AnySplat is trained, or kept at the full 686 x 448. The views were training frames only, either consecutive from the start of the sequence or spread evenly over it.

To score the poses, the method took the rotation that best fits all the camera rotations, then the scale and translation that best fit the centres. It then reported each view's rotation error and centre error, and AnySplat's focal length against COLMAP's.

To score the Gaussians, they were moved into the COLMAP frame by the same similarity. They were drawn for the held-out frames among the input views at 1297 x 840. Each held-out pose was first fitted to the frozen Gaussians for 100 steps.

AnySplat's Gaussians are drawn as it was trained: gsplat's classic mode, eps2d 0.3, a white background. Drawn the online map's way (antialiased, eps2d 0.1), its many small Gaussians lose 6 dB. With these settings, AnySplat's own decoder and this drawing agree: 21.85 dB on the 8 consecutive square inputs. Dropping its fourth SH degree, which the map does not hold, costs 0.01 dB. ReSplat is given the COLMAP poses and drawn as the online map draws it.

| views | input | time | peak memory | Gaussians | rotation error (max) | focal vs COLMAP | inputs, own poses | held-out | ReSplat held-out |
|---|---|---|---|---|---|---|---|---|---|
| 8 consecutive | 448 x 448 | 390 ms | 6.7 GB | 1.30 M | 0.67 deg (1.21) | 0.85 | 22.41 | 12.12 | 20.62 |
| 8 consecutive | 686 x 448 | 659 ms | 8.8 GB | 1.84 M | 0.48 deg (1.26) | 1.22 | 17.98 | 13.28 | 20.62 |
| 16 consecutive | 448 x 448 | 921 ms | 9.3 GB | 2.51 M | 1.28 deg (2.03) | 0.87 | 21.77 | 13.11 | 22.30 |
| 16 consecutive | 686 x 448 | 1,666 ms | 12.7 GB | 3.83 M | 0.45 deg (0.90) | 1.27 | 16.86 | 14.92 | 22.30 |
| 32 consecutive | 448 x 448 | 2,216 ms | 15.6 GB | 4.72 M | 1.84 deg (2.56) | 0.88 | 20.96 | 13.49 | 21.52 |
| 8 spread | 448 x 448 | 389 ms | 6.7 GB | 1.29 M | 2.24 deg (3.33) | 0.84 | 23.09 | 10.71 | 19.08 |
| 16 spread | 448 x 448 | 921 ms | 9.3 GB | 2.51 M | 2.50 deg (4.06) | 0.84 | 21.66 | 12.78 | 21.05 |
| 16 spread | 686 x 448 | 1,643 ms | 12.8 GB | 4.02 M | 1.53 deg (2.64) | 1.22 | 18.35 | 14.36 | 21.05 |
| 32 spread | 448 x 448 | 2,218 ms | 15.5 GB | 4.59 M | 2.62 deg (4.33) | 0.85 | 20.88 | 14.34 | 22.00 |

The PSNR columns are in dB. "Inputs, own poses" draws the input views at AnySplat's own poses and intrinsics, against the 448-row images it was given. "Held-out" is the whole frame; within the columns of AnySplat's crop it is 1 to 2 dB higher for the square inputs. A consecutive window holds 1 to 4 held-out views; a spread set holds all 24.

- **The poses are far from what the map needs.** The error is 0.45 to 2.6 deg against the 0.1 deg that the online map reached with the SfM points. It grows with the spread of the views and, for consecutive square windows, with their number. The focal length is off by 12 to 27 %, which no rigid or similar motion can absorb. Under 0.5 deg of jitter the map already lost 2 to 3 dB.
- **The reconstruction is weaker than ReSplat's.** Even its own input views come back at only 21 to 23 dB. In the COLMAP frame the held-out views reach 11 to 15 dB. Drawing them with AnySplat's focal lengths changes that by -0.3 to +1.3 dB. ReSplat, from the true poses, reaches 19 to 22 dB on the same views.
- **Wide input is out of its training.** At 686 x 448 the poses improve, but the input views lose about 4 dB.
- **It is heavy.** AnySplat gives about one Gaussian per pixel (80 % remain after voxel fusion): 1.3 M for 8 views, about 20 times ReSplat's. Each call takes 0.4 to 2.2 s. On 24 GB, 64 square views or 32 wide views run out of memory.

This scoring is not AnySplat's own protocol, which predicts the target views' poses with the network. Here everything is judged in COLMAP's frame, with COLMAP's intrinsics, because a robot's map lives in its own frame with calibrated intrinsics. On that measure, AnySplat is no replacement for a tracker. Its poses could at most start a bundle adjustment. For poses accurate to a tenth of a degree, a visual odometry or SLAM front end is still needed, with ReSplat placing Gaussians from its poses.

## A SLAM front end: DROID-SLAM

AnySplat cannot give the poses, so the next test uses a tracker. DROID-SLAM (https://github.com/princeton-vl/DROID-SLAM, BSD-3-Clause, `droid.pth`, 16 MB) is monocular and uses the calibrated intrinsics. It was built on Shannon in an environment of its own, with torch 2.7 and its CUDA extensions compiled by CUDA 12.4 for sm_89.

It tracked Garden's frames in capture order at 544 x 352 with its default settings.

At first it was given only the streamed frames. Its frame-to-frame rotation was then right to a median 0.02 deg (90 % under 0.05 deg). But leaving out held-out frame 152 makes one step of 31.7 deg, and DROID lost track there: the whole trajectory was 17 deg off.

Garden is a set of photographs about 12 deg apart, much sparser than a robot's video. A robot's tracker sees every image, so DROID was given all 185 frames, and only the streamed ones are scored.

| moment | rotation error | max | centre error |
|---|---|---|---|
| when each frame first had a pose (online) | 0.260 deg | 2.94 deg | 0.0885 units |
| after `terminate()`: global bundle adjustment (offline, 20 s) | 0.032 deg | 0.076 deg | 0.0047 units |
| (0.5 deg jitter, earlier sections) | 0.80 deg | | 0.039 units |

Each frame's pose was available within a frame of its arrival, apart from the 8-frame warmup. Tracking took 54 ms a frame. Its online error is drift, correlated along the path, not independent per frame. Over the 360 deg orbit it builds up in position more than in rotation. The global bundle adjustment removes it.

The online map then used these poses in place of COLMAP's, for the held-out frames as well (10 Hz, ReSplat asynchronous, as before). DROID ran first, so the map had the GPU to itself. On one GPU, tracking at 10 Hz would take about half of it.

| init | poses | 8 s | 16 s | 40 s | 76 s | rotation error at 76 s | centre error at 76 s |
|---|---|---|---|---|---|---|---|
| ReSplat | exact | 20.09 | 21.95 | 23.78 | 24.69 | | |
| ReSplat | DROID after global BA | 20.88 | 22.02 | 23.42 | **24.35** | 0.031 deg | 0.0046 |
| ReSplat | DROID online | 19.58 | 20.35 | 20.49 | 21.01 | 0.259 deg | 0.0884 |
| ReSplat | DROID online, optimised with the map | 19.78 | 20.36 | 21.57 | **22.33** | 0.251 deg | 0.0611 |
| SfM points | DROID online, optimised with the map | 19.26 | 20.57 | 21.33 | 22.54 | 0.167 deg | 0.0333 |
| ReSplat | 0.5 deg jitter, optimised | 18.66 | 19.87 | 20.69 | 21.69 | 0.320 deg | 0.0241 |
| SfM points | 0.5 deg jitter, optimised | 19.37 | 21.14 | 22.01 | 23.50 | 0.100 deg | 0.0270 |

The final column is the end-of-run PSNR; the others are the scores at those times.

- **With bundle-adjusted poses, the map is as good as with exact ones.** DROID's globally adjusted poses bring ReSplat's map to 24.35 dB, 0.3 dB short of exact poses.
- **With DROID's online poses, the map lands between.** It reaches 22.3 dB, 0.6 dB above the 0.5 deg jitter. Optimising the poses with the map is worth 1.3 dB. It mostly corrects position (0.088 to 0.061) and barely moves rotation (0.26 to 0.25 deg).
- **The SfM points' lead mostly goes.** Under jitter they led ReSplat by 1.8 dB. Under DROID's drift they lead by 0.2 dB: a map anchored to the true frame by COLMAP's points fits poorly to a drifting trajectory.

What closes the gap is DROID's own bundle adjustment, not the map's pose optimisation. So the online map should take a SLAM back end's corrected poses as they come: DROID's asynchronous mode runs global adjustment beside tracking. When a keyframe's pose moves, the Gaussians built from it should move rigidly with it. The per-call chunk tags already record which ReSplat call built each Gaussian. Rebuilding with ReSplat was tried above and lost 1.7 dB.

### Taking the tracker's corrections as they come

DROID-SLAM also has an asynchronous mode, `DroidAsync`. A second process runs the global adjustment on its own copy of the keyframes (`video2`) while the frontend tracks.

- It starts once there are 32 keyframes.
- Each round, it brings the frontend's newer poses into its own frame by the motion that best fits about nine keyframes they share. It then adjusts everything for 8 iterations.
- It pauses 10 s between rounds.
- Its results are not written back to the frontend.

Here it ran on the same GPU as the frontend. All 185 frames were handed to it at 10 Hz by the wall clock, and both copies' keyframe poses were recorded after every frame.

At each moment, a frame's best pose is the backend's where it has the frame. Otherwise it is the frontend's, carried into the backend's frame by a similarity fitted to their shared keyframes. Each moment's set of poses is fitted to COLMAP separately, so the errors show how consistent the frames seen so far are with each other:

| backend pause | tracking | rotation error, all frames so far | frames the backend has not reached |
|---|---|---|---|
| 10 s (DROID's) | 76 ms a frame | 0.06 to 0.18 deg; it builds up between rounds | 0.13 to 0.31 deg |
| 1 s | 79 ms a frame | 0.03 to 0.06 deg (one moment at 0.21) | 0.09 to 0.17 deg |

With a 1 s pause the backend is 1 to 2 s behind the frontend. Online, it then holds the poses almost as well as the offline adjustment (0.03 deg). With the backend beside it, tracking takes 79 ms a frame instead of 54, still within 10 Hz. With the 1 s pause, `terminate()`'s last backend round failed (a reshape of an empty tensor). Only the online record is used here.

That record, with the 1 s pause, was replayed into the online map with `online_splat_map.py --pose-stream`. The poses were moved into COLMAP's frame by one similarity, fitted to the last moment; this sets the units and gauge once. Each frame arrives when DROID first has a pose for it, which spreads the stream over 19 s instead of 16.

DROID gives a pose online only to keyframes. Three frames were not kept as keyframes, and one of them never had a pose, so the map is given 160 frames. A neighbour's pose is no stand-in on Garden, whose photographs are about 12 deg apart: it was up to 10 deg off.

Four variants were run:

- **at arrival:** each frame keeps its first pose;
- **live** (`--pose-stream-live`): each later change of a pose is applied as it comes;
- **live, follow** (`--pose-follow`): the Gaussians built from a frame's view move rigidly with that frame's correction. Each Gaussian carries its source frame, and gsplat's densification copies it. Gaussians from a ReSplat call that finishes after its poses changed are moved from the sent poses to the current ones;
- **live, follow, pose-opt:** the same, with the map's own pose optimisation.

The corrections reached 1.5 deg early in the stream and about 0.9 deg later. Their causes are the backend's catching up and its rounds, the loop closing at about 19 s, and the end of the stream.

| poses | 8 s | 16 s | 24 s | 40 s | end (79 s) | rotation error at the end | centre error at the end |
|---|---|---|---|---|---|---|---|
| exact (16 s stream) | 20.09 | 21.95 | 22.71 | 23.78 | 24.69 | | |
| DROID after global BA, offline (16 s stream) | 20.88 | 22.02 | 22.77 | 23.42 | 24.35 | 0.031 deg | 0.0046 |
| DROID online, at arrival | 18.27 | 19.43 | 19.75 | 19.71 | 19.96 | 0.240 deg | 0.1514 |
| DROID online, live | 18.57 | 20.42 | 21.67 | 22.30 | **23.38 / 23.43** | 0.047 deg | 0.0066 |
| DROID online, live, follow | 18.82 | 20.05 | 21.43 | 22.30 | 23.24 / 23.17 | 0.047 deg | 0.0066 |
| DROID online, live, follow, pose-opt | 19.06 | 19.99 | 20.85 | 21.56 | 22.66 | 0.216 deg | 0.0607 |

The PSNR columns are in dB. Where the end column gives two figures, the run was repeated.

- **Taking the backend's corrections is what counts: +3.4 dB.** The map ends 1.0 dB short of the offline poses and 1.3 dB short of exact ones. Most of that is the first seconds. The backend starts only after 32 keyframes, and the map's beginnings are built on the frontend's poses: at 8 s the map is 2.3 dB behind the offline run, and the map keeps what it was built on.
- **Moving the Gaussians with their frame does not help: 0.2 dB worse, in both repeats.** A Gaussian is seen and optimised from many views once it is in the map. Moving it with the one view it came from tears the map where neighbouring frames move differently. Re-optimising it from its new views does better.
- **The map's own pose optimisation now hurts: -0.5 dB against the same run without it.** It pulls the poses away from DROID's (rotation 0.05 to 0.22 deg). Its corrections are kept in each camera's frame while the tracker moves the base under them.

So on Garden the arrangement that works is a SLAM backend running often beside tracking, its poses given to the map as they change, and the map left to re-fit. These runs did not yet share the GPU between DROID and the map.

### Correction: drawing from the newest frames only while the stream lasts

Every run above drew half of its steps (`--recent-fraction 0.5`) from the 8 newest frames. That share is meant to fit new views soon after they arrive, but it carried on after the last frame. In the 60 s tail, the last 8 frames took half the steps and the other 150 shared the rest.

`online_splat_map.py` now draws every received frame alike once the stream has ended. The comparisons above are between runs with the same sampling, so they stand, but their absolute figures are low by 0.2 to 0.8 dB. Four of the runs were repeated with the correction:

| init | poses | 8 s | 16 s | 24 s | 40 s | end, before | end, corrected |
|---|---|---|---|---|---|---|---|
| ReSplat | exact | 20.89 | 22.22 | 23.20 | 23.49 | 24.69 | **24.90** |
| SfM points (20 %, noisy) | exact | 20.53 | 21.95 | 22.51 | 23.65 | 24.08 | **24.48** |
| ReSplat | DROID after global BA, offline | 20.79 | 22.00 | 23.01 | 23.75 | 24.35 | **24.79** |
| ReSplat | DROID online, live corrections | 18.57 | 20.36 | 22.11 | 22.96 | 23.38 / 23.43 | **24.23** |

The 8 s to 40 s columns are the corrected runs. Those before 16 s ran the same code as before (the stream lasts 16 to 19 s), so their differences from the earlier tables show the run-to-run spread: up to 0.8 dB at 8 s, where it depends on when the asynchronous ReSplat calls land.

The online DROID run gains the most, 0.8 dB. Its poses are corrected after the frames were first fitted, and the tail now re-fits every frame on its final pose, not only the last 8. It now ends 0.67 dB below exact poses and 0.56 dB below DROID's offline adjustment.
