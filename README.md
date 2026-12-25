# Gaussian splatting for ROS 2

An RViz display for 3D Gaussian splatting (3DGS) scenes, the message it draws
them from, and a tool that publishes a trained scene from its `.ply` file.

The display sorts, culls and projects the splats on the GPU - Metal compute on
macOS, OpenGL 4.3 compute on Linux - and keeps a full-size scene interactive
while the camera moves: a scene the size of Garden, 5.8 million splats,
prepares in about 10 ms a frame on an Apple M3 and under 3 ms on an RTX 4090.
Where
neither backend is available it sorts on the CPU instead, which is correct but
much slower for large scenes.

## Packages

| Package | Contents |
| --- | --- |
| `gaussian_splatting_msgs` | [`GaussianSplats.msg`](gaussian_splatting_msgs/msg/GaussianSplats.msg), and the messages for streaming a map in chunks and compressed (design: [`docs/chunked_splat_streaming.md`](docs/chunked_splat_streaming.md)) |
| `gaussian_splatting_codec` | The two compressed payload formats, as a C++ library without ROS dependencies ([`docs/splat_compression.md`](docs/splat_compression.md)) |
| `gaussian_splatting_transport` | Publishers and subscribers for splat messages in the manner of `point_cloud_transport`, with a `compressed` plugin, for C++ and Python ([`docs/chunked_splat_streaming.md`](docs/chunked_splat_streaming.md#the-transport-as-built)) |
| `gaussian_splatting_rviz_plugins` | The `GaussianSplatting` RViz display, and `GaussianSplattingChunks` for a map streamed in chunks |
| `gaussian_splatting` | Metapackage depending on the others |

`tools/` holds the publishers and the developer scripts described below, and
`docs/` the design notes.

## Platforms

| Platform | RViz | View preparation |
| --- | --- | --- |
| Linux | Stock RViz (OpenGL) | OpenGL 4.3 compute, where the driver offers it |
| macOS | RViz with Ogre's Metal render system | Metal compute |
| macOS | Stock RViz (OpenGL) | CPU: macOS stops at OpenGL 4.1 |
| iPadOS | Display linked into the application | Metal compute |
| Windows | Stock RViz | CPU only (untested) |

Tested on ROS 2 Humble on Ubuntu 22.04 with an RTX 4090, ROS 2 Jazzy on macOS
with an Apple M3, and an iPad mini.

Two things come from a patched `rviz_ogre_vendor` rather than from stock RViz:

- **Linux:** `GLRenderSystem::setIndirectDrawBuffer`, which lets the GPU set
  the number of splats drawn. Without it the display still works on stock
  Ogre, but draws an instance for every splat in the scene and leaves the
  ones that were culled empty. The build detects which Ogre it has.
- **macOS:** Ogre's Metal render system, built with
  `OGRE_BUILD_RENDERSYSTEM_METAL` and a set of fixes to Ogre 1.12's Metal
  code, and RViz changed to select it. Offscreen antialiasing on Metal needs
  one more of those fixes. These patches are not part of this repository.

## Building

```bash
cd ~/ros2_ws/src
git clone https://github.com/nicholaslu/gaussian_splatting.git
cd ~/ros2_ws
colcon build --packages-up-to gaussian_splatting
source install/setup.bash
```

The publisher needs a few Python packages of its own:

```bash
pip install -r src/gaussian_splatting/requirements.txt
```

## Quick start

Publish a trained scene once, and keep it for anyone who subscribes later:

```bash
python3 src/gaussian_splatting/tools/publish_gaussian_ply.py \
    point_cloud.ply --frame-id splats --parent-frame map --align-ground --latch
```

Then in RViz:

1. Set **Fixed Frame** to `map`.
2. **Add** → `gaussian_splatting_rviz_plugins` → **GaussianSplatting**.
3. Set its **Topic** to `/gaussian_splats`, and under it set **Durability
   Policy** to **Transient Local**. `--latch` publishes the scene once with
   transient local durability; a volatile subscriber that starts afterwards
   never receives it.

The **Status** of the display reports which view preparation is in use, and
why it fell back if it did.

### Publisher options

Reconstructions are rarely upright in a ROS frame: 3DGS scenes are usually
Y-up, and COLMAP leaves a residual tilt. The publisher never rotates the data
itself, because the spherical harmonics would have to be rotated with it.
Instead `--parent-frame` publishes a static transform from that frame to
`--frame-id`, and the display evaluates colour in the splats' own frame.

| Option | Default | |
| --- | --- | --- |
| `--topic` | `/gaussian_splats` | |
| `--rasterize-mode` | `classic` | `antialiased` for a scene trained that way (gsplat's `--antialiased`, Mip-Splatting); the file does not say. 2DGS has only `classic` |
| `--frame-id` | `map` | Frame of the splats |
| `--parent-frame` | none | Publish a static transform from this frame to `--frame-id` |
| `--align-ground` | off | Fit the scene's dominant plane and lay it flat at z = 0 |
| `--ground-up X Y Z` | none | Rough up direction in the PLY's frame, to tell floor from ceiling; COLMAP scenes are usually `0 -1 0` |
| `--rpy R P Y`, `--xyz X Y Z` | zero | The transform by hand, in radians and metres, instead of `--align-ground` |
| `--latch` | off | Publish once, transient local, instead of at `--rate` |
| `--rate` | 1.0 | Publish rate in Hz without `--latch` |
| `--stride`, `--max-splats` | 1, all | Publish every n-th splat, or at most n |

`publish_ogre_gaussian_mesh.py` publishes splats stored instead as an Ogre
point-list `.mesh` (half-float positions and covariances, RGBA colour), with
degree-0 colour only.

### Large scenes over a network

A full scene is over a gigabyte in one message. Fast DDS sends the fragments
of a large sample unpaced, which overflows the receiver's socket buffer on a
slow link until the sample never completes. For publishing to another machine,
pace it with the profile in `tools/`:

```bash
export FASTRTPS_DEFAULT_PROFILES_FILE=$PWD/src/gaussian_splatting/tools/fastdds_large_sample.xml
```

### A map streamed in chunks

A map that keeps changing, such as `tools/online_splat_map.py
--publish-chunks` publishes, goes out in chunks: each revision sends only the
parts that changed, within a bandwidth budget, compressed on
`<topic>/compressed` when a subscriber asks for that. To try it without a
model, `tools/stream_synthetic_map.py` grows a synthetic map:

```bash
python3 src/gaussian_splatting/tools/stream_synthetic_map.py --topic /splat_map
```

In RViz, add **GaussianSplattingChunks** with the topic `/splat_map`, or
`/splat_map/compressed` across a slow link. A display that starts late asks
the publisher for a snapshot of the whole map. The design is in
[`docs/chunked_splat_streaming.md`](docs/chunked_splat_streaming.md).

## The message

`GaussianSplats` holds N splats as parallel arrays, in the frame of its
header. It carries the parameters in their definitional form, not the
optimiser's: linear scales (standard deviations, in metres), linear opacity,
normalised quaternions in ROS order (x, y, z, w), and raw spherical harmonic
coefficients (the display evaluates up to degree 3). 3DGS `.ply` files store log-scales,
logit-opacities and unnormalised (w, x, y, z) quaternions, which the publisher
converts. `rasterize_mode` and `eps2d` describe how the opacities were trained,
so that data from antialiased training (Mip-Splatting) is drawn as it was
fitted. `color_encoding`, `reference_white_nits` and `color_primaries` say
what the colours mean: the sRGB curve (the default), linear light, PQ or HLG,
with BT.709, P3-D65 or BT.2020 primaries. The splats are blended in that
encoding, as in training, and the display converts the blended image to the
window: `Exposure` and `Tone Mapping` say how HDR splats fit into it. That needs
the offscreen target at half float, which such splats always use. Where RViz can
give its window extended range (not upstream), `HDR Output` shows them brighter
than white. See
[`GaussianSplats.msg`](gaussian_splatting_msgs/msg/GaussianSplats.msg) for the
exact layout.

The message also defines 2D Gaussian splats (`TYPE_2DGS`, oriented discs).
The display draws them as the 2DGS reference does, intersecting each pixel's
ray with the disc, with OpenGL 4.3 or Metal GPU preparation or on the CPU
fallback. The publisher reads both kinds of `.ply` and tells them
apart by their number of scales. See
[`docs/2dgs_rendering.md`](docs/2dgs_rendering.md).

## Display properties

What each one costs and gains, with measurements, is in
[`docs/display_settings.md`](docs/display_settings.md).

| Property | Default | |
| --- | --- | --- |
| Render Scale | 1.0 | Resolution of the splats relative to the window; lower is faster but softer |
| ↳ Upscaling | MetalFX | How they are enlarged below 1: MetalFX or Bilinear; Metal only |
| Training Focal Length | 0 (off) | Focal length of the training images in their pixels: keeps splats the size and weight they were trained with in a window of another resolution. When to set it and where the value comes from: [`docs/render_scale.md`](docs/render_scale.md#when-to-set-it) |
| HDR | | Shown for splats with HDR colors |
| ↳ Exposure | 0 | Brightness, in stops |
| ↳ Tone Mapping | Smooth | Highlights too bright for the screen: Smooth fades them to white, Clip cuts them off |
| ↳ HDR Output | on | Show highlights brighter than white; only where RViz can give its window extended range |
| Advanced | | |
| ↳ Splat Cutoff | 3.0 | How far from its center each splat is drawn, in standard deviations |
| ↳ Skip Unseen Splats | on | Skip splats outside the view |
| ↳↳ Skip Small Splats | 0 | Also skip splats with a smaller radius than this, in pixels |
| ↳↳ Skip Faint Splats | 0 | Also skip splats adding up to less than this many opaque pixels; 0.1-0.25 saves 10-18% of the splat pass on Garden |
| ↳ Smooth Camera Motion | on | Spread the sorting over several frames while the camera moves |
| ↳↳ Update Colors | Every Other Frame | When view-dependent colors follow the moving camera: Every Frame, Every Other Frame or After Sorting |
| ↳ Antialiasing | Off | Smooth the edges where other displays cover the splats |
| ↳ Color Precision | 16-bit | 16-bit keeps faint layers and highlights that 8-bit loses |
| ↳ Idle Update Interval | 0.5 s | Time between redraws while nothing changes, for other displays moving over the splats |

Configurations saved with the settings' earlier names still load. Smooth Camera
Motion, Update Colors and Skip Faint Splats need GPU view preparation.

## Environment variables

| Variable | Effect |
| --- | --- |
| `GSPLAT_GPU_BACKEND` | `auto` (default), `metal`, `opengl` or `cpu` |
| `GSPLAT_DISABLE_GPU_PREPARATION` | Any value: prepare on the CPU |
| `GSPLAT_DIRECT_RENDERING` | Any value: draw the splats straight into the window where possible, for comparing and tracing problems |
| `GSPLAT_PROFILE_GPU=1` | Run the preparation stages synchronously and report their times in the display's status, with the other diagnostics |
| `GSPLAT_PROFILE_CPU` | Any value: log the CPU preparation's stage times, and show the diagnostics in the display's status |
| `GSPLAT_GL_NO_SUBGROUPS=1` | Do not use subgroup ballots in the OpenGL sort, even where the driver offers them |
| `GSPLAT_TIMING_LOG` | A CSV file that gets a row per message of the `GaussianSplatting` display: when it arrived, how long it took, when it was drawn |
| `GSPLAT_CHUNK_TIMING_LOG` | The same per revision of the `GaussianSplattingChunks` display |

On macOS with the Metal-enabled RViz, `RVIZ_RENDER_SYSTEM=opengl` selects
RViz's OpenGL renderer instead, and with it CPU preparation.

## Performance

The Garden scene, 5,834,784 splats with degree-3 spherical harmonics; on the
M3 at 2940x1905, and on the RTX 4090 a synthetic scene of the same size:

| | Apple M3 | RTX 4090 |
| --- | ---: | ---: |
| Full preparation, camera still | 26-28 ms | 5.9 ms |
| Incremental frame, camera moving | 8-10 ms | 1.2 ms (at most 2.5) |
| Incremental frame, Update Colors every frame | 18-20 ms | 3.0 ms |

These are GPU times for view preparation; the RTX 4090 figures were measured
headless by the OpenGL verifier, not in RViz. Rasterising the splats comes on
top, and on the M3 it is the larger cost: about 31 ms at 2940x1905, mostly
geometry rather than fill, so Render Scale saves little there (25 ms at a
quarter of the pixels) while Skip Faint Splats and Splat Cutoff do. The
measurements and the reasons behind each design choice are in
[`docs/gpu_sorting_plan.md`](docs/gpu_sorting_plan.md).

## Testing

```bash
colcon test --packages-select gaussian_splatting_rviz_plugins
colcon test-result --verbose
```

This runs the ament linters, the tests of the renderer's chunk layout and of
the chunk display's assembly of revisions, and a verifier for the GPU backend
the platform has. `verify_gpu_preparation` (macOS) and `verify_gl_preparation` (Linux, an
OpenGL 4.3 context through EGL, no display needed) check the GPU's draw order,
colours and projected splats against the CPU path on synthetic scenes, splat
by splat, including incremental preparation and colour refresh. The OpenGL
verifier skips where it cannot get a context. Run either by hand without
`--quick` for the full set and stage timings.

`tools/check_linux_build.sh` builds a commit from scratch on a Linux machine
over ssh, against both the patched and the stock Ogre, which compile the
OpenGL path differently.

## Known issues

- The CPU fallback on OpenGL addresses its data texture through a float, which
  is exact only up to 5,592,405 splats; above that some splats may read a
  neighbour's data. GPU preparation is not affected. See
  [`docs/known_issues.md`](docs/known_issues.md).

## Documentation

- [`docs/gpu_sorting_plan.md`](docs/gpu_sorting_plan.md): how GPU view
  preparation works, what was measured, and what is still open
- [`docs/opengl_garden_performance_findings.md`](docs/opengl_garden_performance_findings.md):
  the investigation that led to the OpenGL backend's current shape
- [`docs/display_settings.md`](docs/display_settings.md): what each display
  setting does, costs and gains
- [`docs/2dgs_rendering.md`](docs/2dgs_rendering.md): how 2D Gaussian splats
  are drawn, and how that was checked against the reference
- [`docs/chunked_splat_streaming.md`](docs/chunked_splat_streaming.md): streaming
  a changing map in chunks across a network, and
  [`docs/splat_compression.md`](docs/splat_compression.md): its compressed formats
- [`docs/render_scale.md`](docs/render_scale.md): drawing splats at another
  resolution than they were trained at
- [`docs/known_issues.md`](docs/known_issues.md)

## License

Apache License 2.0; see [`LICENSE`](LICENSE).

The GPU radix sort and compaction are adapted from
[MetalSprocketsGaussianSplats](https://github.com/schwa/MetalSprocketsGaussianSplats)
by Jonathan Wight, under the MIT License; see
[`THIRD_PARTY_NOTICES.md`](gaussian_splatting_rviz_plugins/THIRD_PARTY_NOTICES.md).
The compressed transport uses Zstandard, which an application that links it
statically has to credit; see the codec's
[`THIRD_PARTY_NOTICES.md`](gaussian_splatting_codec/THIRD_PARTY_NOTICES.md).
