# Compressing Gaussian splats for the network

Status: the message and both formats are fixed and implemented, in
`gaussian_splatting_msgs` and `gaussian_splatting_codec` (2026-12-03), and
`gaussian_splatting_transport` carries them as its `compressed` transport (see
[The transport as built](chunked_splat_streaming.md#the-transport-as-built)).
The comparison below
was measured on 2026-12-01 and 2026-12-02 with Python prototypes; see
[The C++ codec](#the-c-codec) for the implementation.

`GaussianSplats` stores every field as float32, which is 236 bytes per
Gaussian at SH degree 3 (232 for 2DGS). The SH coefficients are 192 of those
bytes, 81%. Locally this costs nothing worth saving
([Same machine](chunked_splat_streaming.md#same-machine)). Across a network,
a 2 M-Gaussian map is 478 MB, about 38 s at 100 Mbit/s.

This note compares the ways to compress it and specifies two formats:

- `int-step-zstd`, lossy;
- `float32-shuffle-zstd`, lossless.

The `compressed` plugin of a transport package, `gaussian_splatting_transport`,
carries both, the way `image_transport`'s `compressed` plugin carries JPEG and
PNG images. The package is designed in
[`chunked_splat_streaming.md`](chunked_splat_streaming.md#transport).

## Decision

- **Quantise every attribute to integers, sort, entropy-code each stream.**
  - The Gaussians are sorted along a Morton curve. Rendering sorts them by
    depth anyway, so their order carries nothing.
  - Positions are fixed point, stored as differences from the previous
    Gaussian. Scales and opacities use spz's 8-bit formulas. Rotations take
    23 bits.
  - The colours are quantised with a fixed step and no range: DC as int16 at
    a step of 1/64, the higher coefficients as int8 at 1/32. The rare value
    beyond the int8 range escapes to a float16 stream of its own.
  - The step was chosen and measured for sRGB colours. A DC step of 1/64 is
    a colour step of about 1/227, roughly 8 bits. PQ and HLG colours need 10
    bits or more, and linear colours, having no range, are not suited to a
    fixed step at all; neither has been measured yet. Until it is, send them
    with `float32-shuffle-zstd`.
  - Each stream is then zstd-compressed.
- **About 27 to 29 bytes per Gaussian, 8 to 8.6 times smaller.** The PSNR
  loss stays within 0.07 dB on all three test maps, including the online
  map, whose colours defeat every fixed-range scheme. Its error does not
  depend on the largest value in the message.
- **A transport plugin carries it.** `gaussian_splatting_transport`'s
  `compressed` plugin publishes it on `<topic>/compressed` as
  `CompressedGaussianSplats` (see [Message](#message)).
  - Publishers publish plain `GaussianSplats`, and subscribers receive it.
  - A subscriber on the same machine takes the base topic and costs no
    encoding.
  - `GaussianSplats` itself is unchanged.
- **The same plugin has a lossless format.** `float32-shuffle-zstd`
  byte-shuffles each float32 array and compresses it with zstd.
  - It is 1.18 to 1.21 times smaller, and every value comes back bit for
    bit. No lossless method measured beat 1.27 (see [Lossless](#lossless)).
  - **The publisher chooses the format** with the plugin's `format`
    parameter. The default is `int-step-zstd`. This is as
    `compressed_image_transport` chooses between JPEG and PNG.
  - Every subscriber of `<topic>/compressed` therefore gets the same format.
    A subscriber that needs exact values while the publisher sends the lossy
    format takes `<topic>` instead. The lossless format would only have
    saved it about 17%, so it does not need a topic of its own.

## What was measured

Three maps of Mip-NeRF 360 Garden:

| Map | Gaussians | Rasteriser | Uncompressed PSNR |
|---|---|---|---|
| 3DGS: original 3DGS training, 30k steps | 5,995,397 | classic, eps2d 0.3 | 27.41 dB |
| 2DGS: the 2DGS reference training, 30k steps | 2,500,261 | 2DGS surfels | 26.70 dB |
| Online map: ReSplat initialisation and `online_splat_map.py` optimisation, 76 s, capped | 2,023,990 | antialiased, eps2d 0.1 | 24.71 dB |

- **Quality.** Each scheme encodes and decodes the map. The decoded map is
  rendered with gsplat at Garden's 24 held-out views (every 8th image, full
  `images_4` resolution). The table reports PSNR against the photographs, as
  a loss from the uncompressed map's PSNR. PSNR against the uncompressed
  render was also recorded, and ranks the schemes the same way.
- **Sizes.** Payload only: per-message headers and ranges are tens of bytes.
- **Time.** CPU, single-threaded Python/numpy, except spz (its own C++
  library through Python bindings). It is an upper bound for a C++ codec.
  The machine was Shannon (i9-14900KF).
- **Units.** Positions are in COLMAP units (online map, 2DGS) or gsplat's
  normalised units (3DGS), not metres. Position quantisation cost nothing
  measurable in either (below), but the step has to be checked again on a
  metric map.

The benchmark script and the maps are not in the repository: the maps are
derived from a dataset whose licence has not been checked.

## Results

Two rounds:

- The first compared existing codecs and found that μ-law companding of the
  colours survives the online map.
- The second refined that scheme, and replaced μ-law with a fixed step.

### First round: existing codecs and μ-law

Schemes:

| Scheme | What it is |
|---|---|
| SH 0 | `sh_degree` lowered to 0: the only reduction the message allows today |
| fp16 | everything but positions in half precision |
| q8+zstd | spz's quantisation with SH at 8 bits, each stream zstd level 3 |
| spz | the spz library (v4) with its default SH bits (5 for degree 1, 4 above) |
| Draco | Draco sequential point-cloud coding: positions at 20 bits, the other attributes as spz's default integers |
| **μ-law 8/6** | q8 geometry; colours μ-law companded, DC 8 bits, higher degrees 6 bits; zstd per stream |
| μ-law 8/5 | the same with the higher degrees at 5 bits |
| μ-law 8/6, range per coefficient | one range per SH coefficient instead of per stream |
| lossless | float32 streams byte-shuffled, zstd level 3 |

Bytes per Gaussian (uncompressed: 236, 232, 236):

| Scheme | 3DGS | 2DGS | Online map |
|---|---|---|---|
| SH 0 | 56 | 52 | 56 |
| fp16 | 124 | 122 | 124 |
| q8+zstd | 44.3 | 46.4 | 53.2 |
| spz | 23.9 | 25.8 | 26.3 |
| Draco | 27.0 | 28.4 | 39.4 |
| **μ-law 8/6** | **46.0** | **46.6** | **35.3** |
| μ-law 8/5 | 40.4 | 40.6 | 29.8 |
| μ-law 8/6, per coefficient | 47.0 | 46.9 | 38.5 |
| lossless | 199.5 | 194.8 | 195.0 |

PSNR loss against the photographs, in dB:

| Scheme | 3DGS | 2DGS | Online map |
|---|---|---|---|
| SH 0 | 3.55 | 4.21 | 5.45 |
| fp16 | 0.00 | 0.05 | 0.00 |
| q8+zstd | 0.03 | 0.02 | 1.08 |
| spz | 0.48 | 0.45 | 1.29 |
| Draco | 0.46 | 0.45 | 1.29 |
| **μ-law 8/6** | **0.04** | **0.02** | **0.10** |
| μ-law 8/5 | 0.05 | 0.04 | 0.40 |
| μ-law 8/6, per coefficient | 0.04 | 0.02 | 0.08 |
| lossless | 0 | 0 | 0 |

Time for the online map (2 M Gaussians):

| Scheme | Encode | Decode | Per 50,000 Gaussians (scaled) | Whole map at 100 Mbit/s |
|---|---|---|---|---|
| uncompressed | | | | 38 s |
| fp16 | 0.33 s | 0.16 s | 8 / 4 ms | 20 s |
| q8+zstd | 1.00 s | 0.42 s | 25 / 10 ms | 8.6 s |
| spz | 2.82 s | 0.50 s | 70 / 12 ms | 4.3 s |
| Draco | 2.82 s | 0.97 s | 70 / 24 ms | 6.4 s |
| **μ-law 8/6** | **1.56 s** | **0.56 s** | **39 / 14 ms** | **5.7 s** |
| lossless | 1.46 s | 1.25 s | 36 / 31 ms | 32 s |

The 3DGS map takes about three times as long, in proportion to its count.

### Second round: order, deltas and a fixed step

Each refinement was added to μ-law 8/6 in turn. The fixed-step schemes have
all three refinements:

| Scheme | What it is |
|---|---|
| + Morton | the Gaussians sorted along a Morton curve before encoding |
| + delta positions | the fixed-point positions as differences from the previous Gaussian |
| + 23-bit rotations | smallest three at 6 magnitude bits per component instead of 9 |
| step a/b | colours at a fixed step, no range: DC as int16 at a step of a, higher coefficients as int8 at b, values beyond ±127 steps escaped to float16 |
| **`int-step-zstd`** | **step 1/64 / 1/32** |

Bytes per Gaussian:

| Scheme | 3DGS | 2DGS | Online map |
|---|---|---|---|
| μ-law 8/6 | 46.0 | 46.6 | 35.3 |
| + Morton | 42.9 | 44.3 | 26.8 |
| + delta positions | 40.6 | 41.3 | 23.8 |
| + 23-bit rotations | 39.5 | 40.2 | 22.7 |
| step 1/64 / 1/16 | 22.2 | 24.2 | 23.2 |
| step 1/32 / 1/32 | 27.0 | 29.0 | 28.3 |
| **`int-step-zstd`** | **27.4** | **29.5** | **28.7** |
| step 1/64 / 1/64 | 32.9 | 34.9 | 37.7 |

Step 1/64 / 1/16 was measured with DC as int8 plus escapes. At the same
step, int16 DC changed the other schemes' sizes by 0 to −0.3 bytes and left
their PSNR unchanged.

PSNR loss against the photographs, in dB, and PSNR against the uncompressed
render in brackets:

| Scheme | 3DGS | 2DGS | Online map |
|---|---|---|---|
| μ-law 8/6 | 0.04 (46.9) | 0.02 (50.0) | 0.10 (41.5) |
| + Morton, + delta positions | unchanged | unchanged | unchanged |
| + 23-bit rotations | 0.04 (46.5) | 0.03 (48.2) | 0.11 (40.7) |
| step 1/64 / 1/16 | 0.17 (41.2) | 0.13 (41.9) | 0.09 (41.5) |
| step 1/32 / 1/32 | 0.07 (44.7) | 0.05 (46.0) | 0.04 (45.2) |
| **`int-step-zstd`** | **0.07 (44.8)** | **0.04 (46.1)** | **0.03 (45.3)** |
| step 1/64 / 1/64 | 0.04 (46.3) | 0.03 (48.1) | 0.02 (47.1) |

Time for the online map, numpy as before:

| Scheme | Encode | Decode | Per 50,000 Gaussians (scaled) | Whole map at 100 Mbit/s |
|---|---|---|---|---|
| μ-law 8/6 with all three refinements | 1.80 s | 0.49 s | 44 / 12 ms | 3.7 s |
| **`int-step-zstd`** | **1.38 s** | **0.41 s** | **34 / 10 ms** | **4.6 s** |

## Findings

**Lowering the SH degree is the most expensive way to save bytes.**

- Degree 0 saves 76% and costs 3.5 to 5.5 dB.
- On the online map, every truncation costs more than 5 dB, degree 2
  included (18.76 dB against 24.71). Its higher-degree coefficients are large
  and cancel each other, so removing some of them is worse than removing
  all.
- `online_splat_map.py --publish-sh-degree` below 3 should not be used to
  save bandwidth.

**Fixed quantisation ranges fail on optimised maps.**

- spz quantises DC over ±3.33 and the higher coefficients over ±1. That holds
  for the original 3DGS map: no higher coefficient exceeds ±1.28, and
  clipping to ±1 changes no rendered pixel.
- In the online map, 10.5% of the higher coefficients exceed ±1 (29.6% of
  Gaussians have at least one). They reach 38, and DC reaches −57. Nothing
  in its optimisation bounds them.
- **The colours carry the whole loss.** Quantising one attribute at a time
  on the online map gave these PSNRs against the uncompressed render:
  - positions 59.5 dB, scales 54.9 dB, rotations 67.5 dB, opacities 67.4 dB;
  - DC 27.8 dB, higher coefficients 29.6 dB.
- Clipping alone, without quantising, gives the same 29.6 dB.
- Every scheme built on spz's ranges (q8, spz, Draco here) therefore loses
  about 1 dB on the online map, however many bits it spends. A feed-forward
  model's output is not bounded either.

**μ-law companding was the first fix.** A fixed step replaced it in the
second round (below).

- **Linear scaling by the largest magnitude is no fix.** Even with a range
  per coefficient it keeps the outliers but spreads 64 levels over ranges of
  up to ±38. The online map then loses 3.6 dB at 6 bits.
- **μ-law (G.711, μ = 255) keeps both ends.** Small values get fine steps and
  outliers coarse ones. The same scheme costs at most 0.05 dB on the two
  bounded maps.
- **A range per coefficient is not worth it.** It gains 0.02 to 0.06 dB and
  costs 1 to 3 bytes. A chunked stream gets a local range anyway, since each
  chunk is encoded on its own.
- **Prior use.** CC-4DGS (Park and Rhee, IEEE TVCG 2026) companded the
  long-tailed dynamic indicator of 4D Gaussians with μ-law, but kept DC in
  full precision and vector-quantised the higher coefficients. We found no
  use of it on SH coefficients.
- **The non-uniform alternative.** "Non-Uniform Quantisation for 3DGS
  Compression" (Van hauwermeiren, Rondao Alface, Munteanu, 2026) proposes
  weighted Lloyd-Max quantisation, for MPEG's 3DGS standardisation. It fits
  its levels to each map by iteration. Run on a histogram of the values, the
  fit is cheap enough for a stream. It was not measured; see the fixed step
  below for why little gain is expected.

**8-bit μ-law is larger than 8-bit linear on a bounded map.**

- On the 3DGS map, μ-law at 8/8 is 57.5 bytes against 44.3. Companding spreads
  values that linear quantisation would pile on a few codes, so zstd gains
  less.
- At 6 bits it matches linear's size and quality (46.0 bytes, 0.04 dB).

**The order of the Gaussians is free, and sorting it pays most on the online
map.**

- Rendering sorts the Gaussians by depth every frame, and a chunk replaces
  its Gaussians whole. Nothing reads meaning into their order, so the encoder
  may reorder them and need not send the permutation. The lossless format
  cannot, since restoring the order costs 3.2 bytes per Gaussian.
- A Morton order saves 2.3 to 3.1 bytes on the two trained maps and 8.5 on
  the online map. There the higher coefficients alone fall from 18.5 to 10.9
  bytes. The online map stores its Gaussians in the order they were added,
  so spatial neighbours, which have similar colours, lie far apart in the
  arrays.
- Differences from the previous Gaussian then shrink the positions from
  about 7 bytes to 2.3 to 3.8.
- Neither changes a rendered pixel. Sorting adds 0.4 s to the online map's
  numpy encode and 1.7 s to the 6 M-Gaussian 3DGS map's.

**23-bit rotations are nearly free.** They save 1.1 bytes. PSNR against the
uncompressed render drops by 0.4 to 1.8 dB but stays above 40 dB, and the
loss against the photographs grows by 0.01 dB at most.

**A fixed step with escapes beats μ-law.**

- **Smaller on bounded maps at the same quality.** On the 3DGS map, step
  1/64 / 1/64 is 32.9 bytes against μ-law's 39.5, both at 46.3 to 46.5 dB
  against the uncompressed render. On 2DGS it is 34.9 against 40.2 at 48.1
  to 48.2 dB. On the online map the two are level: step 1/64 / 1/16 is 23.2
  bytes against 22.7, at 41.5 against 40.7 dB.
- **The same error everywhere.** A fixed step bounds every value's error by
  half the step, whatever the rest of the message holds. At step 1/32 the
  three maps reach 44.8, 46.1 and 45.3 dB against the uncompressed render.
  μ-law reaches 46.5, 48.2 and 40.7: its range follows the largest value, so
  one outlier coarsens a whole message.
- **The step is a quality setting.** It is in the payload header, so a
  publisher can trade size for quality without a new format, like a JPEG
  quality.
- **Why it works.** With an entropy coder behind it, a uniform quantiser is
  close to optimal (Gish and Pierce, 1968). Most coefficients fall on a few
  codes near zero, which zstd packs tightly. The outliers get escapes, and
  they are rare: 1.7% of the online map's higher coefficients at step 1/32,
  none in the other two maps. Their float16 stream costs 0.9 bytes per
  Gaussian there.
- **Encoding is faster**, with no logarithm per coefficient: 1.38 s against
  1.80 s for the online map.

**DC needs int16.**

- As int8 at a step of 1/64, DC spans only ±2. 20% of the online map's DC
  values escaped, and 2 to 6% in the other maps.
- As int16 at the same step it spans ±512, and none escaped. Zigzag coding
  and byte planes keep the high bytes as zeros, which zstd removes. It saves
  0.3 bytes on the online map and the same quality.
- A step of 1/32 would save another 0.35 to 0.45 bytes for at most 0.01 dB
  against the photographs. 1/64 is kept anyway: with the SH constant 0.282
  it is a colour step of about 1.1/255, an 8-bit display's. At 1/32 it is
  2.2/255, which may show as banding in smooth gradients that PSNR does not
  register. Not checked visually.

**The other candidates.**

- **spz** is the smallest and well specified, under the MIT licence. Its
  fixed ranges are the problem above. Its file container is not needed
  inside a ROS message, whose fields already carry the attributes.
- **Draco**:
  - Its kd-tree coding treats all attributes as one point of the
    position's bit width, so it is unusable for 59 attributes.
  - Its sequential coding is slightly larger than spz at the same
    quantisation, and twice as slow to decode.
  - It helps positions only, which are 9 bytes per Gaussian before entropy
    coding, and all four geometry streams 14 bytes after it.
- **Lossless** float compression saves 17 to 21%. See [Lossless](#lossless).
- **fp16** is lossless in practice, but saves only half.
- **Vector quantisation of the SH** replaces each Gaussian's 45 higher
  coefficients with an index into a codebook fitted by k-means. It might
  reach 15 to 20 bytes per Gaussian, but the fit takes seconds, the codebook
  costs about 370 KB per message, and it typically loses 0.1 to 0.5 dB
  without fine-tuning. It could suit a slow link or an archived snapshot.
  Not measured.
- **Not applicable:** codecs trained per scene (anchor-based ones such as
  HAC), which encode a different representation, not any message's
  Gaussians; and image-based layouts (Self-Organizing Gaussians, PlayCanvas
  SOG), whose sorting needs iterative GPU work and whose gains come mostly
  from spatial order and codebooks, covered above.

## Lossless

A second measurement asked how far exact compression of the message's float32
arrays can go:

- linear scales and opacities, xyzw quaternions, as `GaussianSplats`
  carries them;
- every variant decoded again and compared bit for bit, and all matched;
- single-threaded, on the same three maps.

Variants:

- **zstd level.** zstd at levels 1, 3, 9 and 19, and xz (LZMA) as a stronger
  entropy coder.
- **Shuffling.** Byte shuffling (byte k of every value together), or bit
  shuffling. Either over each array as it is interleaved in the message, or
  separately per component.
- **Spatial order and deltas.** Morton (Z-order) reordering, which keeps the
  set of Gaussians but not their order, plus an XOR or integer delta with the
  previous Gaussian.

Ratio to the uncompressed message (encode time in brackets):

| Variant | 3DGS | 2DGS | Online map |
|---|---|---|---|
| zstd 3 | 1.09 | 1.10 | 1.07 |
| **byte shuffle + zstd 3** | **1.18** (6.4 s) | **1.19** (2.6 s) | **1.21** (1.9 s) |
| byte shuffle + zstd 1 | 1.19 (5.5 s) | 1.20 (2.2 s) | 1.20 (1.7 s) |
| byte shuffle + zstd 19 | 1.22 (276 s) | 1.23 (107 s) | 1.27 (83 s) |
| per component, byte shuffle + zstd 3 | 1.17 | 1.17 | 1.16 |
| Morton, per component, byte shuffle + zstd 3 | 1.21 | 1.21 | 1.23 |
| Morton, per component, XOR, bit shuffle + zstd 3 | 1.21 | 1.21 | 1.25 |
| Morton, per component, bit shuffle + xz | 1.20 (266 s) | 1.20 (94 s) | 1.24 (75 s) |

- **The cost of restoring the order.** It takes about 3.2 bytes per Gaussian
  to store the permutation. With it, the Morton variants fall to 1.18 to
  1.23, level with plain byte shuffling.
- **Combining the best layout per attribute.** That means Morton and XOR for
  positions, and the interleaved array for SH. Estimated from the
  per-attribute sizes, not measured:
  - 1.21 to 1.25 with zstd 9;
  - 1.23 to 1.29 with zstd 19 on SH.

Where the bytes go, with byte shuffle and zstd 3, on the online map:

| Array | Uncompressed | Compressed | Saved |
|---|---|---|---|
| sh_rest | 180 B | 148 B | 18% |
| quats | 16 B | 13.5 B | 16% |
| means | 12 B | 10.0 B (7.5 B with Morton and XOR) | 17% (37%) |
| scales | 12 B | 10.0 B | 17% |
| sh_dc | 12 B | 10.0 B | 17% |
| opacities | 4 B | 3.2 B | 20% |

Findings:

- **The higher SH coefficients bound it.** They are 76% of the message and
  compress by 16 to 19% on all three maps. Below the exponent, a trained
  float32's mantissa is close to noise, which no lossless coder removes.
- **The entropy coder is not the limit.** xz is no better than zstd 19. Both
  encode about 40 times slower than zstd 3 for 3 to 4% less size.
- **Spatial order helps positions only.** Means go from 10 to 7.5 bytes; the
  other arrays barely change.
- **Per-component layouts hurt SH.** They give 156 bytes against 148
  interleaved.
- **Deltas and bit shuffling are inconsistent.** XOR helps a little on the
  online map and loses on the other two.
- **zstd 1 is as good as zstd 3** on these arrays, and slightly better on two
  of the three maps.

Choice, for the `float32-shuffle-zstd` format of the `compressed` plugin:

- Byte-shuffle each array as the message lays it out, then compress with
  zstd level 1 (a parameter).
- Keep the order.
- At 83% of the message, it is within 4 to 6% of the best measured or
  estimated, without sorting or deltas.
- In numpy it took 1.7 s each way for the 2 M-Gaussian online map. zstd
  and an unshuffle in C++ should be several times faster; not measured.

## Message

This is the `compressed` plugin's message on the wire, as
`sensor_msgs/CompressedImage` is `compressed_image_transport`'s. Publishers
and subscribers that go through the transport never handle it. It is a
message of its own anyway, in `gaussian_splatting_msgs`, so that bags and
tools without the plugin can still read what was sent. Its `format` field
says which of the two formats `data` holds.

`gaussian_splatting_msgs/msg/CompressedGaussianSplats.msg`:

```
# A collection of N Gaussian splatting primitives, as in GaussianSplats, with
# the per-primitive arrays encoded together in one byte array. The fields
# outside data have GaussianSplats' meaning. This is what
# gaussian_splatting_transport's compressed plugin sends on
# <topic>/compressed; publishers and subscribers that go through the transport
# handle GaussianSplats instead.

std_msgs/Header header

uint8 TYPE_3DGS=0
uint8 TYPE_2DGS=1
uint8 type

uint8 RASTERIZE_MODE_CLASSIC=0
uint8 RASTERIZE_MODE_ANTIALIASED=1
uint8 rasterize_mode

float32 eps2d 0.3
uint8 sh_degree

# The primitive count N. data encodes N primitives with GaussianSplats' array
# sizes for this type and sh_degree.
uint32 count

# How data is encoded:
#   "int-step-zstd"         lossy: every attribute quantised to integers,
#                           colours at a fixed step, each stream
#                           zstd-compressed. The primitives may come in a
#                           different order from the one published.
#   "float32-shuffle-zstd"  lossless: GaussianSplats' float32 arrays, each
#                           byte-shuffled and zstd-compressed.
# Both are specified in docs/splat_compression.md. A subscriber rejects a
# format it does not know.
string format

uint8[] data
```

- **The plugin name is generic; the format names the codec.** This follows
  `compressed_image_transport`: its plugin is `compressed` and its
  `CompressedImage.format` says `jpeg` or `png`, lossy or lossless, as the
  publisher chose. A later codec, or a new version of one, is a new format
  string on the same plugin, topic and message. A separate plugin is only
  worth it when different subscribers must get different formats at the
  same time.
- **The format names** follow one pattern: what the values become, how they
  are transformed, and the entropy coder.
  - `int-step-zstd`: integers, colours at a fixed step, zstd per stream.
  - `float32-shuffle-zstd`: the float32 values themselves, byte-shuffled,
    zstd per stream.
- **The chunked stream has its own wire message.** A transport carries one
  message type whole, so chunks need `CompressedGaussianSplatsChunks`. It is
  `GaussianSplatsChunks` with this message in place of `GaussianSplats`
  (`chunked_splat_streaming.md`).
- **Why `GaussianSplats` stays as it is.** Changing it would change its type
  hash, so recorded bags and existing publishers would no longer match.
- **The attributes are copied, not embedded.** Embedding `GaussianSplats`
  with empty arrays would carry six empty arrays and leave it ambiguous which
  copy of the data counts.

### Conventions of both payloads

- **Byte order.** Little-endian throughout.
- **Rounding.** round(x) is to the nearest integer, ties to even (C's
  `nearbyint` in the default rounding mode, numpy's `rint`). It is computed
  in double precision from the float32 values.
- **Streams.** Each stream is a uint32 byte count followed by that many
  bytes.
  - An empty stream has a byte count of 0 and no bytes.
  - A non-empty stream is exactly one zstd frame, and the frame must declare
    its content size. The decoder rejects a frame whose declared size is not
    the size the message's fields imply, before allocating anything.
  - The zstd level is the encoder's choice and does not affect decoding.
- **Rejection.** A decoder rejects a payload that is truncated, has bytes
  after its last stream, or has a stream of the wrong size. It never trusts
  the payload.

### The "int-step-zstd" payload

A fixed header of 36 bytes:

```
float64 origin[3]      positions are stored relative to this point
uint8   position_bits  fractional bits of the positions (12: steps of 1/4096 m)
uint8   rotation_bits  magnitude bits per rotation component (6)
uint8   reserved[2]    0
float32 dc_step        quantisation step of sh_dc (1/64)
float32 sh_step        quantisation step of sh_rest (1/32)
```

A decoder rejects a header whose origin is not finite, whose position_bits
exceeds 30, whose rotation_bits is outside 1 to 9, whose reserved bytes are
not 0, or whose steps are not finite and positive.

After the header come eight streams, in the order below. Each stream is a
uint32 byte count, then one zstd frame of the stream's bytes. There are N
primitives, S scales per primitive (3, or 2 for 2DGS), and K − 1 higher SH
coefficients. E_dc and E_sh are the numbers of escaped values.

| Stream | Bytes before zstd | Encoding |
|---|---|---|
| positions | 12 N | per-axis differences of fixed-point positions, zigzag uint32, byte planes (below) |
| scales | S N | round((ln max(s, 10⁻³⁰) + 10) · 16), clamped to 0..255: s from 45 µm to 380 m, in steps of 6.5% |
| rotations | 3 N | "smallest three" in 23 bits (below) |
| opacities | N | round(α · 255), clamped to 0..255 |
| sh_dc | 6 N | int16 codes (below), zigzag uint16, byte planes, in `sh_dc` order |
| sh_dc escapes | 2 E_dc | float16, the escaped sh_dc values in order |
| sh_rest | 3 N (K − 1) | int8 codes (below), in `sh_rest` order |
| sh_rest escapes | 2 E_sh | float16, the escaped sh_rest values in order |

**Values.** Every value in the message must be finite; the encoder rejects
a message that is not. (`float32-shuffle-zstd` carries any value.)

**Order.** The encoder may put the primitives in any order, and the decoded
message holds them in that order. A subscriber must not match primitives
across messages by index. Nothing in this package does, and a chunk is
replaced whole. The decoder does not need to know the order; the library's
encoder uses this one:

- each axis of the positions is quantised to 21 bits over the bounding box:
  round((p − low) · ((2²¹ − 1) / (high − low))), or 0 where high equals low;
- the three are interleaved bit by bit into a key, x in bit 0, y in bit 1,
  z in bit 2;
- the primitives are sorted by key, keeping the message order of equal keys.

**Positions.** For primitive i and each axis:

- q_i = round((p_i − origin) · 2^position_bits), clamped to ±(2^23 − 1);
- d_i = q_i − q_(i−1), with q_(−1) = 0;
- z_i = (d_i << 1) XOR (d_i >> 31), the zigzag code, as uint32.
- The 3N codes are laid out axis by axis, all x, then all y, then all z.
  Byte k of code j goes to position k · 3N + j, for k from 0 to 3.
- The decoder undoes the zigzag code, takes a running sum, and returns
  q · 2^−position_bits + origin, rounded to float32.
- The library's encoder takes the origin at the centre of the bounding box
  and lowers position_bits from the requested 12 until the primitive
  farthest from the origin fits in the 24 bits, so that nothing is clamped.

**Rotations.** Take the quaternion in ROS order (x, y, z, w) and normalise
it; a zero quaternion becomes (0, 0, 0, 1). Its largest-magnitude component
is the first of the largest, and the quaternion is negated if needed so that
this component is positive. With m = rotation_bits and w = m + 1:

- Bits 3w and 3w + 1 hold that component's index, 0 to 3.
- The other three components, in increasing index order, take w-bit fields
  from bit 0. In each field, bit m is the sign and bits 0 to m − 1 hold
  round((2^m − 1) · |c| / √½), at most 2^m − 1. The sign bit is set when c
  is negative.
- The word takes ceil((3w + 2) / 8) bytes: 3 at m = 6.
- The decoder takes each of the three as (field / (2^m − 1)) · √½ with its
  sign, and restores the largest component as √max(0, 1 − sum of the
  squares of the other three).

**Colour codes.** For a coefficient x and step t, let q = round(x / t).

- sh_dc: if |q| ≤ 32767, the code is q. Otherwise the code is −32768 and x
  goes to the sh_dc escape stream: clamped to float16's ±65504 and rounded
  to float16, to nearest with ties to even. The codes
  are zigzag-coded to uint16 and laid out in byte planes, all low bytes,
  then all high bytes.
- sh_rest: if |q| ≤ 127, the code is q, as int8. Otherwise the code is −128
  and x goes to the sh_rest escape stream.
- To decode, x = code · t in float32, except that each escape code takes
  the next value of its escape stream.
- The escape streams' frames are empty when nothing escapes, and sh_rest's
  frame is empty when `sh_degree` is 0.

**What differs from what was measured.**

- The measured encoder used no origin.
- It used the PLY order (w, x, y, z) for the rotation index. A permutation of
  the index changes nothing in quality or size.
- The format adds the origin so that positions keep their step far from the
  frame's origin. At 12 fractional bits, 24 bits reach ±2048 m from it.
- The library sets the origin to the centre of the message's bounding box,
  which for a spatial chunk is about its block's centre.
- The measured Morton order quantised the positions to 21 bits per axis over
  the bounding box, as the library's encoder does. The format leaves the
  order to the encoder.
- The measured encoder did not clamp escaped values to float16's range. No
  value came near it: the largest was 57.

### The "float32-shuffle-zstd" payload

No header beyond the message's own fields. Six streams
follow, one per `GaussianSplats` array, in field order: means, scales,
quats, opacities, sh_dc, sh_rest. Each stream is a uint32 byte count, then
one zstd frame.

- **Values.** A frame holds the array's M float32 values exactly as
  `GaussianSplats` lays them out (xyz interleaved, and so on), byte-shuffled.
  Byte k of value i goes to position k · M + i, for k from 0 to 3.
- **sh_rest at degree 0.** It is an empty frame when `sh_degree` is 0.
- **Decoding.** The decoder decompresses and unshuffles. The arrays are then
  identical, bit for bit, to the ones published.
- **zstd level.** It is the plugin's choice, default 1. It does not affect
  decoding.

## The C++ codec

`gaussian_splatting_codec` implements both formats in C++17 with no ROS
dependency, on top of zstd from `zstd_vendor`. Its interface
(`codec.hpp`) takes and returns the six arrays as `GaussianSplats` lays them
out, so the transport plugin can move decoded arrays straight into a
message. Every failure is a `CodecError`.

Checks, run by `colcon test` and by `tools/check_linux_build.sh` on Linux:

- **Against a Python reference.** `test/splat_codec_reference.py`
  implements both formats from this note, in numpy. On synthetic scenes that
  reach every clamp, escape and edge case, the C++ and Python encoders
  produce the same header and the same streams byte for byte, and each
  decoder decodes both encoders' payloads to the same arrays bit for bit.
  This holds on the Mac (clang, arm64) and on Shannon (GCC 11, x86-64, zstd
  1.4.8). Exact agreement needs the library built without fused
  multiply-adds, which its CMake file sets.
- **Malformed payloads.** Every truncation of a payload is rejected, and
  thousands of payloads with bytes changed at random decode or are rejected.
  Run under AddressSanitizer and UndefinedBehaviorSanitizer, nothing reads
  out of bounds.

On the three maps of [What was measured](#what-was-measured), on Shannon
(i9-14900KF, one thread):

| Map | `int-step-zstd` | PSNR loss (vs uncompressed render) | `float32-shuffle-zstd` |
|---|---|---|---|
| 3DGS | 27.5 bytes, 8.57x | 0.06 dB (44.8 dB) | 1.19x, bit exact |
| 2DGS | 29.6 bytes, 7.84x | 0.04 dB (46.1 dB) | 1.19x, bit exact |
| Online map | 28.8 bytes, 8.20x | 0.03 dB (45.3 dB) | 1.20x, bit exact |

These match the Python prototype's measurements above to within 0.1 bytes
and 0.01 dB.

**Chunks cost nothing.** Each map was also split into spatial chunks of at
most 50,000 Gaussians (by halving along the longest axis), and each chunk
encoded on its own. `int-step-zstd` stayed within 0.1 bytes per Gaussian of
the whole map on all three. `float32-shuffle-zstd` got smaller, 1.20 to
1.25x, since a chunk groups neighbours in its arrays.

**Time.** Per chunk of 31,000 to 47,000 Gaussians, encoding took 10.6 to
16.1 ms and decoding 2.7 to 3.7 ms. Scaled to 50,000 Gaussians that is
16 to 17 ms to encode and 4 ms to decode, about 2 and 2.5 times faster than
numpy. Whole maps were slower per Gaussian than chunks: the online map took
0.85 s to encode and 0.29 s to decode in one message.

- **Encoding** is mostly zstd level 3 on the higher SH coefficients. The
  rest is reading the arrays in Morton order, which is random in memory;
  the encoder prefetches ahead, which saved a quarter of the time on a 2 M
  synthetic scene on the M3. zstd level 1, or a thread per stream, would cut it
  further if a publisher needs it.
- **Decoding** 4 ms per 50,000 Gaussians fits in a frame if the display
  decodes one chunk per frame. It has yet to be timed inside the display.

## Open questions

- **Look at the colour steps.** Check DC at 1/64 and 1/32, and the higher
  coefficients at 1/32 and 1/16, by eye on smooth gradients such as sky,
  not only by PSNR.
- **A step per SH degree.** Degree 1 may deserve a finer step than degrees 2
  and 3, as spz gives it more bits. The header would then carry three steps,
  which makes it a new format string.
- **Bound the colours in the optimiser.** Unbounded colours now cost only
  escapes, 0.9 bytes per Gaussian on the online map, so this matters less
  than it did for fixed ranges. The SH schedule from the optimiser ablation
  would also bound them. Not tested.
- **Measure positions in metres.** The 1/4096 step was checked in COLMAP
  units only. A metric map from a robot needs its own check.
- **Time the decoder inside the display**, per chunk, against the frame
  budget, and the encoder against the publisher's rate (see
  [The C++ codec](#the-c-codec) for the times on their own).
