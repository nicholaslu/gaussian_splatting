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

uint8 COLOR_ENCODING_SRGB=0
uint8 COLOR_ENCODING_LINEAR=1
uint8 COLOR_ENCODING_PQ=2
uint8 COLOR_ENCODING_HLG=3
uint8 color_encoding

float32 reference_white_nits 203.0

uint8 COLOR_PRIMARIES_BT709=0
uint8 COLOR_PRIMARIES_P3_D65=1
uint8 COLOR_PRIMARIES_BT2020=2
uint8 color_primaries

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
