"""GaussianSplats and GaussianSplatsChunks to and from their compressed forms.

What the compressed transport does to each message, in Python, through the C++
codec. The C++ counterpart is compression.hpp.
"""

import array
from dataclasses import dataclass

from gaussian_splatting_msgs.msg import CompressedGaussianSplats
from gaussian_splatting_msgs.msg import CompressedGaussianSplatsChunks
from gaussian_splatting_msgs.msg import GaussianSplats
from gaussian_splatting_msgs.msg import GaussianSplatsChunks

from . import _codec
from ._codec import FLOAT32_SHUFFLE_ZSTD
from ._codec import INT_STEP_ZSTD

COMPRESSED_TYPES = {
    GaussianSplats: CompressedGaussianSplats,
    GaussianSplatsChunks: CompressedGaussianSplatsChunks,
}


@dataclass
class CompressionOptions:
    """The compressed transport's settings; the defaults are C++'s."""

    format: str = INT_STEP_ZSTD
    position_bits: int = 12
    rotation_bits: int = 6
    dc_step: float = 1.0 / 64.0
    sh_step: float = 1.0 / 32.0
    int_step_zstd_level: int = 3
    float32_shuffle_zstd_level: int = 1

    def check(self):
        """Raise ValueError for settings the codec would refuse."""
        if not _codec.is_known_format(self.format):
            raise ValueError(f'unknown format "{self.format}"')
        e = array.array('f')
        empty = (0, 0, e, e, e, e, e, e)
        _encode(empty, self, INT_STEP_ZSTD)
        _encode(empty, self, FLOAT32_SHUFFLE_ZSTD)


def _arrays(msg):
    return (msg.type, msg.sh_degree, msg.means, msg.scales, msg.quats,
            msg.opacities, msg.sh_dc, msg.sh_rest)


def _encode(arrays, options, fmt):
    if fmt == INT_STEP_ZSTD:
        return _codec.encode_int_step(
            *arrays, position_bits=options.position_bits,
            rotation_bits=options.rotation_bits, dc_step=options.dc_step,
            sh_step=options.sh_step, zstd_level=options.int_step_zstd_level)
    if fmt == FLOAT32_SHUFFLE_ZSTD:
        return _codec.encode_float32_shuffle(
            *arrays, zstd_level=options.float32_shuffle_zstd_level)
    raise ValueError(f'unknown format "{fmt}"')


def _compress_splats(msg, options):
    out = CompressedGaussianSplats()
    out.header = msg.header
    out.type = msg.type
    out.rasterize_mode = msg.rasterize_mode
    out.eps2d = msg.eps2d
    out.sh_degree = msg.sh_degree
    out.color_encoding = msg.color_encoding
    out.reference_white_nits = msg.reference_white_nits
    out.color_primaries = msg.color_primaries
    out.count = len(msg.means) // 3
    out.format = options.format
    out.data = _encode(_arrays(msg), options, options.format)
    return out


def _decompress_splats(msg):
    out = GaussianSplats()
    out.header = msg.header
    out.type = msg.type
    out.rasterize_mode = msg.rasterize_mode
    out.eps2d = msg.eps2d
    out.sh_degree = msg.sh_degree
    out.color_encoding = msg.color_encoding
    out.reference_white_nits = msg.reference_white_nits
    out.color_primaries = msg.color_primaries
    (out.means, out.scales, out.quats, out.opacities, out.sh_dc,
     out.sh_rest) = _codec.decode(msg.format, msg.type, msg.sh_degree, msg.count, msg.data)
    return out


def _each_chunk(chunks, f):
    out = []
    for i, chunk in enumerate(chunks):
        try:
            out.append(f(chunk))
        except ValueError as e:
            raise type(e)(f'chunk {i}: {e}') from e
    return out


def _copy_revision(msg, out):
    out.header = msg.header
    out.session = msg.session
    out.revision = msg.revision
    out.revision_chunks = msg.revision_chunks
    out.snapshot = msg.snapshot
    out.ids = msg.ids
    out.removed_ids = msg.removed_ids
    return out


def compress(msg, options=None):
    """
    Compress a GaussianSplats or GaussianSplatsChunks message.

    Every field but the arrays is copied, and each chunk is encoded on its own.
    int-step-zstd reorders the primitives. Raises ValueError (CodecError for
    what the codec refuses) for a message whose arrays disagree with its type
    and sh_degree.
    """
    options = options or CompressionOptions()
    if isinstance(msg, GaussianSplats):
        return _compress_splats(msg, options)
    if isinstance(msg, GaussianSplatsChunks):
        out = _copy_revision(msg, CompressedGaussianSplatsChunks())
        out.chunks = _each_chunk(msg.chunks, lambda c: _compress_splats(c, options))
        return out
    raise TypeError(f'cannot compress {type(msg).__name__}')


def decompress(msg):
    """Decompress a CompressedGaussianSplats or CompressedGaussianSplatsChunks."""
    if isinstance(msg, CompressedGaussianSplats):
        return _decompress_splats(msg)
    if isinstance(msg, CompressedGaussianSplatsChunks):
        out = _copy_revision(msg, GaussianSplatsChunks())
        out.chunks = _each_chunk(msg.chunks, _decompress_splats)
        return out
    raise TypeError(f'cannot decompress {type(msg).__name__}')
