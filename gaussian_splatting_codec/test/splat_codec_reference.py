"""Reference implementation of the CompressedGaussianSplats payload formats.

Written from docs/splat_compression.md, in numpy, for clarity rather than
speed. test_reference.py checks the C++ library against it: the two encoders
must produce the same streams, and each decoder must decode the other's
payloads to the same arrays.

A splat set is a dict with the GaussianSplats arrays as flat float32 numpy
arrays ("means", "scales", "quats", "opacities", "sh_dc", "sh_rest") and
"type", "sh_degree" and "count".

zstd comes from the zstandard module when it is installed, and otherwise from
the system's libzstd through ctypes.
"""

import ctypes
import ctypes.util
import struct

import numpy as np

INT_STEP_ZSTD = "int-step-zstd"
FLOAT32_SHUFFLE_ZSTD = "float32-shuffle-zstd"
TYPE_3DGS = 0
TYPE_2DGS = 1
ARRAYS = ("means", "scales", "quats", "opacities", "sh_dc", "sh_rest")

POSITION_LIMIT = (1 << 23) - 1
MORTON_MAX = (1 << 21) - 1
HALF_MAX = np.float32(65504.0)


# ---- zstd ---------------------------------------------------------------------

class _Zstd:
    def __init__(self):
        try:
            import zstandard
            self._zstandard = zstandard
            return
        except ImportError:
            self._zstandard = None
        candidates = [ctypes.util.find_library("zstd"), "libzstd.so.1",
                      "/opt/homebrew/lib/libzstd.dylib", "/usr/local/lib/libzstd.dylib"]
        for name in candidates:
            if not name:
                continue
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        else:
            raise ImportError("neither the zstandard module nor libzstd was found")
        size_t = ctypes.c_size_t
        lib.ZSTD_compressBound.restype = size_t
        lib.ZSTD_compressBound.argtypes = [size_t]
        lib.ZSTD_compress.restype = size_t
        lib.ZSTD_compress.argtypes = [ctypes.c_void_p, size_t, ctypes.c_void_p, size_t,
                                      ctypes.c_int]
        lib.ZSTD_decompress.restype = size_t
        lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, size_t, ctypes.c_void_p, size_t]
        lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
        lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, size_t]
        lib.ZSTD_isError.restype = ctypes.c_uint
        lib.ZSTD_isError.argtypes = [size_t]
        self._lib = lib

    def compress(self, data, level):
        if self._zstandard:
            return self._zstandard.ZstdCompressor(level=level).compress(data)
        lib = self._lib
        bound = lib.ZSTD_compressBound(len(data))
        out = ctypes.create_string_buffer(bound)
        n = lib.ZSTD_compress(out, bound, data, len(data), level)
        if lib.ZSTD_isError(n):
            raise ValueError("zstd compression failed")
        return out.raw[:n]

    def decompress(self, data, size):
        if self._zstandard:
            out = self._zstandard.ZstdDecompressor().decompress(data, max_output_size=size)
        else:
            lib = self._lib
            declared = lib.ZSTD_getFrameContentSize(data, len(data))
            if declared != size:
                raise ValueError("zstd frame declares the wrong size")
            buf = ctypes.create_string_buffer(max(size, 1))
            n = lib.ZSTD_decompress(buf, size, data, len(data))
            if lib.ZSTD_isError(n):
                raise ValueError("zstd decompression failed")
            out = buf.raw[:n]
        if len(out) != size:
            raise ValueError("stream has the wrong size")
        return out


zstd = _Zstd()


def put_stream(out, raw, level):
    raw = bytes(raw)
    if not raw:
        out += struct.pack("<I", 0)
        return
    frame = zstd.compress(raw, level)
    out += struct.pack("<I", len(frame)) + frame


class _Reader:
    def __init__(self, data):
        self.data = bytes(data)
        self.at = 0

    def take(self, n):
        if self.at + n > len(self.data):
            raise ValueError("payload truncated")
        chunk = self.data[self.at:self.at + n]
        self.at += n
        return chunk

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))

    def stream(self, size):
        (n,) = self.unpack("<I")
        frame = self.take(n)
        if n == 0:
            if size:
                raise ValueError("stream missing")
            return b""
        return zstd.decompress(frame, size)


# ---- sizes ----------------------------------------------------------------------

def scale_components(type_):
    return 2 if type_ == TYPE_2DGS else 3


def rest_components(sh_degree):
    return 3 * ((sh_degree + 1) ** 2 - 1)


def array_sizes(type_, sh_degree, n):
    return dict(means=3 * n, scales=scale_components(type_) * n, quats=4 * n, opacities=n,
                sh_dc=3 * n, sh_rest=rest_components(sh_degree) * n)


# ---- int-step-zstd ------------------------------------------------------------

def _spread21(v):
    x = v.astype(np.uint64) & np.uint64(0x1FFFFF)
    for shift, mask in ((32, 0x001F00000000FFFF), (16, 0x001F0000FF0000FF),
                        (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3),
                        (2, 0x1249249249249249)):
        x = (x | (x << np.uint64(shift))) & np.uint64(mask)
    return x


def morton_order(means, low, high):
    """The plugin's order: positions quantised to 21 bits per axis over their
    bounding box, interleaved x, y, z from bit 0, stably sorted."""
    n = len(means)
    keys = np.zeros(n, np.uint64)
    for axis in range(3):
        extent = high[axis] - low[axis]
        if not extent > 0.0:
            continue
        scale = float(MORTON_MAX) / extent
        k = np.rint((means[:, axis].astype(np.float64) - low[axis]) * scale)
        k = np.clip(k, 0.0, float(MORTON_MAX)).astype(np.uint64)
        keys |= _spread21(k) << np.uint64(axis)
    return np.argsort(keys, kind="stable")


def _rotation_bytes(m):
    return (3 * (m + 1) + 2 + 7) // 8


_OTHERS = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])


def encode_int_step(s, position_bits=12, rotation_bits=6, dc_step=1 / 64, sh_step=1 / 32,
                    level=3, return_order=False):
    """The payload, and with return_order the order in which it holds the
    primitives: decoded primitive i is input primitive order[i]."""
    n = s["count"]
    sc = scale_components(s["type"])
    rest = rest_components(s["sh_degree"])
    dc_step = np.float32(dc_step)
    sh_step = np.float32(sh_step)
    for name in ARRAYS:
        if not np.all(np.isfinite(s[name])):
            raise ValueError("int-step-zstd needs finite values")
    means = s["means"].reshape(n, 3)

    low = np.zeros(3)
    high = np.zeros(3)
    origin = np.zeros(3)
    bits = position_bits
    if n:
        low = means.min(axis=0).astype(np.float64)
        high = means.max(axis=0).astype(np.float64)
        origin = (low + high) * 0.5
        reach = max(max(high[a] - origin[a], origin[a] - low[a]) for a in range(3))
        while bits > 0 and np.rint(np.ldexp(reach, bits)) > POSITION_LIMIT:
            bits -= 1
    order = morton_order(means, low, high)

    out = bytearray()
    out += struct.pack("<3dBBBBff", *origin, bits, rotation_bits, 0, 0, dc_step, sh_step)

    # positions
    q = np.rint((means[order].astype(np.float64) - origin) * 2.0 ** bits)
    q = np.clip(q, -POSITION_LIMIT, POSITION_LIMIT).astype(np.int32)
    d = np.diff(q, axis=0, prepend=np.zeros((1, 3), np.int32))
    z = ((d << 1) ^ (d >> 31)).view(np.uint32)
    codes = z.T.reshape(-1)  # axis by axis
    planes = codes.view(np.uint8).reshape(-1, 4).T  # byte k of every code together
    put_stream(out, planes.tobytes(), level)

    # scales
    v = np.maximum(s["scales"].reshape(n, sc)[order].astype(np.float64), 1e-30)
    scodes = np.clip(np.rint((np.log(v) + 10.0) * 16.0), 0, 255).astype(np.uint8)
    put_stream(out, scodes.tobytes(), level)

    # rotations
    m = rotation_bits
    w = m + 1
    limit = float((1 << m) - 1)
    c = s["quats"].reshape(n, 4)[order].astype(np.float64)
    norm2 = c[:, 0] * c[:, 0] + c[:, 1] * c[:, 1] + c[:, 2] * c[:, 2] + c[:, 3] * c[:, 3]
    zero = norm2 == 0.0
    c = c / np.where(zero, 1.0, np.sqrt(norm2))[:, None]
    c[zero] = (0.0, 0.0, 0.0, 1.0)
    largest = np.argmax(np.abs(c), axis=1)
    rows = np.arange(n)
    c[c[rows, largest] < 0.0] *= -1.0
    word = largest.astype(np.uint64) << np.uint64(3 * w)
    for slot in range(3):
        comp = c[rows, _OTHERS[largest, slot]]
        mag = np.minimum(np.rint(limit * np.abs(comp) / np.sqrt(0.5)), limit).astype(np.uint64)
        field = mag | (comp < 0.0).astype(np.uint64) << np.uint64(m)
        word |= field << np.uint64(w * slot)
    nbytes = _rotation_bytes(m)
    words = word.astype("<u8").view(np.uint8).reshape(n, 8)[:, :nbytes]
    put_stream(out, words.tobytes(), level)

    # opacities
    a = s["opacities"][order].astype(np.float64)
    put_stream(out, np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8).tobytes(), level)

    # sh_dc and its escapes
    x = s["sh_dc"].reshape(n, 3)[order].reshape(-1)
    q = np.rint(x.astype(np.float64) / np.float64(dc_step))
    escaped = ~(np.abs(q) <= 32767.0)
    code = np.where(escaped, -32768.0, q).astype(np.int32)
    z = ((code << 1) ^ (code >> 31)).astype(np.uint32) & 0xFFFF
    planes = np.concatenate([(z & 0xFF).astype(np.uint8), (z >> 8).astype(np.uint8)])
    put_stream(out, planes.tobytes(), level)
    put_stream(out, np.clip(x[escaped], -HALF_MAX, HALF_MAX).astype("<f2").tobytes(), level)

    # sh_rest and its escapes
    x = s["sh_rest"].reshape(n, rest)[order].reshape(-1)
    q = np.rint(x.astype(np.float64) / np.float64(sh_step))
    escaped = ~(np.abs(q) <= 127.0)
    code = np.where(escaped, -128.0, q).astype(np.int8)
    put_stream(out, code.tobytes(), level)
    put_stream(out, np.clip(x[escaped], -HALF_MAX, HALF_MAX).astype("<f2").tobytes(), level)
    return (bytes(out), order) if return_order else bytes(out)


def int_step_streams(type_, sh_degree, n, data):
    """The header fields and the eight decompressed streams of a payload."""
    r = _Reader(data)
    ox, oy, oz, bits, m, r0, r1, dc_step, sh_step = r.unpack("<3dBBBBff")
    if r0 or r1:
        raise ValueError("reserved header bytes are not 0")
    header = dict(origin=(ox, oy, oz), position_bits=bits, rotation_bits=m,
                  dc_step=np.float32(dc_step), sh_step=np.float32(sh_step))
    sizes = array_sizes(type_, sh_degree, n)
    streams = {}
    streams["positions"] = r.stream(12 * n)
    streams["scales"] = r.stream(sizes["scales"])
    streams["rotations"] = r.stream(_rotation_bytes(m) * n)
    streams["opacities"] = r.stream(n)
    streams["sh_dc"] = r.stream(2 * sizes["sh_dc"])
    z = np.frombuffer(streams["sh_dc"], np.uint8).reshape(2, -1).astype(np.uint32)
    z = z[0] | z[1] << 8
    dc_codes = (z >> 1).astype(np.int32) ^ -(z & 1).astype(np.int32)
    streams["sh_dc_escapes"] = r.stream(2 * int(np.sum(dc_codes == -32768)))
    streams["sh_rest"] = r.stream(sizes["sh_rest"])
    rest_codes = np.frombuffer(streams["sh_rest"], np.int8)
    streams["sh_rest_escapes"] = r.stream(2 * int(np.sum(rest_codes == -128)))
    if r.at != len(r.data):
        raise ValueError("bytes after the last stream")
    return header, streams, dc_codes, rest_codes


def decode_int_step(type_, sh_degree, n, data):
    header, streams, dc_codes, rest_codes = int_step_streams(type_, sh_degree, n, data)
    bits = header["position_bits"]
    m = header["rotation_bits"]
    out = dict(type=type_, sh_degree=sh_degree, count=n)

    planes = np.frombuffer(streams["positions"], np.uint8).reshape(4, 3 * n)
    z = (planes[0].astype(np.uint32) | planes[1].astype(np.uint32) << 8 |
         planes[2].astype(np.uint32) << 16 | planes[3].astype(np.uint32) << 24)
    d = (z >> 1).astype(np.int64) ^ -(z & 1).astype(np.int64)
    q = np.cumsum(d.reshape(3, n), axis=1).T
    origin = np.array(header["origin"])
    out["means"] = (q.astype(np.float64) * 2.0 ** -bits + origin).astype(np.float32).reshape(-1)

    table = np.exp(np.arange(256) / 16.0 - 10.0).astype(np.float32)
    out["scales"] = table[np.frombuffer(streams["scales"], np.uint8)]

    nbytes = _rotation_bytes(m)
    raw = np.frombuffer(streams["rotations"], np.uint8).reshape(n, nbytes)
    word = np.zeros(n, np.uint64)
    for k in range(nbytes):
        word |= raw[:, k].astype(np.uint64) << np.uint64(8 * k)
    w = m + 1
    limit = float((1 << m) - 1)
    largest = ((word >> np.uint64(3 * w)) & np.uint64(3)).astype(np.int64)
    c = np.zeros((n, 4))
    rows = np.arange(n)
    total = np.zeros(n)
    for slot in range(3):
        field = word >> np.uint64(w * slot)
        v = (field & np.uint64((1 << m) - 1)).astype(np.float64) / limit * np.sqrt(0.5)
        v = np.where((field >> np.uint64(m)) & np.uint64(1), -v, v)
        c[rows, _OTHERS[largest, slot]] = v
        total = total + v * v
    c[rows, largest] = np.sqrt(np.maximum(0.0, 1.0 - total))
    out["quats"] = c.astype(np.float32).reshape(-1)

    out["opacities"] = (np.frombuffer(streams["opacities"], np.uint8).astype(np.float32) /
                        np.float32(255.0))

    for name, codes, escape, step in (
            ("sh_dc", dc_codes, -32768, header["dc_step"]),
            ("sh_rest", rest_codes, -128, header["sh_step"])):
        values = codes.astype(np.float32) * step
        escaped = codes == escape
        values[escaped] = np.frombuffer(streams[name + "_escapes"], "<f2").astype(np.float32)
        out[name] = values
    return out


# ---- float32-shuffle-zstd -------------------------------------------------------

def encode_float32_shuffle(s, level=1):
    out = bytearray()
    for name in ARRAYS:
        values = np.ascontiguousarray(s[name], dtype="<f4")
        put_stream(out, values.view(np.uint8).reshape(-1, 4).T.tobytes(), level)
    return bytes(out)


def decode_float32_shuffle(type_, sh_degree, n, data):
    r = _Reader(data)
    out = dict(type=type_, sh_degree=sh_degree, count=n)
    for name, size in array_sizes(type_, sh_degree, n).items():
        raw = np.frombuffer(r.stream(4 * size), np.uint8).reshape(4, size)
        out[name] = np.ascontiguousarray(raw.T).view("<f4").reshape(-1)
    if r.at != len(r.data):
        raise ValueError("bytes after the last stream")
    return out


def decode(fmt, type_, sh_degree, n, data):
    if fmt == INT_STEP_ZSTD:
        return decode_int_step(type_, sh_degree, n, data)
    if fmt == FLOAT32_SHUFFLE_ZSTD:
        return decode_float32_shuffle(type_, sh_degree, n, data)
    raise ValueError(f"unknown format {fmt!r}")
