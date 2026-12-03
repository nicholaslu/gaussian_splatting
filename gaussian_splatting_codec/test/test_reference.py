"""Checks the C++ codec against the Python reference.

    test_reference.py <path to splat_codec_tool>

For "int-step-zstd", on synthetic scenes that reach the formats' edges
(escapes, clamped values, positions far from the frame's origin, an empty
message):

- the C++ and the reference encoders produce the same header and the same
  eight streams, byte for byte, before zstd;
- each decoder decodes both encoders' payloads to the same arrays, bit for bit;
- the decoded values lie within the format's error bounds of the input.

For "float32-shuffle-zstd": every value, NaN payloads, infinities and negative
zero included, comes back bit for bit through either pair of encoder and
decoder.

Malformed payloads must be rejected (exit 3), not crash.
"""

import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import splat_codec_reference as ref  # noqa: E402

TOOL = None
WORK = None
failures = []


def check(condition, what):
    if not condition:
        failures.append(what)
        print("FAIL:", what)


def write_gspl(path, s):
    with open(path, "wb") as f:
        f.write(struct.pack("<4sBBxxQ", b"GSPL", s["type"], s["sh_degree"], s["count"]))
        for name in ref.ARRAYS:
            f.write(np.ascontiguousarray(s[name], "<f4").tobytes())


def read_gspl(path):
    data = open(path, "rb").read()
    magic, type_, deg, n = struct.unpack("<4sBBxxQ", data[:16])
    assert magic == b"GSPL"
    s = dict(type=type_, sh_degree=deg, count=n)
    at = 16
    for name, size in ref.array_sizes(type_, deg, n).items():
        s[name] = np.frombuffer(data[at:at + 4 * size], "<f4").copy()
        at += 4 * size
    return s


def tool(*args, expect=0):
    result = subprocess.run([TOOL, *map(str, args)], capture_output=True, text=True)
    if result.returncode != expect:
        raise RuntimeError(f"splat_codec_tool {' '.join(map(str, args))}: exit "
                           f"{result.returncode}, expected {expect}: {result.stderr.strip()}")
    return result


def cpp_encode(s, fmt, options=None):
    src = os.path.join(WORK, "in.gspl")
    dst = os.path.join(WORK, "out.bin")
    write_gspl(src, s)
    tool("encode", fmt, src, dst, *(options or ()))
    return open(dst, "rb").read()


def cpp_decode(fmt, type_, deg, n, payload):
    src = os.path.join(WORK, "payload.bin")
    dst = os.path.join(WORK, "decoded.gspl")
    open(src, "wb").write(payload)
    tool("decode", fmt, src, type_, deg, n, dst)
    return read_gspl(dst)


def same_bits(a, b):
    return all(np.array_equal(np.asarray(a[k], np.float32).view(np.uint32),
                              np.asarray(b[k], np.float32).view(np.uint32))
               for k in ref.ARRAYS)


def scene(rng, n, type_=ref.TYPE_3DGS, deg=3, spread=10.0, offset=0.0):
    """Long-tailed attributes like an optimised map's, with values at and past
    every clamp the format has."""
    sc = ref.scale_components(type_)
    rest = ref.rest_components(deg)
    means = rng.normal(0.0, spread, (n, 3)) + offset
    scales = np.exp(rng.normal(-4.0, 2.0, (n, sc)))
    quats = rng.normal(0.0, 1.0, (n, 4)) * rng.uniform(0.1, 3.0, (n, 1))
    opacities = rng.uniform(-0.05, 1.05, n)
    sh_dc = rng.laplace(0.0, 0.5, (n, 3))
    sh_rest = rng.laplace(0.0, 0.1, (n, rest))
    if n >= 16:
        scales[0] = 0.0
        scales[1] = 1e6
        scales[2] = 1e-38
        quats[3] = 0.0
        quats[4] = (0.0, 0.0, 0.0, -2.0)
        quats[5] = (0.5, -0.5, 0.5, -0.5)  # a four-way tie
        opacities[6:8] = (0.0, 1.0)
        sh_dc[8] = (60.0, -57.0, 600.0)
        sh_dc[9] = (1e5, -1e5, 511.99)
        if rest:
            sh_rest[10, :3] = (38.0, -38.0, 3.97)
            sh_rest[11, :3] = (1e5, -70000.0, 4.0)
        means[12] = means[13]  # two primitives at one place
    s = dict(type=type_, sh_degree=deg, count=n, means=means, scales=scales, quats=quats,
             opacities=opacities, sh_dc=sh_dc, sh_rest=sh_rest)
    for name in ref.ARRAYS:
        s[name] = np.ascontiguousarray(s[name], np.float32).reshape(-1)
    return s


def check_bounds(name, s, order, decoded, header):
    """The decoded values against the input, within the format's errors."""
    n = s["count"]
    if n == 0:
        return
    bits = header["position_bits"]
    p = s["means"].reshape(n, 3)[order].astype(np.float64)
    d = decoded["means"].reshape(n, 3).astype(np.float64)
    tolerance = 0.5 * 2.0 ** -bits + np.abs(p) * 2.0 ** -23
    check(np.all(np.abs(d - p) <= tolerance), f"{name}: positions outside half a step")

    v = s["scales"].reshape(n, -1)[order].astype(np.float64)
    inside = (v > np.exp(-10.0)) & (v < np.exp(255 / 16 - 10.0))
    err = np.abs(np.log(decoded["scales"].reshape(n, -1).astype(np.float64)) - np.log(
        np.where(inside, v, 1.0)))
    check(np.all(err[inside] <= 0.5 / 16 + 1e-6), f"{name}: scales outside half a step")
    check(np.all(decoded["scales"] > 0), f"{name}: scales not positive")

    if header["rotation_bits"] >= 6:
        q = s["quats"].reshape(n, 4)[order].astype(np.float64)
        norm = np.linalg.norm(q, axis=1)
        q = np.where(norm[:, None] > 0, q / np.where(norm > 0, norm, 1)[:, None], (0, 0, 0, 1))
        dot = np.abs(np.sum(q * decoded["quats"].reshape(n, 4), axis=1))
        check(np.all(dot > 0.999), f"{name}: rotations off by more than 2.6 degrees")

    a = np.clip(s["opacities"][order].astype(np.float64), 0.0, 1.0)
    check(np.all(np.abs(decoded["opacities"] - a) <= 0.5 / 255 + 1e-7),
          f"{name}: opacities outside half a step")

    for field, limit, step in (("sh_dc", 32767, header["dc_step"]),
                               ("sh_rest", 127, header["sh_step"])):
        x = s[field].reshape(n, -1)[order].reshape(-1)
        y = decoded[field]
        escaped = ~(np.abs(np.rint(x.astype(np.float64) / float(step))) <= limit)
        err = np.abs(y[~escaped].astype(np.float64) - x[~escaped])
        check(np.all(err <= float(step) * 0.5 * (1 + 1e-6) + np.abs(x[~escaped]) * 2.0 ** -23),
              f"{name}: {field} outside half a step")
        half = np.clip(x[escaped], -65504, 65504).astype(np.float16).astype(np.float32)
        check(np.array_equal(y[escaped], half), f"{name}: {field} escapes not float16")


def int_step_case(name, s, **options):
    keys = ("position_bits", "rotation_bits", "dc_step", "sh_step", "level")
    defaults = dict(position_bits=12, rotation_bits=6, dc_step=1 / 64, sh_step=1 / 32, level=3)
    defaults.update(options)
    args = [repr(float(np.float32(defaults[k]))) if "step" in k else defaults[k] for k in keys]
    n, type_, deg = s["count"], s["type"], s["sh_degree"]

    py_payload, order = ref.encode_int_step(s, return_order=True, **defaults)
    cpp_payload = cpp_encode(s, ref.INT_STEP_ZSTD, args)

    py_header, py_streams, _, _ = ref.int_step_streams(type_, deg, n, py_payload)
    cpp_header, cpp_streams, _, _ = ref.int_step_streams(type_, deg, n, cpp_payload)
    check(py_header == cpp_header, f"{name}: headers differ: {py_header} {cpp_header}")
    for stream in py_streams:
        a = np.frombuffer(py_streams[stream], np.uint8)
        b = np.frombuffer(cpp_streams[stream], np.uint8)
        same = a.shape == b.shape and np.array_equal(a, b)
        detail = "" if same or a.shape != b.shape else f" at {np.count_nonzero(a != b)} bytes"
        check(same, f"{name}: {stream} streams differ{detail}")

    py_of_py = ref.decode_int_step(type_, deg, n, py_payload)
    cpp_of_py = cpp_decode(ref.INT_STEP_ZSTD, type_, deg, n, py_payload)
    py_of_cpp = ref.decode_int_step(type_, deg, n, cpp_payload)
    cpp_of_cpp = cpp_decode(ref.INT_STEP_ZSTD, type_, deg, n, cpp_payload)
    for field in ref.ARRAYS:
        check(np.array_equal(py_of_py[field].view(np.uint32), cpp_of_py[field].view(np.uint32)),
              f"{name}: decoders disagree on {field} of the reference's payload")
        check(np.array_equal(py_of_cpp[field].view(np.uint32), cpp_of_cpp[field].view(np.uint32)),
              f"{name}: decoders disagree on {field} of the C++ payload")
    check_bounds(name, s, order, cpp_of_cpp, cpp_header)

    escapes = len(cpp_streams["sh_dc_escapes"]) // 2 + len(cpp_streams["sh_rest_escapes"]) // 2
    print(f"  {name}: {n} primitives, {len(cpp_payload)} bytes "
          f"({len(cpp_payload) / max(n, 1):.1f} per primitive), {escapes} escapes, "
          f"position bits {cpp_header['position_bits']}")


def lossless_case(name, s):
    n, type_, deg = s["count"], s["type"], s["sh_degree"]
    py_payload = ref.encode_float32_shuffle(s)
    cpp_payload = cpp_encode(s, ref.FLOAT32_SHUFFLE_ZSTD)
    check(same_bits(ref.decode_float32_shuffle(type_, deg, n, cpp_payload), s),
          f"{name}: reference decoder changed the C++ payload's values")
    check(same_bits(cpp_decode(ref.FLOAT32_SHUFFLE_ZSTD, type_, deg, n, py_payload), s),
          f"{name}: C++ decoder changed the reference payload's values")
    check(same_bits(cpp_decode(ref.FLOAT32_SHUFFLE_ZSTD, type_, deg, n, cpp_payload), s),
          f"{name}: C++ round trip changed values")
    print(f"  {name}: {n} primitives, {len(cpp_payload)} bytes")


def rejected(name, fmt, type_, deg, n, payload):
    src = os.path.join(WORK, "bad.bin")
    open(src, "wb").write(payload)
    result = subprocess.run([TOOL, "decode", fmt, src, str(type_), str(deg), str(n),
                             os.path.join(WORK, "bad.gspl")], capture_output=True)
    check(result.returncode == 3, f"{name}: exit {result.returncode}, expected a rejection")


def main():
    global TOOL, WORK
    TOOL = sys.argv[1]
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as WORK:
        print("int-step-zstd")
        int_step_case("3DGS, SH 3", scene(rng, 20000))
        int_step_case("2DGS, SH 0", scene(rng, 3000, ref.TYPE_2DGS, 0))
        int_step_case("SH 1, one primitive", scene(rng, 1, deg=1))
        int_step_case("empty", scene(rng, 0))
        int_step_case("far from the origin", scene(rng, 2000, spread=3000.0, offset=1e4))
        int_step_case("all at one place", scene(rng, 500, spread=0.0, offset=5.0))
        int_step_case("fine steps, escapes everywhere", scene(rng, 4000, deg=2),
                      position_bits=16, rotation_bits=9, dc_step=0.03, sh_step=1e-7,
                      level=1)
        int_step_case("one rotation bit", scene(rng, 1000), rotation_bits=1, dc_step=1e-9)

        print("float32-shuffle-zstd")
        s = scene(rng, 5000)
        special = np.array([np.nan, -np.nan, np.inf, -np.inf, -0.0, 1e-45, -3e38],
                           np.float32)
        s["sh_rest"][:len(special)] = special
        s["means"].view(np.uint32)[0] = 0x7FC01234  # a NaN with a payload
        lossless_case("3DGS, SH 3, special values", s)
        lossless_case("2DGS, SH 0", scene(rng, 700, ref.TYPE_2DGS, 0))
        lossless_case("empty", scene(rng, 0, deg=1))

        print("rejections")
        s = scene(rng, 300)
        good = ref.encode_int_step(s)
        rejected("wrong count", ref.INT_STEP_ZSTD, 0, 3, 301, good)
        rejected("wrong degree", ref.INT_STEP_ZSTD, 0, 2, 300, good)
        rejected("truncated", ref.INT_STEP_ZSTD, 0, 3, 300, good[:-1])
        rejected("trailing byte", ref.INT_STEP_ZSTD, 0, 3, 300, good + b"\0")
        rejected("reserved byte", ref.INT_STEP_ZSTD, 0, 3, 300,
                 good[:26] + b"\1" + good[27:])
        rejected("unknown format", "int-step-zstd-2", 0, 3, 300, good)
        rejected("lossless, wrong count", ref.FLOAT32_SHUFFLE_ZSTD, 0, 3, 299,
                 ref.encode_float32_shuffle(s))
        result = subprocess.run([TOOL, "encode", ref.INT_STEP_ZSTD, "/dev/null", "x"],
                                capture_output=True)
        check(result.returncode == 2, "a file that is not .gspl")
        nan_scene = scene(rng, 20)
        nan_scene["sh_dc"][4] = np.nan
        path = os.path.join(WORK, "nan.gspl")
        write_gspl(path, nan_scene)
        result = subprocess.run([TOOL, "encode", ref.INT_STEP_ZSTD, path,
                                 os.path.join(WORK, "nan.bin")], capture_output=True)
        check(result.returncode == 3, "int-step-zstd accepted a NaN")

    if failures:
        print(f"{len(failures)} failures")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
