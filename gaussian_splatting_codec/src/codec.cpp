#include "gaussian_splatting_codec/codec.hpp"

#include <zstd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

// Arithmetic here is written to match the Python reference
// (test/splat_codec_reference.py) operation for operation: doubles where it
// computes in float64, floats where it computes in float32, and rounding half
// to even (std::nearbyint in the default rounding mode, numpy's rint). The
// cross-check in test/test_reference.py compares the streams byte for byte.

namespace gaussian_splatting_codec
{

namespace
{

constexpr std::size_t kIntStepHeaderBytes = 36;
constexpr std::int32_t kPositionLimit = (1 << 23) - 1;
constexpr std::uint32_t kMortonMax = (1u << 21) - 1;
constexpr float kHalfMax = 65504.0f;

std::size_t multiply(std::size_t a, std::size_t b)
{
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
    throw CodecError("array size overflows");
  }
  return a * b;
}

// The sizes of the six arrays, in GaussianSplats' field order.
std::array<std::size_t, 6> arraySizes(PrimitiveType type, std::uint8_t sh_degree, std::size_t n)
{
  return {multiply(3, n), multiply(scaleComponents(type), n), multiply(4, n), n,
    multiply(3, n), multiply(restComponents(sh_degree), n)};
}

void checkType(PrimitiveType type)
{
  if (type != PrimitiveType::Gaussian3d && type != PrimitiveType::Surfel2d) {
    throw CodecError("unknown primitive type");
  }
}

std::array<const float *, 6> arrays(const SplatView & s)
{
  return {s.means, s.scales, s.quats, s.opacities, s.sh_dc, s.sh_rest};
}

void checkView(const SplatView & s)
{
  checkType(s.type);
  const auto sizes = arraySizes(s.type, s.sh_degree, s.count);
  const auto pointers = arrays(s);
  for (std::size_t a = 0; a < 6; ++a) {
    if (sizes[a] > 0 && pointers[a] == nullptr) {
      throw CodecError("an array the count requires is missing");
    }
  }
}

// ---- Little-endian bytes ----------------------------------------------------

void putU32(std::vector<std::uint8_t> & out, std::uint32_t v)
{
  for (int k = 0; k < 4; ++k) {
    out.push_back(static_cast<std::uint8_t>(v >> (8 * k)));
  }
}

void putF32(std::vector<std::uint8_t> & out, float v)
{
  std::uint32_t bits;
  std::memcpy(&bits, &v, 4);
  putU32(out, bits);
}

void putF64(std::vector<std::uint8_t> & out, double v)
{
  std::uint64_t bits;
  std::memcpy(&bits, &v, 8);
  for (int k = 0; k < 8; ++k) {
    out.push_back(static_cast<std::uint8_t>(bits >> (8 * k)));
  }
}

class Reader
{
public:
  Reader(const std::uint8_t * data, std::size_t size)
  : data_(data), size_(size) {}

  const std::uint8_t * take(std::size_t n)
  {
    if (n > size_ - at_) {
      throw CodecError("payload truncated");
    }
    const std::uint8_t * p = data_ + at_;
    at_ += n;
    return p;
  }
  std::uint8_t u8() {return *take(1);}
  std::uint32_t u32()
  {
    const std::uint8_t * p = take(4);
    return std::uint32_t(p[0]) | std::uint32_t(p[1]) << 8 | std::uint32_t(p[2]) << 16 |
           std::uint32_t(p[3]) << 24;
  }
  float f32()
  {
    const std::uint32_t bits = u32();
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
  }
  double f64()
  {
    const std::uint8_t * p = take(8);
    std::uint64_t bits = 0;
    for (int k = 0; k < 8; ++k) {
      bits |= std::uint64_t(p[k]) << (8 * k);
    }
    double v;
    std::memcpy(&v, &bits, 8);
    return v;
  }
  bool done() const {return at_ == size_;}

private:
  const std::uint8_t * data_;
  std::size_t size_;
  std::size_t at_ = 0;
};

// ---- Streams: a uint32 byte count, then zstd data ---------------------------

void putStream(std::vector<std::uint8_t> & out, const void * bytes, std::size_t size, int level)
{
  if (size == 0) {
    putU32(out, 0);
    return;
  }
  const std::size_t bound = ZSTD_compressBound(size);
  const std::size_t start = out.size();
  out.resize(start + 4 + bound);
  const std::size_t written = ZSTD_compress(out.data() + start + 4, bound, bytes, size, level);
  if (ZSTD_isError(written)) {
    throw CodecError(std::string("zstd: ") + ZSTD_getErrorName(written));
  }
  if (written > std::numeric_limits<std::uint32_t>::max()) {
    throw CodecError("stream larger than 4 GB");
  }
  out.resize(start + 4 + written);
  for (int k = 0; k < 4; ++k) {
    out[start + k] = static_cast<std::uint8_t>(written >> (8 * k));
  }
}

// Decompresses the next stream, which must be one zstd frame that declares
// exactly `size` bytes of content. The declaration is checked before anything
// is allocated, so a payload cannot make the decoder allocate more than it
// claims to hold.
std::vector<std::uint8_t> takeStream(Reader & reader, std::size_t size, const char * name)
{
  const std::uint32_t compressed = reader.u32();
  const std::uint8_t * src = reader.take(compressed);
  if (compressed == 0) {
    if (size != 0) {
      throw CodecError(std::string(name) + " stream is missing");
    }
    return {};
  }
  const std::size_t frame = ZSTD_findFrameCompressedSize(src, compressed);
  if (ZSTD_isError(frame) || frame != compressed) {
    throw CodecError(std::string(name) + " stream is not one zstd frame");
  }
  const unsigned long long declared = ZSTD_getFrameContentSize(src, compressed);  // NOLINT
  if (declared == ZSTD_CONTENTSIZE_ERROR || declared == ZSTD_CONTENTSIZE_UNKNOWN) {
    throw CodecError(std::string(name) + " stream does not declare its size");
  }
  if (declared != size) {
    throw CodecError(std::string(name) + " stream has the wrong size");
  }
  std::vector<std::uint8_t> out(size);
  const std::size_t got = ZSTD_decompress(out.data(), size, src, compressed);
  if (ZSTD_isError(got)) {
    throw CodecError(std::string(name) + " stream: zstd: " + ZSTD_getErrorName(got));
  }
  if (got != size) {
    throw CodecError(std::string(name) + " stream has the wrong size");
  }
  return out;
}

void checkLevel(int level)
{
  if (level < ZSTD_minCLevel() || level > ZSTD_maxCLevel()) {
    throw CodecError("zstd level out of range");
  }
}

// ---- float16 ----------------------------------------------------------------

// Round to nearest, ties to even, as numpy converts float32 to float16.
std::uint16_t floatToHalf(float f)
{
  std::uint32_t x;
  std::memcpy(&x, &f, 4);
  const std::uint32_t sign = (x >> 16) & 0x8000u;
  x &= 0x7fffffffu;
  if (x >= 0x7f800000u) {
    return static_cast<std::uint16_t>(sign | 0x7c00u | (x > 0x7f800000u ? 0x200u : 0u));
  }
  if (x >= 0x477ff000u) {  // 65520 and above round to infinity
    return static_cast<std::uint16_t>(sign | 0x7c00u);
  }
  if (x >= 0x38800000u) {  // a normal float16
    const std::uint32_t mantissa = x & 0x7fffffu;
    std::uint32_t h = ((((x >> 23) - 127u + 15u)) << 10) | (mantissa >> 13);
    const std::uint32_t rest = mantissa & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) {
      ++h;
    }
    return static_cast<std::uint16_t>(sign | h);
  }
  if (x < 0x33000000u) {  // below 2^-25: zero
    return static_cast<std::uint16_t>(sign);
  }
  // A subnormal float16, in units of 2^-24.
  const std::uint32_t mantissa = (x & 0x7fffffu) | 0x800000u;
  const int shift = 126 - static_cast<int>(x >> 23);
  std::uint32_t h = mantissa >> shift;
  const std::uint32_t rest = mantissa & ((1u << shift) - 1u);
  const std::uint32_t half = 1u << (shift - 1);
  if (rest > half || (rest == half && (h & 1u))) {
    ++h;
  }
  return static_cast<std::uint16_t>(sign | h);
}

float halfToFloat(std::uint16_t h)
{
  const bool negative = h & 0x8000u;
  const std::uint32_t exponent = (h >> 10) & 0x1fu;
  const std::uint32_t mantissa = h & 0x3ffu;
  float v;
  if (exponent == 0) {
    v = std::ldexp(static_cast<float>(mantissa), -24);
  } else {
    const std::uint32_t bits = exponent == 31 ?
      (0x7f800000u | (mantissa << 13)) :
      (((exponent - 15u + 127u) << 23) | (mantissa << 13));
    std::memcpy(&v, &bits, 4);
  }
  return negative ? -v : v;
}

// ---- Morton order -----------------------------------------------------------

std::uint64_t spread21(std::uint32_t v)
{
  std::uint64_t x = v & 0x1fffffu;
  x = (x | x << 32) & 0x001f00000000ffffull;
  x = (x | x << 16) & 0x001f0000ff0000ffull;
  x = (x | x << 8) & 0x100f00f00f00f00full;
  x = (x | x << 4) & 0x10c30c30c30c30c3ull;
  x = (x | x << 2) & 0x1249249249249249ull;
  return x;
}

// The plugin's order: a Morton curve of the positions quantised to 21 bits per
// axis over their bounding box, ties kept in message order. The decoder does
// not depend on it; the reference implements the same order so that the two
// encoders' streams can be compared.
std::vector<std::uint32_t> mortonOrder(
  const float * means, std::size_t n, const double low[3], const double high[3])
{
  std::vector<std::uint64_t> keys(n, 0);
  for (int axis = 0; axis < 3; ++axis) {
    const double extent = high[axis] - low[axis];
    if (!(extent > 0.0)) {
      continue;
    }
    const double scale = static_cast<double>(kMortonMax) / extent;
    for (std::size_t i = 0; i < n; ++i) {
      double k = std::nearbyint((static_cast<double>(means[3 * i + axis]) - low[axis]) * scale);
      k = std::min(std::max(k, 0.0), static_cast<double>(kMortonMax));
      keys[i] |= spread21(static_cast<std::uint32_t>(k)) << axis;
    }
  }
  // LSD radix sort, 11 bits a pass: stable.
  std::vector<std::uint32_t> order(n), next(n);
  for (std::size_t i = 0; i < n; ++i) {
    order[i] = static_cast<std::uint32_t>(i);
  }
  std::vector<std::size_t> counts(2048);
  for (int pass = 0; pass < 6; ++pass) {
    const int shift = 11 * pass;
    std::fill(counts.begin(), counts.end(), 0);
    for (std::size_t i = 0; i < n; ++i) {
      ++counts[(keys[i] >> shift) & 2047u];
    }
    std::size_t total = 0;
    for (std::size_t & c : counts) {
      const std::size_t here = c;
      c = total;
      total += here;
    }
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint32_t index = order[i];
      next[counts[(keys[index] >> shift) & 2047u]++] = index;
    }
    order.swap(next);
  }
  return order;
}

// The encoder reads the arrays in Morton order, which is random in memory.
// Without prefetching it waits on a cache miss for nearly every primitive.
constexpr std::size_t kPrefetchAhead = 16;

void prefetchRow(
  const float * base, std::size_t per_primitive, const std::vector<std::uint32_t> & order,
  std::size_t i)
{
#if defined(__GNUC__) || defined(__clang__)
  if (i + kPrefetchAhead < order.size()) {
    const char * row = reinterpret_cast<const char *>(
      base + per_primitive * order[i + kPrefetchAhead]);
    for (std::size_t b = 0; b < 4 * per_primitive; b += 64) {
      __builtin_prefetch(row + b);
    }
  }
#else
  (void)base;
  (void)per_primitive;
  (void)order;
  (void)i;
#endif
}

// ---- int-step-zstd ----------------------------------------------------------

void checkIntStepOptions(const IntStepOptions & o)
{
  if (o.position_bits > 30) {
    throw CodecError("position_bits above 30");
  }
  if (o.rotation_bits < 1 || o.rotation_bits > 9) {
    throw CodecError("rotation_bits outside 1 to 9");
  }
  if (!(std::isfinite(o.dc_step) && o.dc_step > 0.0f && std::isfinite(o.sh_step) &&
    o.sh_step > 0.0f))
  {
    throw CodecError("colour steps must be finite and positive");
  }
  checkLevel(o.zstd_level);
}

std::size_t rotationBytes(int m)
{
  return static_cast<std::size_t>((3 * (m + 1) + 2 + 7) / 8);
}

// round(x / step) for `count` coefficients, or the escape code -(limit + 1)
// where that exceeds the limit. Branch-free, so that it vectorises; dividing
// by a power of two is exactly multiplying by its reciprocal.
void colourCodes(
  const float * x, std::size_t count, float step, std::int32_t limit, std::int32_t * codes)
{
  const double t = step;
  const double bound = limit;
  const std::int32_t escape = -limit - 1;
  int exponent;
  if (std::frexp(t, &exponent) == 0.5) {
    const double inverse = 1.0 / t;
    for (std::size_t c = 0; c < count; ++c) {
      const double q = std::nearbyint(static_cast<double>(x[c]) * inverse);
      codes[c] = std::fabs(q) <= bound ? static_cast<std::int32_t>(q) : escape;
    }
  } else {
    for (std::size_t c = 0; c < count; ++c) {
      const double q = std::nearbyint(static_cast<double>(x[c]) / t);
      codes[c] = std::fabs(q) <= bound ? static_cast<std::int32_t>(q) : escape;
    }
  }
}

// The escaped values, clamped to float16's range, in code order.
std::vector<std::uint8_t> colourEscapes(
  const std::vector<std::int32_t> & codes, const float * values, std::size_t per_primitive,
  const std::vector<std::uint32_t> & order, std::int32_t escape)
{
  std::vector<std::uint8_t> escapes;
  for (std::size_t j = 0; j < codes.size(); ++j) {
    if (codes[j] == escape) {
      const float x = values[per_primitive * order[j / per_primitive] + j % per_primitive];
      const std::uint16_t h = floatToHalf(std::min(std::max(x, -kHalfMax), kHalfMax));
      escapes.push_back(static_cast<std::uint8_t>(h));
      escapes.push_back(static_cast<std::uint8_t>(h >> 8));
    }
  }
  return escapes;
}

}  // namespace

CodecError::~CodecError() = default;

std::size_t scaleComponents(PrimitiveType type)
{
  return type == PrimitiveType::Surfel2d ? 2 : 3;
}

std::size_t restComponents(std::uint8_t sh_degree)
{
  const std::size_t k = static_cast<std::size_t>(sh_degree) + 1;
  return 3 * (k * k - 1);
}

SplatView Splats::view() const
{
  SplatView v;
  v.type = type;
  v.sh_degree = sh_degree;
  v.count = count;
  v.means = means.data();
  v.scales = scales.data();
  v.quats = quats.data();
  v.opacities = opacities.data();
  v.sh_dc = sh_dc.data();
  v.sh_rest = sh_rest.data();
  return v;
}

bool isKnownFormat(const std::string & format)
{
  return format == kIntStepZstd || format == kFloat32ShuffleZstd;
}

std::vector<std::uint8_t> encodeIntStep(const SplatView & s, const IntStepOptions & options)
{
  checkView(s);
  checkIntStepOptions(options);
  const std::size_t n = s.count;
  const std::size_t sc = scaleComponents(s.type);
  const std::size_t rest = restComponents(s.sh_degree);
  const auto sizes = arraySizes(s.type, s.sh_degree, n);
  const auto pointers = arrays(s);
  for (std::size_t a = 0; a < 6; ++a) {
    for (std::size_t j = 0; j < sizes[a]; ++j) {
      if (!std::isfinite(pointers[a][j])) {
        throw CodecError("int-step-zstd needs finite values");
      }
    }
  }

  // The bounding box, its centre as the origin, and as many fractional bits
  // as keep every position inside the 24-bit range around it.
  double low[3] = {0.0, 0.0, 0.0};
  double high[3] = {0.0, 0.0, 0.0};
  double origin[3] = {0.0, 0.0, 0.0};
  int bits = options.position_bits;
  if (n > 0) {
    for (int axis = 0; axis < 3; ++axis) {
      low[axis] = high[axis] = s.means[axis];
      for (std::size_t i = 1; i < n; ++i) {
        const double p = s.means[3 * i + axis];
        low[axis] = std::min(low[axis], p);
        high[axis] = std::max(high[axis], p);
      }
      origin[axis] = (low[axis] + high[axis]) * 0.5;
    }
    double reach = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
      reach = std::max({reach, high[axis] - origin[axis], origin[axis] - low[axis]});
    }
    while (bits > 0 && std::nearbyint(std::ldexp(reach, bits)) > kPositionLimit) {
      --bits;
    }
  }
  const std::vector<std::uint32_t> order = mortonOrder(s.means, n, low, high);

  std::vector<std::uint8_t> out;
  out.reserve(kIntStepHeaderBytes + 32 * n);
  for (double o : origin) {
    putF64(out, o);
  }
  out.push_back(static_cast<std::uint8_t>(bits));
  out.push_back(options.rotation_bits);
  out.push_back(0);
  out.push_back(0);
  putF32(out, options.dc_step);
  putF32(out, options.sh_step);
  const int level = options.zstd_level;

  {  // positions
    std::vector<std::uint8_t> planes(12 * n);
    const double scale = std::ldexp(1.0, bits);
    for (int axis = 0; axis < 3; ++axis) {
      std::int32_t previous = 0;
      for (std::size_t i = 0; i < n; ++i) {
        prefetchRow(s.means, 3, order, i);
        const double p = s.means[3 * order[i] + axis];
        double q = std::nearbyint((p - origin[axis]) * scale);
        q = std::min(std::max(q, -double(kPositionLimit)), double(kPositionLimit));
        const std::int32_t value = static_cast<std::int32_t>(q);
        const std::int32_t d = value - previous;
        previous = value;
        const std::uint32_t z = (static_cast<std::uint32_t>(d) << 1) ^
          static_cast<std::uint32_t>(d >> 31);
        const std::size_t j = axis * n + i;
        for (int k = 0; k < 4; ++k) {
          planes[k * 3 * n + j] = static_cast<std::uint8_t>(z >> (8 * k));
        }
      }
    }
    putStream(out, planes.data(), planes.size(), level);
  }

  {  // scales
    std::vector<std::uint8_t> codes(sc * n);
    for (std::size_t i = 0; i < n; ++i) {
      prefetchRow(s.scales, sc, order, i);
      for (std::size_t c = 0; c < sc; ++c) {
        const double v = std::max(static_cast<double>(s.scales[sc * order[i] + c]), 1e-30);
        const double code = std::nearbyint((std::log(v) + 10.0) * 16.0);
        codes[sc * i + c] = static_cast<std::uint8_t>(std::min(std::max(code, 0.0), 255.0));
      }
    }
    putStream(out, codes.data(), codes.size(), level);
  }

  {  // rotations: smallest three
    const int m = options.rotation_bits;
    const int w = m + 1;
    const std::size_t bytes = rotationBytes(m);
    const double limit = static_cast<double>((1u << m) - 1u);
    const double sqrt_half = std::sqrt(0.5);
    std::vector<std::uint8_t> words(bytes * n);
    for (std::size_t i = 0; i < n; ++i) {
      prefetchRow(s.quats, 4, order, i);
      const float * q = s.quats + 4 * order[i];
      double c[4] = {q[0], q[1], q[2], q[3]};
      const double norm2 = c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + c[3] * c[3];
      if (norm2 == 0.0) {
        c[0] = c[1] = c[2] = 0.0;
        c[3] = 1.0;
      } else {
        const double norm = std::sqrt(norm2);
        for (double & v : c) {
          v = v / norm;
        }
      }
      int largest = 0;
      for (int k = 1; k < 4; ++k) {
        if (std::fabs(c[k]) > std::fabs(c[largest])) {
          largest = k;
        }
      }
      if (c[largest] < 0.0) {
        for (double & v : c) {
          v = -v;
        }
      }
      std::uint32_t word = static_cast<std::uint32_t>(largest) << (3 * w);
      int slot = 0;
      for (int k = 0; k < 4; ++k) {
        if (k == largest) {
          continue;
        }
        double magnitude = std::nearbyint(limit * std::fabs(c[k]) / sqrt_half);
        magnitude = std::min(magnitude, limit);
        std::uint32_t field = static_cast<std::uint32_t>(magnitude);
        if (c[k] < 0.0) {
          field |= 1u << m;
        }
        word |= field << (w * slot++);
      }
      for (std::size_t k = 0; k < bytes; ++k) {
        words[bytes * i + k] = static_cast<std::uint8_t>(word >> (8 * k));
      }
    }
    putStream(out, words.data(), words.size(), level);
  }

  {  // opacities
    std::vector<std::uint8_t> codes(n);
    for (std::size_t i = 0; i < n; ++i) {
      prefetchRow(s.opacities, 1, order, i);
      const double code = std::nearbyint(static_cast<double>(s.opacities[order[i]]) * 255.0);
      codes[i] = static_cast<std::uint8_t>(std::min(std::max(code, 0.0), 255.0));
    }
    putStream(out, codes.data(), codes.size(), level);
  }

  {  // sh_dc, and its escapes
    std::vector<std::int32_t> codes(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
      prefetchRow(s.sh_dc, 3, order, i);
      colourCodes(s.sh_dc + 3 * order[i], 3, options.dc_step, 32767, codes.data() + 3 * i);
    }
    std::vector<std::uint8_t> planes(6 * n);
    for (std::size_t j = 0; j < 3 * n; ++j) {
      const std::int32_t code = codes[j];
      const std::uint16_t z = static_cast<std::uint16_t>(
        (static_cast<std::uint32_t>(code) << 1) ^ static_cast<std::uint32_t>(code >> 31));
      planes[j] = static_cast<std::uint8_t>(z);
      planes[3 * n + j] = static_cast<std::uint8_t>(z >> 8);
    }
    putStream(out, planes.data(), planes.size(), level);
    const auto escapes = colourEscapes(codes, s.sh_dc, 3, order, -32768);
    putStream(out, escapes.data(), escapes.size(), level);
  }

  {  // sh_rest, and its escapes
    std::vector<std::int32_t> codes(rest * n);
    for (std::size_t i = 0; i < n; ++i) {
      prefetchRow(s.sh_rest, rest, order, i);
      colourCodes(s.sh_rest + rest * order[i], rest, options.sh_step, 127, codes.data() + rest * i);
    }
    std::vector<std::uint8_t> bytes(rest * n);
    for (std::size_t j = 0; j < rest * n; ++j) {
      bytes[j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(codes[j]));
    }
    putStream(out, bytes.data(), bytes.size(), level);
    const auto escapes = colourEscapes(codes, s.sh_rest, rest, order, -128);
    putStream(out, escapes.data(), escapes.size(), level);
  }
  return out;
}

namespace
{

Splats decodeIntStep(
  PrimitiveType type, std::uint8_t sh_degree, std::size_t n,
  const std::uint8_t * data, std::size_t size)
{
  Reader reader(data, size);
  double origin[3];
  for (double & o : origin) {
    o = reader.f64();
    if (!std::isfinite(o)) {
      throw CodecError("origin is not finite");
    }
  }
  const int bits = reader.u8();
  const int m = reader.u8();
  if (reader.u8() != 0 || reader.u8() != 0) {
    throw CodecError("reserved header bytes are not 0");
  }
  const float dc_step = reader.f32();
  const float sh_step = reader.f32();
  if (bits > 30 || m < 1 || m > 9) {
    throw CodecError("position_bits or rotation_bits out of range");
  }
  if (!(std::isfinite(dc_step) && dc_step > 0.0f && std::isfinite(sh_step) && sh_step > 0.0f)) {
    throw CodecError("colour steps must be finite and positive");
  }

  const auto sizes = arraySizes(type, sh_degree, n);
  Splats out;
  out.type = type;
  out.sh_degree = sh_degree;
  out.count = n;

  {  // positions
    const auto planes = takeStream(reader, multiply(12, n), "positions");
    out.means.resize(sizes[0]);
    const double scale = std::ldexp(1.0, -bits);
    for (int axis = 0; axis < 3; ++axis) {
      std::int64_t value = 0;
      for (std::size_t i = 0; i < n; ++i) {
        const std::size_t j = axis * n + i;
        std::uint32_t z = 0;
        for (int k = 0; k < 4; ++k) {
          z |= std::uint32_t(planes[k * 3 * n + j]) << (8 * k);
        }
        const std::int64_t d = static_cast<std::int64_t>(z >>
          1) ^ -static_cast<std::int64_t>(z & 1u);
        value += d;
        out.means[3 * i + axis] =
          static_cast<float>(static_cast<double>(value) * scale + origin[axis]);
      }
    }
  }

  {  // scales
    const auto codes = takeStream(reader, sizes[1], "scales");
    std::array<float, 256> table;
    for (int c = 0; c < 256; ++c) {
      table[c] = static_cast<float>(std::exp(c / 16.0 - 10.0));
    }
    out.scales.resize(sizes[1]);
    for (std::size_t j = 0; j < sizes[1]; ++j) {
      out.scales[j] = table[codes[j]];
    }
  }

  {  // rotations
    const int w = m + 1;
    const std::size_t bytes = rotationBytes(m);
    const auto words = takeStream(reader, multiply(bytes, n), "rotations");
    const double limit = static_cast<double>((1u << m) - 1u);
    const double sqrt_half = std::sqrt(0.5);
    const std::uint32_t mask = (1u << m) - 1u;
    out.quats.resize(sizes[2]);
    for (std::size_t i = 0; i < n; ++i) {
      std::uint32_t word = 0;
      for (std::size_t k = 0; k < bytes; ++k) {
        word |= std::uint32_t(words[bytes * i + k]) << (8 * k);
      }
      const int largest = static_cast<int>((word >> (3 * w)) & 3u);
      double c[4];
      double sum = 0.0;
      int slot = 0;
      for (int k = 0; k < 4; ++k) {
        if (k == largest) {
          continue;
        }
        const std::uint32_t field = word >> (w * slot++);
        double v = static_cast<double>(field & mask) / limit * sqrt_half;
        if (field & (1u << m)) {
          v = -v;
        }
        c[k] = v;
        sum += v * v;
      }
      c[largest] = std::sqrt(std::max(0.0, 1.0 - sum));
      for (int k = 0; k < 4; ++k) {
        out.quats[4 * i + k] = static_cast<float>(c[k]);
      }
    }
  }

  {  // opacities
    const auto codes = takeStream(reader, n, "opacities");
    out.opacities.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      out.opacities[i] = static_cast<float>(codes[i]) / 255.0f;
    }
  }

  {  // sh_dc
    const std::size_t values = sizes[4];
    const auto planes = takeStream(reader, multiply(2, values), "sh_dc");
    std::vector<std::int32_t> codes(values);
    std::size_t escaped = 0;
    for (std::size_t j = 0; j < values; ++j) {
      const std::uint32_t z = std::uint32_t(planes[j]) | std::uint32_t(planes[values + j]) << 8;
      codes[j] = static_cast<std::int32_t>(z >> 1) ^ -static_cast<std::int32_t>(z & 1u);
      escaped += codes[j] == -32768;
    }
    const auto escapes = takeStream(reader, 2 * escaped, "sh_dc escapes");
    out.sh_dc.resize(values);
    std::size_t e = 0;
    for (std::size_t j = 0; j < values; ++j) {
      if (codes[j] == -32768) {
        out.sh_dc[j] = halfToFloat(
          static_cast<std::uint16_t>(escapes[2 * e] | escapes[2 * e + 1] << 8));
        ++e;
      } else {
        out.sh_dc[j] = static_cast<float>(codes[j]) * dc_step;
      }
    }
  }

  {  // sh_rest
    const std::size_t values = sizes[5];
    const auto codes = takeStream(reader, values, "sh_rest");
    std::size_t escaped = 0;
    for (std::size_t j = 0; j < values; ++j) {
      escaped += codes[j] == 0x80u;
    }
    const auto escapes = takeStream(reader, 2 * escaped, "sh_rest escapes");
    out.sh_rest.resize(values);
    std::size_t e = 0;
    for (std::size_t j = 0; j < values; ++j) {
      const std::int8_t code = static_cast<std::int8_t>(codes[j]);
      if (code == -128) {
        out.sh_rest[j] = halfToFloat(
          static_cast<std::uint16_t>(escapes[2 * e] | escapes[2 * e + 1] << 8));
        ++e;
      } else {
        out.sh_rest[j] = static_cast<float>(code) * sh_step;
      }
    }
  }

  if (!reader.done()) {
    throw CodecError("bytes after the last stream");
  }
  return out;
}

}  // namespace

// ---- float32-shuffle-zstd ---------------------------------------------------

std::vector<std::uint8_t> encodeFloat32Shuffle(
  const SplatView & s, const Float32ShuffleOptions & options)
{
  checkView(s);
  checkLevel(options.zstd_level);
  const auto sizes = arraySizes(s.type, s.sh_degree, s.count);
  const auto pointers = arrays(s);
  std::vector<std::uint8_t> out;
  std::vector<std::uint8_t> shuffled;
  for (std::size_t a = 0; a < 6; ++a) {
    const std::size_t values = sizes[a];
    shuffled.resize(multiply(4, values));
    const auto * bytes = reinterpret_cast<const std::uint8_t *>(pointers[a]);
    for (std::size_t i = 0; i < values; ++i) {
      std::uint32_t v;
      std::memcpy(&v, bytes + 4 * i, 4);
      for (int k = 0; k < 4; ++k) {
        shuffled[k * values + i] = static_cast<std::uint8_t>(v >> (8 * k));
      }
    }
    putStream(out, shuffled.data(), shuffled.size(), options.zstd_level);
  }
  return out;
}

namespace
{

Splats decodeFloat32Shuffle(
  PrimitiveType type, std::uint8_t sh_degree, std::size_t n,
  const std::uint8_t * data, std::size_t size)
{
  static const char * const names[6] = {"means", "scales", "quats", "opacities", "sh_dc",
    "sh_rest"};
  const auto sizes = arraySizes(type, sh_degree, n);
  Splats out;
  out.type = type;
  out.sh_degree = sh_degree;
  out.count = n;
  std::vector<float> * targets[6] = {&out.means, &out.scales, &out.quats, &out.opacities,
    &out.sh_dc, &out.sh_rest};
  Reader reader(data, size);
  for (std::size_t a = 0; a < 6; ++a) {
    const std::size_t values = sizes[a];
    const auto shuffled = takeStream(reader, multiply(4, values), names[a]);
    targets[a]->resize(values);
    for (std::size_t i = 0; i < values; ++i) {
      std::uint32_t v = 0;
      for (int k = 0; k < 4; ++k) {
        v |= std::uint32_t(shuffled[k * values + i]) << (8 * k);
      }
      std::memcpy(targets[a]->data() + i, &v, 4);
    }
  }
  if (!reader.done()) {
    throw CodecError("bytes after the last stream");
  }
  return out;
}

}  // namespace

Splats decode(
  const std::string & format, PrimitiveType type, std::uint8_t sh_degree,
  std::size_t count, const std::uint8_t * data, std::size_t size)
{
  checkType(type);
  if (size > 0 && data == nullptr) {
    throw CodecError("no payload");
  }
  if (format == kIntStepZstd) {
    return decodeIntStep(type, sh_degree, count, data, size);
  }
  if (format == kFloat32ShuffleZstd) {
    return decodeFloat32Shuffle(type, sh_degree, count, data, size);
  }
  throw CodecError("unknown format \"" + format + "\"");
}

}  // namespace gaussian_splatting_codec
