#pragma once

// The two payload formats of CompressedGaussianSplats, specified in
// docs/splat_compression.md:
//
//   "int-step-zstd"         lossy, about 8 times smaller;
//   "float32-shuffle-zstd"  lossless, about 1.2 times smaller.
//
// The library knows nothing of ROS: it works on the arrays of a
// GaussianSplats message, laid out as that message lays them out, so that the
// transport plugin and tests can both use it.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace gaussian_splatting_codec
{

inline constexpr const char * kIntStepZstd = "int-step-zstd";
inline constexpr const char * kFloat32ShuffleZstd = "float32-shuffle-zstd";

// GaussianSplats' TYPE_3DGS and TYPE_2DGS.
enum class PrimitiveType : std::uint8_t
{
  Gaussian3d = 0,
  Surfel2d = 1,
};

// Thrown for input that cannot be encoded and payloads that cannot be decoded.
// Decoding never trusts the payload: anything malformed throws this.
//
// Its type information has default visibility and lives in the library (the
// destructor is its key function), so that code built with hidden visibility,
// such as a Python extension, still catches it as a CodecError.
#if defined(__GNUC__) || defined(__clang__)
#define GAUSSIAN_SPLATTING_CODEC_VISIBLE __attribute__((visibility("default")))
#else
#define GAUSSIAN_SPLATTING_CODEC_VISIBLE
#endif
class GAUSSIAN_SPLATTING_CODEC_VISIBLE CodecError : public std::runtime_error
{
public:
  using std::runtime_error::runtime_error;
  ~CodecError() override;
};

// The array sizes GaussianSplats gives a primitive.
std::size_t scaleComponents(PrimitiveType type);       // 3, or 2 for 2DGS
std::size_t restComponents(std::uint8_t sh_degree);    // 3 (K - 1)

// The arrays of a GaussianSplats message, not owned. Sizes are implied by
// count, type and sh_degree; sh_rest may be null when sh_degree is 0.
struct SplatView
{
  PrimitiveType type = PrimitiveType::Gaussian3d;
  std::uint8_t sh_degree = 0;
  std::size_t count = 0;
  const float * means = nullptr;
  const float * scales = nullptr;
  const float * quats = nullptr;
  const float * opacities = nullptr;
  const float * sh_dc = nullptr;
  const float * sh_rest = nullptr;
};

// Decoded arrays, sized as GaussianSplats sizes them. The vectors can be
// moved into a message's fields.
struct Splats
{
  PrimitiveType type = PrimitiveType::Gaussian3d;
  std::uint8_t sh_degree = 0;
  std::size_t count = 0;
  std::vector<float> means;
  std::vector<float> scales;
  std::vector<float> quats;
  std::vector<float> opacities;
  std::vector<float> sh_dc;
  std::vector<float> sh_rest;

  SplatView view() const;
};

struct IntStepOptions
{
  // Fractional bits of the positions: 12 is steps of 1/4096 m. The encoder
  // uses fewer when a primitive would otherwise lie beyond the 24-bit range
  // around the origin, and the payload records what it used.
  std::uint8_t position_bits = 12;
  // Magnitude bits per rotation component, 1 to 9.
  std::uint8_t rotation_bits = 6;
  float dc_step = 1.0f / 64.0f;
  float sh_step = 1.0f / 32.0f;
  int zstd_level = 3;
};

struct Float32ShuffleOptions
{
  int zstd_level = 1;
};

// "int-step-zstd". The primitives are sorted along a Morton curve of their
// positions, so the decoded message holds them in a different order. Every
// value must be finite.
std::vector<std::uint8_t> encodeIntStep(
  const SplatView & splats, const IntStepOptions & options = {});

// "float32-shuffle-zstd". Every value, NaN payloads included, comes back bit
// for bit and in the same order.
std::vector<std::uint8_t> encodeFloat32Shuffle(
  const SplatView & splats, const Float32ShuffleOptions & options = {});

bool isKnownFormat(const std::string & format);

// Decodes a payload of either format. type, sh_degree and count are the
// message's fields.
Splats decode(
  const std::string & format, PrimitiveType type, std::uint8_t sh_degree,
  std::size_t count, const std::uint8_t * data, std::size_t size);

}  // namespace gaussian_splatting_codec
