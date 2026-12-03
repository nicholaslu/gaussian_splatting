// Malformed input against the C++ codec: every truncation of a payload, and
// payloads with bytes changed at random, must either decode or throw
// CodecError, never crash or read out of bounds (run it under a sanitizer to
// check the latter). Also the encoders' rejections of what they cannot encode.
//
// The values themselves are checked against the Python reference by
// test_reference.py.

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "gaussian_splatting_codec/codec.hpp"

namespace codec = gaussian_splatting_codec;

namespace
{

int failures = 0;

void check(bool condition, const std::string & what)
{
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

codec::Splats scene(std::size_t n, std::uint8_t sh_degree, std::mt19937 & random)
{
  std::normal_distribution<float> normal(0.0f, 1.0f);
  codec::Splats s;
  s.sh_degree = sh_degree;
  s.count = n;
  auto fill = [&](std::vector<float> & v, std::size_t size, float scale) {
      v.resize(size);
      for (float & x : v) {
        x = normal(random) * scale;
      }
    };
  fill(s.means, 3 * n, 5.0f);
  fill(s.scales, 3 * n, 0.01f);
  fill(s.quats, 4 * n, 1.0f);
  fill(s.opacities, n, 0.3f);
  fill(s.sh_dc, 3 * n, 20.0f);  // some escapes
  fill(s.sh_rest, codec::restComponents(sh_degree) * n, 3.0f);
  for (float & x : s.scales) {
    x = std::fabs(x);
  }
  return s;
}

// Decoding either succeeds or throws CodecError; anything else is a failure.
bool decodes(
  const std::string & format, const codec::Splats & s, const std::vector<std::uint8_t> & payload,
  std::size_t size)
{
  try {
    const codec::Splats d = codec::decode(
      format, s.type, s.sh_degree, s.count, payload.data(), size);
    return d.means.size() == 3 * s.count;
  } catch (const codec::CodecError &) {
    return false;
  }
}

template<typename F>
bool throwsCodecError(F f)
{
  try {
    f();
  } catch (const codec::CodecError &) {
    return true;
  }
  return false;
}

}  // namespace

int main()
{
  std::mt19937 random(11);
  const codec::Splats s = scene(400, 3, random);

  for (const std::string format : {codec::kIntStepZstd, codec::kFloat32ShuffleZstd}) {
    const std::vector<std::uint8_t> payload = format == codec::kIntStepZstd ?
      codec::encodeIntStep(s.view()) : codec::encodeFloat32Shuffle(s.view());
    check(decodes(format, s, payload, payload.size()), format + ": the payload decodes");

    std::size_t truncations_decoded = 0;
    for (std::size_t size = 0; size < payload.size(); ++size) {
      truncations_decoded += decodes(format, s, payload, size);
    }
    check(truncations_decoded == 0, format + ": a truncated payload decoded");

    // Changed bytes: zstd's checksum is off, so some decode to other values.
    // They only have to be handled.
    std::uniform_int_distribution<std::size_t> where(0, payload.size() - 1);
    std::uniform_int_distribution<int> value(0, 255);
    for (int trial = 0; trial < 4000; ++trial) {
      std::vector<std::uint8_t> changed = payload;
      const int changes = 1 + trial % 4;
      for (int c = 0; c < changes; ++c) {
        changed[where(random)] = static_cast<std::uint8_t>(value(random));
      }
      decodes(format, s, changed, changed.size());
    }

    codec::Splats wrong = s;
    wrong.count = s.count + 1;
    check(!decodes(format, wrong, payload, payload.size()), format + ": wrong count decoded");
    wrong.count = s.count;
    wrong.type = codec::PrimitiveType::Surfel2d;
    check(!decodes(format, wrong, payload, payload.size()), format + ": wrong type decoded");
  }

  // A count no payload of this size could hold is rejected before anything
  // that large is allocated.
  {
    const auto payload = codec::encodeIntStep(s.view());
    check(
      throwsCodecError([&] {
        codec::decode(codec::kIntStepZstd, s.type, s.sh_degree, std::size_t(1) << 40,
          payload.data(), payload.size());
      }), "a huge count is rejected");
    check(
      throwsCodecError([&] {
        codec::decode(codec::kIntStepZstd, s.type, s.sh_degree, ~std::size_t(0) / 2,
        payload.data(), payload.size());
      }), "an overflowing count is rejected");
  }

  // Encoder rejections.
  {
    codec::SplatView missing = s.view();
    missing.sh_rest = nullptr;
    check(throwsCodecError([&] {codec::encodeIntStep(missing);}), "missing array");
    check(throwsCodecError([&] {codec::encodeFloat32Shuffle(missing);}), "missing array, lossless");
    codec::IntStepOptions bad;
    bad.rotation_bits = 10;
    check(throwsCodecError([&] {codec::encodeIntStep(s.view(), bad);}), "rotation_bits 10");
    bad = {};
    bad.sh_step = 0.0f;
    check(throwsCodecError([&] {codec::encodeIntStep(s.view(), bad);}), "zero step");
    bad = {};
    bad.zstd_level = 1000;
    check(throwsCodecError([&] {codec::encodeIntStep(s.view(), bad);}), "zstd level 1000");
    codec::Splats inf = s;
    inf.means[7] = INFINITY;
    check(throwsCodecError([&] {codec::encodeIntStep(inf.view());}), "an infinite position");
    check(!throwsCodecError([&] {codec::encodeFloat32Shuffle(inf.view());}),
      "lossless takes an infinite position");
  }

  // An empty message needs no arrays at all.
  {
    codec::SplatView empty;
    empty.sh_degree = 3;
    for (const std::string format : {codec::kIntStepZstd, codec::kFloat32ShuffleZstd}) {
      const auto payload = format == codec::kIntStepZstd ?
        codec::encodeIntStep(empty) : codec::encodeFloat32Shuffle(empty);
      const auto d = codec::decode(format, empty.type, 3, 0, payload.data(), payload.size());
      check(d.count == 0 && d.means.empty() && d.sh_rest.empty(), format + ": empty message");
    }
  }

  if (failures) {
    std::fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  std::printf("codec: all checks passed\n");
  return 0;
}
