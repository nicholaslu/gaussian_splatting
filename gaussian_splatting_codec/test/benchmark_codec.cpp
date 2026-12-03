// Times both formats, single-threaded, on a synthetic scene or on scenes
// read from files:
//
//   benchmark_codec [count] [repeats]
//   benchmark_codec --repeats R <a.gspl> [<b.gspl> ...]
//
// The synthetic scene has an optimised map's long-tailed colours but none of
// a real map's spatial coherence, so its sizes are only indicative. Files are
// in splat_codec_tool's .gspl format; given several, for instance the chunks
// of one map, each is encoded on its own and the totals are reported.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "gaussian_splatting_codec/codec.hpp"

namespace codec = gaussian_splatting_codec;

namespace
{

codec::Splats readSplats(const char * path)
{
  std::ifstream in(path, std::ios::binary);
  const std::vector<char> bytes{std::istreambuf_iterator<char>(in),
    std::istreambuf_iterator<char>()};
  if (bytes.size() < 16 || std::memcmp(bytes.data(), "GSPL", 4) != 0) {
    std::fprintf(stderr, "%s is not a .gspl file\n", path);
    std::exit(2);
  }
  codec::Splats s;
  s.type = static_cast<codec::PrimitiveType>(bytes[4]);
  s.sh_degree = static_cast<std::uint8_t>(bytes[5]);
  std::uint64_t count;
  std::memcpy(&count, bytes.data() + 8, 8);
  s.count = count;
  std::vector<float> * arrays[6] = {&s.means, &s.scales, &s.quats, &s.opacities, &s.sh_dc,
    &s.sh_rest};
  const std::size_t sizes[6] = {3 * s.count, codec::scaleComponents(s.type) * s.count,
    4 * s.count, s.count, 3 * s.count, codec::restComponents(s.sh_degree) * s.count};
  std::size_t at = 16;
  for (int a = 0; a < 6; ++a) {
    if (bytes.size() < at + 4 * sizes[a]) {
      std::fprintf(stderr, "%s is truncated\n", path);
      std::exit(2);
    }
    arrays[a]->resize(sizes[a]);
    std::memcpy(arrays[a]->data(), bytes.data() + at, 4 * sizes[a]);
    at += 4 * sizes[a];
  }
  return s;
}

codec::Splats synthetic(std::size_t n)
{
  std::mt19937 random(5);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::exponential_distribution<float> tail(1.0f);
  codec::Splats s;
  s.sh_degree = 3;
  s.count = n;
  auto fill = [&](std::vector<float> & v, std::size_t size, auto f) {
      v.resize(size);
      for (float & x : v) {
        x = f();
      }
    };
  fill(s.means, 3 * n, [&] {return normal(random) * 20.0f;});
  fill(s.scales, 3 * n, [&] {return std::exp(normal(random) - 4.0f);});
  fill(s.quats, 4 * n, [&] {return normal(random);});
  fill(s.opacities, n, [&] {return std::min(1.0f, std::min(tail(random), 40.0f) * 0.3f);});
  auto laplace = [&](float b) {
      return [&random, &tail, b] {
               // float's exponential_distribution can return infinity
               return (random() & 1 ? 1.0f : -1.0f) * std::min(tail(random), 40.0f) * b;
             };
    };
  fill(s.sh_dc, 3 * n, laplace(0.5f));
  fill(s.sh_rest, 45 * n, laplace(0.08f));
  return s;
}

}  // namespace

int main(int argc, char ** argv)
{
  std::vector<codec::Splats> scenes;
  int repeats = 5;
  if (argc > 1 && std::string(argv[1]) == "--repeats") {
    repeats = argc > 2 ? std::atoi(argv[2]) : 5;
    for (int a = 3; a < argc; ++a) {
      scenes.push_back(readSplats(argv[a]));
    }
  } else {
    const std::size_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 50000;
    repeats = argc > 2 ? std::atoi(argv[2]) : 5;
    scenes.push_back(synthetic(n));
  }
  if (scenes.empty()) {
    std::fprintf(stderr, "no scenes\n");
    return 2;
  }
  std::size_t n = 0;
  double raw = 0.0;
  for (const codec::Splats & s : scenes) {
    n += s.count;
    raw += 4.0 * static_cast<double>(
      s.means.size() + s.scales.size() + s.quats.size() + s.opacities.size() + s.sh_dc.size() +
      s.sh_rest.size());
  }
  for (const char * format : {codec::kIntStepZstd, codec::kFloat32ShuffleZstd}) {
    std::vector<double> encode, decode;
    std::size_t bytes = 0;
    for (int r = 0; r < repeats; ++r) {
      double e = 0.0, d = 0.0;
      bytes = 0;
      for (const codec::Splats & s : scenes) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto payload = std::string(format) == codec::kIntStepZstd ?
          codec::encodeIntStep(s.view()) : codec::encodeFloat32Shuffle(s.view());
        const auto t1 = std::chrono::steady_clock::now();
        const auto decoded = codec::decode(
          format, s.type, s.sh_degree, s.count, payload.data(), payload.size());
        const auto t2 = std::chrono::steady_clock::now();
        bytes += payload.size();
        e += std::chrono::duration<double, std::milli>(t1 - t0).count();
        d += std::chrono::duration<double, std::milli>(t2 - t1).count();
      }
      encode.push_back(e);
      decode.push_back(d);
    }
    std::sort(encode.begin(), encode.end());
    std::sort(decode.begin(), decode.end());
    std::printf(
      "%-22s %zu primitives in %zu message(s): %.1f bytes each (%.2fx), encode %.1f ms, "
      "decode %.1f ms (medians of %d)\n", format, n, scenes.size(),
      bytes / static_cast<double>(n), raw / bytes, encode[encode.size() / 2],
      decode[decode.size() / 2], repeats);
  }
  return 0;
}
