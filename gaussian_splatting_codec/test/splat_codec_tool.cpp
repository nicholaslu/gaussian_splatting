// The C++ codec as a command, for test_reference.py to drive:
//
//   splat_codec_tool encode <format> <in.gspl> <out.bin>
//       [position_bits rotation_bits dc_step sh_step zstd_level]
//   splat_codec_tool decode <format> <in.bin> <type> <sh_degree> <count> <out.gspl>
//
// A .gspl file is "GSPL", uint8 type, uint8 sh_degree, two zero bytes, uint64
// count, then the six GaussianSplats arrays as little-endian float32 in field
// order. Exits 3 when the codec rejects its input.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "gaussian_splatting_codec/codec.hpp"

namespace codec = gaussian_splatting_codec;

namespace
{

std::vector<std::uint8_t> readFile(const char * path)
{
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "cannot read %s\n", path);
    std::exit(2);
  }
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void writeFile(const char * path, const std::vector<std::uint8_t> & bytes)
{
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char *>(bytes.data()),
      static_cast<std::streamsize>(bytes.size()));
  if (!out) {
    std::fprintf(stderr, "cannot write %s\n", path);
    std::exit(2);
  }
}

codec::Splats readSplats(const char * path)
{
  const auto bytes = readFile(path);
  if (bytes.size() < 16 || std::memcmp(bytes.data(), "GSPL", 4) != 0) {
    std::fprintf(stderr, "%s is not a .gspl file\n", path);
    std::exit(2);
  }
  codec::Splats s;
  s.type = static_cast<codec::PrimitiveType>(bytes[4]);
  s.sh_degree = bytes[5];
  std::uint64_t count;
  std::memcpy(&count, bytes.data() + 8, 8);
  s.count = count;
  std::size_t at = 16;
  std::vector<float> * arrays[6] = {&s.means, &s.scales, &s.quats, &s.opacities, &s.sh_dc,
    &s.sh_rest};
  const std::size_t sizes[6] = {3 * s.count, codec::scaleComponents(s.type) * s.count,
    4 * s.count, s.count, 3 * s.count, codec::restComponents(s.sh_degree) * s.count};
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

void writeSplats(const char * path, const codec::Splats & s)
{
  std::vector<std::uint8_t> bytes = {'G', 'S', 'P', 'L', static_cast<std::uint8_t>(s.type),
    s.sh_degree, 0, 0};
  const std::uint64_t count = s.count;
  bytes.resize(16);
  std::memcpy(bytes.data() + 8, &count, 8);
  for (const std::vector<float> * a : {&s.means, &s.scales, &s.quats, &s.opacities, &s.sh_dc,
      &s.sh_rest})
  {
    const auto * p = reinterpret_cast<const std::uint8_t *>(a->data());
    bytes.insert(bytes.end(), p, p + 4 * a->size());
  }
  writeFile(path, bytes);
}

int usage()
{
  std::fprintf(
    stderr,
    "usage: splat_codec_tool encode <format> <in.gspl> <out.bin> "
    "[position_bits rotation_bits dc_step sh_step zstd_level]\n"
    "       splat_codec_tool decode <format> <in.bin> <type> <sh_degree> <count> <out.gspl>\n");
  return 2;
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 5) {
    return usage();
  }
  const std::string command = argv[1];
  const std::string format = argv[2];
  try {
    if (command == "encode") {
      const codec::Splats s = readSplats(argv[3]);
      std::vector<std::uint8_t> payload;
      if (format == codec::kIntStepZstd) {
        codec::IntStepOptions options;
        if (argc == 10) {
          options.position_bits = static_cast<std::uint8_t>(std::atoi(argv[5]));
          options.rotation_bits = static_cast<std::uint8_t>(std::atoi(argv[6]));
          options.dc_step = std::strtof(argv[7], nullptr);
          options.sh_step = std::strtof(argv[8], nullptr);
          options.zstd_level = std::atoi(argv[9]);
        } else if (argc != 5) {
          return usage();
        }
        payload = codec::encodeIntStep(s.view(), options);
      } else if (format == codec::kFloat32ShuffleZstd) {
        payload = codec::encodeFloat32Shuffle(s.view());
      } else {
        throw codec::CodecError("unknown format");
      }
      writeFile(argv[4], payload);
      return 0;
    }
    if (command == "decode" && argc == 8) {
      const auto payload = readFile(argv[3]);
      const codec::Splats s = codec::decode(
        format, static_cast<codec::PrimitiveType>(std::atoi(argv[4])),
        static_cast<std::uint8_t>(std::atoi(argv[5])), std::strtoull(argv[6], nullptr, 10),
        payload.data(), payload.size());
      writeSplats(argv[7], s);
      return 0;
    }
  } catch (const codec::CodecError & e) {
    std::fprintf(stderr, "codec: %s\n", e.what());
    return 3;
  }
  return usage();
}
