#include "gaussian_splatting_transport/compression.hpp"

#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace gaussian_splatting_transport
{

namespace codec = gaussian_splatting_codec;

namespace
{

codec::PrimitiveType primitiveType(std::uint8_t type)
{
  if (type != GaussianSplats::TYPE_3DGS && type != GaussianSplats::TYPE_2DGS) {
    throw CompressionError("unknown type " + std::to_string(type));
  }
  return static_cast<codec::PrimitiveType>(type);
}

void checkSize(const char * field, std::size_t size, std::size_t expected)
{
  if (size != expected) {
    throw CompressionError(
            std::string(field) + " has " + std::to_string(size) + " values where " +
            std::to_string(expected) + " are expected");
  }
}

codec::SplatView view(const GaussianSplats & m)
{
  codec::SplatView v;
  v.type = primitiveType(m.type);
  v.sh_degree = m.sh_degree;
  if (m.means.size() % 3 != 0) {
    throw CompressionError("means has " + std::to_string(m.means.size()) + " values");
  }
  v.count = m.means.size() / 3;
  if (v.count > std::numeric_limits<std::uint32_t>::max()) {
    throw CompressionError("more primitives than count can hold");
  }
  checkSize("scales", m.scales.size(), codec::scaleComponents(v.type) * v.count);
  checkSize("quats", m.quats.size(), 4 * v.count);
  checkSize("opacities", m.opacities.size(), v.count);
  checkSize("sh_dc", m.sh_dc.size(), 3 * v.count);
  checkSize("sh_rest", m.sh_rest.size(), codec::restComponents(v.sh_degree) * v.count);
  v.means = m.means.data();
  v.scales = m.scales.data();
  v.quats = m.quats.data();
  v.opacities = m.opacities.data();
  v.sh_dc = m.sh_dc.data();
  v.sh_rest = m.sh_rest.data();
  return v;
}

std::string chunkError(std::size_t index, const std::exception & e)
{
  return "chunk " + std::to_string(index) + ": " + e.what();
}

}  // namespace

CompressedGaussianSplats compress(
  const GaussianSplats & message,
  const CompressionOptions & options)
{
  const codec::SplatView v = view(message);
  CompressedGaussianSplats out;
  out.header = message.header;
  out.type = message.type;
  out.rasterize_mode = message.rasterize_mode;
  out.eps2d = message.eps2d;
  out.sh_degree = message.sh_degree;
  out.color_encoding = message.color_encoding;
  out.reference_white_nits = message.reference_white_nits;
  out.color_primaries = message.color_primaries;
  out.count = static_cast<std::uint32_t>(v.count);
  out.format = options.format;
  if (options.format == codec::kIntStepZstd) {
    out.data = codec::encodeIntStep(v, options.int_step);
  } else if (options.format == codec::kFloat32ShuffleZstd) {
    out.data = codec::encodeFloat32Shuffle(v, options.float32_shuffle);
  } else {
    throw CompressionError("unknown format \"" + options.format + "\"");
  }
  return out;
}

CompressedGaussianSplatsChunks compress(
  const GaussianSplatsChunks & message, const CompressionOptions & options)
{
  CompressedGaussianSplatsChunks out;
  out.header = message.header;
  out.session = message.session;
  out.revision = message.revision;
  out.revision_chunks = message.revision_chunks;
  out.snapshot = message.snapshot;
  out.ids = message.ids;
  out.removed_ids = message.removed_ids;
  out.chunks.reserve(message.chunks.size());
  for (std::size_t i = 0; i < message.chunks.size(); ++i) {
    try {
      out.chunks.push_back(compress(message.chunks[i], options));
    } catch (const CompressionError & e) {
      throw CompressionError(chunkError(i, e));
    } catch (const codec::CodecError & e) {
      throw codec::CodecError(chunkError(i, e));
    }
  }
  return out;
}

GaussianSplats decompress(const CompressedGaussianSplats & message)
{
  if (!codec::isKnownFormat(message.format)) {
    throw CompressionError("unknown format \"" + message.format + "\"");
  }
  codec::Splats s = codec::decode(
    message.format, primitiveType(message.type), message.sh_degree, message.count,
    message.data.data(), message.data.size());
  GaussianSplats out;
  out.header = message.header;
  out.type = message.type;
  out.rasterize_mode = message.rasterize_mode;
  out.eps2d = message.eps2d;
  out.sh_degree = message.sh_degree;
  out.color_encoding = message.color_encoding;
  out.reference_white_nits = message.reference_white_nits;
  out.color_primaries = message.color_primaries;
  out.means = std::move(s.means);
  out.scales = std::move(s.scales);
  out.quats = std::move(s.quats);
  out.opacities = std::move(s.opacities);
  out.sh_dc = std::move(s.sh_dc);
  out.sh_rest = std::move(s.sh_rest);
  return out;
}

GaussianSplatsChunks decompress(const CompressedGaussianSplatsChunks & message)
{
  GaussianSplatsChunks out;
  out.header = message.header;
  out.session = message.session;
  out.revision = message.revision;
  out.revision_chunks = message.revision_chunks;
  out.snapshot = message.snapshot;
  out.ids = message.ids;
  out.removed_ids = message.removed_ids;
  out.chunks.reserve(message.chunks.size());
  for (std::size_t i = 0; i < message.chunks.size(); ++i) {
    try {
      out.chunks.push_back(decompress(message.chunks[i]));
    } catch (const CompressionError & e) {
      throw CompressionError(chunkError(i, e));
    } catch (const codec::CodecError & e) {
      throw codec::CodecError(chunkError(i, e));
    }
  }
  return out;
}

}  // namespace gaussian_splatting_transport
