// compress() and decompress() on messages: both formats, both message types,
// and the messages they must refuse. The payloads themselves are checked in
// gaussian_splatting_codec's tests.

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <string>

#include "gaussian_splatting_transport/compression.hpp"

namespace gst = gaussian_splatting_transport;
namespace codec = gaussian_splatting_codec;

namespace
{

gst::GaussianSplats scene(std::size_t n, std::uint8_t type, std::uint8_t sh_degree, int seed)
{
  std::mt19937 random(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  gst::GaussianSplats m;
  m.header.frame_id = "map";
  m.header.stamp.sec = 7;
  m.type = type;
  m.rasterize_mode = gst::GaussianSplats::RASTERIZE_MODE_ANTIALIASED;
  m.eps2d = 0.25f;
  m.sh_degree = sh_degree;
  m.color_encoding = gst::GaussianSplats::COLOR_ENCODING_PQ;
  m.reference_white_nits = 180.0f;
  m.color_primaries = gst::GaussianSplats::COLOR_PRIMARIES_BT2020;
  auto fill = [&](std::vector<float> & v, std::size_t size, float scale) {
      v.resize(size);
      for (float & x : v) {
        x = normal(random) * scale;
      }
    };
  fill(m.means, 3 * n, 4.0f);
  fill(m.scales, codec::scaleComponents(static_cast<codec::PrimitiveType>(type)) * n, 0.02f);
  fill(m.quats, 4 * n, 1.0f);
  fill(m.opacities, n, 0.5f);
  fill(m.sh_dc, 3 * n, 1.0f);
  fill(m.sh_rest, codec::restComponents(sh_degree) * n, 0.3f);
  for (float & s : m.scales) {
    s = std::fabs(s) + 1e-4f;
  }
  return m;
}

void expectSameFields(const gst::GaussianSplats & a, const gst::GaussianSplats & b)
{
  EXPECT_EQ(a.header, b.header);
  EXPECT_EQ(a.type, b.type);
  EXPECT_EQ(a.rasterize_mode, b.rasterize_mode);
  EXPECT_EQ(a.eps2d, b.eps2d);
  EXPECT_EQ(a.sh_degree, b.sh_degree);
  EXPECT_EQ(a.color_encoding, b.color_encoding);
  EXPECT_EQ(a.reference_white_nits, b.reference_white_nits);
  EXPECT_EQ(a.color_primaries, b.color_primaries);
}

gst::CompressionOptions lossless()
{
  gst::CompressionOptions o;
  o.format = codec::kFloat32ShuffleZstd;
  return o;
}

}  // namespace

TEST(Compression, LosslessRoundTripIsExact)
{
  for (std::uint8_t type : {0, 1}) {
    for (std::uint8_t degree : {0, 1, 3}) {
      const auto m = scene(300, type, degree, 1 + type + degree);
      const auto wire = gst::compress(m, lossless());
      EXPECT_EQ(wire.count, 300u);
      EXPECT_EQ(wire.format, codec::kFloat32ShuffleZstd);
      EXPECT_EQ(gst::decompress(wire), m);
    }
  }
}

TEST(Compression, LossyRoundTripKeepsEverythingButTheArraysExactly)
{
  const auto m = scene(500, 0, 3, 3);
  const auto wire = gst::compress(m);
  EXPECT_EQ(wire.format, codec::kIntStepZstd);
  const auto d = gst::decompress(wire);
  expectSameFields(m, d);
  ASSERT_EQ(d.means.size(), m.means.size());
  ASSERT_EQ(d.sh_rest.size(), m.sh_rest.size());
  // Reordered along a Morton curve, so compare as sets of positions: every
  // decoded position is within half a step of some original.
  const float half_step = 0.5f / 4096.0f + 1e-6f;
  for (std::size_t i = 0; i < 500; ++i) {
    bool found = false;
    for (std::size_t j = 0; j < 500 && !found; ++j) {
      found = std::fabs(d.means[3 * i] - m.means[3 * j]) <= half_step &&
        std::fabs(d.means[3 * i + 1] - m.means[3 * j + 1]) <= half_step &&
        std::fabs(d.means[3 * i + 2] - m.means[3 * j + 2]) <= half_step;
    }
    EXPECT_TRUE(found) << "primitive " << i;
  }
}

TEST(Compression, ChunksAreEncodedOneByOne)
{
  gst::GaussianSplatsChunks m;
  m.header.frame_id = "map";
  m.session = 42;
  m.revision = 3;
  m.revision_chunks = 4;
  m.snapshot = true;
  m.ids = {10, 11, 12};
  m.chunks = {scene(100, 0, 3, 5), scene(0, 0, 3, 6), scene(37, 1, 1, 7)};
  m.removed_ids = {99};
  const auto wire = gst::compress(m, lossless());
  ASSERT_EQ(wire.chunks.size(), 3u);
  EXPECT_EQ(wire.chunks[1].count, 0u);
  EXPECT_EQ(gst::decompress(wire), m);

  const auto lossy = gst::decompress(gst::compress(m));
  EXPECT_EQ(lossy.header, m.header);
  EXPECT_EQ(lossy.session, m.session);
  EXPECT_EQ(lossy.revision, m.revision);
  EXPECT_EQ(lossy.revision_chunks, m.revision_chunks);
  EXPECT_EQ(lossy.snapshot, m.snapshot);
  EXPECT_EQ(lossy.ids, m.ids);
  EXPECT_EQ(lossy.removed_ids, m.removed_ids);
  ASSERT_EQ(lossy.chunks.size(), 3u);
  for (std::size_t i = 0; i < 3; ++i) {
    expectSameFields(lossy.chunks[i], m.chunks[i]);
    EXPECT_EQ(lossy.chunks[i].opacities.size(), m.chunks[i].opacities.size());
  }
}

TEST(Compression, EmptySnapshotHasNoChunks)
{
  gst::GaussianSplatsChunks m;
  m.session = 1;
  m.revision = 1;
  m.snapshot = true;
  EXPECT_EQ(gst::decompress(gst::compress(m)), m);
}

TEST(Compression, MalformedMessagesAreRejected)
{
  const auto good = scene(10, 0, 3, 8);
  auto bad = good;
  bad.means.pop_back();
  EXPECT_THROW(gst::compress(bad), gst::CompressionError);
  bad = good;
  bad.sh_rest.pop_back();
  EXPECT_THROW(gst::compress(bad), gst::CompressionError);
  bad = good;
  bad.type = 2;
  EXPECT_THROW(gst::compress(bad), gst::CompressionError);
  bad = good;
  bad.type = 1;  // 2DGS has two scales per primitive
  EXPECT_THROW(gst::compress(bad), gst::CompressionError);
  bad = good;
  bad.means[4] = NAN;
  EXPECT_THROW(gst::compress(bad), codec::CodecError);  // int-step needs finite values
  EXPECT_NO_THROW(gst::compress(bad, lossless()));

  gst::CompressionOptions unknown;
  unknown.format = "png";
  EXPECT_THROW(gst::compress(good, unknown), gst::CompressionError);

  // A chunk's error names the chunk.
  gst::GaussianSplatsChunks chunks;
  chunks.ids = {1, 2};
  chunks.chunks = {good, good};
  chunks.chunks[1].opacities.clear();
  try {
    gst::compress(chunks);
    FAIL() << "a malformed chunk was compressed";
  } catch (const gst::CompressionError & e) {
    EXPECT_NE(std::string(e.what()).find("chunk 1"), std::string::npos) << e.what();
  }
}

TEST(Compression, MalformedPayloadsAreRejected)
{
  auto wire = gst::compress(scene(50, 0, 3, 9));
  auto bad = wire;
  bad.format = "png";
  EXPECT_THROW(gst::decompress(bad), gst::CompressionError);
  bad = wire;
  bad.data.resize(bad.data.size() / 2);
  EXPECT_THROW(gst::decompress(bad), codec::CodecError);
  bad = wire;
  bad.count += 1;
  EXPECT_THROW(gst::decompress(bad), codec::CodecError);
  bad = wire;
  bad.type = 7;
  EXPECT_THROW(gst::decompress(bad), gst::CompressionError);
}
