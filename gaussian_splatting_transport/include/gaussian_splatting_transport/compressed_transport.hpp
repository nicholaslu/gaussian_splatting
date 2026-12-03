#pragma once

// The compressed transport: CompressedGaussianSplats or
// CompressedGaussianSplatsChunks on <base topic>/compressed, encoded by
// gaussian_splatting_codec.
//
// The publisher's parameters, under its topic (for /splats/compressed, the
// first is splats.compressed.format):
//
//   format                     "int-step-zstd" (default) or
//                              "float32-shuffle-zstd"
//   int_step.position_bits     12; 0 to 30
//   int_step.rotation_bits     6; 1 to 9
//   int_step.dc_step           1/64
//   int_step.sh_step           1/32
//   int_step.zstd_level        3
//   float32_shuffle.zstd_level 1
//
// A change takes effect on the next message, and a value the codec would
// reject is refused when it is set. docs/splat_compression.md specifies the
// formats and what the values mean. The subscriber decodes either format and
// has no parameters.

#include <string>

#include "gaussian_splatting_transport/compression.hpp"
#include "gaussian_splatting_transport/simple_publisher_plugin.hpp"
#include "gaussian_splatting_transport/simple_subscriber_plugin.hpp"

namespace gaussian_splatting_transport
{

template<class M>
class CompressedPublisher
  : public SimplePublisherPlugin<M, typename MessageTraits<M>::Compressed>
{
public:
  using Compressed = typename MessageTraits<M>::Compressed;

  std::string getTransportName() const override
  {
    return "compressed";
  }

  Compressed encodeTyped(const M & message) const override;

  // The options the parameters hold now.
  CompressionOptions options() const;

protected:
  void declareParameters() override;
};

template<class M>
class CompressedSubscriber
  : public SimpleSubscriberPlugin<M, typename MessageTraits<M>::Compressed>
{
public:
  using Compressed = typename MessageTraits<M>::Compressed;

  std::string getTransportName() const override
  {
    return "compressed";
  }

  typename M::ConstSharedPtr decodeTyped(const Compressed & message) const override;
};

extern template class CompressedPublisher<GaussianSplats>;
extern template class CompressedPublisher<GaussianSplatsChunks>;
extern template class CompressedSubscriber<GaussianSplats>;
extern template class CompressedSubscriber<GaussianSplatsChunks>;

using SplatsCompressedPublisher = CompressedPublisher<GaussianSplats>;
using SplatsCompressedSubscriber = CompressedSubscriber<GaussianSplats>;
using ChunksCompressedPublisher = CompressedPublisher<GaussianSplatsChunks>;
using ChunksCompressedSubscriber = CompressedSubscriber<GaussianSplatsChunks>;

}  // namespace gaussian_splatting_transport
