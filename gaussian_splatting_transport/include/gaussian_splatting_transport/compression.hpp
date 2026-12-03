#pragma once

// GaussianSplats and GaussianSplatsChunks to and from their compressed wire
// messages, without a node: what the compressed plug-in does to each message,
// for tests and tools to use directly.

#include <string>

#include "gaussian_splatting_codec/codec.hpp"
#include "gaussian_splatting_transport/exception.hpp"
#include "gaussian_splatting_transport/message_traits.hpp"

namespace gaussian_splatting_transport
{

// A message whose arrays disagree with its count, type or sh_degree, or a
// format the codec does not know. A payload that does not decode throws
// gaussian_splatting_codec::CodecError instead.
class CompressionError : public Exception
{
public:
  using Exception::Exception;
};

struct CompressionOptions
{
  // gaussian_splatting_codec::kIntStepZstd or kFloat32ShuffleZstd.
  std::string format = gaussian_splatting_codec::kIntStepZstd;
  gaussian_splatting_codec::IntStepOptions int_step;
  gaussian_splatting_codec::Float32ShuffleOptions float32_shuffle;
};

// Every field but the arrays is copied; the arrays become data, in the
// options' format. int-step-zstd reorders the primitives.
CompressedGaussianSplats compress(
  const GaussianSplats & message, const CompressionOptions & options = {});

// Each chunk on its own, as above; the rest is copied as it is, so a
// malformed message (ids and chunks of different lengths, say) stays as
// malformed for the subscriber to reject.
CompressedGaussianSplatsChunks compress(
  const GaussianSplatsChunks & message, const CompressionOptions & options = {});

GaussianSplats decompress(const CompressedGaussianSplats & message);
GaussianSplatsChunks decompress(const CompressedGaussianSplatsChunks & message);

}  // namespace gaussian_splatting_transport
