#include "gaussian_splatting_transport/compressed_transport.hpp"

#include <memory>
#include <string>
#include <vector>

namespace gaussian_splatting_transport
{

namespace codec = gaussian_splatting_codec;

namespace
{

const char * const kFormat = "format";
const char * const kPositionBits = "int_step.position_bits";
const char * const kRotationBits = "int_step.rotation_bits";
const char * const kDcStep = "int_step.dc_step";
const char * const kShStep = "int_step.sh_step";
const char * const kIntStepLevel = "int_step.zstd_level";
const char * const kShuffleLevel = "float32_shuffle.zstd_level";

rcl_interfaces::msg::ParameterDescriptor describe(
  const std::string & description, int from = 0, int to = -1)
{
  rcl_interfaces::msg::ParameterDescriptor d;
  d.description = description;
  if (from <= to) {
    rcl_interfaces::msg::IntegerRange range;
    range.from_value = from;
    range.to_value = to;
    range.step = 1;
    d.integer_range.push_back(range);
  }
  return d;
}

// Throws CompressionError or CodecError for options the codec would refuse:
// the codec's own checks, run on an empty message.
void check(const CompressionOptions & o)
{
  if (!codec::isKnownFormat(o.format)) {
    throw CompressionError("unknown format \"" + o.format + "\"");
  }
  const codec::SplatView empty;
  codec::encodeIntStep(empty, o.int_step);
  codec::encodeFloat32Shuffle(empty, o.float32_shuffle);
}

// Applies one parameter by its name relative to the plug-in's prefix.
// Returns false for a name that is not one of the plug-in's.
bool apply(const std::string & name, const rclcpp::Parameter & p, CompressionOptions & o)
{
  if (name == kFormat) {
    o.format = p.as_string();
  } else if (name == kPositionBits) {
    const auto v = p.as_int();
    o.int_step.position_bits = static_cast<std::uint8_t>(v < 0 || v > 255 ? 255 : v);
  } else if (name == kRotationBits) {
    const auto v = p.as_int();
    o.int_step.rotation_bits = static_cast<std::uint8_t>(v < 0 || v > 255 ? 255 : v);
  } else if (name == kDcStep) {
    o.int_step.dc_step = static_cast<float>(p.as_double());
  } else if (name == kShStep) {
    o.int_step.sh_step = static_cast<float>(p.as_double());
  } else if (name == kIntStepLevel) {
    o.int_step.zstd_level = static_cast<int>(p.as_int());
  } else if (name == kShuffleLevel) {
    o.float32_shuffle.zstd_level = static_cast<int>(p.as_int());
  } else {
    return false;
  }
  return true;
}

}  // namespace

template<class M>
typename CompressedPublisher<M>::Compressed CompressedPublisher<M>::encodeTyped(
  const M & message) const
{
  return compress(message, options());
}

template<class M>
CompressionOptions CompressedPublisher<M>::options() const
{
  const CompressionOptions defaults;
  CompressionOptions o;
  o.format = this->getParameter(kFormat, defaults.format);
  o.int_step.position_bits = static_cast<std::uint8_t>(
    this->getParameter(kPositionBits, static_cast<int64_t>(defaults.int_step.position_bits)));
  o.int_step.rotation_bits = static_cast<std::uint8_t>(
    this->getParameter(kRotationBits, static_cast<int64_t>(defaults.int_step.rotation_bits)));
  o.int_step.dc_step = static_cast<float>(
    this->getParameter(kDcStep, static_cast<double>(defaults.int_step.dc_step)));
  o.int_step.sh_step = static_cast<float>(
    this->getParameter(kShStep, static_cast<double>(defaults.int_step.sh_step)));
  o.int_step.zstd_level = static_cast<int>(
    this->getParameter(kIntStepLevel, static_cast<int64_t>(defaults.int_step.zstd_level)));
  o.float32_shuffle.zstd_level = static_cast<int>(
    this->getParameter(kShuffleLevel, static_cast<int64_t>(defaults.float32_shuffle.zstd_level)));
  return o;
}

template<class M>
void CompressedPublisher<M>::declareParameters()
{
  const CompressionOptions d;
  this->declareParameter(
    kFormat, d.format,
    describe("Payload format: int-step-zstd (lossy, about 8 times smaller) or "
    "float32-shuffle-zstd (lossless, about 1.2 times smaller)"));
  this->declareParameter(
    kPositionBits, static_cast<int64_t>(d.int_step.position_bits),
    describe("int-step-zstd: fractional bits of the positions (12 is steps of 1/4096 m)", 0, 30));
  this->declareParameter(
    kRotationBits, static_cast<int64_t>(d.int_step.rotation_bits),
    describe("int-step-zstd: magnitude bits per rotation component", 1, 9));
  this->declareParameter(
    kDcStep, static_cast<double>(d.int_step.dc_step),
    describe("int-step-zstd: step of the degree-0 SH coefficients"));
  this->declareParameter(
    kShStep, static_cast<double>(d.int_step.sh_step),
    describe("int-step-zstd: step of the higher SH coefficients"));
  this->declareParameter(
    kIntStepLevel, static_cast<int64_t>(d.int_step.zstd_level),
    describe("int-step-zstd: zstd compression level"));
  this->declareParameter(
    kShuffleLevel, static_cast<int64_t>(d.float32_shuffle.zstd_level),
    describe("float32-shuffle-zstd: zstd compression level"));

  // Refuses a value the codec would refuse, so that a bad setting fails where
  // it is made rather than on every message after it.
  const std::string prefix = this->parameterName("");
  this->setParametersCallback(
    [this, prefix](const std::vector<rclcpp::Parameter> & parameters) {
      rcl_interfaces::msg::SetParametersResult result;
      result.successful = true;
      CompressionOptions o = options();
      bool ours = false;
      try {
        for (const rclcpp::Parameter & p : parameters) {
          if (p.get_name().compare(0, prefix.size(), prefix) == 0) {
            ours = apply(p.get_name().substr(prefix.size()), p, o) || ours;
          }
        }
        if (ours) {
          check(o);
        }
      } catch (const std::exception & e) {
        result.successful = false;
        result.reason = e.what();
      }
      return result;
    });
}

template<class M>
typename M::ConstSharedPtr CompressedSubscriber<M>::decodeTyped(const Compressed & message) const
{
  return std::make_shared<const M>(decompress(message));
}

template class CompressedPublisher<GaussianSplats>;
template class CompressedPublisher<GaussianSplatsChunks>;
template class CompressedSubscriber<GaussianSplats>;
template class CompressedSubscriber<GaussianSplatsChunks>;

}  // namespace gaussian_splatting_transport
