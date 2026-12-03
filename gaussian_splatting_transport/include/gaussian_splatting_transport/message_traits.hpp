#pragma once

// The plain message types the transport carries, the wire message of the
// compressed plugin for each, and the names pluginlib knows their plugin base
// classes by. The framework is a set of templates over the plain type,
// instantiated for these two types only.

#include <string>

#include "gaussian_splatting_msgs/msg/compressed_gaussian_splats.hpp"
#include "gaussian_splatting_msgs/msg/compressed_gaussian_splats_chunks.hpp"
#include "gaussian_splatting_msgs/msg/gaussian_splats.hpp"
#include "gaussian_splatting_msgs/msg/gaussian_splats_chunks.hpp"

namespace gaussian_splatting_transport
{

using gaussian_splatting_msgs::msg::CompressedGaussianSplats;
using gaussian_splatting_msgs::msg::CompressedGaussianSplatsChunks;
using gaussian_splatting_msgs::msg::GaussianSplats;
using gaussian_splatting_msgs::msg::GaussianSplatsChunks;

// The package plug-ins are declared to, and the prefix of every lookup name.
inline constexpr const char * kPackageName = "gaussian_splatting_transport";

template<class M>
struct MessageTraits;

template<>
struct MessageTraits<GaussianSplats>
{
  using Compressed = CompressedGaussianSplats;
  static constexpr const char * publisher_base =
    "gaussian_splatting_transport::SplatsPublisherPlugin";
  static constexpr const char * subscriber_base =
    "gaussian_splatting_transport::SplatsSubscriberPlugin";
};

template<>
struct MessageTraits<GaussianSplatsChunks>
{
  using Compressed = CompressedGaussianSplatsChunks;
  static constexpr const char * publisher_base =
    "gaussian_splatting_transport::ChunksPublisherPlugin";
  static constexpr const char * subscriber_base =
    "gaussian_splatting_transport::ChunksSubscriberPlugin";
};

// "gaussian_splatting_transport/compressed_pub" and so on. Both message types
// use the same lookup names; pluginlib tells them apart by base class.
inline std::string publisherLookupName(const std::string & transport)
{
  return std::string(kPackageName) + "/" + transport + "_pub";
}

inline std::string subscriberLookupName(const std::string & transport)
{
  return std::string(kPackageName) + "/" + transport + "_sub";
}

// The transport a lookup name names: "compressed" for
// "gaussian_splatting_transport/compressed_pub". A name without the package
// prefix or the suffix comes back as it is.
std::string transportFromLookupName(const std::string & lookup_name);

}  // namespace gaussian_splatting_transport
