// Copyright (c) 2023, Czech Technical University in Prague
// Copyright (c) 2019, paplhjak
// Copyright (c) 2009, Willow Garage, Inc.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//    * Redistributions of source code must retain the above copyright
//      notice, this list of conditions and the following disclaimer.
//
//    * Redistributions in binary form must reproduce the above copyright
//      notice, this list of conditions and the following disclaimer in the
//      documentation and/or other materials provided with the distribution.
//
//    * Neither the name of the copyright holder nor the names of its
//      contributors may be used to endorse or promote products derived from
//      this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//
// Adapted from point_cloud_transport/publisher.hpp, templated on the message
// type.

#pragma once

#include <map>
#include <memory>
#include <string>

#include "rclcpp/node.hpp"

#include "gaussian_splatting_transport/loaders.hpp"

namespace gaussian_splatting_transport
{

// Publishes plain messages on a base topic through every enabled transport.
// Each transport advertises its own topic ("raw" the base topic itself,
// "compressed" <base topic>/compressed), and publish() hands a message only to
// the transports whose topics have subscribers, so a transport nobody listens
// to costs nothing.
//
// The base topic is resolved with the node's remappings, so remapping it moves
// every transport's topic, and the parameters follow the resolved name. The
// parameter <base topic>.enable_pub_plugins (dots for slashes, relative to the
// node's namespace) lists the transports to load, as
// "gaussian_splatting_transport/compressed" or just "compressed"; all of them
// by default.
template<class M>
class Publisher
{
public:
  Publisher() = default;

  // Throws Exception when no transport could be loaded.
  Publisher(
    rclcpp::Node::SharedPtr node, const std::string & base_topic, PublisherLoaderPtr<M> loader,
    const rclcpp::QoS & qos,
    const rclcpp::PublisherOptions & options = rclcpp::PublisherOptions());

  // Over all transports.
  std::size_t getNumSubscribers() const;

  // The base topic, fully qualified.
  std::string getTopic() const;

  void publish(const M & message) const;
  void publish(const typename M::ConstSharedPtr & message) const;

  void shutdown();

  // Each transport's publisher, by transport name.
  std::map<std::string, rclcpp::PublisherBase::SharedPtr> getPublishers() const;

  explicit operator bool() const;

private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

extern template class Publisher<GaussianSplats>;
extern template class Publisher<GaussianSplatsChunks>;

using SplatsPublisher = Publisher<GaussianSplats>;
using ChunksPublisher = Publisher<GaussianSplatsChunks>;

}  // namespace gaussian_splatting_transport
