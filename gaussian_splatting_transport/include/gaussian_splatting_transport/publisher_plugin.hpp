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
// Adapted from point_cloud_transport/publisher_plugin.hpp: templated on the
// plain message type, QoS as rclcpp::QoS, and without the serialised encode()
// that only its Python codec used.

#pragma once

#include <memory>
#include <string>

#include "rclcpp/node.hpp"

#include "gaussian_splatting_transport/message_traits.hpp"

namespace gaussian_splatting_transport
{

// The base class of a transport's publishing half. A plug-in publishes plain
// messages of type M in its own form on its own topic, derived from the base
// topic.
template<class M>
class PublisherPlugin
{
public:
  using Message = M;

  PublisherPlugin() = default;
  PublisherPlugin(const PublisherPlugin &) = delete;
  PublisherPlugin & operator=(const PublisherPlugin &) = delete;
  virtual ~PublisherPlugin() = default;

  // The transport's name, such as "raw" or "compressed".
  virtual std::string getTransportName() const = 0;

  // Advertises the plug-in's topic for base_topic.
  void advertise(
    rclcpp::Node::SharedPtr node, const std::string & base_topic, const rclcpp::QoS & qos,
    const rclcpp::PublisherOptions & options = rclcpp::PublisherOptions())
  {
    advertiseImpl(std::move(node), base_topic, qos, options);
  }

  virtual std::size_t getNumSubscribers() const = 0;

  // The topic the plug-in publishes on, fully qualified.
  virtual std::string getTopic() const = 0;

  // The type of message on that topic, such as
  // "gaussian_splatting_msgs/msg/CompressedGaussianSplats".
  virtual std::string getDataType() const = 0;

  virtual void publish(const M & message) const = 0;

  virtual void publishPtr(const typename M::ConstSharedPtr & message) const
  {
    publish(*message);
  }

  virtual rclcpp::PublisherBase::SharedPtr getPublisher() const = 0;

  virtual void shutdown() = 0;

  // The topic the plug-in would advertise for base_topic.
  virtual std::string getTopicToAdvertise(const std::string & base_topic) const = 0;

  static std::string getLookupName(const std::string & transport)
  {
    return publisherLookupName(transport);
  }

protected:
  virtual void advertiseImpl(
    rclcpp::Node::SharedPtr node, const std::string & base_topic, const rclcpp::QoS & qos,
    const rclcpp::PublisherOptions & options) = 0;
};

// The base classes pluginlib is given: plug-in description files name these.
using SplatsPublisherPlugin = PublisherPlugin<GaussianSplats>;
using ChunksPublisherPlugin = PublisherPlugin<GaussianSplatsChunks>;

}  // namespace gaussian_splatting_transport
