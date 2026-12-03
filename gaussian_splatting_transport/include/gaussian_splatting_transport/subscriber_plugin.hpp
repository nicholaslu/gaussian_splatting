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
// Adapted from point_cloud_transport/subscriber_plugin.hpp: templated on the
// plain message type, QoS as rclcpp::QoS, and without the serialised decode()
// that only its Python codec used.

#pragma once

#include <functional>
#include <memory>
#include <string>

#include "rclcpp/node.hpp"

#include "gaussian_splatting_transport/message_traits.hpp"

namespace gaussian_splatting_transport
{

// The base class of a transport's subscribing half. A plug-in subscribes to
// its own topic, derived from the base topic, and hands the callback plain
// messages of type M.
template<class M>
class SubscriberPlugin
{
public:
  using Message = M;
  using Callback = std::function<void (const typename M::ConstSharedPtr &)>;

  SubscriberPlugin() = default;
  SubscriberPlugin(const SubscriberPlugin &) = delete;
  SubscriberPlugin & operator=(const SubscriberPlugin &) = delete;
  virtual ~SubscriberPlugin() = default;

  // The transport's name, such as "raw" or "compressed".
  virtual std::string getTransportName() const = 0;

  void subscribe(
    rclcpp::Node::SharedPtr node, const std::string & base_topic, const Callback & callback,
    const rclcpp::QoS & qos,
    const rclcpp::SubscriptionOptions & options = rclcpp::SubscriptionOptions())
  {
    subscribeImpl(std::move(node), base_topic, callback, qos, options);
  }

  virtual rclcpp::SubscriptionBase::SharedPtr getSubscription() const = 0;

  // The topic the plug-in subscribes to, fully qualified.
  virtual std::string getTopic() const = 0;

  virtual std::size_t getNumPublishers() const = 0;

  virtual void shutdown() = 0;

  // The type of message on the plug-in's topic.
  virtual std::string getDataType() const = 0;

  // The topic the plug-in would subscribe to for base_topic.
  virtual std::string getTopicToSubscribe(const std::string & base_topic) const = 0;

  static std::string getLookupName(const std::string & transport)
  {
    return subscriberLookupName(transport);
  }

protected:
  virtual void subscribeImpl(
    rclcpp::Node::SharedPtr node, const std::string & base_topic, const Callback & callback,
    const rclcpp::QoS & qos, const rclcpp::SubscriptionOptions & options) = 0;
};

// The base classes pluginlib is given: plug-in description files name these.
using SplatsSubscriberPlugin = SubscriberPlugin<GaussianSplats>;
using ChunksSubscriberPlugin = SubscriberPlugin<GaussianSplatsChunks>;

}  // namespace gaussian_splatting_transport
