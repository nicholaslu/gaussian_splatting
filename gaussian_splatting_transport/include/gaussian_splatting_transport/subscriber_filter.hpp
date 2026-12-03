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
// Adapted from point_cloud_transport/subscriber_filter.hpp (with
// src/subscriber_filter.cpp), templated on the message type.

#pragma once

#include <memory>
#include <string>

#include "message_filters/simple_filter.hpp"
#include "rclcpp/node.hpp"

#include "gaussian_splatting_transport/subscriber.hpp"

namespace gaussian_splatting_transport
{

// A Subscriber as the first stage of a message_filters chain, such as a
// tf2_ros::MessageFilter. Messages come out decoded, whichever transport
// carried them.
template<class M>
class SubscriberFilter : public message_filters::SimpleFilter<M>
{
public:
  SubscriberFilter() = default;

  SubscriberFilter(
    rclcpp::Node::SharedPtr node, const std::string & base_topic, const std::string & transport,
    const rclcpp::QoS & qos)
  {
    subscribe(std::move(node), base_topic, transport, qos);
  }

  ~SubscriberFilter()
  {
    unsubscribe();
  }

  // Replaces any earlier subscription. Throws as Subscriber does.
  void subscribe(
    rclcpp::Node::SharedPtr node, const std::string & base_topic, const std::string & transport,
    const rclcpp::QoS & qos,
    const rclcpp::SubscriptionOptions & options = rclcpp::SubscriptionOptions())
  {
    unsubscribe();
    subscriber_ = Subscriber<M>(
      std::move(node), base_topic,
      [this](const typename M::ConstSharedPtr & message) {this->signalMessage(message);},
      nullptr, transport, qos, options);
  }

  void unsubscribe()
  {
    subscriber_.shutdown();
  }

  std::string getTopic() const
  {
    return subscriber_.getTopic();
  }

  std::size_t getNumPublishers() const
  {
    return subscriber_.getNumPublishers();
  }

  std::string getTransport() const
  {
    return subscriber_.getTransport();
  }

  const Subscriber<M> & getSubscriber() const
  {
    return subscriber_;
  }

private:
  Subscriber<M> subscriber_;
};

using SplatsSubscriberFilter = SubscriberFilter<GaussianSplats>;
using ChunksSubscriberFilter = SubscriberFilter<GaussianSplatsChunks>;

}  // namespace gaussian_splatting_transport
