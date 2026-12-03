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
// Adapted from point_cloud_transport/point_cloud_transport.hpp (with
// src/point_cloud_transport.cpp), templated on the message type.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "rclcpp/node.hpp"

#include "gaussian_splatting_transport/loaders.hpp"
#include "gaussian_splatting_transport/publisher.hpp"
#include "gaussian_splatting_transport/subscriber.hpp"

namespace gaussian_splatting_transport
{

// Advertises and subscribes through the transports, sharing one pair of
// plug-in loaders between them; each is made when first needed.
//
//   gaussian_splatting_transport::ChunksTransport transport(node);
//   auto pub = transport.advertise("splat_chunks", rclcpp::QoS(10));
//   auto sub = transport.subscribe("splat_chunks", rclcpp::QoS(10), callback, "compressed");
template<class M>
class Transport
{
public:
  explicit Transport(rclcpp::Node::SharedPtr node);

  Publisher<M> advertise(
    const std::string & base_topic, const rclcpp::QoS & qos,
    const rclcpp::PublisherOptions & options = rclcpp::PublisherOptions());

  Subscriber<M> subscribe(
    const std::string & base_topic, const rclcpp::QoS & qos,
    const typename Subscriber<M>::Callback & callback, const std::string & transport = "raw",
    const rclcpp::SubscriptionOptions & options = rclcpp::SubscriptionOptions());

  // The transports with a publisher plug-in installed, such as "raw" and
  // "compressed".
  std::vector<std::string> getDeclaredTransports();

  PublisherLoaderPtr<M> getPublisherLoader();
  SubscriberLoaderPtr<M> getSubscriberLoader();

private:
  rclcpp::Node::SharedPtr node_;
  PublisherLoaderPtr<M> publisher_loader_;
  SubscriberLoaderPtr<M> subscriber_loader_;
};

extern template class Transport<GaussianSplats>;
extern template class Transport<GaussianSplatsChunks>;

using SplatsTransport = Transport<GaussianSplats>;
using ChunksTransport = Transport<GaussianSplatsChunks>;

}  // namespace gaussian_splatting_transport
