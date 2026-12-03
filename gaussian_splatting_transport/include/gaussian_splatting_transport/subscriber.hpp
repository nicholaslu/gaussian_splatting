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
// Adapted from point_cloud_transport/subscriber.hpp, templated on the message
// type.

#pragma once

#include <functional>
#include <memory>
#include <string>

#include "rclcpp/node.hpp"

#include "gaussian_splatting_transport/loaders.hpp"

namespace gaussian_splatting_transport
{

// Subscribes to a base topic through one transport, which decodes, so that the
// callback receives plain messages whichever transport carried them.
template<class M>
class Subscriber
{
public:
  using Callback = std::function<void (const typename M::ConstSharedPtr &)>;

  Subscriber() = default;

  // transport is "raw", "compressed" or another installed transport's name.
  // The static registry is asked first, then loader; a null loader is made
  // when it is needed. Throws TransportLoadException for a transport neither
  // has.
  Subscriber(
    rclcpp::Node::SharedPtr node, const std::string & base_topic, const Callback & callback,
    SubscriberLoaderPtr<M> loader, const std::string & transport, const rclcpp::QoS & qos,
    const rclcpp::SubscriptionOptions & options = rclcpp::SubscriptionOptions());

  // The topic the transport subscribes to, fully qualified.
  std::string getTopic() const;

  std::size_t getNumPublishers() const;

  std::string getTransport() const;

  void shutdown();

  rclcpp::SubscriptionBase::SharedPtr getSubscription() const;

  explicit operator bool() const;

private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

extern template class Subscriber<GaussianSplats>;
extern template class Subscriber<GaussianSplatsChunks>;

using SplatsSubscriber = Subscriber<GaussianSplats>;
using ChunksSubscriber = Subscriber<GaussianSplatsChunks>;

}  // namespace gaussian_splatting_transport
