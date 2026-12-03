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
// Adapted from point_cloud_transport/raw_publisher.hpp and raw_subscriber.hpp
// (with src/raw_subscriber.cpp), templated on the message type.

#pragma once

#include <memory>
#include <string>

#include "gaussian_splatting_transport/simple_publisher_plugin.hpp"
#include "gaussian_splatting_transport/simple_subscriber_plugin.hpp"

namespace gaussian_splatting_transport
{

// Publishes the plain message as it is on the base topic itself.
template<class M>
class RawPublisher : public SimplePublisherPlugin<M, M>
{
public:
  std::string getTransportName() const override
  {
    return "raw";
  }

  std::string getTopicToAdvertise(const std::string & base_topic) const override
  {
    return base_topic;
  }

  M encodeTyped(const M & message) const override
  {
    return message;
  }

  // Without the copy encodeTyped() would make.
  void publish(const M & message) const override
  {
    if (const auto pub = this->typedPublisher()) {
      pub->publish(message);
    }
  }

  void publishPtr(const typename M::ConstSharedPtr & message) const override
  {
    publish(*message);
  }
};

// Subscribes to the base topic and passes each message on as it came.
template<class M>
class RawSubscriber : public SimpleSubscriberPlugin<M, M>
{
public:
  using typename SimpleSubscriberPlugin<M, M>::Callback;

  std::string getTransportName() const override
  {
    return "raw";
  }

  std::string getTopicToSubscribe(const std::string & base_topic) const override
  {
    return base_topic;
  }

  typename M::ConstSharedPtr decodeTyped(const M & message) const override
  {
    return std::make_shared<const M>(message);
  }

protected:
  // Without the copy decodeTyped() would make.
  void callback(const std::shared_ptr<const M> & message, const Callback & user_callback) override
  {
    user_callback(message);
  }
};

using SplatsRawPublisher = RawPublisher<GaussianSplats>;
using SplatsRawSubscriber = RawSubscriber<GaussianSplats>;
using ChunksRawPublisher = RawPublisher<GaussianSplatsChunks>;
using ChunksRawSubscriber = RawSubscriber<GaussianSplatsChunks>;

}  // namespace gaussian_splatting_transport
