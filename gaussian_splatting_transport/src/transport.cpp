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
// Adapted from point_cloud_transport's src/point_cloud_transport.cpp,
// templated on the message type.

#include "gaussian_splatting_transport/transport.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace gaussian_splatting_transport
{

std::string transportFromLookupName(const std::string & lookup_name)
{
  std::string name = lookup_name;
  const std::string prefix = std::string(kPackageName) + "/";
  if (name.compare(0, prefix.size(), prefix) == 0) {
    name = name.substr(prefix.size());
  }
  for (const std::string suffix : {"_pub", "_sub"}) {
    if (name.size() > suffix.size() &&
      name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
    {
      name = name.substr(0, name.size() - suffix.size());
      break;
    }
  }
  return name;
}

template<class M>
Transport<M>::Transport(rclcpp::Node::SharedPtr node)
: node_(std::move(node))
{
}

template<class M>
Publisher<M> Transport<M>::advertise(
  const std::string & base_topic, const rclcpp::QoS & qos,
  const rclcpp::PublisherOptions & options)
{
  return Publisher<M>(node_, base_topic, getPublisherLoader(), qos, options);
}

template<class M>
Subscriber<M> Transport<M>::subscribe(
  const std::string & base_topic, const rclcpp::QoS & qos,
  const typename Subscriber<M>::Callback & callback, const std::string & transport,
  const rclcpp::SubscriptionOptions & options)
{
  return Subscriber<M>(
    node_, base_topic, callback, getSubscriberLoader(), transport, qos, options);
}

template<class M>
std::vector<std::string> Transport<M>::getDeclaredTransports()
{
  std::vector<std::string> transports;
  for (const std::string & lookup_name : getPublisherLoader()->getDeclaredClasses()) {
    transports.push_back(transportFromLookupName(lookup_name));
  }
  return transports;
}

template<class M>
PublisherLoaderPtr<M> Transport<M>::getPublisherLoader()
{
  if (!publisher_loader_) {
    publisher_loader_ = makePublisherLoader<M>();
  }
  return publisher_loader_;
}

template<class M>
SubscriberLoaderPtr<M> Transport<M>::getSubscriberLoader()
{
  if (!subscriber_loader_) {
    subscriber_loader_ = makeSubscriberLoader<M>();
  }
  return subscriber_loader_;
}

template class Transport<GaussianSplats>;
template class Transport<GaussianSplatsChunks>;

}  // namespace gaussian_splatting_transport
