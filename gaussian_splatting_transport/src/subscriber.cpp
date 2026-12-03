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
// Adapted from point_cloud_transport's src/subscriber.cpp (with the static
// registry of the point_cloud_transport fork), templated on the message type.

#include "gaussian_splatting_transport/subscriber.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "pluginlib/exceptions.hpp"
#include "rclcpp/logging.hpp"

#include "gaussian_splatting_transport/exception.hpp"
#include "gaussian_splatting_transport/static_plugin_registry.hpp"

namespace gaussian_splatting_transport
{

template<class M>
struct Subscriber<M>::Impl
{
  explicit Impl(const rclcpp::Node::SharedPtr & node)
  : logger(node->get_logger())
  {
  }

  ~Impl()
  {
    shutdown();
  }

  void shutdown()
  {
    if (!unsubscribed) {
      unsubscribed = true;
      if (subscriber) {
        subscriber->shutdown();
      }
    }
  }

  rclcpp::Logger logger;
  // Declared before the plug-in it may have created, so that it is destroyed
  // after.
  SubscriberLoaderPtr<M> loader;
  std::shared_ptr<SubscriberPlugin<M>> subscriber;
  bool unsubscribed = false;
};

template<class M>
Subscriber<M>::Subscriber(
  rclcpp::Node::SharedPtr node, const std::string & base_topic, const Callback & callback,
  SubscriberLoaderPtr<M> loader, const std::string & transport, const rclcpp::QoS & qos,
  const rclcpp::SubscriptionOptions & options)
: impl_(std::make_shared<Impl>(node))
{
  const std::string lookup_name = subscriberLookupName(transport);
  impl_->subscriber = createStaticSubscriberPlugin<M>(lookup_name);
  if (!impl_->subscriber) {
    try {
      if (!loader) {
        loader = makeSubscriberLoader<M>();
      }
      impl_->loader = loader;
      impl_->subscriber = loader->createSharedInstance(lookup_name);
    } catch (const pluginlib::PluginlibException & e) {
      throw TransportLoadException(transport, e.what());
    }
  }

  // Subscribing to <base>/compressed with the raw transport, say, finds no
  // publisher of the right type.
  const std::size_t slash = base_topic.rfind('/');
  if (slash != std::string::npos) {
    const std::string last = subscriberLookupName(base_topic.substr(slash + 1));
    std::vector<std::string> known = staticSubscriberPluginNames<M>();
    if (loader) {
      const auto declared = loader->getDeclaredClasses();
      known.insert(known.end(), declared.begin(), declared.end());
    }
    if (std::find(known.begin(), known.end(), last) != known.end()) {
      RCLCPP_WARN(
        impl_->logger,
        "%s looks like a transport's own topic. Subscribe to the base topic %s with "
        "transport \"%s\" instead.",
        base_topic.c_str(), base_topic.substr(0, slash).c_str(),
        base_topic.substr(slash + 1).c_str());
    }
  }

  // Remapped as Publisher remaps it.
  impl_->subscriber->subscribe(
    node, node->get_node_topics_interface()->resolve_topic_name(base_topic), callback, qos,
    options);
  RCLCPP_DEBUG(
    impl_->logger, "Subscribed to %s through transport %s",
    impl_->subscriber->getTopic().c_str(), transport.c_str());
}

template<class M>
std::string Subscriber<M>::getTopic() const
{
  return impl_ ? impl_->subscriber->getTopic() : std::string();
}

template<class M>
std::size_t Subscriber<M>::getNumPublishers() const
{
  return impl_ ? impl_->subscriber->getNumPublishers() : 0;
}

template<class M>
std::string Subscriber<M>::getTransport() const
{
  return impl_ ? impl_->subscriber->getTransportName() : std::string();
}

template<class M>
void Subscriber<M>::shutdown()
{
  if (impl_) {
    impl_->shutdown();
  }
}

template<class M>
rclcpp::SubscriptionBase::SharedPtr Subscriber<M>::getSubscription() const
{
  return impl_ ? impl_->subscriber->getSubscription() : nullptr;
}

template<class M>
Subscriber<M>::operator bool() const
{
  return impl_ && !impl_->unsubscribed;
}

template class Subscriber<GaussianSplats>;
template class Subscriber<GaussianSplatsChunks>;

}  // namespace gaussian_splatting_transport
