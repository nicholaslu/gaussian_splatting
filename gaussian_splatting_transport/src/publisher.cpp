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
// Adapted from point_cloud_transport's src/publisher.cpp, templated on the
// message type.

#include "gaussian_splatting_transport/publisher.hpp"

#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "rclcpp/logging.hpp"

#include "gaussian_splatting_transport/exception.hpp"
#include "gaussian_splatting_transport/parameters.hpp"

namespace gaussian_splatting_transport
{

template<class M>
struct Publisher<M>::Impl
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
    if (!unadvertised) {
      unadvertised = true;
      for (auto & pub : publishers) {
        pub->shutdown();
      }
      publishers.clear();
    }
  }

  rclcpp::Logger logger;
  std::string base_topic;
  // Declared before the plug-ins it created, so that it is destroyed after.
  PublisherLoaderPtr<M> loader;
  std::vector<std::shared_ptr<PublisherPlugin<M>>> publishers;
  bool unadvertised = false;
};

template<class M>
Publisher<M>::Publisher(
  rclcpp::Node::SharedPtr node, const std::string & base_topic, PublisherLoaderPtr<M> loader,
  const rclcpp::QoS & qos, const rclcpp::PublisherOptions & options)
: impl_(std::make_shared<Impl>(node))
{
  // Remapped, unlike point_cloud_transport, so that remapping the base topic
  // moves every transport's topic with it.
  const std::string topic = node->get_node_topics_interface()->resolve_topic_name(base_topic);
  impl_->base_topic = topic;
  impl_->loader = loader;

  std::vector<std::string> all_transports;
  for (const auto & lookup_name : loader->getDeclaredClasses()) {
    const std::string suffix = "_pub";
    if (lookup_name.size() > suffix.size() &&
      lookup_name.compare(lookup_name.size() - suffix.size(), suffix.size(), suffix) == 0)
    {
      all_transports.push_back(lookup_name.substr(0, lookup_name.size() - suffix.size()));
    }
  }
  const std::string parameter = parameterPrefix(*node, topic) + ".enable_pub_plugins";
  std::vector<std::string> enabled;
  try {
    rcl_interfaces::msg::ParameterDescriptor descriptor;
    descriptor.description = "Transports to publish " + topic + " through";
    enabled = node->declare_parameter<std::vector<std::string>>(
      parameter, all_transports, descriptor);
  } catch (const rclcpp::exceptions::ParameterAlreadyDeclaredException &) {
    enabled = node->get_parameter(parameter).get_value<std::vector<std::string>>();
  }

  std::set<std::string> lookup_names;
  for (const std::string & name : enabled) {
    lookup_names.insert(
      (name.find('/') == std::string::npos ? std::string(kPackageName) + "/" + name : name) +
      "_pub");
  }
  for (const std::string & lookup_name : lookup_names) {
    try {
      std::shared_ptr<PublisherPlugin<M>> pub = loader->createUniqueInstance(lookup_name);
      pub->advertise(node, topic, qos, options);
      impl_->publishers.push_back(std::move(pub));
    } catch (const std::exception & e) {
      RCLCPP_ERROR(
        impl_->logger, "Failed to load transport %s for %s: %s", lookup_name.c_str(),
        topic.c_str(), e.what());
    }
  }
  if (impl_->publishers.empty()) {
    throw Exception(
            "No transport could be loaded for " + topic + "; " + parameter +
            " names none that this installation provides");
  }
}

template<class M>
std::size_t Publisher<M>::getNumSubscribers() const
{
  std::size_t count = 0;
  if (impl_ && !impl_->unadvertised) {
    for (const auto & pub : impl_->publishers) {
      count += pub->getNumSubscribers();
    }
  }
  return count;
}

template<class M>
std::string Publisher<M>::getTopic() const
{
  return impl_ ? impl_->base_topic : std::string();
}

template<class M>
void Publisher<M>::publish(const M & message) const
{
  if (!impl_ || impl_->unadvertised) {
    RCLCPP_FATAL(
      impl_ ? impl_->logger : rclcpp::get_logger(kPackageName),
      "publish() on an invalid gaussian_splatting_transport::Publisher");
    return;
  }
  for (const auto & pub : impl_->publishers) {
    if (pub->getNumSubscribers() > 0) {
      pub->publish(message);
    }
  }
}

template<class M>
void Publisher<M>::publish(const typename M::ConstSharedPtr & message) const
{
  if (!impl_ || impl_->unadvertised) {
    RCLCPP_FATAL(
      impl_ ? impl_->logger : rclcpp::get_logger(kPackageName),
      "publish() on an invalid gaussian_splatting_transport::Publisher");
    return;
  }
  for (const auto & pub : impl_->publishers) {
    if (pub->getNumSubscribers() > 0) {
      pub->publishPtr(message);
    }
  }
}

template<class M>
void Publisher<M>::shutdown()
{
  if (impl_) {
    impl_->shutdown();
    impl_.reset();
  }
}

template<class M>
std::map<std::string, rclcpp::PublisherBase::SharedPtr> Publisher<M>::getPublishers() const
{
  std::map<std::string, rclcpp::PublisherBase::SharedPtr> publishers;
  if (impl_) {
    for (const auto & pub : impl_->publishers) {
      publishers[pub->getTransportName()] = pub->getPublisher();
    }
  }
  return publishers;
}

template<class M>
Publisher<M>::operator bool() const
{
  return impl_ && !impl_->unadvertised;
}

template class Publisher<GaussianSplats>;
template class Publisher<GaussianSplatsChunks>;

}  // namespace gaussian_splatting_transport
