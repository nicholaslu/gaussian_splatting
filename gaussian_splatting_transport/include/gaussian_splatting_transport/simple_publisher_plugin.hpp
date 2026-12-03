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
// Adapted from point_cloud_transport/simple_publisher_plugin.hpp: templated on
// the plain message type as well as the wire type, encoding by exception
// rather than tl::expected, and parameter names that check the namespace.

#pragma once

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "rosidl_runtime_cpp/traits.hpp"

#include "gaussian_splatting_transport/parameters.hpp"
#include "gaussian_splatting_transport/publisher_plugin.hpp"

namespace gaussian_splatting_transport
{

// A plug-in that publishes one wire message W per plain message M on
// <base topic>/<transport name>. A subclass encodes, and may declare
// parameters, which live under the plug-in's topic: for the topic
// /splats/compressed, a parameter "format" is "splats.compressed.format".
template<class M, class W>
class SimplePublisherPlugin : public PublisherPlugin<M>
{
public:
  using WireMessage = W;

  std::size_t getNumSubscribers() const override
  {
    return impl_ ? impl_->pub->get_subscription_count() : 0;
  }

  std::string getTopic() const override
  {
    return impl_ ? impl_->pub->get_topic_name() : std::string();
  }

  std::string getDataType() const override
  {
    return rosidl_generator_traits::name<W>();
  }

  void publish(const M & message) const override
  {
    if (!impl_) {
      RCLCPP_ERROR(getLogger(), "publish() on a %s publisher that is not advertised",
        this->getTransportName().c_str());
      return;
    }
    auto wire = std::make_unique<W>();
    try {
      *wire = encodeTyped(message);
    } catch (const std::exception & e) {
      RCLCPP_ERROR(
        getLogger(), "Transport %s cannot encode a message for %s: %s",
        this->getTransportName().c_str(), getTopic().c_str(), e.what());
      return;
    }
    impl_->pub->publish(std::move(wire));
  }

  rclcpp::PublisherBase::SharedPtr getPublisher() const override
  {
    return impl_ ? impl_->pub : nullptr;
  }

  void shutdown() override
  {
    impl_.reset();
  }

  std::string getTopicToAdvertise(const std::string & base_topic) const override
  {
    return base_topic + "/" + this->getTransportName();
  }

  // Throws on a message that cannot be encoded.
  virtual W encodeTyped(const M & message) const = 0;

protected:
  void advertiseImpl(
    rclcpp::Node::SharedPtr node, const std::string & base_topic, const rclcpp::QoS & qos,
    const rclcpp::PublisherOptions & options) override
  {
    impl_ = std::make_unique<Impl>(node);
    impl_->pub = node->template create_publisher<W>(getTopicToAdvertise(base_topic), qos, options);
    impl_->parameter_prefix = parameterPrefix(*node, impl_->pub->get_topic_name());
    declareParameters();
  }

  // Called once the topic is advertised.
  virtual void declareParameters() {}

  rclcpp::Logger getLogger() const
  {
    return impl_ ? impl_->node->get_logger() : rclcpp::get_logger(kPackageName);
  }

  rclcpp::Node * node() const
  {
    return impl_ ? impl_->node.get() : nullptr;
  }

  // The full name of one of this plug-in's parameters.
  std::string parameterName(const std::string & name) const
  {
    return impl_ ? impl_->parameter_prefix + "." + name : name;
  }

  // Declares a parameter of this plug-in, or takes the value it already has
  // when something declared it before (another publisher on the same topic).
  template<typename T>
  T declareParameter(
    const std::string & name, const T & default_value,
    rcl_interfaces::msg::ParameterDescriptor descriptor = rcl_interfaces::msg::ParameterDescriptor())
  {
    const std::string full_name = parameterName(name);
    descriptor.name = full_name;
    try {
      return impl_->node->template declare_parameter<T>(full_name, default_value, descriptor);
    } catch (const rclcpp::exceptions::ParameterAlreadyDeclaredException &) {
      return impl_->node->get_parameter(full_name).template get_value<T>();
    }
  }

  template<typename T>
  T getParameter(const std::string & name, const T & fallback) const
  {
    T value = fallback;
    if (impl_) {
      impl_->node->get_parameter(parameterName(name), value);
    }
    return value;
  }

  // Keeps a parameter callback for as long as the plug-in is advertised. The
  // signature is spelled out because Humble and Jazzy name its type
  // differently.
  void setParametersCallback(
    std::function<rcl_interfaces::msg::SetParametersResult(
      const std::vector<rclcpp::Parameter> &)> callback)
  {
    if (impl_) {
      impl_->parameters_callback = impl_->node->add_on_set_parameters_callback(std::move(callback));
    }
  }

  typename rclcpp::Publisher<W>::SharedPtr typedPublisher() const
  {
    return impl_ ? impl_->pub : nullptr;
  }

private:
  struct Impl
  {
    explicit Impl(rclcpp::Node::SharedPtr node_in)
    : node(std::move(node_in))
    {
    }

    rclcpp::Node::SharedPtr node;
    typename rclcpp::Publisher<W>::SharedPtr pub;
    std::string parameter_prefix;
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr parameters_callback;
  };

  std::unique_ptr<Impl> impl_;
};

}  // namespace gaussian_splatting_transport
