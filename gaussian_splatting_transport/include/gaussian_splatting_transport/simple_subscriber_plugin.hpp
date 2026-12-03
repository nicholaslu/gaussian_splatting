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
// Adapted from point_cloud_transport/simple_subscriber_plugin.hpp: templated
// on the plain message type as well as the wire type, and decoding by
// exception rather than tl::expected.

#pragma once

#include <functional>
#include <memory>
#include <string>
#include <utility>

#include "rclcpp/rclcpp.hpp"
#include "rosidl_runtime_cpp/traits.hpp"

#include "gaussian_splatting_transport/subscriber_plugin.hpp"

namespace gaussian_splatting_transport
{

// A plug-in that subscribes to wire messages W on <base topic>/<transport
// name> and decodes each into a plain message M.
template<class M, class W>
class SimpleSubscriberPlugin : public SubscriberPlugin<M>
{
public:
  using WireMessage = W;
  using typename SubscriberPlugin<M>::Callback;

  std::string getTopic() const override
  {
    return impl_ ? impl_->sub->get_topic_name() : std::string();
  }

  std::size_t getNumPublishers() const override
  {
    return impl_ ? impl_->sub->get_publisher_count() : 0;
  }

  void shutdown() override
  {
    impl_.reset();
  }

  rclcpp::SubscriptionBase::SharedPtr getSubscription() const override
  {
    return impl_ ? impl_->sub : nullptr;
  }

  std::string getDataType() const override
  {
    return rosidl_generator_traits::name<W>();
  }

  std::string getTopicToSubscribe(const std::string & base_topic) const override
  {
    return base_topic + "/" + this->getTransportName();
  }

  // Throws on a message that cannot be decoded.
  virtual typename M::ConstSharedPtr decodeTyped(const W & message) const = 0;

protected:
  // Decodes and calls back; a message that does not decode is reported and
  // dropped.
  virtual void callback(const std::shared_ptr<const W> & message, const Callback & user_callback)
  {
    typename M::ConstSharedPtr decoded;
    try {
      decoded = decodeTyped(*message);
    } catch (const std::exception & e) {
      RCLCPP_ERROR(
        getLogger(), "Transport %s cannot decode a message on %s: %s",
        this->getTransportName().c_str(), getTopic().c_str(), e.what());
      return;
    }
    user_callback(decoded);
  }

  void subscribeImpl(
    rclcpp::Node::SharedPtr node, const std::string & base_topic, const Callback & callback,
    const rclcpp::QoS & qos, const rclcpp::SubscriptionOptions & options) override
  {
    impl_ = std::make_unique<Impl>(node);
    impl_->sub = node->template create_subscription<W>(
      getTopicToSubscribe(base_topic), qos,
      [this, callback](std::shared_ptr<const W> message) {
        this->callback(message, callback);
      },
      options);
  }

  rclcpp::Logger getLogger() const
  {
    return impl_ ? impl_->node->get_logger() : rclcpp::get_logger(kPackageName);
  }

private:
  struct Impl
  {
    explicit Impl(rclcpp::Node::SharedPtr node_in)
    : node(std::move(node_in))
    {
    }

    rclcpp::Node::SharedPtr node;
    typename rclcpp::Subscription<W>::SharedPtr sub;
  };

  std::unique_ptr<Impl> impl_;
};

}  // namespace gaussian_splatting_transport
