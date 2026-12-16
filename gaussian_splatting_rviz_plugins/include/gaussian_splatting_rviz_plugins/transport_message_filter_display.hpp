/*
 * Copyright (c) 2012, Willow Garage, Inc.
 * Copyright (c) 2017, Bosch Software Innovations GmbH.
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the Willow Garage, Inc. nor the names of its
 *       contributors may be used to endorse or promote products derived from
 *       this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

// Adapted from rviz_common/message_filter_display.hpp (Jazzy, with the
// RCLError handling of the rviz fork): the subscription goes through
// gaussian_splatting_transport, after rviz_default_plugins'
// PointCloud2TransportDisplay, and still feeds the tf message filter. Humble's
// RViz has neither that template nor point_cloud_transport, so this carries
// its own.

#pragma once

#include <memory>
#include <string>

#include "tf2_ros/message_filter.h"

#include "gaussian_splatting_transport/exception.hpp"
#include "gaussian_splatting_transport/subscriber_filter.hpp"
#include "rviz_common/ros_topic_display.hpp"
#include "rviz_common/properties/int_property.hpp"

namespace gaussian_splatting_rviz_plugins
{

// The transport a topic names and the base topic it is on: "/splats/compressed"
// is "/splats" through "compressed"; any other topic is itself through "raw".
// As RViz's getPointCloud2TransportFromTopic, by a known list of names. A
// topic that is only "compressed" or "/compressed" has no base topic, so it is
// itself, through "raw".
inline std::string transportFromTopic(const std::string & topic)
{
  const auto slash = topic.find_last_of('/');
  if (slash == std::string::npos || slash == 0) {
    return "raw";
  }
  return topic.compare(slash + 1, std::string::npos, "compressed") == 0 ? "compressed" : "raw";
}

inline std::string baseTopicFromTopic(const std::string & topic)
{
  return transportFromTopic(topic) == "raw" ? topic : topic.substr(0, topic.find_last_of('/'));
}

// rviz_common::MessageFilterDisplay, subscribing through the transport. The
// topic property takes <topic> or <topic>/compressed.
template<class MessageType>
class TransportMessageFilterDisplay : public rviz_common::_RosTopicDisplay
{
// No Q_OBJECT macro here, moc does not support Q_OBJECT in a templated class.

public:
  typedef TransportMessageFilterDisplay<MessageType> MFDClass;

  TransportMessageFilterDisplay()
  : tf_filter_(nullptr),
    messages_received_(0)
  {
    QString message_type = QString::fromStdString(rosidl_generator_traits::name<MessageType>());
    topic_property_->setMessageType(message_type);
    topic_property_->setDescription(
      message_type + " topic to subscribe to, or its /compressed topic to receive it "
      "compressed.");
    message_queue_property_ = new rviz_common::properties::IntProperty(
      "Filter size", 10,
      "Set the filter size of the Message Filter Display.",
      topic_property_, SLOT(updateMessageQueueSize()), this,
      1, INT_MAX);
  }

  void onInitialize() override
  {
    _RosTopicDisplay::onInitialize();
  }

  ~TransportMessageFilterDisplay() override
  {
    unsubscribe();
  }

  void reset() override
  {
    Display::reset();
    if (tf_filter_) {
      tf_filter_->clear();
    }
    messages_received_ = 0;
  }

  void setTopic(const QString & topic, const QString & datatype) override
  {
    (void) datatype;
    topic_property_->setString(topic);
  }

protected:
  void updateTopic() override
  {
    resetSubscription();
  }

  virtual void subscribe()
  {
    if (!isEnabled()) {
      return;
    }

    if (topic_property_->isEmpty()) {
      setStatus(
        rviz_common::properties::StatusProperty::Error, "Topic",
        QString("Error subscribing: Empty topic name"));
      return;
    }

    try {
      rclcpp::Node::SharedPtr node = rviz_ros_node_.lock()->get_raw_node();
      const std::string topic = topic_property_->getTopicStd();
      subscription_ =
        std::make_shared<gaussian_splatting_transport::SubscriberFilter<MessageType>>();
      subscription_->subscribe(
        node, baseTopicFromTopic(topic), transportFromTopic(topic), qos_profile);
      subscription_start_time_ = node->now();
      tf_filter_ = std::make_shared<
        tf2_ros::MessageFilter<MessageType, rviz_common::transformation::FrameTransformer>>(
        *context_->getFrameManager()->getTransformer(),
        fixed_frame_.toStdString(),
        static_cast<uint32_t>(message_queue_property_->getInt()),
        node);
      tf_filter_->connectInput(*subscription_);
      tf_filter_->registerCallback(
        std::bind(
          &TransportMessageFilterDisplay<MessageType>::messageTaken, this,
          std::placeholders::_1));
      setStatus(rviz_common::properties::StatusProperty::Ok, "Topic", "OK");
    } catch (rclcpp::exceptions::InvalidTopicNameError & e) {
      setStatus(
        rviz_common::properties::StatusProperty::Error, "Topic",
        QString("Error subscribing: ") + e.what());
    } catch (rclcpp::exceptions::RCLError & e) {
      // A subscription the middleware refused to make.
      setStatus(
        rviz_common::properties::StatusProperty::Error, "Topic",
        QString("Error subscribing: ") + e.what());
    } catch (gaussian_splatting_transport::Exception & e) {
      // A transport that is not installed.
      setStatus(
        rviz_common::properties::StatusProperty::Error, "Topic",
        QString("Error subscribing: ") + e.what());
    }
  }

  void updateMessageQueueSize() override
  {
    if (tf_filter_) {
      tf_filter_->setQueueSize(static_cast<uint32_t>(message_queue_property_->getInt()));
    }
  }

  void transformerChangedCallback() override
  {
    resetSubscription();
  }

  void resetSubscription()
  {
    unsubscribe();
    reset();
    subscribe();
    context_->queueRender();
  }

  virtual void unsubscribe()
  {
    tf_filter_.reset();
    subscription_.reset();
  }

  void onEnable() override
  {
    subscribe();
  }

  void onDisable() override
  {
    unsubscribe();
    reset();
  }

  void fixedFrameChanged() override
  {
    if (tf_filter_) {
      tf_filter_->setTargetFrame(fixed_frame_.toStdString());
    }
    reset();
  }

  void messageTaken(typename MessageType::ConstSharedPtr msg)
  {
    if (!msg) {
      return;
    }
    // tf2_ros::MessageFilter may call back from the TransformListener's thread;
    // the type-erased signal processes the message on the main thread.
    Q_EMIT typeErasedMessageTaken(std::static_pointer_cast<const void>(msg));
  }

  void processTypeErasedMessage(std::shared_ptr<const void> type_erased_msg) override
  {
    auto msg = std::static_pointer_cast<const MessageType>(type_erased_msg);

    ++messages_received_;
    QString topic_str = QString::number(messages_received_) + " messages received";
    std::shared_ptr<rviz_common::ros_integration::RosNodeAbstractionIface> node_interface =
      rviz_ros_node_.lock();
    if (node_interface != nullptr) {
      const double duration =
        (node_interface->get_raw_node()->now() - subscription_start_time_).seconds();
      const double subscription_frequency =
        static_cast<double>(messages_received_) / duration;
      topic_str += " at " + QString::number(subscription_frequency, 'f', 1) + " hz.";
    }
    setStatus(rviz_common::properties::StatusProperty::Ok, "Topic", topic_str);

    processMessage(msg);
  }

  // Implement this to process the contents of a message.
  virtual void processMessage(typename MessageType::ConstSharedPtr msg) = 0;

  std::shared_ptr<gaussian_splatting_transport::SubscriberFilter<MessageType>> subscription_;
  rclcpp::Time subscription_start_time_;
  std::shared_ptr<tf2_ros::MessageFilter<MessageType,
    rviz_common::transformation::FrameTransformer>> tf_filter_;
  uint32_t messages_received_;
  rviz_common::properties::IntProperty * message_queue_property_;
};

}  // namespace gaussian_splatting_rviz_plugins
