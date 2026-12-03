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
// Adapted from point_cloud_transport's src/republish.cpp: either message type,
// and subscribing through the transport on both sides.
//
// Subscribes to "in" through one transport and publishes on "out" through the
// enabled ones, for example to turn a compressed stream back into raw
// messages for local subscribers on the far side of a link:
//
//   ros2 run gaussian_splatting_transport republish --ros-args
//     -p type:=chunks -p in_transport:=compressed
//     -r in:=/splat_chunks -r out:=/splat_chunks_local
//
// Parameters: type ("chunks", GaussianSplatsChunks, or "splats",
// GaussianSplats), in_transport ("raw"), the publisher's transport parameters
// under the remapped name of out (splat_chunks_local.enable_pub_plugins and
// so on above), and the QoS of both sides: reliable, with depth (0,
// the default, keeps all messages, which a chunk stream needs unless the
// depth covers a whole revision) and transient_local (false).

#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"

#include "gaussian_splatting_transport/transport.hpp"

namespace gaussian_splatting_transport
{

class Republisher : public rclcpp::Node
{
public:
  explicit Republisher(const rclcpp::NodeOptions & options)
  : Node("splat_republisher", options)
  {
    // shared_from_this() is not available in the constructor.
    timer_ = create_wall_timer(
      std::chrono::milliseconds(1), [this] {
        timer_->cancel();
        initialize();
      });
  }

private:
  template<class M>
  struct Relay
  {
    Publisher<M> publisher;
    Subscriber<M> subscriber;
  };

  template<class M>
  std::shared_ptr<void> relay(const std::string & in_transport, const rclcpp::QoS & qos)
  {
    auto r = std::make_shared<Relay<M>>();
    Transport<M> transport(shared_from_this());
    r->publisher = transport.advertise("out", qos);
    Relay<M> * raw = r.get();
    r->subscriber = transport.subscribe(
      "in", qos, [raw](const typename M::ConstSharedPtr & message) {
        raw->publisher.publish(message);
      }, in_transport);
    RCLCPP_INFO(
      get_logger(), "Republishing %s (%s) on %s", r->subscriber.getTopic().c_str(),
      in_transport.c_str(), r->publisher.getTopic().c_str());
    return r;
  }

  void initialize()
  {
    const std::string type = declare_parameter<std::string>("type", "chunks");
    const std::string in_transport = declare_parameter<std::string>("in_transport", "raw");
    const int64_t depth = declare_parameter<int64_t>("depth", 0);
    const bool transient_local = declare_parameter<bool>("transient_local", false);
    rclcpp::QoS qos = depth > 0 ?
      rclcpp::QoS(rclcpp::KeepLast(static_cast<std::size_t>(depth))) :
      rclcpp::QoS(rclcpp::KeepAll());
    qos.reliable();
    if (transient_local) {
      qos.transient_local();
    }
    if (type == "chunks") {
      relay_ = relay<GaussianSplatsChunks>(in_transport, qos);
    } else if (type == "splats") {
      relay_ = relay<GaussianSplats>(in_transport, qos);
    } else {
      RCLCPP_FATAL(get_logger(), "type is \"%s\"; it must be \"chunks\" or \"splats\"",
        type.c_str());
      rclcpp::shutdown();
    }
  }

  rclcpp::TimerBase::SharedPtr timer_;
  std::shared_ptr<void> relay_;
};

}  // namespace gaussian_splatting_transport

RCLCPP_COMPONENTS_REGISTER_NODE(gaussian_splatting_transport::Republisher)
