#include "gaussian_splatting_rviz_plugins/gaussian_splatting_display.hpp"
#include "gaussian_splatting_rviz_plugins/splat_renderer.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <OgreQuaternion.h>
#include <OgreVector.h>

#ifdef RVIZ_STATIC_PLUGINS_ONLY
// An application that links this plug-in registers it by calling
// registerStaticPlugins(); there is no class loader to export to, and the
// registration object would only be dropped by the linker anyway.
#define PLUGINLIB_EXPORT_CLASS(class_type, base_class_type)
#else
#include "pluginlib/class_list_macros.hpp"
#endif
#include "rclcpp/logging.hpp"
#include "rviz_common/display_context.hpp"
#include "rviz_common/frame_manager_iface.hpp"

namespace gaussian_splatting_rviz_plugins
{

GaussianSplattingDisplay::GaussianSplattingDisplay()
{
  // After the topic properties, as they have always been.
  renderer_ = std::make_unique<SplatRenderer>(this);
}

GaussianSplattingDisplay::~GaussianSplattingDisplay()
{
  // Before the properties it added, which the base class deletes.
  renderer_.reset();
  if (timing_log_) {
    std::fclose(timing_log_);
    timing_log_ = nullptr;
  }
}

void GaussianSplattingDisplay::onInitialize()
{
  TransportMessageFilterDisplay<GaussianSplats>::onInitialize();
  renderer_->initialize(context_, scene_manager_);
  renderer_->setDrawnCallback([this] {messageDrawn();});

  if (const char * path = std::getenv("GSPLAT_TIMING_LOG")) {
    timing_log_ = std::fopen(path, "w");
    if (timing_log_) {
      std::fprintf(timing_log_, "stamp_ns,count,arrival_ms,processing_ms,drawn_ms\n");
    } else {
      RCLCPP_WARN(
        rclcpp::get_logger("gaussian_splatting_rviz_plugins"),
        "GSPLAT_TIMING_LOG: cannot open %s", path);
    }
  }
}

void GaussianSplattingDisplay::load(const rviz_common::Config & config)
{
  TransportMessageFilterDisplay<GaussianSplats>::load(config);
  renderer_->loadOldSettings(config);
}

void GaussianSplattingDisplay::reset()
{
  TransportMessageFilterDisplay<GaussianSplats>::reset();
  clear();
}

void GaussianSplattingDisplay::onDisable()
{
  unsubscribe();
  message_undrawn_ = false;
}

void GaussianSplattingDisplay::clear()
{
  message_undrawn_ = false;
  renderer_->clear();
}

void GaussianSplattingDisplay::update(float wall_dt, float ros_dt)
{
  TransportMessageFilterDisplay<GaussianSplats>::update(wall_dt, ros_dt);
  updateMessageTimingStatus();
  if (renderer_->takeResendRequest()) {
    message_undrawn_ = false;
    // Clears the statuses, so the explanation is set after it.
    updateTopic();
    setStatus(
      rviz_common::properties::StatusProperty::Warn, "Message",
      "GPU preparation failed after the scene was handed to the GPU; subscribed again "
      "to receive it for CPU preparation, which needs Transient Local durability or "
      "a new message");
  }
  renderer_->update();
}

void GaussianSplattingDisplay::processMessage(GaussianSplats::ConstSharedPtr msg)
{
  if (!msg) {
    return;
  }
  const auto received = std::chrono::steady_clock::now();
  const std::int64_t received_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::system_clock::now().time_since_epoch()).count();

  // What was wrong with the message before it; validate() says what is with
  // this one.
  deleteStatus("Message");
  std::size_t count = 0;
  if (!renderer_->validate(*msg, count)) {
    clear();
    return;
  }

  Ogre::Vector3 frame_position;
  Ogre::Quaternion frame_orientation;
  if (!context_->getFrameManager()->getTransform(msg->header, frame_position, frame_orientation)) {
    setMissingTransformToFixedFrame(msg->header.frame_id);
    return;
  }

  setTransformOk();
  renderer_->setPose(frame_position, frame_orientation);

  if (count == 0) {
    clear();
    return;
  }

  // Streaming sources (feed-forward models) emit a constant primitive count
  // because their output is pixel-aligned; the renderer reallocates only when
  // a message outgrows its buffers.
  if (!renderer_->replaceChunk(0, *msg)) {
    return;
  }
  renderer_->prepare();

  // Replaced before any frame drew it: the source is outrunning the display.
  if (message_undrawn_) {
    recordMessageTiming(undrawn_message_);
  }
  const auto processed = std::chrono::steady_clock::now();
  undrawn_message_ = MessageTiming{};
  undrawn_message_.stamp_ns =
    static_cast<std::int64_t>(msg->header.stamp.sec) * 1000000000 + msg->header.stamp.nanosec;
  undrawn_message_.count = count;
  undrawn_message_.arrival_ms = static_cast<double>(received_ns - undrawn_message_.stamp_ns) * 1e-6;
  undrawn_message_.processing_ms =
    std::chrono::duration<double, std::milli>(processed - received).count();
  undrawn_message_.at = processed;
  message_undrawn_ = true;
}

void GaussianSplattingDisplay::messageDrawn()
{
  if (!message_undrawn_) {
    return;
  }
  const std::int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::system_clock::now().time_since_epoch()).count();
  undrawn_message_.drawn_ms = static_cast<double>(now_ns - undrawn_message_.stamp_ns) * 1e-6;
  recordMessageTiming(undrawn_message_);
  message_undrawn_ = false;
}

void GaussianSplattingDisplay::recordMessageTiming(const MessageTiming & timing)
{
  recent_message_timings_.push_back(timing);
  if (timing_log_) {
    std::fprintf(
      timing_log_, "%lld,%zu,%.3f,%.3f,%.3f\n", static_cast<long long>(timing.stamp_ns),  // NOLINT
      timing.count, timing.arrival_ms, timing.processing_ms, timing.drawn_ms);
    std::fflush(timing_log_);
  }
}

void GaussianSplattingDisplay::updateMessageTimingStatus()
{
  const auto now = std::chrono::steady_clock::now();
  while (!recent_message_timings_.empty() &&
    now - recent_message_timings_.front().at > std::chrono::seconds(2))
  {
    recent_message_timings_.pop_front();
  }
  // Of use only to whoever is timing a stream.
  if (!timing_log_ && !renderer_->diagnostics()) {
    return;
  }
  if (recent_message_timings_.empty()) {
    deleteStatus("Message timing");
    return;
  }
  double arrival = 0.0;
  double processing = 0.0;
  double drawn = 0.0;
  std::size_t drawn_count = 0;
  for (const MessageTiming & t : recent_message_timings_) {
    arrival += t.arrival_ms;
    processing += t.processing_ms;
    if (t.drawn_ms >= 0.0) {
      drawn += t.drawn_ms;
      ++drawn_count;
    }
  }
  const double n = static_cast<double>(recent_message_timings_.size());
  setStatus(
    rviz_common::properties::StatusProperty::Ok, "Message timing",
    QString(
      "%1 messages/s, %2 drawn; from header.stamp: processing starts at %3 ms, takes %4 ms, "
      "drawn at %5 ms (means over the last 2 s)")
    .arg(n / 2.0, 0, 'f', 1).arg(static_cast<double>(drawn_count) / 2.0, 0, 'f', 1)
    .arg(arrival / n, 0, 'f', 1).arg(processing / n, 0, 'f', 1)
    .arg(drawn_count ? drawn / static_cast<double>(drawn_count) : -1.0, 0, 'f', 1));
}

}  // namespace gaussian_splatting_rviz_plugins

PLUGINLIB_EXPORT_CLASS(
  gaussian_splatting_rviz_plugins::GaussianSplattingDisplay,
  rviz_common::Display)
