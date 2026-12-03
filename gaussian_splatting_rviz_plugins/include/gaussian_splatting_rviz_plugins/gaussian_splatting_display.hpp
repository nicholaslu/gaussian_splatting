#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>

#include "gaussian_splatting_msgs/msg/gaussian_splats.hpp"
#include "rviz_common/message_filter_display.hpp"

namespace gaussian_splatting_rviz_plugins
{

class SplatRenderer;

// Shows the latest GaussianSplats message on a topic. Each message replaces
// the last one whole: it is the shared renderer's chunk 0.
class GaussianSplattingDisplay
  : public rviz_common::MessageFilterDisplay<gaussian_splatting_msgs::msg::GaussianSplats>
{
public:
  GaussianSplattingDisplay();
  ~GaussianSplattingDisplay() override;

  void onInitialize() override;
  void reset() override;
  void update(float wall_dt, float ros_dt) override;

private:
  using GaussianSplats = gaussian_splatting_msgs::msg::GaussianSplats;

  void processMessage(GaussianSplats::ConstSharedPtr msg) override;
  void clear();

  std::unique_ptr<SplatRenderer> renderer_;

  // Message timing, for streaming sources such as feed-forward models. Times
  // are measured from header.stamp on the system clock, so they include the
  // transport and the wait in RViz's queues, and are only meaningful when the
  // publisher stamps with the time it published (and, across machines, when
  // the clocks agree). A message counts as drawn when the first frame that
  // draws it has been encoded, not when the GPU finishes it.
  struct MessageTiming
  {
    std::int64_t stamp_ns = 0;
    std::size_t count = 0;
    double arrival_ms = 0.0;     // stamp to processMessage()
    double processing_ms = 0.0;  // processMessage() itself
    double drawn_ms = -1.0;      // stamp to drawn; -1 if superseded first
    std::chrono::steady_clock::time_point at;
  };
  void recordMessageTiming(const MessageTiming & timing);
  void updateMessageTimingStatus();
  void messageDrawn();
  bool message_undrawn_ = false;
  MessageTiming undrawn_message_;
  std::deque<MessageTiming> recent_message_timings_;
  // GSPLAT_TIMING_LOG names a CSV file that gets a row per message.
  std::FILE * timing_log_ = nullptr;
};

}  // namespace gaussian_splatting_rviz_plugins
