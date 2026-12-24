#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <thread>

#include "gaussian_splatting_msgs/msg/gaussian_splats_chunks.hpp"
#include "gaussian_splatting_rviz_plugins/chunk_assembler.hpp"
#include "gaussian_splatting_transport/subscriber.hpp"
#include "rclcpp/callback_group.hpp"
#include "rclcpp/client.hpp"
#include "rclcpp/executors/single_threaded_executor.hpp"
#include "rclcpp/node.hpp"
#include "rviz_common/ros_topic_display.hpp"
#include "std_srvs/srv/trigger.hpp"

namespace gaussian_splatting_rviz_plugins
{

class SplatRenderer;

// Shows a map streamed as GaussianSplatsChunks (docs/chunked_splat_streaming.md).
// The topic may be <topic> or <topic>/compressed, through
// gaussian_splatting_transport.
//
// Chunks are assembled into revisions by a ChunkAssembler, and each complete
// revision is applied to the shared renderer in one step, between two frames.
// A snapshot is asked for through <topic>/request_snapshot when the display
// has no base or found a gap. There is no tf filter, which would hold back or
// drop chunks and leave revisions incomplete: the map's frame is looked up at
// the latest transform when drawing. Disabling keeps the map, hidden.
//
// Defaults differ from RViz's: the subscription keeps all messages, so that
// a burst of a revision's messages between two frames is not cut short.
class GaussianSplattingChunkDisplay : public rviz_common::_RosTopicDisplay
{
// No Q_OBJECT: no slots of its own, and the base's are virtual.

public:
  GaussianSplattingChunkDisplay();
  ~GaussianSplattingChunkDisplay() override;

  void onInitialize() override;
  void load(const rviz_common::Config & config) override;
  void reset() override;
  void update(float wall_dt, float ros_dt) override;
  void setTopic(const QString & topic, const QString & datatype) override;

protected:
  void onEnable() override;
  void onDisable() override;
  void updateTopic() override;
  void transformerChangedCallback() override;
  void processTypeErasedMessage(std::shared_ptr<const void> type_erased_message) override;

private:
  using Chunks = gaussian_splatting_msgs::msg::GaussianSplatsChunks;
  using Trigger = std_srvs::srv::Trigger;
  using Clock = std::chrono::steady_clock;

  void subscribe();
  void unsubscribe();
  // The receive thread spins the subscription's callback group.
  void startReceiving(const rclcpp::Node::SharedPtr & node);
  void stopReceiving();
  // Drops the map and everything held towards the next revision.
  void clearMap();
  void applyRevision(const ChunkAssembler::Revision & revision);
  void reportProblems();
  void requestSnapshotIfNeeded(Clock::time_point now);
  void updateTransform();
  void updateMapStatus();

  std::unique_ptr<SplatRenderer> renderer_;
  ChunkAssembler assembler_;

  std::shared_ptr<gaussian_splatting_transport::Subscriber<Chunks>> subscriber_;
  rclcpp::Client<Trigger>::SharedPtr snapshot_client_;
  rclcpp::CallbackGroup::SharedPtr receive_group_;
  std::shared_ptr<rclcpp::executors::SingleThreadedExecutor> receive_executor_;
  std::thread receive_thread_;
  std::atomic<bool> receiving_{false};
  // Held while the display lives, for the snapshot response's callback to
  // check before it touches the display.
  std::shared_ptr<bool> alive_ = std::make_shared<bool>(true);
  std::string snapshot_service_;
  // When a snapshot was first found needed, and when one was last asked for.
  std::optional<Clock::time_point> needed_since_;
  std::optional<Clock::time_point> last_request_;
  std::uint64_t messages_received_ = 0;
  Clock::time_point subscribed_at_;
  // Seconds from subscribing to the first revision that gave a whole map.
  std::optional<double> first_map_s_;
  // Errors and warnings stay up until the next snapshot is applied.
  std::size_t errors_ = 0;
  std::size_t warnings_ = 0;
  std::string last_error_;
  std::string last_warning_;

  // Per revision, for the "Revision timing" status and GSPLAT_TIMING_LOG.
  // Times are measured from header.stamp on the system clock, as the
  // GaussianSplats display does, so across machines they need the clocks to
  // agree.
  struct RevisionTiming
  {
    std::uint64_t session = 0;
    std::uint64_t revision = 0;
    bool snapshot = false;
    std::int64_t stamp_ns = 0;
    std::size_t messages = 0;
    std::size_t replaced = 0;
    std::size_t removed = 0;
    std::size_t count = 0;
    double first_ms = 0.0;     // stamp to its first message
    double complete_ms = 0.0;  // stamp to its last message
    double apply_ms = 0.0;     // applying it to the renderer
    double drawn_ms = -1.0;    // stamp to drawn; -1 if superseded first
    // The longest frame interval from the revision recorded before this one
    // to this one being drawn: where applying it shows up as a hitch, since
    // that runs on RViz's main thread between frames (taking and decoding
    // messages runs on the receive thread).
    double max_frame_ms = 0.0;
    // The frames over the same interval, and their total time: the frame
    // rate while revisions arrive.
    std::size_t frames = 0;
    double frames_ms = 0.0;
    Clock::time_point at;
  };
  void recordTiming(const RevisionTiming & timing);
  void updateTimingStatus();
  void revisionDrawn();
  bool revision_undrawn_ = false;
  double max_frame_ms_ = 0.0;
  std::size_t frames_ = 0;
  double frames_ms_ = 0.0;
  std::optional<Clock::time_point> last_update_;
  RevisionTiming undrawn_revision_;
  std::deque<RevisionTiming> recent_timings_;
  std::FILE * timing_log_ = nullptr;
};

}  // namespace gaussian_splatting_rviz_plugins
