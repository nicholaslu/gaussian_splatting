#include "gaussian_splatting_rviz_plugins/gaussian_splatting_chunk_display.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

#include <OgreQuaternion.h>
#include <OgreVector.h>

#include "gaussian_splatting_rviz_plugins/splat_renderer.hpp"
#include "gaussian_splatting_rviz_plugins/transport_message_filter_display.hpp"
#include "gaussian_splatting_transport/exception.hpp"
#ifdef RVIZ_STATIC_PLUGINS_ONLY
#define PLUGINLIB_EXPORT_CLASS(class_type, base_class_type)
#else
#include "pluginlib/class_list_macros.hpp"
#endif
#include "rclcpp/logging.hpp"
#include "rviz_common/display_context.hpp"
#include "rviz_common/frame_manager_iface.hpp"
#include "rviz_common/properties/ros_topic_property.hpp"

namespace gaussian_splatting_rviz_plugins
{

namespace
{

using rviz_common::properties::StatusProperty;

// A publisher sends a snapshot of its own when its first subscriber appears,
// so a display that has just found it needs one waits this long before
// asking; and asks again at most this often while it still needs one.
constexpr std::chrono::seconds kFirstRequestDelay{1};
constexpr std::chrono::seconds kRequestInterval{5};

std::int64_t systemNowNs()
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::system_clock::now().time_since_epoch()).count();
}

}  // namespace

GaussianSplattingChunkDisplay::GaussianSplattingChunkDisplay()
{
  const QString message_type =
    QString::fromStdString(rosidl_generator_traits::name<Chunks>());
  topic_property_->setMessageType(message_type);
  topic_property_->setDescription(
    message_type + " topic to subscribe to, or its /compressed topic to receive it "
    "compressed.");
  // RViz keeps the last 5 messages, and takes messages only once a frame: a
  // revision of more messages than that, arriving between two frames, would
  // lose some and never complete. The property shows the profile; this is
  // what is used until the property is changed.
  topic_property_->subProp("History Policy")->setValue("Keep All");
  qos_profile = rclcpp::QoS(rclcpp::KeepAll()).reliable().durability_volatile();

  // After the topic properties.
  renderer_ = std::make_unique<SplatRenderer>(this);
}

GaussianSplattingChunkDisplay::~GaussianSplattingChunkDisplay()
{
  unsubscribe();
  // Before the properties it added, which the base class deletes.
  renderer_.reset();
  if (timing_log_) {
    std::fclose(timing_log_);
    timing_log_ = nullptr;
  }
}

void GaussianSplattingChunkDisplay::onInitialize()
{
  _RosTopicDisplay::onInitialize();
  renderer_->initialize(context_, scene_manager_);
  renderer_->setDrawnCallback([this] {revisionDrawn();});

  if (const char * path = std::getenv("GSPLAT_CHUNK_TIMING_LOG")) {
    timing_log_ = std::fopen(path, "w");
    if (timing_log_) {
      std::fprintf(
        timing_log_,
        "session,revision,snapshot,messages,replaced,removed,count,first_ms,complete_ms,"
        "apply_ms,drawn_ms,max_frame_ms,frames,frames_ms\n");
    } else {
      RCLCPP_WARN(
        rclcpp::get_logger("gaussian_splatting_rviz_plugins"),
        "GSPLAT_CHUNK_TIMING_LOG: cannot open %s", path);
    }
  }
}

void GaussianSplattingChunkDisplay::setTopic(const QString & topic, const QString & datatype)
{
  (void)datatype;
  topic_property_->setString(topic);
}

void GaussianSplattingChunkDisplay::load(const rviz_common::Config & config)
{
  _RosTopicDisplay::load(config);
  renderer_->loadOldSettings(config);
}

void GaussianSplattingChunkDisplay::reset()
{
  _RosTopicDisplay::reset();
  clearMap();
  messages_received_ = 0;
}

void GaussianSplattingChunkDisplay::clearMap()
{
  assembler_.reset();
  renderer_->clear();
  revision_undrawn_ = false;
  needed_since_.reset();
  last_request_.reset();
  first_map_s_.reset();
  errors_ = 0;
  warnings_ = 0;
  last_error_.clear();
  last_warning_.clear();
  subscribed_at_ = Clock::now();
}

void GaussianSplattingChunkDisplay::onEnable()
{
  subscribe();
}

void GaussianSplattingChunkDisplay::onDisable()
{
  // Keeps the map, which the renderer hides while the display is disabled.
  // Whatever was published meanwhile is missed, so a snapshot is needed
  // once the display is enabled again.
  unsubscribe();
  assembler_.dropPending();
  if (assembler_.session()) {
    assembler_.markGap("the display was disabled");
  }
}

void GaussianSplattingChunkDisplay::updateTopic()
{
  // Another topic is another map.
  unsubscribe();
  reset();
  subscribe();
  context_->queueRender();
}

void GaussianSplattingChunkDisplay::transformerChangedCallback()
{
  // No tf filter to rebuild: the transform is looked up when drawing.
  context_->queueRender();
}

void GaussianSplattingChunkDisplay::subscribe()
{
  if (!isEnabled()) {
    return;
  }
  if (topic_property_->isEmpty()) {
    setStatus(StatusProperty::Error, "Topic", "Error subscribing: Empty topic name");
    return;
  }
  try {
    rclcpp::Node::SharedPtr node = rviz_ros_node_.lock()->get_raw_node();
    const std::string topic = topic_property_->getTopicStd();
    const std::string base = baseTopicFromTopic(topic);
    // The subscription has a callback group of its own, spun on the display's
    // receive thread, so taking a message (deserialising it, and decoding it
    // when compressed) costs the main thread no frame time. The queued signal
    // then processes the message on the main thread, as the other displays do.
    // The snapshot client stays in RViz's executor.
    receive_group_ = node->create_callback_group(
      rclcpp::CallbackGroupType::MutuallyExclusive, false);
    rclcpp::SubscriptionOptions options;
    options.callback_group = receive_group_;
    subscriber_ = std::make_shared<gaussian_splatting_transport::Subscriber<Chunks>>(
      node, base,
      [this](const Chunks::ConstSharedPtr & message) {
        if (message) {
          Q_EMIT typeErasedMessageTaken(std::static_pointer_cast<const void>(message));
        }
      },
      nullptr, transportFromTopic(topic), qos_profile, options);
    snapshot_service_ = base + "/request_snapshot";
    snapshot_client_ = node->create_client<Trigger>(snapshot_service_);
    startReceiving(node);
    subscribed_at_ = Clock::now();
    first_map_s_.reset();
    setStatus(StatusProperty::Ok, "Topic", "OK");
  } catch (rclcpp::exceptions::InvalidTopicNameError & e) {
    setStatus(StatusProperty::Error, "Topic", QString("Error subscribing: ") + e.what());
  } catch (rclcpp::exceptions::InvalidServiceNameError & e) {
    setStatus(StatusProperty::Error, "Topic", QString("Error subscribing: ") + e.what());
  } catch (rclcpp::exceptions::RCLError & e) {
    setStatus(StatusProperty::Error, "Topic", QString("Error subscribing: ") + e.what());
  } catch (gaussian_splatting_transport::Exception & e) {
    // A transport that is not installed.
    setStatus(StatusProperty::Error, "Topic", QString("Error subscribing: ") + e.what());
  }
}

void GaussianSplattingChunkDisplay::startReceiving(const rclcpp::Node::SharedPtr & node)
{
  receive_executor_ = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
  receive_executor_->add_callback_group(receive_group_, node->get_node_base_interface());
  receiving_ = true;
  receive_thread_ = std::thread(
    [this, executor = receive_executor_] {
      try {
        while (receiving_.load() && rclcpp::ok()) {
          executor->spin_once(std::chrono::milliseconds(100));
        }
      } catch (const std::exception & e) {
        RCLCPP_ERROR(
          rclcpp::get_logger("gaussian_splatting_rviz_plugins"),
          "Chunk display: receiving stopped: %s", e.what());
      }
    });
}

void GaussianSplattingChunkDisplay::stopReceiving()
{
  // Joined before the subscription goes, so no callback runs after it. A
  // message already queued for the main thread is dropped with the display,
  // or processed against the cleared map, as before.
  receiving_ = false;
  if (receive_executor_) {
    receive_executor_->cancel();
  }
  if (receive_thread_.joinable()) {
    receive_thread_.join();
  }
  receive_executor_.reset();
}

void GaussianSplattingChunkDisplay::unsubscribe()
{
  stopReceiving();
  subscriber_.reset();
  receive_group_.reset();
  snapshot_client_.reset();
  needed_since_.reset();
  last_request_.reset();
}

void GaussianSplattingChunkDisplay::processTypeErasedMessage(
  std::shared_ptr<const void> type_erased_message)
{
  // Queued before the subscription went away.
  if (!subscriber_) {
    return;
  }
  auto message = std::static_pointer_cast<const Chunks>(type_erased_message);
  const auto now = Clock::now();

  ++messages_received_;
  const double seconds = std::chrono::duration<double>(now - subscribed_at_).count();
  setStatus(
    StatusProperty::Ok, "Topic",
    QString("%1 messages received at %2 hz.").arg(messages_received_)
    .arg(seconds > 0.0 ? static_cast<double>(messages_received_) / seconds : 0.0, 0, 'f', 1));

  ChunkAssembler::Result result = assembler_.feed(message, now);
  if (result.new_session) {
    // What is shown belongs to the session before.
    renderer_->clear();
    revision_undrawn_ = false;
    errors_ = 0;
    warnings_ = 0;
    deleteStatus("Chunks");
    deleteStatus("Frame");
  }
  for (const ChunkAssembler::Revision & revision : result.revisions) {
    applyRevision(revision);
  }
  reportProblems();
  updateMapStatus();
}

void GaussianSplattingChunkDisplay::applyRevision(const ChunkAssembler::Revision & revision)
{
  const auto start = Clock::now();
  // What was wrong with the revision before it. Once here rather than for each
  // chunk, so that a good chunk does not hide what is wrong with another.
  deleteStatus("Message");
  renderer_->beginChanges();
  for (const ChunkAssembler::Id id : revision.removed) {
    renderer_->removeChunk(id);
  }
  for (const ChunkAssembler::Chunk & chunk : revision.replaced) {
    std::size_t count = 0;
    // validate() says what is wrong in the "Message" status.
    if (!renderer_->validate(chunk.splats(), count)) {
      renderer_->removeChunk(chunk.id);
      continue;
    }
    renderer_->replaceChunk(chunk.id, chunk.splats());
  }
  renderer_->commitChanges();
  renderer_->prepare();
  const auto applied = Clock::now();
  if (!first_map_s_) {
    first_map_s_ = std::chrono::duration<double>(applied - subscribed_at_).count();
    RCLCPP_INFO(
      rclcpp::get_logger("gaussian_splatting_rviz_plugins"),
      "First map %.2f s after subscribing: revision %llu, %zu splats in %zu chunks",
      *first_map_s_, static_cast<unsigned long long>(revision.revision),  // NOLINT
      renderer_->count(), renderer_->chunks());
  }

  // Applied before any frame drew the one before: revisions are arriving
  // faster than frames.
  if (revision_undrawn_) {
    recordTiming(undrawn_revision_);
  }
  const std::int64_t now_ns = systemNowNs();
  const auto since = [&](Clock::time_point t) {
      // When `t` was on the system clock, from header.stamp, in ms.
      const auto ago = std::chrono::duration_cast<std::chrono::nanoseconds>(applied - t).count();
      return static_cast<double>(now_ns - ago - revision.stamp_ns) * 1e-6;
    };
  RevisionTiming t;
  t.session = revision.session;
  t.revision = revision.revision;
  t.snapshot = revision.snapshot;
  t.stamp_ns = revision.stamp_ns;
  t.messages = revision.messages;
  t.replaced = revision.replaced.size();
  t.removed = revision.removed.size();
  t.count = renderer_->count();
  t.first_ms = since(revision.first_arrival);
  t.complete_ms = since(revision.completed);
  t.apply_ms = std::chrono::duration<double, std::milli>(applied - start).count();
  t.at = applied;
  undrawn_revision_ = t;
  revision_undrawn_ = true;
}

void GaussianSplattingChunkDisplay::reportProblems()
{
  for (std::string & e : assembler_.takeErrors()) {
    ++errors_;
    last_error_ = std::move(e);
  }
  for (std::string & w : assembler_.takeWarnings()) {
    ++warnings_;
    last_warning_ = std::move(w);
  }
  if (errors_) {
    setStatus(
      StatusProperty::Error, "Chunks",
      QString("%1 rejected in this session; the last: %2")
      .arg(errors_).arg(QString::fromStdString(last_error_)));
  }
  if (warnings_) {
    setStatus(
      StatusProperty::Warn, "Frame",
      QString("%1 chunks not drawn in this session for their frame; the last: %2")
      .arg(warnings_).arg(QString::fromStdString(last_warning_)));
  }
}

void GaussianSplattingChunkDisplay::updateMapStatus()
{
  // "Splats" says how many there are, and "Snapshot" that some are missing.
  const bool diagnostics = timing_log_ || renderer_->diagnostics();
  if (!assembler_.session() || (assembler_.revision() && !diagnostics)) {
    deleteStatus("Map");
    return;
  }
  if (!diagnostics) {
    setStatus(StatusProperty::Ok, "Map", "Waiting for the first complete map");
    return;
  }
  QString text = QString("%1 splats in %2 chunks; session %3, ")
    .arg(renderer_->count()).arg(renderer_->chunks()).arg(*assembler_.session());
  if (assembler_.revision()) {
    text += QString("revision %1").arg(*assembler_.revision());
  } else {
    text += "no revision applied yet";
  }
  if (assembler_.pending()) {
    text += QString(", %1 incomplete").arg(assembler_.pending());
  }
  if (first_map_s_) {
    text += QString("; the first map came %1 s after subscribing").arg(*first_map_s_, 0, 'f', 2);
  }
  setStatus(StatusProperty::Ok, "Map", text);
}

void GaussianSplattingChunkDisplay::update(float wall_dt, float ros_dt)
{
  _RosTopicDisplay::update(wall_dt, ros_dt);
  const auto now = Clock::now();
  if (last_update_) {
    const double frame_ms = std::chrono::duration<double, std::milli>(now - *last_update_).count();
    max_frame_ms_ = std::max(max_frame_ms_, frame_ms);
    ++frames_;
    frames_ms_ += frame_ms;
  }
  last_update_ = now;
  if (renderer_->takeResendRequest()) {
    // The renderer let go of the map when GPU preparation failed: start
    // afresh, which asks for a snapshot.
    assembler_.reset();
    revision_undrawn_ = false;
    setStatus(
      StatusProperty::Warn, "Message",
      "GPU preparation failed after the map was handed to the GPU; waiting for a snapshot "
      "to show it with CPU preparation");
  }
  requestSnapshotIfNeeded(now);
  updateTransform();
  updateTimingStatus();
  renderer_->update();
}

void GaussianSplattingChunkDisplay::requestSnapshotIfNeeded(Clock::time_point now)
{
  if (!snapshot_client_ || !assembler_.snapshotNeeded(now)) {
    if (needed_since_) {
      needed_since_.reset();
      deleteStatus("Snapshot");
    }
    return;
  }
  if (!needed_since_) {
    needed_since_ = now;
  }
  if (now - *needed_since_ < kFirstRequestDelay ||
    (last_request_ && now - *last_request_ < kRequestInterval))
  {
    return;
  }
  last_request_ = now;
  const QString why = QString::fromStdString(assembler_.gap());
  const QString service = QString::fromStdString(snapshot_service_);
  if (!snapshot_client_->service_is_ready()) {
    setStatus(
      StatusProperty::Warn, "Snapshot",
      QString("Needs a snapshot (%1), and nothing serves %2; waiting for a periodic one")
      .arg(why).arg(service));
    return;
  }
  setStatus(
    StatusProperty::Warn, "Snapshot",
    QString("Needs a snapshot (%1); asked for one on %2").arg(why).arg(service));
  // A request left unanswered would stay in the client for as long as the
  // client lives; it is asked again below, so drop it.
  snapshot_client_->prune_pending_requests();
  snapshot_client_->async_send_request(
    std::make_shared<Trigger::Request>(),
    [this, alive = std::weak_ptr<bool>(alive_), service](
      rclcpp::Client<Trigger>::SharedFuture future) {
      if (alive.expired()) {
        return;
      }
      const auto response = future.get();
      if (response && !response->success) {
        setStatus(
          StatusProperty::Warn, "Snapshot",
          QString("%1 refused a snapshot: %2").arg(service)
          .arg(QString::fromStdString(response->message)));
      }
    });
}

void GaussianSplattingChunkDisplay::updateTransform()
{
  const std::string & frame = assembler_.frame();
  if (!assembler_.session()) {
    return;
  }
  // The latest transform: a map frame barely moves, and a revision's stamp
  // can be older than tf's buffer.
  Ogre::Vector3 position;
  Ogre::Quaternion orientation;
  if (!context_->getFrameManager()->getTransform(frame, position, orientation)) {
    setMissingTransformToFixedFrame(frame);
    return;
  }
  setTransformOk();
  renderer_->setPose(position, orientation);
}

void GaussianSplattingChunkDisplay::revisionDrawn()
{
  if (!revision_undrawn_) {
    return;
  }
  undrawn_revision_.drawn_ms =
    static_cast<double>(systemNowNs() - undrawn_revision_.stamp_ns) * 1e-6;
  recordTiming(undrawn_revision_);
  revision_undrawn_ = false;
}

void GaussianSplattingChunkDisplay::recordTiming(const RevisionTiming & timing)
{
  RevisionTiming t = timing;
  t.max_frame_ms = max_frame_ms_;
  t.frames = frames_;
  t.frames_ms = frames_ms_;
  max_frame_ms_ = 0.0;
  frames_ = 0;
  frames_ms_ = 0.0;
  recent_timings_.push_back(t);
  if (timing_log_) {
    std::fprintf(
      timing_log_, "%llu,%llu,%d,%zu,%zu,%zu,%zu,%.3f,%.3f,%.3f,%.3f,%.1f,%zu,%.1f\n",
      static_cast<unsigned long long>(t.session),  // NOLINT
      static_cast<unsigned long long>(t.revision),  // NOLINT
      t.snapshot ? 1 : 0, t.messages, t.replaced, t.removed, t.count, t.first_ms,
      t.complete_ms, t.apply_ms, t.drawn_ms, t.max_frame_ms, t.frames, t.frames_ms);
    std::fflush(timing_log_);
  }
}

void GaussianSplattingChunkDisplay::updateTimingStatus()
{
  const auto now = Clock::now();
  while (!recent_timings_.empty() && now - recent_timings_.front().at > std::chrono::seconds(5)) {
    recent_timings_.pop_front();
  }
  // Of use only to whoever is timing a stream.
  if (!timing_log_ && !renderer_->diagnostics()) {
    return;
  }
  if (recent_timings_.empty()) {
    deleteStatus("Revision timing");
    return;
  }
  double complete = 0.0;
  double apply = 0.0;
  double drawn = 0.0;
  std::size_t drawn_count = 0;
  for (const RevisionTiming & t : recent_timings_) {
    complete += t.complete_ms;
    apply += t.apply_ms;
    if (t.drawn_ms >= 0.0) {
      drawn += t.drawn_ms;
      ++drawn_count;
    }
  }
  const double n = static_cast<double>(recent_timings_.size());
  setStatus(
    StatusProperty::Ok, "Revision timing",
    QString(
      "%1 revisions/s; from header.stamp: complete at %2 ms, applied in %3 ms, drawn at %4 ms "
      "(means over the last 5 s)")
    .arg(n / 5.0, 0, 'f', 1).arg(complete / n, 0, 'f', 1).arg(apply / n, 0, 'f', 1)
    .arg(drawn_count ? drawn / static_cast<double>(drawn_count) : -1.0, 0, 'f', 1));
}

}  // namespace gaussian_splatting_rviz_plugins

PLUGINLIB_EXPORT_CLASS(
  gaussian_splatting_rviz_plugins::GaussianSplattingChunkDisplay,
  rviz_common::Display)
