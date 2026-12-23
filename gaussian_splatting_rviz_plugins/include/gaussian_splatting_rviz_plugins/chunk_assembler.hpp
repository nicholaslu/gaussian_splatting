#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gaussian_splatting_msgs/msg/gaussian_splats.hpp"
#include "gaussian_splatting_msgs/msg/gaussian_splats_chunks.hpp"

namespace gaussian_splatting_rviz_plugins
{

// Turns GaussianSplatsChunks messages into the revisions a subscriber applies,
// as docs/chunked_splat_streaming.md ("Subscriber behaviour") specifies. It
// holds the chunks of incomplete revisions, applies revisions in order, lets a
// snapshot apply whatever is held, drops everything for a new session, and
// says when a snapshot is needed. The ChunkedMapAssembler of
// gaussian_splatting_transport.chunks is the reference; this one does not hold
// the map itself, only which chunk ids it has, and hands each completed
// revision over as the chunks to remove and the chunks to replace.
//
// A chunk that cannot be shown is turned into a removal of its id, so that
// its revision still completes: one whose type, rasterize_mode, eps2d,
// sh_degree or color attributes differ from the session's (an error), and one in another frame
// than the map's (a warning). A message whose ids and chunks differ in length
// is ignored whole, and an id repeated within a revision is ignored after its
// first appearance; both are errors.
//
// Holds no ROS state and takes the time from its caller, so that it can be
// tested on its own.
class ChunkAssembler
{
public:
  using Id = std::uint64_t;
  using Clock = std::chrono::steady_clock;
  using Message = gaussian_splatting_msgs::msg::GaussianSplatsChunks;
  using Splats = gaussian_splatting_msgs::msg::GaussianSplats;

  // A chunk to replace, kept as the message it arrived in.
  struct Chunk
  {
    Id id = 0;
    Message::ConstSharedPtr message;
    std::size_t index = 0;
    const Splats & splats() const {return message->chunks[index];}
  };

  // A completed revision, in the form to apply: remove `removed`, then
  // replace `replaced`. For a snapshot `removed` lists every chunk held that
  // the snapshot does not.
  struct Revision
  {
    std::uint64_t session = 0;
    std::uint64_t revision = 0;
    bool snapshot = false;
    std::int64_t stamp_ns = 0;
    std::vector<Id> removed;
    std::vector<Chunk> replaced;
    // Messages it arrived in, when the first arrived, and when it completed.
    std::size_t messages = 0;
    Clock::time_point first_arrival;
    Clock::time_point completed;
  };

  struct Result
  {
    // The message started a new session: drop everything shown, before
    // applying `revisions`.
    bool new_session = false;
    // Completed revisions, in the order to apply them.
    std::vector<Revision> revisions;
  };

  // `ahead_limit` revisions may wait for the ones before them; past that the
  // oldest are dropped and a snapshot is needed. An incomplete revision that
  // gains nothing for `stall` also makes a snapshot needed.
  explicit ChunkAssembler(
    std::size_t ahead_limit = 8, Clock::duration stall = std::chrono::seconds(10));

  Result feed(const Message::ConstSharedPtr & message, Clock::time_point now);

  // Whether a snapshot should be asked for now: one is needed, and none is
  // already arriving (an incomplete snapshot that gained chunks within the
  // stall time). Checks the stall time too.
  bool snapshotNeeded(Clock::time_point now);
  // Why the last snapshot was needed, for a status.
  const std::string & gap() const {return gap_;}
  // Marks a snapshot as needed, for a subscriber that missed messages.
  void markGap(const std::string & why);

  // Drops everything: the next message starts a new session.
  void reset();
  // Drops the incomplete revisions but keeps what is held.
  void dropPending();

  // Errors and warnings since the last call.
  std::vector<std::string> takeErrors();
  std::vector<std::string> takeWarnings();

  std::optional<std::uint64_t> session() const {return session_;}
  // The last revision applied; empty while there is no base.
  std::optional<std::uint64_t> revision() const {return revision_;}
  // The map's frame: the first message's of the session.
  const std::string & frame() const {return frame_;}
  std::size_t chunks() const {return held_.size();}
  std::size_t pending() const {return pending_.size();}

private:
  struct Pending
  {
    bool snapshot = false;
    std::uint32_t expected = 0;
    std::int64_t stamp_ns = 0;
    std::unordered_set<Id> seen;
    std::vector<Chunk> replaced;
    std::vector<Id> removed;
    std::size_t messages = 0;
    Clock::time_point first_arrival;
    Clock::time_point last_arrival;
  };

  struct Attributes
  {
    std::uint8_t type = 0;
    std::uint8_t rasterize_mode = 0;
    float eps2d = 0.0f;
    std::uint8_t sh_degree = 0;
    std::uint8_t color_encoding = 0;
    float reference_white_nits = 0.0f;
    std::uint8_t color_primaries = 0;
  };

  // Whether `chunk` can be shown; records the error or warning if not.
  bool accept(const Message & message, std::size_t index);
  std::vector<Revision> apply(Clock::time_point now);
  Revision take(std::uint64_t revision, Pending && pending, Clock::time_point now);

  std::size_t ahead_limit_;
  Clock::duration stall_;

  std::optional<std::uint64_t> session_;
  std::optional<std::uint64_t> revision_;
  std::string frame_;
  std::optional<Attributes> attributes_;
  std::unordered_set<Id> held_;
  std::map<std::uint64_t, Pending> pending_;
  bool needs_snapshot_ = false;
  std::string gap_;
  std::vector<std::string> errors_;
  std::vector<std::string> warnings_;
};

}  // namespace gaussian_splatting_rviz_plugins
