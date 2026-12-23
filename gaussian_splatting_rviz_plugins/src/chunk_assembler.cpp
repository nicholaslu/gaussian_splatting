#include "gaussian_splatting_rviz_plugins/chunk_assembler.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace gaussian_splatting_rviz_plugins
{

ChunkAssembler::ChunkAssembler(std::size_t ahead_limit, Clock::duration stall)
: ahead_limit_(ahead_limit), stall_(stall)
{
}

ChunkAssembler::Result ChunkAssembler::feed(
  const Message::ConstSharedPtr & message, Clock::time_point now)
{
  Result result;
  if (!message) {
    return result;
  }
  const Message & m = *message;
  if (!session_ || m.session != *session_) {
    result.new_session = true;
    session_ = m.session;
    // Revision 1 applies to the empty map, revision 0; a subscriber that
    // joins later has no base until a snapshot.
    revision_.reset();
    if (m.revision == 1) {
      revision_ = 0;
    }
    frame_ = m.header.frame_id;
    attributes_.reset();
    held_.clear();
    pending_.clear();
    needs_snapshot_ = !revision_;
    gap_ = needs_snapshot_ ?
      "joined session " + std::to_string(m.session) + " at revision " +
      std::to_string(m.revision) : std::string();
  }
  if (revision_ && m.revision <= *revision_) {
    return result;  // already applied, or older than what is held
  }
  if (m.ids.size() != m.chunks.size()) {
    errors_.push_back(
      "revision " + std::to_string(m.revision) + ": " + std::to_string(m.ids.size()) +
      " ids for " + std::to_string(m.chunks.size()) + " chunks; message ignored");
    return result;
  }

  Pending & p = pending_[m.revision];
  if (p.messages == 0) {
    p.snapshot = m.snapshot;
    p.expected = m.revision_chunks;
    p.stamp_ns = static_cast<std::int64_t>(m.header.stamp.sec) * 1000000000 +
      m.header.stamp.nanosec;
    p.first_arrival = now;
  }
  ++p.messages;
  p.last_arrival = now;
  const auto first_time = [&](Id id) {
      if (p.seen.insert(id).second) {
        return true;
      }
      errors_.push_back(
        "revision " + std::to_string(m.revision) + " repeats chunk " + std::to_string(id));
      return false;
    };
  for (std::size_t i = 0; i < m.ids.size(); ++i) {
    if (!first_time(m.ids[i])) {
      continue;
    }
    if (accept(m, i)) {
      p.replaced.push_back(Chunk{m.ids[i], message, i});
    } else {
      p.removed.push_back(m.ids[i]);
    }
  }
  for (const Id id : m.removed_ids) {
    if (first_time(id)) {
      p.removed.push_back(id);
    }
  }
  result.revisions = apply(now);
  return result;
}

bool ChunkAssembler::accept(const Message & message, std::size_t index)
{
  const Splats & c = message.chunks[index];
  const std::string name = "chunk " + std::to_string(message.ids[index]);
  if (c.header.frame_id != frame_) {
    warnings_.push_back(
      name + " is in frame \"" + c.header.frame_id + "\", not the map's \"" + frame_ +
      "\"; not drawn");
    return false;
  }
  const Attributes a{c.type, c.rasterize_mode, c.eps2d, c.sh_degree, c.color_encoding,
    c.reference_white_nits, c.color_primaries};
  if (!attributes_) {
    attributes_ = a;
    return true;
  }
  const Attributes & s = *attributes_;
  const auto describe = [](const Attributes & x) {
      return "type " + std::to_string(x.type) + ", rasterize_mode " +
             std::to_string(x.rasterize_mode) + ", eps2d " + std::to_string(x.eps2d) +
             ", sh_degree " + std::to_string(x.sh_degree) + ", color_encoding " +
             std::to_string(x.color_encoding) + ", reference_white_nits " +
             std::to_string(x.reference_white_nits) + ", color_primaries " +
             std::to_string(x.color_primaries);
    };
  if (a.type != s.type || a.rasterize_mode != s.rasterize_mode || a.eps2d != s.eps2d ||
    a.sh_degree != s.sh_degree || a.color_encoding != s.color_encoding ||
    a.reference_white_nits != s.reference_white_nits || a.color_primaries != s.color_primaries)
  {
    errors_.push_back(
      name + " has " + describe(a) + " where the session has " + describe(s) + "; not drawn");
    return false;
  }
  return true;
}

std::vector<ChunkAssembler::Revision> ChunkAssembler::apply(Clock::time_point now)
{
  std::vector<Revision> applied;
  while (true) {
    std::optional<std::uint64_t> next_patch;
    std::optional<std::uint64_t> last_snapshot;
    for (const auto & [r, p] : pending_) {
      if (p.seen.size() < p.expected) {
        continue;
      }
      if (p.snapshot) {
        last_snapshot = r;  // pending_ is ordered, so this ends at the newest
      } else if (revision_ && r == *revision_ + 1) {
        next_patch = r;
      }
    }
    // A complete snapshot overrides the patches before it.
    const std::optional<std::uint64_t> r = last_snapshot ? last_snapshot : next_patch;
    if (!r) {
      break;
    }
    auto it = pending_.find(*r);
    Pending p = std::move(it->second);
    pending_.erase(pending_.begin(), std::next(it));
    applied.push_back(take(*r, std::move(p), now));
  }

  // Revisions waiting for one before them, past the bound: the oldest go,
  // snapshots excepted, and a snapshot is needed.
  std::vector<std::uint64_t> ahead;
  for (const auto & [r, p] : pending_) {
    if (!revision_ || r > *revision_ + 1) {
      ahead.push_back(r);
    }
  }
  if (ahead.size() > ahead_limit_) {
    if (!needs_snapshot_) {
      gap_ = revision_ ?
        "revision " + std::to_string(*revision_ + 1) + " did not arrive" :
        std::string("no snapshot has arrived");
    }
    needs_snapshot_ = true;
    for (std::size_t i = 0; i + ahead_limit_ < ahead.size(); ++i) {
      auto it = pending_.find(ahead[i]);
      if (!it->second.snapshot) {
        pending_.erase(it);
      }
    }
  }
  return applied;
}

ChunkAssembler::Revision ChunkAssembler::take(
  std::uint64_t revision, Pending && p, Clock::time_point now)
{
  Revision out;
  out.session = *session_;
  out.revision = revision;
  out.snapshot = p.snapshot;
  out.stamp_ns = p.stamp_ns;
  out.messages = p.messages;
  out.first_arrival = p.first_arrival;
  out.completed = now;
  out.replaced = std::move(p.replaced);
  if (p.snapshot) {
    std::unordered_set<Id> listed;
    for (const Chunk & c : out.replaced) {
      listed.insert(c.id);
    }
    for (const Id id : held_) {
      if (listed.count(id) == 0) {
        out.removed.push_back(id);
      }
    }
    std::sort(out.removed.begin(), out.removed.end());
    held_ = std::move(listed);
    needs_snapshot_ = false;
    gap_.clear();
  } else {
    out.removed = std::move(p.removed);
    for (const Id id : out.removed) {
      held_.erase(id);
    }
    for (const Chunk & c : out.replaced) {
      held_.insert(c.id);
    }
  }
  revision_ = revision;
  return out;
}

bool ChunkAssembler::snapshotNeeded(Clock::time_point now)
{
  for (const auto & [r, p] : pending_) {
    if (now - p.last_arrival > stall_ && !needs_snapshot_) {
      needs_snapshot_ = true;
      gap_ = "revision " + std::to_string(r) + " stalled with " + std::to_string(p.seen.size()) +
        " of its " + std::to_string(p.expected) + " chunks";
    }
  }
  if (!needs_snapshot_) {
    return false;
  }
  for (const auto & [r, p] : pending_) {
    (void)r;
    if (p.snapshot && now - p.last_arrival <= stall_) {
      return false;
    }
  }
  return true;
}

void ChunkAssembler::markGap(const std::string & why)
{
  needs_snapshot_ = true;
  gap_ = why;
}

void ChunkAssembler::reset()
{
  session_.reset();
  revision_.reset();
  frame_.clear();
  attributes_.reset();
  held_.clear();
  pending_.clear();
  needs_snapshot_ = false;
  gap_.clear();
}

void ChunkAssembler::dropPending()
{
  pending_.clear();
}

std::vector<std::string> ChunkAssembler::takeErrors()
{
  return std::exchange(errors_, {});
}

std::vector<std::string> ChunkAssembler::takeWarnings()
{
  return std::exchange(warnings_, {});
}

}  // namespace gaussian_splatting_rviz_plugins
