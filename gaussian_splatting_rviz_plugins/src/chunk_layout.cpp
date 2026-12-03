#include "gaussian_splatting_rviz_plugins/chunk_layout.hpp"

#include <algorithm>
#include <iterator>
#include <utility>

namespace gaussian_splatting_rviz_plugins
{

std::size_t ChunkLayout::count(Id id) const
{
  const auto chunk = chunks_.find(id);
  return chunk == chunks_.end() ? 0u : chunk->second.count;
}

std::vector<ChunkLayout::Range> ChunkLayout::ranges(Id id) const
{
  std::vector<Range> result;
  const auto chunk = chunks_.find(id);
  if (chunk == chunks_.end()) {
    return result;
  }
  result.reserve(chunk->second.segments.size());
  for (const std::size_t first : chunk->second.segments) {
    result.push_back(Range{first, segments_.at(first).count});
  }
  return result;
}

ChunkLayout::Range ChunkLayout::append(Id id, std::size_t count)
{
  Chunk & chunk = chunks_[id];
  const Range range{size_, count};
  if (count > 0) {
    segments_.emplace(size_, Segment{id, count});
    chunk.segments.insert(size_);
    chunk.count += count;
    size_ += count;
  }
  return range;
}

std::vector<ChunkLayout::Move> ChunkLayout::remove(Id id)
{
  std::vector<Move> moves;
  const auto found = chunks_.find(id);
  if (found == chunks_.end()) {
    return moves;
  }
  const std::set<std::size_t> gaps = std::move(found->second.segments);
  chunks_.erase(found);

  // Highest first: every segment of this chunk still to come lies below the
  // gap being filled, so none of them is ever part of what moves into it.
  for (auto gap = gaps.rbegin(); gap != gaps.rend(); ++gap) {
    const std::size_t first = *gap;
    const auto segment = segments_.find(first);
    const std::size_t count = segment->second.count;
    segments_.erase(segment);

    // The last `count` primitives, or all of those past the gap if fewer.
    // Either way the source starts past the gap's end and the destination
    // ends before the source starts, so the two never overlap.
    const std::size_t source = std::max(first + count, size_ - count);
    const std::size_t moved = size_ - source;
    if (moved > 0) {
      moves.push_back(Move{source, first, moved});
      split(source);
      std::vector<std::pair<std::size_t, Segment>> carried(
        segments_.lower_bound(source), segments_.end());
      segments_.erase(segments_.lower_bound(source), segments_.end());
      const std::size_t shift = source - first;
      for (const auto & [offset, piece] : carried) {
        segments_.emplace(offset - shift, piece);
        Chunk & owner = chunks_.at(piece.id);
        owner.segments.erase(offset);
        owner.segments.insert(offset - shift);
      }
      // Moved pieces can now sit next to pieces of the same chunk.
      join(first + moved);
      join(first);
    }
    size_ -= count;
  }
  return moves;
}

void ChunkLayout::clear()
{
  segments_.clear();
  chunks_.clear();
  size_ = 0;
}

void ChunkLayout::split(std::size_t at)
{
  if (at >= size_ || segments_.empty()) {
    return;
  }
  auto after = segments_.upper_bound(at);
  auto containing = std::prev(after);
  const std::size_t first = containing->first;
  if (first == at) {
    return;
  }
  Segment & head = containing->second;
  const Segment tail{head.id, first + head.count - at};
  head.count = at - first;
  segments_.emplace_hint(after, at, tail);
  chunks_.at(tail.id).segments.insert(at);
}

void ChunkLayout::join(std::size_t at)
{
  const auto segment = segments_.find(at);
  if (segment == segments_.end() || segment == segments_.begin()) {
    return;
  }
  const auto before = std::prev(segment);
  if (before->second.id != segment->second.id || before->first + before->second.count != at) {
    return;
  }
  before->second.count += segment->second.count;
  chunks_.at(segment->second.id).segments.erase(at);
  segments_.erase(segment);
}

bool ChunkLayout::valid() const
{
  std::size_t expected = 0;
  std::unordered_map<Id, std::size_t> counts;
  for (const auto & [first, segment] : segments_) {
    if (first != expected || segment.count == 0) {
      return false;
    }
    const auto chunk = chunks_.find(segment.id);
    if (chunk == chunks_.end() || chunk->second.segments.count(first) == 0) {
      return false;
    }
    counts[segment.id] += segment.count;
    expected += segment.count;
  }
  if (expected != size_) {
    return false;
  }
  for (const auto & [id, chunk] : chunks_) {
    const auto counted = counts.find(id);
    if ((counted == counts.end() ? 0u : counted->second) != chunk.count) {
      return false;
    }
    for (const std::size_t first : chunk.segments) {
      const auto segment = segments_.find(first);
      if (segment == segments_.end() || segment->second.id != id) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace gaussian_splatting_rviz_plugins
