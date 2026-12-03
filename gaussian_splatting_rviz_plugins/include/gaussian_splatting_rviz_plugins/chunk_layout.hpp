#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <unordered_map>
#include <vector>

namespace gaussian_splatting_rviz_plugins
{

// Where each chunk's primitives sit in buffers shared by every chunk. The
// primitives of all chunks are always packed into [0, size()), so that view
// preparation can run over exactly that many and never over a hole.
//
// A chunk is appended at the end. Removing one leaves gaps, which are filled
// from the end of the buffers: for a gap of n, the last n primitives (or all
// those past the gap, when there are fewer) move into it. Each move is a
// single copy whose source and destination do not overlap, so it can be done
// in place on the GPU. The price is that a chunk can end up in several
// ranges; replacing it with as many primitives writes over them, replacing it
// with a different count removes it and appends it again.
//
// Holds no data, only the bookkeeping; the caller applies the moves.
class ChunkLayout
{
public:
  using Id = std::uint64_t;

  struct Range
  {
    std::size_t first = 0;
    std::size_t count = 0;
  };

  // Copy primitives [source, source + count) to [destination, destination + count).
  struct Move
  {
    std::size_t source = 0;
    std::size_t destination = 0;
    std::size_t count = 0;
  };

  bool contains(Id id) const {return chunks_.count(id) != 0;}
  // The chunk's primitives, 0 for a chunk not held.
  std::size_t count(Id id) const;
  // Primitives in every chunk together, and the number of chunks.
  std::size_t size() const {return size_;}
  std::size_t chunks() const {return chunks_.size();}
  // The ranges holding the chunk's primitives, in buffer order.
  std::vector<Range> ranges(Id id) const;

  // Places `count` primitives of a chunk that is not held at the end.
  Range append(Id id, std::size_t count);
  // Drops a chunk. The moves, applied in order, keep [0, size()) packed.
  std::vector<Move> remove(Id id);
  void clear();

  // Whether the bookkeeping is consistent; for tests.
  bool valid() const;

private:
  struct Segment
  {
    Id id = 0;
    std::size_t count = 0;
  };

  struct Chunk
  {
    std::size_t count = 0;
    // The first primitive of each of its segments.
    std::set<std::size_t> segments;
  };

  // Ensures a segment boundary at `at`.
  void split(std::size_t at);
  // Joins the segment starting at `at` to the one before it, when both hold
  // the same chunk.
  void join(std::size_t at);

  // By first primitive; covers [0, size_) without gaps.
  std::map<std::size_t, Segment> segments_;
  std::unordered_map<Id, Chunk> chunks_;
  std::size_t size_ = 0;
};

}  // namespace gaussian_splatting_rviz_plugins
