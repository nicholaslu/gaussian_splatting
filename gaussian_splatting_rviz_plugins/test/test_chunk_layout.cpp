// Random replaces and removes against ChunkLayout, applying its moves to a
// buffer of tagged primitives and checking after every step that each chunk's
// ranges hold exactly that chunk's primitives, in a packed buffer.

#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <utility>
#include <vector>

#include "gaussian_splatting_rviz_plugins/chunk_layout.hpp"

using gaussian_splatting_rviz_plugins::ChunkLayout;

namespace
{

// A primitive's tag: its chunk and its index within the chunk.
using Tag = std::pair<ChunkLayout::Id, std::size_t>;

int failures = 0;

void check(bool condition, const char * what, int step)
{
  if (!condition) {
    std::fprintf(stderr, "step %d: %s\n", step, what);
    ++failures;
  }
}

void write(std::vector<Tag> & buffer, const ChunkLayout & layout, ChunkLayout::Id id)
{
  std::size_t index = 0;
  for (const ChunkLayout::Range & range : layout.ranges(id)) {
    for (std::size_t i = 0; i < range.count; ++i) {
      buffer[range.first + i] = Tag{id, index++};
    }
  }
}

void apply(std::vector<Tag> & buffer, const std::vector<ChunkLayout::Move> & moves, int step)
{
  for (const ChunkLayout::Move & move : moves) {
    check(
      move.source + move.count <= buffer.size() && move.destination + move.count <= buffer.size(),
      "move outside the buffer", step);
    check(
      move.source >= move.destination + move.count || move.destination >= move.source + move.count,
      "move overlaps itself", step);
    for (std::size_t i = 0; i < move.count; ++i) {
      buffer[move.destination + i] = buffer[move.source + i];
    }
  }
}

}  // namespace

int main()
{
  std::mt19937_64 random(7);
  ChunkLayout layout;
  std::vector<Tag> buffer(1u << 16);
  std::map<ChunkLayout::Id, std::size_t> reference;

  for (int step = 0; step < 20000; ++step) {
    const ChunkLayout::Id id = random() % 40;
    const int action = static_cast<int>(random() % 10);
    if (action < 3) {
      apply(buffer, layout.remove(id), step);
      reference.erase(id);
    } else {
      // Mostly small chunks, now and then a large one, sometimes the same
      // count again so that the chunk is written in place.
      std::size_t count = random() % 8 == 0 ? random() % 3000 : random() % 200;
      if (layout.contains(id) && random() % 3 == 0) {
        count = layout.count(id);
      }
      if (layout.contains(id) && layout.count(id) == count) {
        write(buffer, layout, id);
      } else {
        apply(buffer, layout.remove(id), step);
        if (layout.size() + count > buffer.size()) {
          reference.erase(id);
          continue;
        }
        layout.append(id, count);
        write(buffer, layout, id);
      }
      reference[id] = count;
    }

    check(layout.valid(), "bookkeeping inconsistent", step);
    std::size_t total = 0;
    for (const auto & [chunk, count] : reference) {
      total += count;
      check(layout.count(chunk) == count, "chunk count", step);
      // Every primitive of the chunk exactly once, wherever it sits.
      std::vector<bool> seen(count, false);
      for (const ChunkLayout::Range & range : layout.ranges(chunk)) {
        for (std::size_t i = 0; i < range.count; ++i) {
          const Tag & tag = buffer[range.first + i];
          const bool ok = tag.first == chunk && tag.second < count && !seen[tag.second];
          check(ok, "range holds a primitive of another chunk, or a duplicate", step);
          if (ok) {
            seen[tag.second] = true;
          }
        }
      }
    }
    check(layout.size() == total, "packed size", step);
    if (failures > 10) {
      break;
    }
  }

  // The single-chunk case the existing display is: replacing chunk 0 with a
  // different count never moves anything.
  ChunkLayout single;
  single.append(0, 1000);
  const auto moves = single.remove(0);
  check(moves.empty() && single.size() == 0, "single chunk removal moves nothing", -1);

  if (failures) {
    std::fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  std::printf("chunk layout: all checks passed\n");
  return 0;
}
