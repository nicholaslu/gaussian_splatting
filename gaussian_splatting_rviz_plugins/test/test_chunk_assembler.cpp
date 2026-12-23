// ChunkAssembler against the subscriber behaviour of
// docs/chunked_splat_streaming.md, with the cases tools/test_splat_chunks.py
// checks the Python reference with. Each completed revision is applied to a
// model of the map (chunk id -> primitives), which is then compared with the
// map the publisher meant.

#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gaussian_splatting_rviz_plugins/chunk_assembler.hpp"

using gaussian_splatting_rviz_plugins::ChunkAssembler;
using Message = ChunkAssembler::Message;
using Splats = ChunkAssembler::Splats;
using Id = ChunkAssembler::Id;
using Map = std::map<Id, std::size_t>;

namespace
{

int failures = 0;

#define CHECK(condition) check((condition), #condition, __LINE__)

void check(bool condition, const char * what, int line)
{
  if (!condition) {
    std::fprintf(stderr, "line %d: %s\n", line, what);
    ++failures;
  }
}

Splats chunk(std::size_t count, const std::string & frame = "map", std::uint8_t sh_degree = 1)
{
  Splats s;
  s.header.frame_id = frame;
  s.type = Splats::TYPE_3DGS;
  s.rasterize_mode = Splats::RASTERIZE_MODE_ANTIALIASED;
  s.eps2d = 0.3f;
  s.sh_degree = sh_degree;
  s.means.assign(3 * count, 0.0f);
  s.scales.assign(3 * count, 0.01f);
  s.quats.assign(4 * count, 0.5f);
  s.opacities.assign(count, 0.5f);
  s.sh_dc.assign(3 * count, 0.0f);
  s.sh_rest.assign(9 * count * sh_degree, 0.0f);
  return s;
}

// One message of a revision: `replaced` as (id, primitives), `removed` ids.
Message::ConstSharedPtr message(
  std::uint64_t session, std::uint64_t revision, std::uint32_t revision_chunks, bool snapshot,
  const std::vector<std::pair<Id, std::size_t>> & replaced, const std::vector<Id> & removed = {})
{
  auto m = std::make_shared<Message>();
  m->header.frame_id = "map";
  m->header.stamp.sec = static_cast<std::int32_t>(revision);
  m->session = session;
  m->revision = revision;
  m->revision_chunks = revision_chunks;
  m->snapshot = snapshot;
  for (const auto & [id, count] : replaced) {
    m->ids.push_back(id);
    m->chunks.push_back(chunk(count));
  }
  m->removed_ids = removed;
  return m;
}

// Feeds a message and applies what completes to `map`; returns the revisions
// applied.
struct Subscriber
{
  ChunkAssembler assembler;
  Map map;
  ChunkAssembler::Clock::time_point now{};

  explicit Subscriber(std::size_t ahead_limit = 8)
  : assembler(ahead_limit, std::chrono::seconds(10)) {}

  std::vector<std::uint64_t> feed(const Message::ConstSharedPtr & m)
  {
    now += std::chrono::milliseconds(10);
    ChunkAssembler::Result result = assembler.feed(m, now);
    if (result.new_session) {
      map.clear();
    }
    std::vector<std::uint64_t> applied;
    for (const ChunkAssembler::Revision & r : result.revisions) {
      for (const Id id : r.removed) {
        map.erase(id);
      }
      for (const ChunkAssembler::Chunk & c : r.replaced) {
        map[c.id] = c.splats().opacities.size();
      }
      applied.push_back(r.revision);
    }
    return applied;
  }
};

using Applied = std::vector<std::uint64_t>;

void testRevisionsApplyInOrder()
{
  Subscriber s;
  // Revision 1 of a session applies to the empty map.
  CHECK(s.feed(message(7, 1, 2, false, {{1, 10}, {2, 20}})) == Applied{1});
  CHECK((s.map == Map{{1, 10}, {2, 20}}));
  CHECK(!s.assembler.snapshotNeeded(s.now));
  // A revision across two messages applies with its second.
  CHECK(s.feed(message(7, 2, 3, false, {{3, 30}}, {1})).empty());
  CHECK((s.map == Map{{1, 10}, {2, 20}}));
  CHECK(s.feed(message(7, 2, 3, false, {{2, 25}})) == Applied{2});
  CHECK((s.map == Map{{2, 25}, {3, 30}}));
  // Out of order: 4 waits for 3.
  CHECK(s.feed(message(7, 4, 1, false, {{4, 40}})).empty());
  CHECK((s.feed(message(7, 3, 1, false, {}, {3})) == Applied{3, 4}));
  CHECK((s.map == Map{{2, 25}, {4, 40}}));
  // Older and repeated revisions are ignored.
  CHECK(s.feed(message(7, 2, 1, false, {{9, 90}})).empty());
  CHECK((s.map == Map{{2, 25}, {4, 40}}));
  CHECK(s.assembler.revision() == std::optional<std::uint64_t>(4));
  CHECK(s.assembler.chunks() == 2);
  CHECK(s.assembler.takeErrors().empty());
}

void testLateJoinWaitsForASnapshot()
{
  Subscriber s;
  CHECK(s.feed(message(3, 5, 1, false, {{1, 10}})).empty());
  CHECK(s.assembler.snapshotNeeded(s.now));
  CHECK(s.assembler.gap().find("joined") != std::string::npos);
  CHECK(s.feed(message(3, 6, 1, false, {{2, 20}})).empty());
  CHECK(s.map.empty());
  // A snapshot in three messages: while it arrives, no request is needed.
  CHECK(s.feed(message(3, 7, 3, true, {{1, 11}})).empty());
  CHECK(!s.assembler.snapshotNeeded(s.now));
  CHECK(s.feed(message(3, 7, 3, true, {{5, 50}})).empty());
  CHECK(s.feed(message(3, 7, 3, true, {{6, 60}})) == Applied{7});
  CHECK((s.map == Map{{1, 11}, {5, 50}, {6, 60}}));
  CHECK(!s.assembler.snapshotNeeded(s.now));
  CHECK(s.feed(message(3, 8, 1, false, {}, {5})) == Applied{8});
  CHECK((s.map == Map{{1, 11}, {6, 60}}));
}

void testSnapshotRemovesWhatItDoesNotList()
{
  Subscriber s;
  s.feed(message(1, 1, 3, false, {{1, 10}, {2, 20}, {3, 30}}));
  // A patch waiting for one before it is overridden by a later snapshot.
  CHECK(s.feed(message(1, 3, 1, false, {{9, 90}})).empty());
  CHECK(s.feed(message(1, 4, 2, true, {{2, 21}, {4, 40}})) == Applied{4});
  CHECK((s.map == Map{{2, 21}, {4, 40}}));
  CHECK(s.assembler.pending() == 0);
  // The snapshot of an empty map has no chunks and removes everything.
  CHECK(s.feed(message(1, 5, 0, true, {})) == Applied{5});
  CHECK(s.map.empty());
  CHECK(s.assembler.chunks() == 0);
}

void testGapPastTheBoundNeedsASnapshot()
{
  Subscriber s(4);
  s.feed(message(1, 1, 1, false, {{1, 10}}));
  // Revision 2 never arrives.
  for (std::uint64_t r = 3; r <= 7; ++r) {
    CHECK(s.feed(message(1, r, 1, false, {{r, r}})).empty());
  }
  CHECK(s.assembler.snapshotNeeded(s.now));
  CHECK(s.assembler.gap() == "revision 2 did not arrive");
  CHECK(s.assembler.pending() == 4);
  CHECK((s.map == Map{{1, 10}}));  // still shows what it has
  CHECK(s.feed(message(1, 8, 2, true, {{1, 12}, {8, 80}})) == Applied{8});
  CHECK((s.map == Map{{1, 12}, {8, 80}}));
  CHECK(!s.assembler.snapshotNeeded(s.now));
  CHECK(s.assembler.pending() == 0);
}

void testStalledRevisionNeedsASnapshot()
{
  Subscriber s;
  s.feed(message(1, 1, 1, false, {{1, 10}}));
  CHECK(s.feed(message(1, 2, 2, false, {{2, 20}})).empty());
  CHECK(!s.assembler.snapshotNeeded(s.now + std::chrono::seconds(9)));
  CHECK(s.assembler.snapshotNeeded(s.now + std::chrono::seconds(11)));
  CHECK(s.assembler.gap().find("stalled") != std::string::npos);
}

void testNewSessionDropsEverything()
{
  Subscriber s;
  s.feed(message(1, 1, 2, false, {{1, 10}, {2, 20}}));
  s.now += std::chrono::milliseconds(10);
  ChunkAssembler::Result r = s.assembler.feed(message(2, 1, 1, false, {{5, 50}}), s.now);
  CHECK(r.new_session);
  CHECK(r.revisions.size() == 1);
  CHECK(r.revisions[0].removed.empty());
  CHECK(s.assembler.chunks() == 1);
  CHECK(s.assembler.session() == std::optional<std::uint64_t>(2));
  // reset(): the next message starts a session, without a base.
  s.assembler.reset();
  r = s.assembler.feed(message(2, 2, 1, false, {{6, 60}}), s.now);
  CHECK(r.new_session);
  CHECK(r.revisions.empty());
  CHECK(s.assembler.snapshotNeeded(s.now));
}

void testMalformedMessagesAreRejected()
{
  Subscriber s;
  auto bad = std::make_shared<Message>(*message(1, 1, 2, false, {{1, 10}, {2, 20}}));
  bad->ids.pop_back();
  CHECK(s.feed(bad).empty());
  CHECK(s.assembler.takeErrors().size() == 1);
  CHECK(s.assembler.pending() == 0);
  // A repeated id counts once: the revision is complete only with id 2.
  CHECK(s.feed(message(1, 1, 2, false, {{1, 10}, {1, 11}})).empty());
  auto errors = s.assembler.takeErrors();
  CHECK(errors.size() == 1 && errors[0].find("repeats chunk 1") != std::string::npos);
  CHECK(s.feed(message(1, 1, 2, false, {}, {2})) == Applied{1});
  CHECK((s.map == Map{{1, 10}}));
}

void testChunksThatCannotBeShownAreRemoved()
{
  Subscriber s;
  s.feed(message(1, 1, 2, false, {{1, 10}, {2, 20}}));
  // Another harmonic degree than the session's: an error.
  auto m = std::make_shared<Message>(*message(1, 2, 2, false, {{1, 11}, {3, 30}}));
  m->chunks[0] = chunk(11, "map", 3);
  CHECK(s.feed(m) == Applied{2});
  CHECK((s.map == Map{{2, 20}, {3, 30}}));
  auto errors = s.assembler.takeErrors();
  CHECK(errors.size() == 1 && errors[0].find("chunk 1") != std::string::npos);
  // Another frame than the map's: a warning.
  m = std::make_shared<Message>(*message(1, 3, 1, false, {{2, 22}}));
  m->chunks[0].header.frame_id = "odom";
  CHECK(s.feed(m) == Applied{3});
  CHECK((s.map == Map{{3, 30}}));
  auto warnings = s.assembler.takeWarnings();
  CHECK(warnings.size() == 1 && warnings[0].find("odom") != std::string::npos);
  CHECK(s.assembler.takeErrors().empty());
  // Another color encoding than the session's: an error, like the degree.
  m = std::make_shared<Message>(*message(1, 4, 1, false, {{4, 40}}));
  m->chunks[0].color_encoding = Splats::COLOR_ENCODING_PQ;
  CHECK(s.feed(m) == Applied{4});
  CHECK((s.map == Map{{3, 30}}));
  errors = s.assembler.takeErrors();
  CHECK(errors.size() == 1 && errors[0].find("color_encoding 2") != std::string::npos);
}

void testTimesAndCounts()
{
  Subscriber s;
  const auto start = s.now;
  s.now += std::chrono::milliseconds(10);
  CHECK(s.assembler.feed(message(1, 1, 2, false, {{1, 10}}), s.now).revisions.empty());
  const auto first = s.now;
  s.now += std::chrono::milliseconds(50);
  auto r = s.assembler.feed(message(1, 1, 2, false, {{2, 20}}), s.now);
  CHECK(r.revisions.size() == 1);
  CHECK(r.revisions[0].messages == 2);
  CHECK(r.revisions[0].first_arrival == first);
  CHECK(r.revisions[0].completed == s.now);
  CHECK(r.revisions[0].stamp_ns == 1000000000);
  (void)start;
}

}  // namespace

int main()
{
  testRevisionsApplyInOrder();
  testLateJoinWaitsForASnapshot();
  testSnapshotRemovesWhatItDoesNotList();
  testGapPastTheBoundNeedsASnapshot();
  testStalledRevisionNeedsASnapshot();
  testNewSessionDropsEverything();
  testMalformedMessagesAreRejected();
  testChunksThatCannotBeShownAreRemoved();
  testTimesAndCounts();
  if (failures) {
    std::fprintf(stderr, "%d checks failed\n", failures);
    return 1;
  }
  std::printf("test_chunk_assembler: all checks passed\n");
  return 0;
}
