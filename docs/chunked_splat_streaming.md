# Streaming a splat map across a network

Status: design. Nothing here is implemented, and the message is a draft that
may still change.

A robot that keeps improving a Gaussian splat map from its camera, such as
`tools/online_splat_map.py`, has to get that map to a viewer. This note covers
the case where the viewer runs on another machine. On the same machine, the
existing `GaussianSplats` message is published whole and nothing new is
needed (see [Same machine](#same-machine)).

## Same machine

`GaussianSplats` carries the whole map, and each message replaces the
previous one. Locally that holds up: Fast DDS carries about a megabyte a
millisecond, and the display's processing costs 2 to 6 ms on Metal and about
0.4 ms a megabyte on OpenGL (`feed_forward_streaming.md`).

A 2 M-Gaussian map at SH degree 3 is a 472 MB message. Published every 2 s, that
is about half a second of transport, and about 190 ms of render-thread work on
OpenGL. That is usable.

A publisher that goes through the transport (see [Transport](#transport))
serves both cases from one topic. A local display takes `<topic>`
uncompressed, a remote one `<topic>/compressed`, and each is produced only
while it has a subscriber.

One display change matters here regardless of the network case: the display
reallocates every buffer whenever the primitive count changes (see
[Display](#display)), and an optimising map's count changes with every
densification.

The table gives the median render-thread processing time per message, with
the count held constant and with the count varying. The stream is
`tools/stream_synthetic_splats.py` at SH degree 3. For the varying runs,
`--vary-count 0.02` drops a random 1 to 2% of the splats from each message.
The times come from `GSPLAT_TIMING_LOG`.

| Splats | Metal, constant | Metal, varying | OpenGL, constant | OpenGL, varying |
|---|---|---|---|---|
| 0.5 M | 4.6 ms | 14.4 ms | 47.6 ms | 70.0 ms |
| 2 M | 25.1 ms | 54.8 ms | 195.5 ms | 337.6 ms |

- Metal is the Mac. OpenGL is Shannon (RTX 4090, the patched Ogre build).
- A varying count makes RViz reallocate its buffers for every message. That
  adds 10 to 30 ms on Metal and 22 to 142 ms on OpenGL, which is 1.5 to 3
  times the work at a constant count.
- At 4 M, too few messages arrived to measure. Over loopback a 960 MB message
  took about 4 s.

Capacity-based buffers (see [A shared renderer, extracted
first](#a-shared-renderer-extracted-first)) remove this cost.

## Why the network case needs a new message

A primitive at SH degree 3 is 236 bytes as `GaussianSplats` stores it, and 56
bytes at degree 0.

| Map | SH 3 | SH 0 | Over Wi-Fi at 100 to 300 Mbit/s |
|---|---|---|---|
| 2 M Gaussians (the online map's cap) | 472 MB | 112 MB | 13 to 38 s; 3 to 9 s |
| 6 M Gaussians (original 3DGS, converged on Garden) | 1.4 GB | 336 MB | |

These are computed from the message layout, not measured. Lowering the SH
degree is costly: degree 0 loses 3.5 to 5.5 dB of PSNR
(`splat_compression.md`).

Compression cuts a map to 27 to 29 bytes per Gaussian, within 0.07 dB
(`splat_compression.md`). That puts the 2 M map at about 58 MB, 2 to 5 s over
the same Wi-Fi. Whole-map messages every few seconds still do not fit. What
else can be cut depends on what changes between two publications.

**Per-Gaussian deltas do not work for an optimising map.**

- Adam moves every parameter on every step, including those whose gradient
  is zero this step, for as long as their momentum lasts.
- Every 100 steps densification splits, clones and prunes, and gsplat
  compacts the arrays when it prunes. The i-th Gaussian of one publication is
  not the i-th of the next.

A delta by index would be about as large as the map, and a delta by identity
would first need a stable id on every Gaussian.

**Spatial chunks do work, to the extent that parts of the map stop
changing.**

- The world is cut into blocks. A chunk is the set of Gaussians whose means
  fall in one block, and it is always sent whole.
- While a robot explores, new chunks appear and chunks it has left behind
  settle. Only chunks that changed by more than a threshold are sent again.
- While the optimiser is still refining everything, nearly every chunk
  changes and chunking saves little. That case is handled by the
  publisher's budget (see [Publisher](#publisher)), not by the message.

## Message

One message per chunk. The alternatives considered were:

- one message holding every chunk of an update, with each chunk embedding a
  `GaussianSplats`;
- one message holding a single `GaussianSplats` and a table of chunk ids and
  counts.

Both make an update atomic and let a late joiner catch up from one latched
message. But their size grows with the update, which across a network is
exactly what has to be bounded. With one message per chunk:

- a message stays at a few megabytes;
- a lost or retransmitted fragment costs one chunk;
- the display's work spreads over frames as the chunks arrive.

Draft, `gaussian_splatting_msgs/msg/GaussianSplatsChunk.msg`:

```
# One chunk of a Gaussian splat map streamed in chunks: a set of primitives
# that is always replaced or removed as a whole. What a chunk covers (a
# spatial block, a keyframe) is the publisher's choice; the id is opaque to
# subscribers.
#
# Chunks are grouped into revisions. A subscriber applies a revision only once
# it holds all of its chunks, so that a Gaussian that moved from one chunk to
# another is never shown twice or not at all.

uint8 ACTION_REPLACE=0   # add the chunk, or replace the one with this id
uint8 ACTION_REMOVE=1    # remove the chunk with this id; splats is empty

uint8 action
uint64 id

# A new value whenever the publisher starts a map afresh. A subscriber drops
# everything it holds for another session.
uint64 session

# The revision this chunk belongs to. Revisions of a session are numbered
# 1, 2, 3, ...; revision r is applied to the map at revision r - 1.
uint64 revision

# How many chunk messages make up this revision (at least 1).
uint32 revision_chunks

# True when this revision is a snapshot: it lists every chunk of the map, and
# chunks it does not list are removed when it is applied. A snapshot applies
# whatever revision the subscriber holds, which is how a late or lagging
# subscriber catches up.
bool snapshot

# The chunk's primitives, with the conventions of GaussianSplats.
# splats.header.stamp is the time of the map state this revision brings the
# map to. splats.header.frame_id must be the same for every chunk of a
# session, as must type, rasterize_mode, eps2d and sh_degree.
GaussianSplats splats
```

Across a network the chunk travels through the `compressed` plugin of
`gaussian_splatting_transport` (see [Transport](#transport)). A transport
carries one message type whole, so the chunk has its own wire message. Draft,
`gaussian_splatting_msgs/msg/CompressedGaussianSplatsChunk.msg`:

```
# GaussianSplatsChunk as gaussian_splatting_transport's compressed plugin
# sends it on <topic>/compressed. The fields have GaussianSplatsChunk's
# meaning; splats holds the chunk's primitives encoded
# (docs/splat_compression.md).

uint8 ACTION_REPLACE=0
uint8 ACTION_REMOVE=1

uint8 action
uint64 id
uint64 session
uint64 revision
uint32 revision_chunks
bool snapshot
CompressedGaussianSplats splats
```

Notes on the drafts:

- **Name.** It follows the existing `GaussianSplats`. "Delta" was avoided
  because the message is not a delta of individual Gaussians. The wire
  message takes the `Compressed` prefix, as `sensor_msgs/CompressedImage`
  does.
- **Why it embeds `GaussianSplats`.**
  - The field conventions (linear scales, ROS quaternion order, harmonic
    layout) are already specified there, and the display's parsing can be
    reused.
  - Compression belongs to the transport, so the message the publisher and
    the display handle stays plain.
  - The repeated header costs a few dozen bytes a chunk.
- **Each chunk is encoded on its own.** Its colour ranges and position origin
  are therefore local to it.
- **Why it does not add fields to `GaussianSplats` instead.** That would change
  its type hash, so recorded bags and existing publishers, such as the
  feed-forward tools, would no longer match.
- **Chunk size.** What has to stay at a few megabytes is the message on the
  link. A chunk of 50,000 to 100,000 Gaussians at SH degree 3 is:
  - 1.4 to 3 MB encoded as `int-step-zstd`, measured on whole maps; a chunk
    encoded on its own may be slightly larger;
  - 12 to 24 MB uncompressed, on the base topic, which only a subscriber on
    the same machine takes.
- **Snapshots are revisions too.** A snapshot of a 2 M-Gaussian map is tens
  of chunk messages, about 58 MB in all on `<topic>/compressed`. That is the
  point: it streams like any other revision instead of arriving as one
  472 MB message.
- **A feed-forward model across a network does not need chunks.** Its
  `GaussianSplats` goes through the same transport (see
  [Transport](#transport)), and the remote display subscribes to
  `<topic>/compressed`.

Deliberately left out of the first version:

- **A different SH degree per chunk.** For example, distant chunks could use
  degree 0. The display would have to mix degrees.
- **A frame per chunk.** For example, chunks could be anchored to keyframes,
  so that a corrected pose moves them through tf without resending any
  Gaussians. The display would need a transform per chunk in its projection
  and sorting. The field is already there (`splats.header.frame_id`); the
  first version requires it to be constant.

## Topics and QoS

- **One topic carries every chunk: reliable, volatile.**
  - Its history must hold a whole revision, so either KEEP_ALL, or KEEP_LAST
    with a depth at least the largest revision.
  - Through the transport, "one topic" is one topic per plugin: `<topic>`
    with `GaussianSplatsChunk`, and `<topic>/compressed` with
    `CompressedGaussianSplatsChunk`. Both are advertised with the QoS above.
- **No latched snapshot topic.** Transient local keeps the last N messages of
  each writer, and a map is hundreds of chunks. DDS's keyed topics, which keep
  the last sample of each key, would fit, but they are not usable here:
  - Jazzy's Fast DDS type support handles `@key` members, which only an
    `.idl` file can declare, not a `.msg`;
  - Humble's type support has no key handling at all.
- **Catching up.** A subscriber that joined late or found a gap waits for a
  snapshot. The publisher sends one periodically, and on request through a
  service on `<topic>/request_snapshot` (`std_srvs/srv/Trigger`). A snapshot
  goes to every subscriber, which is acceptable as long as requests are rare.

## Subscriber behaviour

- **Hold incomplete revisions.** Chunks are held per revision until
  `revision_chunks` distinct chunks of it have arrived. The revision is then
  applied in one step, between two frames.
- **Apply revisions in order.**
  - A patch revision r applies only on top of r - 1.
  - Revisions that arrive ahead of time wait, up to a bound.
  - When the bound is exceeded, or an incomplete revision times out, the
    display keeps showing what it has, reports the gap in its status, and
    requests a snapshot.
- **A snapshot applies whatever the subscriber holds.** Chunks it does not
  list are removed.
- **A new session drops everything.**
- **Wrong frame or attributes.** A chunk whose frame or attributes differ from
  the session's is rejected with an error status.

## Publisher

The message fixes what a subscriber can rely on. How well it works over a
link is up to the publisher. For the online map:

- **Assign chunks.** Each Gaussian belongs to the chunk of the world-aligned
  block that contains its mean. Densification and optimisation move
  Gaussians between chunks; both chunks then go out in the same revision.
- **Mark chunks dirty.** A chunk is dirty when its membership changed, or when
  a parameter moved by more than a threshold since it was last sent.
- **Spend a bandwidth budget.** Each revision sends dirty chunks within a
  budget of bytes per second, nearest to the robot or the viewer first. The
  rest wait for the next revision.
- **Refresh in the background.** Periodic snapshots use what is left of the
  budget.
- **Publish through the transport.** The publisher publishes plain chunks.
  Encoding is the transport's job, and only happens for a sub-topic someone
  subscribes to.
- **Keep SH degree 3 on the online map.** `--publish-sh-degree` below 3 costs
  more than 5 dB there (`splat_compression.md`).

## Transport

Compression is carried by a transport plugin package,
`gaussian_splatting_transport`, written after `image_transport` and
`point_cloud_transport`. `splat_compression.md` compares the codecs and
specifies two formats. Both go through one plugin, `compressed`, and its
`format` parameter picks one:

- **`int-step-zstd`, lossy, about 8 times smaller (the default).** Every
  attribute quantised to integers, colours at a fixed step, the Gaussians
  sorted in space, and zstd per stream. It is within 0.07 dB of PSNR.
- **`float32-shuffle-zstd`, lossless, about 1.2 times smaller.** It is for
  links where exact values are wanted and 17% still matters. Otherwise a
  subscriber that needs exact values takes `<topic>`.

### How it behaves

What follows was checked in Jazzy's `point_cloud_transport`
(`src/publisher.cpp`); `image_transport` behaves the same way.

- **One publisher, several topics.** The publisher creates a transport
  publisher on `<topic>` and calls `publish()` with the plain message. Each
  enabled plugin advertises its own topic:
  - `raw` publishes the plain message on `<topic>` itself;
  - `compressed` publishes the wire message on `<topic>/compressed`, in the
    format its parameter names.
- **Only what someone subscribes to is produced.** `publish()` calls a
  plugin only while its topic has subscribers, `raw` included.
  - A local display alone costs no encoding.
  - A remote display alone means nothing uncompressed is sent.
- **Choosing plugins.** The parameter `<topic>.enable_pub_plugins` lists the
  plugins to load, all of them by default.
- **Subscribers.** A subscriber names the base topic and a transport. The
  plugin decodes, and the callback receives the plain message.

### What the package contains

`point_cloud_transport` is about 4,300 lines of C++, with `PointCloud2`
written into 17 files, plus 440 lines of Python bindings. Both are under
the BSD licence, so the package can be derived from it, keeping its
copyright notices.

- **The framework, templated on the plain message type.**
  - `image_transport` and `point_cloud_transport` each fix one type.
  - This one is instantiated twice: for `GaussianSplats`, with wire message
    `CompressedGaussianSplats`, and for `GaussianSplatsChunk`, with wire
    message `CompressedGaussianSplatsChunk`.
  - The framework consists of: the publisher and subscriber, the plugin base
    classes, `SubscriberFilter` (for the tf message filter), and pluginlib
    registration.
- **Plugins.**
  - `raw`.
  - `compressed`, wrapping a ROS-free C++ library of both formats that
    tests can also use directly.
    - Its parameters are the format, the steps of `int-step-zstd`, and the
      zstd level. Changing them takes effect on the next message.
    - The subscriber side decodes whichever format a message carries.
    - A later codec is a new format value in the same plugin.
- **Python bindings.** `online_splat_map.py` and the feed-forward tools are
  Python.
  - `point_cloud_transport_py` binds the C++ publisher. Python serialises
    the message, and the binding deserialises it and publishes it through
    the plugins. That costs one extra copy of each message.
  - For chunks of a few tens of megabytes this should not matter; it is to
    be measured.
  - If it does matter, a Python publisher can publish
    `CompressedGaussianSplatsChunk` on `<topic>/compressed` itself, with a
    Python encoder. A transport subscriber cannot tell the difference, but
    the publisher then has to handle the raw topic and the
    no-subscriber case itself.
- **Humble.** Shannon's Humble has no `point_cloud_transport`, and its RViz
  has no transport display. The package depends only on rclcpp, pluginlib,
  the messages and zstd (`zstd_vendor`), so it should build on both
  distributions. To be checked with `tools/check_linux_build.sh`.

## Display

### A new display in the same plugin library

The new display is `GaussianSplattingChunkDisplay`, listed as
`GaussianSplattingChunks`. The existing `GaussianSplattingDisplay` keeps its
behaviour.

- **One message type per display.** Each display subscribes to one plain
  type, `GaussianSplats` or `GaussianSplatsChunk`. RViz's "add by topic" also
  matches displays to topics by type.
- **Both displays subscribe through the transport.**
  - They no longer derive from `rviz_common::MessageFilterDisplay<T>`, which
    subscribes directly.
  - They follow Jazzy RViz's `PointCloud2TransportDisplay<T>`
    (`point_cloud_transport_display.hpp`). It derives from
    `_RosTopicDisplay`, subscribes through the transport's
    `SubscriberFilter`, and feeds the tf filter from it.
  - The user picks `<topic>` or `<topic>/compressed` as the topic. The
    display splits the transport off the last name component, as RViz's
    `getPointCloud2TransportFromTopic` does. RViz lists the known transport
    names in code (`draco`, `zlib`, `zstd`, ...), and this display does the
    same with `compressed`.
  - Humble's RViz has no such template, so the plugin carries its own,
    derived from Jazzy's (RViz is BSD-licensed too).
- **The chunk display's logic is its own.** It holds sessions, revisions,
  pending chunks and snapshot requests. Chunks reach it already decoded by
  the transport. The existing display just replaces everything with each
  message.
- **RViz has the same split.** `PointCloudDisplay` and `PointCloud2Display`
  are separate displays sharing `PointCloudCommon`.
  - The Map display is the other pattern: one display subscribes to
    `OccupancyGrid` and to `OccupancyGridUpdate` on `<topic>_updates`.
  - That fits because a map update is meaningless without the full grid from
    the main topic. Chunks carry the whole map themselves, snapshots
    included.

### A shared renderer, extracted first

Everything below the message handling moves out of
`gaussian_splatting_display.cpp` (about 2,400 lines) into a class that both
displays use. That covers:

- rendering properties;
- GPU buffers;
- Metal and OpenGL view preparation;
- sorting;
- drawing;
- the CPU fallback.

Its interface is: replace chunk (id, primitives), remove chunk (id), clear.

- **Buffers by capacity, with ranges per chunk.** Buffers are allocated by
  capacity, and each chunk owns a range in them.
  - Capacity grows with headroom (about 1.25x) when a chunk does not fit.
  - It shrinks after the content has stayed below half of it for a while.
- **Preparation runs on the live count, not the capacity.** The view
  preparation cores now derive their tile count and dispatch sizes from one
  `count_`. That splits into the buffer size and the live count, so slack is
  never culled, sorted or drawn. Slack matters most on back ends that draw
  every instance (`drawsEveryInstance()`).
- **Sorting covers every chunk together.** It runs over the live primitives
  of all chunks, as it does now over one message.
- **The existing display is the one-chunk case.** Each `GaussianSplats`
  message replaces chunk 0. With capacity-based buffers it stops reallocating
  when the count changes, so the online map published locally benefits too.
  A feed-forward model whose count is constant takes the same path as today.

The extraction comes first and stands on its own. Before the new display is
built on it, it has to leave the existing display's behaviour and frame times
unchanged:

- Metal on macOS;
- both Ogre builds on Shannon (`tools/check_linux_build.sh`);
- the GL verifier.

### The shared renderer as built

`SplatRenderer` (`splat_renderer.hpp`) holds everything that was below
`processMessage()`. `GaussianSplattingDisplay` keeps the subscription, the
frame transform and the message timing, and replaces chunk 0 with each
message.

- **Layout.** `ChunkLayout` packs every chunk's primitives into
  `[0, count)`.
  - A chunk is appended at the end.
  - Removing one fills each gap from the end of the buffers. Each fill is
    one copy whose source and destination never overlap, so the GPU
    backends do it in place: `glCopyBufferSubData` on OpenGL, a copy in
    shared memory on Metal.
  - A chunk can therefore end up in several ranges. Replacing it with the
    same count writes over those ranges; replacing it with a different count
    removes it and appends it again.
  - With one chunk, removing it moves nothing, so the existing display never
    moves data.
- **Capacity.**
  - The first content is allocated exactly, so a stream of constant size
    uses no more memory than before.
  - Outgrowing the buffers grows them to 1.25x what is needed, keeping the
    content.
  - After 10 s below half the capacity, the next replace shrinks it to fit.
- **Backends.** `GpuViewPreparation` gained `uploadRange`, `moveRange`,
  `setCount` and `resize`. Both cores size their buffers by capacity and
  dispatch over the live count.
  - On OpenGL, the first preparation clears instance slots up to the
    capacity, so on stock Ogre, which draws every instance, slack is never
    drawn stale.
- **CPU fallback.** It now copies the harmonics into its own packed arrays
  instead of pointing into the message. That costs a copy per message on the
  fallback path only.

Checks:

- `test_chunk_layout`: 20,000 random replaces and removes against a model of
  the data.
- Both GPU verifiers gained a case with spare capacity. The scene arrives in
  two ranges, one parked past the count and moved into place. The buffers
  then grow keeping it, and the count drops below what they hold. It matches
  the CPU reference exactly on Metal (M3) and OpenGL (RTX 4090, stock-Ogre
  build).
- `tools/check_linux_build.sh --verify` builds against both Ogres.

Mac (M3, Metal), `GSPLAT_TIMING_LOG`, processing and drawn medians, before
and after:

| Stream | processing ms | drawn ms |
|---|---|---|
| 2x256x256 at 25 Hz | 1.61 → 1.60 | 43 → 39 |
| 6x256x448 at 5 Hz | 5.31 → 5.27 | 125 → 124 |
| 6x256x448 at 5 Hz, `--vary-count 0.02` | 13.1 → 5.3 | 125 → 124 |

Frame times in a GUI RViz on Shannon were not measured.

### RViz defaults the chunk display has to change

Checked in rviz 14.1.19 (Jazzy):

- **Subscription depth.** `RosTopicDisplay` subscribes with QoS depth 5, keep
  last.
  - RViz takes messages once a frame: `VisualizationManager::onUpdate` calls
    `executor_->spin_some(10 ms)` on the main thread.
  - A burst of more than five chunks between two frames therefore loses
    chunks in the reader's history.
  - The chunk display defaults to KEEP_ALL, or to a depth well above the
    largest revision.
- **tf filter queue.** The tf filter's queue ("Filter size" in
  `MessageFilterDisplay`) defaults to 10. It is raised to match, in the
  transport display's own filter.
- **Spreading the work.** Up to 10 ms of messages are taken per frame. A
  snapshot of hundreds of chunks is therefore deserialised over several
  frames rather than in one stall. The upload of a committed revision should
  be spread the same way.
- **Disabling clears the data.** The base class's `onDisable` unsubscribes and
  resets, which clears the display, so re-enabling shows nothing until the
  data arrives again.
  - For a whole-map message this is the black screen seen on Shannon with
    latched multi-hundred-megabyte maps.
  - For chunks it means waiting for a snapshot.
  - Keeping the data while disabled is worth doing in both displays.

## Order of work

1. **Measure.** Time what reallocating on a count change costs now, with
   `tools/stream_synthetic_splats.py` alternating counts. Done: see
   [Same machine](#same-machine).
2. **Extract the shared renderer** with capacity-based buffers. Check the
   existing display on Metal and both Ogre builds. Done: see
   [The shared renderer as built](#the-shared-renderer-as-built).
3. **Freeze the messages and the codec.**
   - Add `GaussianSplatsChunk.msg`, `CompressedGaussianSplats.msg` and
     `CompressedGaussianSplatsChunk.msg`.
   - Write the `int-step-zstd` and `float32-shuffle-zstd` codecs as a C++
     library, tested against the Python reference.
4. **Write `gaussian_splatting_transport`.**
   - Derive the framework from `point_cloud_transport`, templated on the
     plain type.
   - Add the `raw` and `compressed` plugins and the Python bindings.
   - Make the existing display subscribe through it. Check it on Jazzy and
     Humble.
5. **Publish chunks.** Give `online_splat_map.py` a chunked publisher with
   dirty tracking and a budget, publishing through the transport.
6. **Build the chunk display.**
7. **Measure across a real link.** Wired and Wi-Fi: time to the first full
   map, update latency, frame-time hitches, and the codec's time at both
   ends.
