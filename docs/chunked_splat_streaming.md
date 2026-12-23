# Streaming a splat map across a network

Status: in progress. The shared renderer, the messages, the codec, the
transport, the chunked publisher and the chunk display are implemented (steps
2 to 6 of the [order of work](#order-of-work)). Measuring across a real link
(step 7) is partly done: see [Across a real link](#across-a-real-link).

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

A revision goes out in one or more messages, each holding as many chunks as
fit in a few megabytes. The alternatives considered were:

- one message holding every chunk of a revision;
- one message per chunk;
- one message holding a single `GaussianSplats` and a table of chunk ids and
  counts.

A whole revision in one message is atomic, but its size grows with the
update, which across a network is exactly what has to be bounded: a snapshot
of a 2 M-Gaussian map would be one 472 MB message. One message per chunk
bounds the size, but pays a message's fixed cost for every chunk, and an
online map's update is often many small dirty chunks. Bundling chunks up to a
byte budget gets both:

- a message stays at a few megabytes;
- a lost or retransmitted fragment costs at most one message's chunks;
- small chunks share a message, and a small revision fits in one, which is
  then atomic with nothing to assemble;
- the display's work spreads over frames as the messages arrive.

A table over one `GaussianSplats` would give every chunk the same header, so
a chunk could never have a frame of its own.

`gaussian_splatting_msgs/msg/GaussianSplatsChunks.msg`:

```
# One or more chunks of a Gaussian splat map streamed in chunks. A chunk is a
# set of primitives that is always replaced or removed as a whole; what it
# covers (a spatial block, a keyframe) is the publisher's choice, and its id is
# opaque to subscribers. A publisher keeps each message to a few megabytes.
#
# Chunks are grouped into revisions, which may span several messages. A
# subscriber applies a revision only once it holds all of its chunks, so that
# a Gaussian that moved from one chunk to another is never shown twice or not
# at all. The design is in docs/chunked_splat_streaming.md.

# header.stamp is the time of the map state this revision brings the map to,
# the same in every message of the revision. header.frame_id is the map's
# frame. Both describe the message as a whole; the snapshot of an empty map
# has only these.
std_msgs/Header header

# A new value whenever the publisher starts a map afresh. A subscriber drops
# everything it holds for another session.
uint64 session

# The revision these chunks belong to. Revisions of a session, snapshots
# included, are numbered 1, 2, 3, ...; revision r is applied to the map at
# revision r - 1.
uint64 revision

# How many chunk ids, replaced and removed, the revision has across all of its
# messages. Each id appears at most once in a revision. Only the snapshot of
# an empty map has none: it is a single message with no chunks.
uint32 revision_chunks

# True when this revision is a snapshot: the chunks it replaces are the whole
# map, and every chunk it does not list is removed when it is applied. A
# snapshot applies whatever revision the subscriber holds, which is how a late
# or lagging subscriber catches up.
bool snapshot

# Chunks added or replaced: chunks[i] is the chunk with id ids[i], with the
# conventions of GaussianSplats. Each chunk's header gives the frame its
# primitives are expressed in and the time of its content, which may be
# earlier than the revision's. type, rasterize_mode, eps2d, sh_degree,
# color_encoding, reference_white_nits and color_primaries must be the same
# for every chunk of a session.
uint64[] ids
GaussianSplats[] chunks

# Chunks removed.
uint64[] removed_ids
```

Across a network the chunks travel through the `compressed` plugin of
`gaussian_splatting_transport` (see [Transport](#transport)). A transport
carries one message type whole, so the chunks have their own wire message,
`gaussian_splatting_msgs/msg/CompressedGaussianSplatsChunks.msg`:

```
# GaussianSplatsChunks as gaussian_splatting_transport's compressed plugin
# sends it on <topic>/compressed. The fields have GaussianSplatsChunks'
# meaning; each chunk is encoded on its own.

std_msgs/Header header
uint64 session
uint64 revision
uint32 revision_chunks
bool snapshot
uint64[] ids
CompressedGaussianSplats[] chunks
uint64[] removed_ids
```

Notes on the messages:

- **Name.** It follows the existing `GaussianSplats`. "Delta" was avoided
  because the message is not a delta of individual Gaussians. The array is
  named for what its elements are, `chunks`, not for their type. The wire
  message takes the `Compressed` prefix, as `sensor_msgs/CompressedImage`
  does.
- **Why the chunks are `GaussianSplats`.**
  - The field conventions (linear scales, ROS quaternion order, harmonic
    layout) are already specified there, and the display's parsing can be
    reused.
  - Compression belongs to the transport, so the message the publisher and
    the display handle stays plain.
  - Each chunk carries its own header, a few dozen bytes. That is what lets
    a chunk have a frame of its own later (see below).
- **A header at both levels, each describing its own level.**
  - The message's header describes the whole message: the time of the map
    state the revision brings the map to, and the map's frame. The snapshot
    of an empty map, which has no chunks, still says when and in which frame
    the map became empty. Tools that read a top-level `header`, such as
    `ros2 topic delay`, work.
  - A chunk's header describes its primitives, as any `GaussianSplats`
    header does: their frame, and the time of their content. A chunk resent
    unchanged in a background snapshot can keep the time it was made, while
    the message carries the snapshot's.
  - The two are not required to agree. `nav_msgs/Path` also has a header at
    both levels but says nothing of what each means, and RViz's Path display
    reads only the top-level one. Here each has its own meaning, so neither
    is redundant.
  - What a display cannot handle is the display's limitation, not the
    message's: the first chunk display draws every chunk in one frame (see
    [Display](#display)). Writing that into the message would make chunks
    with frames of their own a change to a frozen rule.
  - The chunk display takes no tf filter (see [Display](#display)).
- **Parallel arrays.** `chunks[i]` is the chunk with id `ids[i]`, as
  `sensor_msgs/JointState` pairs `name[i]` with `position[i]`. Removed chunks
  are listed in `removed_ids`, so they need no empty placeholder.
- **`revision_chunks` counts chunk ids, not messages,** so that a subscriber
  can count however the publisher bundled them. The snapshot of an empty map
  has none: it is one message with no chunks.
- **Each chunk is encoded on its own.** Its colour ranges and position origin
  are therefore local to it.
- **Why it does not add fields to `GaussianSplats` instead.** That would change
  its type hash, so recorded bags and existing publishers, such as the
  feed-forward tools, would no longer match.
- **Chunk size.** What has to stay at a few megabytes is the message on the
  link, which the publisher bounds by how many chunks it bundles. A chunk of
  50,000 to 100,000 Gaussians at SH degree 3 is:
  - 1.4 to 3 MB encoded as `int-step-zstd`; a chunk encoded on its own is
    no larger per Gaussian than the whole map
    ([The C++ codec](splat_compression.md#the-c-codec));
  - 12 to 24 MB uncompressed, on the base topic, which only a subscriber on
    the same machine takes.
- **Snapshots are revisions too.** A snapshot of a 2 M-Gaussian map is tens
  of messages, about 58 MB in all on `<topic>/compressed`. That is the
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
  and sorting. The message allows it already (each chunk's
  `header.frame_id`); the first display does not (see
  [Display](#display)).

## Topics and QoS

- **One topic carries every chunk: reliable, volatile.**
  - Its history must hold a whole revision, so either KEEP_ALL, or KEEP_LAST
    with a depth at least the most messages a revision takes.
  - Through the transport, "one topic" is one topic per plugin: `<topic>`
    with `GaussianSplatsChunks`, and `<topic>/compressed` with
    `CompressedGaussianSplatsChunks`. Both are advertised with the QoS above.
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
  `revision_chunks` distinct chunk ids of it, replaced and removed, have
  arrived. A revision with `revision_chunks` 0 is complete with its one
  message. The revision is then applied in one step, between two frames.
- **Apply revisions in order.**
  - A patch revision r applies only on top of r - 1.
  - Revisions that arrive ahead of time wait, up to a bound.
  - When the bound is exceeded, or an incomplete revision times out, the
    display keeps showing what it has, reports the gap in its status, and
    requests a snapshot.
- **A snapshot applies whatever the subscriber holds.** Chunks it does not
  list are removed.
- **A new session drops everything.**
- **Wrong attributes.** A chunk whose `type`, `rasterize_mode`, `eps2d`,
  `sh_degree`, `color_encoding`, `reference_white_nits` or `color_primaries`
  differs from the session's is rejected with an error status.
- **Malformed messages.** A message whose `ids` and `chunks` differ in
  length, or that repeats an id of its revision, is rejected the same way.

## Publisher

The message fixes what a subscriber can rely on. How well it works over a
link is up to the publisher. For the online map, in `gaussian_splatting_transport.chunks`
(`ChunkPlanner` and `ChunkedSplatPublisher`), used by
`tools/online_splat_map.py --publish-chunks`:

- **Chunks are the leaves of an octree.** A chunk is a world-aligned cube,
  from `--chunk-size` (a sixteenth of the scene scale by default) up to 2^6
  times that. A leaf holding more than `--chunk-capacity` Gaussians (65,536)
  is split into its eight children, and eight leaves holding together less
  than a quarter of it are merged into their parent.
  - A fixed grid does not fit a real map. The Garden map of the online map
    (2.04 M Gaussians) reaches 85 units from the centre at a scene scale of
    4.94, with half its Gaussians within 9.8. Cubes of a quarter of the scene
    scale gave 9,705 chunks, the median holding 12 Gaussians and the largest
    27,895; cubes of 5 units still gave 610, the largest holding 210,769.
    The octree gave 173 leaves, the largest holding 62,711.
  - A Gaussian stays in the chunk it was last sent in until it strays out of
    its cube by more than 10% of the cube's side, so that the ones on a
    boundary do not change chunk at every step.
- **Gaussians are told apart by an id.** The online map keeps an int64 id
  per Gaussian as one of its parameters' tags, which densification copies
  to the Gaussians it splits or clones; the publisher gives those a fresh
  one. Matching ids against what was last sent shows each chunk's new, gone,
  moved and changed Gaussians.
- **A chunk is dirty** when its membership changed, or when any Gaussian
  changed by more than a tolerance since it was sent: its position by 0.1 of
  its own largest standard deviation, a scale by 5%, its orientation by 2°,
  its opacity by 0.02, or a coefficient by 0.07 (2% of full brightness in
  the DC term). An optimising map is dirty almost everywhere: without a
  budget, three quarters of the chunks went out in every revision.
- **A move happens only in a revision that sends both chunks.** Until then
  the Gaussian stays in the chunk it was sent in, and goes out with that one,
  at its new position, if it is resent. No Gaussian is ever held twice or
  not at all, and each chunk is chosen on its own merits.
  - The first design sent both chunks of a move in the same revision,
    whatever the budget. On the online map, optimisation moves Gaussians
    across boundaries all the time, and the moves linked nearly every chunk
    into one group: revisions of 55 MB came every 10 s instead of 5 MB
    every second.
  - The chunks a chosen chunk's moves lead to or come from are added while
    they fit. The revision's first chunk takes them even over the budget, so
    that a move waits at most until one of its chunks comes first.
- **Spend a bandwidth budget.** `--publish-budget` is in bytes per second as
  sent: the compressed size (about an eighth of the plain one with
  `int-step-zstd`) while `<topic>/compressed` has subscribers, the plain size
  otherwise. Each revision takes the dirty chunks in order of the Gaussians
  that changed, times one plus the revisions they have waited, over one plus
  their distance from the newest frame in smallest-chunk sides, until it
  holds `--publish-every` seconds' worth. The messages then go out paced to
  the budget, and the next revision is planned only once they have.
- **Bundle chunks.** Chunks go into a message until it would exceed
  `--message-size` (4 MB as sent); a larger chunk goes alone.
- **Snapshots** go out every `--snapshot-every` seconds (60), on request
  through `<topic>/request_snapshot`, and when the first subscriber appears:
  nothing is planned while there is none. A snapshot is paced like any other
  revision, so the patches after it wait for it.
- **Publish through the transport.** The publisher publishes plain chunks.
  Encoding is the transport's job, and only happens for a sub-topic someone
  subscribes to. The planner runs on the training GPU on a copy of the
  map, so only the chosen chunks are copied to the host.
- **Keep SH degree 3 on the online map.** `--publish-sh-degree` below 3 costs
  more than 5 dB there (`splat_compression.md`).

### Measured on the online map

Garden, ReSplat initialisation, 161 frames at 2 per second, 20 s after the
last, capped at 2 M Gaussians, on Shannon (RTX 4090), with one revision a
second and the probe (`python3 -m gaussian_splatting_transport.chunks`) subscribed to
`<topic>/compressed` on the same machine:

| | Steps in 100 s | Final PSNR |
| --- | --- | --- |
| Not published | 7,367 | 24.82 dB |
| Chunks, 5 MB/s | 7,050 | 24.80 dB |
| Chunks, no budget | 6,485 | 24.76 dB |
| Chunks, no budget, fixed grid, raw and compressed probes | 5,642 | 24.60 dB |

- With the 5 MB/s budget, revisions came about once a second with about ten
  chunks each, and the estimate held at 3 to 5 MB/s. Planning took 40 to
  220 ms of the publisher's thread, building a revision's messages 10 ms,
  and publishing them 60 ms. A snapshot (177 chunks, 17 messages) took
  0.2 s to build and 0.7 s to publish.
- Once the map stopped changing (`--hold`), the probe held exactly the final
  map's 2,002,610 Gaussians.
- Without a budget, about 155 of the 167 chunks went out in every revision,
  about 45 MB/s compressed. A revision took 0.15 s to plan, 0.17 s to build
  and 0.8 s to publish, mostly the transport encoding it in Python's
  thread, and training lost 12% of its steps. The probe ended holding the
  final map's 2,021,621 Gaussians.
- The first design, with a fixed grid of 9,300 chunks and both raw and
  compressed probes, lost 23%: building 7,000 chunk messages a revision took
  0.4 s.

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
    `CompressedGaussianSplats`, and for `GaussianSplatsChunks`, with wire
    message `CompressedGaussianSplatsChunks`.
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
- **Python.** `online_splat_map.py` and the feed-forward tools are Python.
  - `point_cloud_transport_py` binds the C++ publisher. Python serialises
    the message, and the binding deserialises it and publishes it through
    the plugins, from a hidden C++ node with an executor thread of its own.
  - This package does it the other way: see
    [The transport as built](#the-transport-as-built).
- **Humble.** Shannon's Humble has no `point_cloud_transport`, and its RViz
  has no transport display. The package depends only on rclcpp, pluginlib,
  message_filters, the messages and the codec, and builds on both
  distributions.

### The transport as built

- **Libraries.**
  - The framework and both plugins are compiled into
    `libgaussian_splatting_transport`. The plugin library holds only the
    pluginlib exports, so a program that links the framework can use `raw`
    and `compressed` without pluginlib finding anything.
  - A static registry, seeded with both subscribers for both types, is
    asked before pluginlib. It is what a static build (the iPad) would use.
  - Plugins are named `gaussian_splatting_transport/raw_pub`,
    `.../compressed_sub` and so on, the same names for both message types:
    pluginlib tells them apart by base class.
  - Tools: the component `republish` (from one transport to all of them, for
    either type) and `list_transports`.
- **Remapping.** The publisher and the subscriber resolve the base topic,
  remappings included, before a plugin adds its suffix. `-r splats:=/robot/map`
  therefore also moves `splats/compressed` to `/robot/map/compressed`.
  `point_cloud_transport` hands plugins the unresolved name, so a remapping of
  the base topic does not reach its sub-topics.
- **Parameters** belong to the resolved topic: its name relative to the node's
  namespace, with dots for slashes.
  - `<topic>.enable_pub_plugins` lists the plugins to load, as
    `gaussian_splatting_transport/compressed` or just `compressed`; all of
    them by default.
  - The `compressed` publisher's parameters are under
    `<topic>.compressed.`, and are read on every message:

    | Parameter | Default | |
    | --- | --- | --- |
    | `format` | `int-step-zstd` | or `float32-shuffle-zstd` |
    | `int_step.position_bits` | 12 | 0 to 30 |
    | `int_step.rotation_bits` | 6 | 1 to 9 |
    | `int_step.dc_step` | 1/64 | |
    | `int_step.sh_step` | 1/32 | |
    | `int_step.zstd_level` | 3 | |
    | `float32_shuffle.zstd_level` | 1 | |

  - A value the codec would refuse is refused when it is set: the check runs
    the codec's own validation on an empty message. Without it, a bad
    setting would only show as an error on every message after it.
- **Errors** are exceptions (`TransportLoadException`, `CompressionError`,
  the codec's `CodecError`). A plugin that fails to encode or decode logs the
  error and drops that message.
- **Python is rclpy, not a binding of the C++ publisher.**
  `gaussian_splatting_transport.Publisher` and `Subscriber` create the same
  topics and declare the same parameters as the C++ classes, with rclpy
  publishers and subscriptions in the caller's node. Only the codec is C++,
  through a pybind11 module working on `array.array`: one copy each way, with
  the GIL released while it encodes or decodes. rclpy assigns an
  `array.array` of the right type in one copy, where a list or a NumPy array
  is copied element by element.
  - The tests send Python to Python, and Python to C++ and back through
    `republish`, both formats.
  - `tools/stream_synthetic_splats.py` publishes through it (`--format`), and
    its probe subscribes through it (`--transport`). On the Mac,
    `publish()` takes about 10 ms for 32,768 to 73,728 Gaussians at SH 3 with
    a `compressed` subscriber, encoding included, and 0.1 ms with none.
- **The existing display subscribes through the transport.**
  - It derives from `TransportMessageFilterDisplay<GaussianSplats>`, adapted
    from `rviz_common::MessageFilterDisplay`. Unlike Jazzy's
    `PointCloud2TransportDisplay`, it keeps the tf filter, as
    `MessageFilterDisplay` has one.
  - A topic `<t>/compressed` is base `<t>` with transport `compressed`.
  - `plugins_description.xml` lists both message types, so "add by topic"
    offers the display for either topic.
  - The iPad build has no zstd yet, so there the display still derives from
    `MessageFilterDisplay` and subscribes to the plain topic only. Adding zstd,
    the codec and the transport to its build scripts would remove the
    difference.
- **Checked** on Jazzy (macOS): the tests, and RViz drawing the synthetic
  stream through either topic. On Humble (Shannon), through
  `tools/check_linux_build.sh`, which now builds the package with both Ogres
  and runs its C++ and Python tests on the loopback interface. Humble names
  the parameter-callback type differently from Jazzy, so the code spells the
  signature out.

## Display

### A new display in the same plugin library

The new display is `GaussianSplattingChunkDisplay`, listed as
`GaussianSplattingChunks`. The existing `GaussianSplattingDisplay` keeps its
behaviour.

- **One message type per display.** Each display subscribes to one plain
  type, `GaussianSplats` or `GaussianSplatsChunks`. RViz's "add by topic" also
  matches displays to topics by type.
- **Both displays subscribe through the transport.**
  - They no longer derive from `rviz_common::MessageFilterDisplay<T>`, which
    subscribes directly.
  - They follow Jazzy RViz's `PointCloud2TransportDisplay<T>`
    (`point_cloud_transport_display.hpp`). It derives from
    `_RosTopicDisplay`, subscribes through the transport's
    `SubscriberFilter`, and feeds the tf filter from it.
  - The chunk display takes no tf filter. A tf filter holds back each
    message until its frame can be transformed, and drops it when its queue
    fills or the wait times out; a dropped message would leave its revision
    incomplete. The chunk display keeps every chunk it receives and looks up
    the transform of the chunks' frame when it draws, as
    `MarkerArrayDisplay` looks up each marker's.
  - The first chunk display draws every chunk in one frame: the renderer has
    one pose for its whole content. A chunk in another frame than the
    others is not drawn, and the display says so in its status.
  - Which time to look the transform up at is the display's choice. A
    chunk's stamp can be older than tf's buffer (10 s by default), so for a
    map frame, which barely moves, the latest transform is the one to use.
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
  - A burst of more than five messages between two frames therefore loses
    messages in the reader's history.
  - The chunk display defaults to KEEP_ALL, or to a depth well above the
    largest revision.
- **tf filter queue.** The tf filter's queue ("Filter size" in
  `MessageFilterDisplay`) defaults to 10. Only the existing display has one;
  the chunk display has none (see above).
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

### The chunk display as built

`GaussianSplattingChunkDisplay` (`gaussian_splatting_chunk_display.hpp`),
listed as `GaussianSplattingChunks`, is built wherever the transport is, so
not yet on iPadOS.

- **Subscription.** It derives from `_RosTopicDisplay` and subscribes through
  the transport's `Subscriber` directly, with no tf filter. The topic is
  `<topic>` or `<topic>/compressed`, split as the other display splits it.
  The QoS defaults to keep all, reliable, volatile, and the property shows
  it.
- **Assembly.** `ChunkAssembler` (`chunk_assembler.hpp`) holds no ROS state
  and takes the time from its caller, so `test_chunk_assembler` checks it on
  its own, with the cases `tools/test_splat_chunks.py` checks the Python
  reference with.
  - It keeps the ids of the chunks held, not the chunks: the renderer has
    them. A completed revision comes out as ids to remove and chunks to
    replace, a snapshot's removals included.
  - Chunks wait as the messages they arrived in, so nothing is copied before
    it is applied.
  - At most 8 revisions wait ahead; past that the oldest go and a snapshot is
    needed. An incomplete revision that gains nothing for 10 s also makes one
    needed.
  - A chunk that cannot be shown becomes a removal of its id, so its revision
    still completes and the map stays consistent: wrong attributes (an error
    status) or another frame than the map's (a warning). The map's frame is
    the first message's of the session.
- **Snapshots.** While one is needed and none is arriving, the display asks on
  `<topic>/request_snapshot`, 1 s after it found the need and then every 5 s.
  The delay leaves room for the snapshot a publisher sends by itself when its
  first subscriber appears.
- **Applying.** A revision is applied between two frames, inside
  `beginChanges()` and `commitChanges()` on the renderer. These defer what
  follows each chunk (the count prepared, the CPU path's data texture, the
  bounds) to the end, so a snapshot of a hundred chunks pays for them once.
  Because a GPU backend's resize keeps only the primitives up to its count,
  the renderer brings the count up to date before it resizes. The upload is
  not spread over frames, as "Spreading the work" above suggested: a snapshot
  of 2 million Gaussians is applied in about 20 ms on the M3 (below).
- **Pose.** Each frame looks up the latest transform of the map's frame.
- **Disabling** keeps the map; the renderer draws nothing while its display is
  disabled. Messages published meanwhile are missed, so enabling again asks
  for a snapshot. `GaussianSplattingDisplay` keeps its scene while disabled
  too.
- **Statuses.** "Map" gives the splats, chunks, session and revision, and
  how long after subscribing the first map came. "Revision timing" gives
  means over 5 s, and `GSPLAT_CHUNK_TIMING_LOG` names a CSV file that gets a
  row per revision. "Snapshot" says why one is needed and whether it was
  asked for. "Chunks" and "Frame" count what was rejected in the session.

`tools/stream_synthetic_map.py` grows and refines a synthetic map and
publishes it with `ChunkedSplatPublisher`, to try a subscriber without a
model.

Checked on the Mac (M3, Metal), with the synthetic map growing to 2,000,000
Gaussians at degree 1 through `/splat_map/compressed` on one machine:

| | median | 95th percentile | max |
| --- | ---: | ---: | ---: |
| Applying a patch revision | 3.2 ms | 11.2 ms | 20.3 ms |
| Header stamp to drawn, patches | 106 ms | 180 ms | 3,163 ms |

- Each snapshot of the full map, 97 chunks in 6 messages, was applied in 16
  to 21 ms. Replacing a chunk with as many primitives writes over its ranges,
  so a snapshot of an unchanged map moves nothing.
- The 3 s outlier came while planning on the CPU at 2 million rows took
  seconds. `ChunkedSplatPublisher` stamps a revision after planning it, when
  it builds the messages, so the planning itself is not in the figure; what
  held those messages back was not pinned down.
- Started after the publisher, the display asked for a snapshot after 1 s and
  took the patches after it in order. A publisher restarted under it (a new
  session) replaced the map.
- With CPU preparation (`GSPLAT_DISABLE_GPU_PREPARATION=1`) and pruning
  that removed chunks, patches were applied in 10 ms median, 17 ms at most,
  at 600,000 Gaussians.
- The Python reference subscriber's compressed subscription once stopped
  receiving after four messages, with nothing logged at either end. It did
  not happen again in three runs, and a plain subscription to the compressed
  topic received every message; the cause is not known.

On Shannon (RTX 4090, Humble, the patched-Ogre build, OpenGL GPU
preparation), with the synthetic map at 1,000,000 Gaussians:

- The first map came 0.17 s after subscribing. Patches were applied in 2 to
  8 ms, and drawn about 100 ms after their stamp.
- Disabling hid the map. Enabling again showed it at once, before any
  message, and the publisher's snapshot (38 chunks) was applied in 30 ms;
  the revision missed meanwhile was skipped.
- RViz's Reset cleared the map, and the snapshot the display asked for (45
  chunks, into buffers allocated afresh) was applied in 57 ms.
- Both Ogre builds compile, and `test_chunk_assembler` passes there
  (`tools/check_linux_build.sh` now runs the plug-in's tests).

## Across a real link

Measured on 2026-12-03 and 04. The publisher was Shannon (i9-14900KF, RTX
4090, Humble) running `tools/stream_synthetic_map.py --sh-degree 3 --device
cuda`: 20,000 Gaussians added a second up to 2,000,000, refining and pruning
around the camera, a revision a second and a snapshot every 60 s. The viewer
was RViz on the Mac (MacBook Air M3, Jazzy, Metal) with a
`GaussianSplattingChunks` display and `GSPLAT_CHUNK_TIMING_LOG`, started once
the map held about 1,000,000 Gaussians (about 550,000 for the shorter runs).
The publisher's calls were timed by wrapping the transport's Python
`Publisher.publish` and `compress`, the bytes each machine put on or took off
the interface were sampled twice a second, and the clocks' offset was
measured over DDS, NTP-style, and taken out of the stamp-based figures.

What the figures include:

- **Stamp to drawn** runs from when the publisher built the revision's
  messages, after planning it (30 to 300 ms on the GPU here), to the first
  frame drawn with it applied.
- **Longest frame** is the longest interval between two of the display's
  `update()` calls since the revision before. RViz calls it at 30 Hz, so 33 ms
  is a frame on time and 66 ms is one frame missed.
- **Synthetic load.** The synthetic map changes far more than a real one: a
  revision replaces 10 to 20 whole chunks, so about 6 MB/s compressed (50 MB/s
  raw) is generated against the 4.7 MB/s raw of new Gaussians.

### The codec at both ends

The messages of a snapshot of the synthetic map at 1,000,000 Gaussians,
degree 3: 236 MB raw in 30 messages of about 8 MB.

| | `int-step-zstd`: encode | decode | `float32-shuffle-zstd`: encode | decode |
| --- | ---: | ---: | ---: | ---: |
| Mac (M3) | 0.33 s, 725 MB/s | 0.11 s, 2,060 MB/s | 0.18 s, 1,330 MB/s | 0.10 s, 2,370 MB/s |
| Shannon | 0.34 s, 700 MB/s | 0.09 s, 2,700 MB/s | 0.22 s, 1,050 MB/s | 0.10 s, 2,250 MB/s |

`int-step-zstd` made it 31 MB (7.6 times smaller), `float32-shuffle-zstd`
198 MB (1.2 times). While streaming, the publisher spent 39 ms median
encoding each message (about 25 MB raw, since the publisher sizes messages
by their compressed estimate), 6 s in 90 s, on its own thread. Decoding the
same message on the Mac takes about 12 ms, on RViz's main thread (see
[Frame time](#frame-time)).

### Lab network, Shannon wired to the Mac's Wi-Fi

Shannon on 1 GbE, the Mac on Wi-Fi 6 (160 MHz) through the same access point,
Fast DDS over UDP unicast, writers as `rmw_fastrtps` makes them
(synchronous, unpaced), compressed, no budget:

- The first map (1,027,145 Gaussians, 32 MB in 10 messages) came **70 s**
  after subscribing, although the publisher had sent it in under a second.
  The next revision was complete 82 s after its stamp; the run ended there.
- The Mac's Wi-Fi took in 2.8 GB in 92 s, 33 MB/s, to deliver about 45 MB.
  Shannon writes each 4 MB message at gigabit rate in 64 KB datagrams, which
  the access point can forward only at the radio's rate. Datagrams are
  dropped, a datagram lost is a sample incomplete, and reliability resends it
  as fast again. Each `publish()` blocked for 0.8 s, and ssh to Shannon over
  the same Wi-Fi dropped.

So **over Wi-Fi the writer has to be paced below the link's rate**, by a
flow controller (as `tools/fastdds_large_sample.xml` does, at 80 MB/s, too
fast for this link). Paced runs on this network are still to do: the Mac had
left it before they ran.

Shannon's Wi-Fi adapter could not be measured as a sender: it shares a subnet
with the wired interface, and without policy routing, which needs root, the
kernel sends from either address through the wired one.

### Through Tailscale

The Mac on another network, reaching Shannon through a direct WireGuard
tunnel: 11 ms round trip, about 33 MB/s for a TCP stream. Shannon is shared
into the Mac's tailnet, and a shared machine cannot open connections to the
devices it is shared with, so UDP discovery from Shannon was dropped. Fast
DDS's TCPv4 transport works: Shannon listens, the Mac connects, and
everything flows over that connection (between Humble's Fast DDS 2.6 and
Jazzy's too). A flow controller needs an asynchronous writer, which
`rmw_fastrtps` only leaves alone with `RMW_FASTRTPS_PUBLICATION_MODE=AUTO`;
otherwise it makes every writer synchronous and creating the publisher fails.

Pacing, compressed, no budget, the map at about 550,000 Gaussians when RViz
subscribed:

| Writer | First map | Patches, stamp to drawn: median / 95th pct | Sent / payload | Longest `publish()` |
| --- | ---: | ---: | ---: | ---: |
| Unpaced | 1.78 s | 810 / 1,288 ms | 1.7 | 2,770 ms |
| Paced, 30 MB/s | 1.20 s | 623 / 895 ms | 1.0 | 119 ms |
| Paced, 20 MB/s | 1.56 s | 706 / 1,525 ms | 1.0 | 736 ms |
| Paced, 10 MB/s | 3.13 s | 4,404 / 5,656 ms | 0.9 | 51 ms |

Even over TCP, an unpaced writer put two thirds more bytes on the wire than
its payload and stalled the publisher for seconds; paced at 30 MB/s, just
under the tunnel's rate, nothing was resent. At 10 MB/s the generated 6 MB/s plus overhead did not
fit, and the patches queued.

Paced at 30 MB/s, the map at about 1,000,000 Gaussians when RViz subscribed:

| Transport, budget | First map | Patches, stamp to drawn: median / 95th pct / max | Link, median |
| --- | ---: | ---: | ---: |
| Compressed, none | 3.50 s | 526 / 956 / 2,910 ms | 5.3 MB/s |
| Compressed, 5 MB/s | 7.02 s | 416 / 708 / 1,983 ms | 3.7 MB/s |
| Raw, none | 12.93 s | 23,191 / 33,502 / 33,502 ms | 23.8 MB/s |
| Raw, 5 MB/s | 47.01 s | 1,386 / 4,104 / 4,104 ms | 4.8 MB/s |

- **Compressed** is the transport for a link: the first million came in
  3.5 s (33 MB), and the periodic snapshot of the whole 2,000,000 (88
  chunks, 16 messages, 62 MB) was complete 3 s after its stamp.
- **The budget** holds the link at what it is given; its patches look faster
  only because each takes fewer chunks, leaving the rest for later
  revisions. The figure does not show how stale those are.
- **Raw without a budget** generates 51 MB/s for a link of 24: the writer's
  history (KEEP_ALL, asynchronous) grows without bound, and patches arrived
  23 to 33 s late. The publisher's budget does not know the link; it has to
  be set to fit it.

### Frame time

Over the link, the longest frame between revisions was 60 ms median and
86 ms at most with the compressed transport (none over 100 ms in 100
revisions), and 35 ms median with raw. With publisher and RViz on the Mac,
on loopback, at the same rates:

| | Longest frame: median / 95th pct / max | Applying patches: median / max |
| --- | ---: | ---: |
| Raw | 35 / 60 / 163 ms | 15 / 155 ms |
| Compressed | 44 / 48 / 98 ms | 8 / 34 ms |

RViz spins its node on its main thread
(`VisualizationManager::onUpdate` calls `spin_some`), so a subscription's
callback takes frame time: deserialising a raw message of tens of megabytes,
or decoding a compressed one (about 12 ms for 25 MB raw on the Mac). Across
the link, compressed messages arrive one at a time, and most revisions cost
one missed frame. The chunk display therefore gives the subscription its own
callback group, spun on a receive thread of the display's, which leaves the
main thread only applying a revision (see
[Receiving off the main thread](#receiving-off-the-main-thread)).

### Receiving off the main thread

The chunk display's subscription has a callback group of its own, spun on a
receive thread of the display's; the queued signal still hands each message
to the main thread, which applies revisions as before.

Measured on Shannon (RTX 4090, GL 4.3) by replaying a recorded
`/garden_chunks/compressed` stream of a live Garden run
(`online_splat_map.py`, 2.1 million Gaussians, no budget; 73 revisions of
about 17 messages and 160 chunks each), with the GPU free of training. With
RViz's frame cap and vsync off:

| | Main thread CPU | Receive thread CPU | Frames per second | Longest frame per revision, median | Applying, median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Taken on the main thread | 20.5% | - | 733 | 61 ms | 60 ms |
| Taken on the receive thread | 8.1% | 12.7% | 849 | 62 ms | 60 ms |

- Decoding took about an eighth of the main thread's time, and now takes
  none of it.
- With the 60 Hz cap both hold 60 fps: on this machine decoding (about 8 ms a
  message) fits in a frame either way. It counts where frames are already
  long, as on the M3, where a message's decoding cost a frame.
- The hitch left is applying a revision: about 60 ms for 160 chunks, in one
  frame. A budget keeps revisions small (12 ms for 12 chunks at 50 MB/s).
- While the map was trained on the same GPU, the longest frame was about
  270 ms either way: the frame waits for the GPU, which training keeps busy.

### Still to measure

- Paced UDP on the lab network, wired to Wi-Fi, and Wi-Fi to Wi-Fi (the Mac
  publishing to Shannon's Wi-Fi address, Shannon showing).
- A real online map (`online_splat_map.py --publish-chunks`) across the link.
  Its rates are far lower than the synthetic map's: 3 to 5 MB/s with the
  budget, about ten chunks a revision
  ([Measured on the online map](#measured-on-the-online-map)).

## Order of work

1. **Measure.** Time what reallocating on a count change costs now, with
   `tools/stream_synthetic_splats.py` alternating counts. Done: see
   [Same machine](#same-machine).
2. **Extract the shared renderer** with capacity-based buffers. Check the
   existing display on Metal and both Ogre builds. Done: see
   [The shared renderer as built](#the-shared-renderer-as-built).
3. **Freeze the messages and the codec.**
   - Add `GaussianSplatsChunks.msg`, `CompressedGaussianSplats.msg` and
     `CompressedGaussianSplatsChunks.msg`.
   - Write the `int-step-zstd` and `float32-shuffle-zstd` codecs as a C++
     library, tested against the Python reference.
   - Done: see [Message](#message) and
     [The C++ codec](splat_compression.md#the-c-codec).
4. **Write `gaussian_splatting_transport`.**
   - Derive the framework from `point_cloud_transport`, templated on the
     plain type.
   - Add the `raw` and `compressed` plugins and the Python bindings.
   - Make the existing display subscribe through it. Check it on Jazzy and
     Humble.
   - Done: see [The transport as built](#the-transport-as-built).
5. **Publish chunks.** Give `online_splat_map.py` a chunked publisher with
   dirty tracking and a budget, publishing through the transport.
   Done: see [Publisher](#publisher).
6. **Build the chunk display.** Done: see
   [The chunk display as built](#the-chunk-display-as-built).
7. **Measure across a real link.** Wired and Wi-Fi: time to the first full
   map, update latency, frame-time hitches, and the codec's time at both
   ends. Partly done: see [Across a real link](#across-a-real-link), which
   lists what is left.
