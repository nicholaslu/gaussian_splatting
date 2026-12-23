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
