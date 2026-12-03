"""Stream a changing Gaussian map as gaussian_splatting_msgs/GaussianSplatsChunks.

    from gaussian_splatting_transport import chunks

It needs PyTorch, which the rest of the package does not: import it only
where a map is streamed.

The design is in docs/chunked_splat_streaming.md. This module has three parts:

- ChunkPlanner decides what each revision carries. It works on torch tensors
  on any device, so that on a training GPU only the chunks it picks are
  copied to the host.
- ChunkedSplatPublisher is the ROS side: revision numbering, bundling chunks
  into messages, pacing them within a bandwidth budget, snapshots on a timer,
  on request and for new subscribers, all through gaussian_splatting_transport.
- ChunkedMapAssembler is a subscriber's side, as the design specifies it. The
  tests use it to check what the publisher sends, and the chunk display
  follows it.

Run as a module, it probes a chunked topic:

    python3 -m gaussian_splatting_transport.chunks --topic /gaussian_splats --transport compressed

The planner identifies Gaussians by a persistent int64 id, which the map
keeps beside its parameters and which densification copies to the Gaussians
it splits or clones. Comparing ids against what was last sent shows which
Gaussians are new, gone, or moved to another chunk.
"""

import argparse
import dataclasses
import math
import os
import threading
import time
from collections import deque

import numpy as np
import torch

# A chunk's id packs the octree level and the integer coordinates of its cube
# at that level: 3 bits, then 20 bits per axis.
_LEVEL_SHIFT = 60
_COORD_BITS = 20
_COORD_OFFSET = 1 << (_COORD_BITS - 1)
_COORD_MAX = (1 << _COORD_BITS) - 1
_MAX_LEVELS = 8
# The planner's composite sort key: a chunk's slot above a Gaussian's id.
_ID_BITS = 43


def chunk_key(level, coords):
    """The chunk id of cube coordinates [..., 3] at an octree level, as int64."""
    c = (coords + _COORD_OFFSET).clamp(0, _COORD_MAX)
    return (torch.as_tensor(level, dtype=torch.long, device=c.device) << _LEVEL_SHIFT) | \
        (c[..., 0] << (2 * _COORD_BITS)) | (c[..., 1] << _COORD_BITS) | c[..., 2]


def chunk_cube(key):
    """(level, x, y, z) of a chunk id, as Python ints."""
    mask = _COORD_MAX
    return (key >> _LEVEL_SHIFT, ((key >> (2 * _COORD_BITS)) & mask) - _COORD_OFFSET,
            ((key >> _COORD_BITS) & mask) - _COORD_OFFSET, (key & mask) - _COORD_OFFSET)


def _unique(x):
    """torch.unique(x, return_inverse=True, return_counts=True) for int64 x.

    Through sort, because on Apple's MPS (torch 2.12) torch.unique and
    unique_consecutive keep only the low 32 bits of int64 values.
    """
    if x.numel() == 0:
        return x, x, x
    values, order = torch.sort(x, stable=True)
    step = torch.ones_like(values, dtype=torch.bool)
    step[1:] = values[1:] != values[:-1]
    group = torch.cumsum(step.long(), 0) - 1
    inverse = torch.empty_like(group)
    inverse[order] = group
    counts = torch.zeros(int(group[-1]) + 1, dtype=torch.long, device=x.device)
    counts.index_add_(0, group, torch.ones_like(group))
    return values[step], inverse, counts


def _rank(sorted_values):
    """For a sorted tensor, each element's place among the equal ones before it."""
    n = sorted_values.shape[0]
    position = torch.arange(n, device=sorted_values.device)
    step = torch.ones(n, dtype=torch.bool, device=sorted_values.device)
    step[1:] = sorted_values[1:] != sorted_values[:-1]
    start = torch.cummax(torch.where(step, position, torch.zeros_like(position)), 0).values
    return position - start


def _member(sorted_keys, keys):
    """Which of keys are in sorted_keys: [n] bool."""
    if sorted_keys.numel() == 0:
        return torch.zeros_like(keys, dtype=torch.bool)
    at = torch.searchsorted(sorted_keys, keys).clamp(max=sorted_keys.numel() - 1)
    return sorted_keys[at] == keys


def deduplicate_ids(ids, next_id):
    """Fresh ids for the rows whose id an earlier row has.

    Densification gives a split or cloned Gaussian its parent's id; with a
    fresh one it reads as a new Gaussian, and its parent keeps the id.
    Returns the rows that changed, their new ids, and the next free id; the
    caller writes them back, so that a Gaussian keeps its id from then on.
    """
    values, order = torch.sort(ids, stable=True)
    repeat = torch.zeros_like(values, dtype=torch.bool)
    repeat[1:] = values[1:] == values[:-1]
    rows = order[repeat]
    new = torch.arange(next_id, next_id + rows.numel(), dtype=ids.dtype, device=ids.device)
    return rows, new, next_id + rows.numel()


@dataclasses.dataclass
class MapState:
    """A map in GaussianSplats' conventions, one row per Gaussian.

    scales are linear, quats are unit x y z w, opacities are linear, and
    sh_rest holds a row's higher coefficients as GaussianSplats lays them out.
    ids are int64 and persistent, and should be unique (deduplicate_ids). A
    shared id is handled correctly, never held twice, but the planner cannot
    tell the rows sharing it apart, so they may trade places and be resent
    again and again.
    """

    ids: torch.Tensor        # [N] int64
    means: torch.Tensor      # [N, 3]
    scales: torch.Tensor     # [N, 3], or [N, 2] for 2DGS
    quats: torch.Tensor      # [N, 4]
    opacities: torch.Tensor  # [N]
    sh_dc: torch.Tensor      # [N, 3]
    sh_rest: torch.Tensor    # [N, 3 * (K - 1)]

    FIELDS = ("means", "scales", "quats", "opacities", "sh_dc", "sh_rest")

    def __len__(self):
        return self.ids.shape[0]

    def attributes(self):
        """Every attribute of each row, side by side: [N, A]."""
        return torch.cat([self.means, self.scales, self.quats, self.opacities[:, None],
                          self.sh_dc, self.sh_rest], 1)


@dataclasses.dataclass
class ChunkOptions:
    """How the planner cuts the map into chunks and decides one is dirty.

    Chunks are the leaves of an octree over world-aligned cubes, from
    chunk_size up to chunk_size * 2**levels. A leaf with more than capacity
    Gaussians is split into its eight children, and eight leaves that
    together hold less than a quarter of it are merged into their parent, so
    that dense places get small chunks and sparse ones large chunks.
    """

    chunk_size: float = 0.5
    levels: int = 6
    capacity: int = 65536
    # How far, as a fraction of its chunk's side, a Gaussian may stray out of
    # the chunk it was last sent in before it belongs to another.
    margin: float = 0.1
    # Changes a Gaussian may have before it counts as changed: its position by
    # this many of its own largest standard deviation, its scales by this
    # log ratio, its orientation by these degrees, its opacity and any
    # spherical harmonic coefficient by these amounts (0.07 in the DC
    # coefficient is 2% of full brightness).
    move: float = 0.1
    scale: float = 0.05
    rotation_deg: float = 2.0
    opacity: float = 0.02
    colour: float = 0.07
    # A chunk whose membership is unchanged is dirty once this share of its
    # Gaussians has changed; with 0, once any has. Above 0 it saves resending
    # a chunk for a few changes, but a Gaussian that jumped is then not shown
    # until enough others have changed.
    dirty_fraction: float = 0.0


@dataclasses.dataclass
class PlannedChunk:
    key: int
    rows: torch.Tensor  # rows of the MapState, sorted by id


@dataclasses.dataclass
class Plan:
    snapshot: bool
    chunks: list         # PlannedChunk
    removed: list        # chunk ids
    dirty: int           # dirty chunks, sent or not
    waiting: int         # dirty chunks left for a later revision


class ChunkPlanner:
    """Chooses the chunks of each revision, and remembers what was sent.

    plan() assumes that what it returns is sent: the next plan is made
    against it.

    A Gaussian that belongs to another chunk than the one it was last sent
    in moves only in a revision that sends both chunks. Until then it stays
    in the old one, and goes out with it, at its new position, if that is
    resent. So no Gaussian is ever held twice or not at all, and chunks are
    chosen one by one within the budget, never pulled in by the moves of
    their neighbours. A snapshot moves every Gaussian to the chunk it
    belongs to.
    """

    def __init__(self, options):
        if not 0 <= options.levels < _MAX_LEVELS:
            raise ValueError(f"levels must be below {_MAX_LEVELS}")
        self.options = options
        self.leaves = set()     # chunk ids of the octree's leaves
        self._leaf_keys = None  # the same, sorted, on the device
        self.slots = {}         # chunk id -> slot
        self.slot_keys = []     # slot -> chunk id
        self.sent = {}          # slot -> (ids sorted [n], attributes [n, A])
        self.waited = {}        # slot -> revisions spent dirty and unsent
        self._index = None      # the sent rows, arranged for lookups

    def _slot(self, key):
        slot = self.slots.get(key)
        if slot is None:
            slot = len(self.slot_keys)
            self.slots[key] = slot
            self.slot_keys.append(key)
        return slot

    def _side(self, level):
        return self.options.chunk_size * (1 << level)

    def _leaf_tensor(self, device):
        if self._leaf_keys is None or self._leaf_keys.device != device:
            self._leaf_keys = torch.tensor(sorted(self.leaves), dtype=torch.long,
                                           device=device)
        return self._leaf_keys

    def _set_leaves(self, remove, add):
        self.leaves.difference_update(remove)
        self.leaves.update(add)
        self._leaf_keys = None

    def _leaf_of(self, means):
        """The leaf containing each point, adding top-level leaves where none does."""
        top = self.options.levels
        out = torch.full((means.shape[0],), -1, dtype=torch.long, device=means.device)
        leaves = self._leaf_tensor(means.device)
        for level in range(top, -1, -1):
            if leaves.numel() == 0:
                break
            k = chunk_key(level, torch.floor(means / self._side(level)).long())
            out = torch.where((out < 0) & _member(leaves, k), k, out)
        missing = out < 0
        if bool(missing.any()):
            # No leaf holds these points, so no cube above them has been made.
            k = chunk_key(top, torch.floor(means[missing] / self._side(top)).long())
            out[missing] = k
            self._set_leaves((), _unique(k)[0].tolist())
        return out

    def _children(self, key):
        level, x, y, z = chunk_cube(key)
        return [int(chunk_key(level - 1, torch.tensor([2 * x + i, 2 * y + j, 2 * z + k])))
                for i in (0, 1) for j in (0, 1) for k in (0, 1)]

    def _assign(self, state):
        """The chunk each Gaussian belongs to now: [N] chunk ids."""
        o = self.options
        n = len(state)
        device = state.means.device
        out = torch.full((n,), -1, dtype=torch.long, device=device)
        index = self._index
        sent_key = torch.full((n,), -1, dtype=torch.long, device=device)
        if index is not None and n:
            # The chunk each was last sent in, as far as its id tells: the
            # k-th row with an id is taken for the k-th sent row with it. Only
            # where a Gaussian belongs depends on this, not what is held.
            by_id = torch.argsort(state.ids, stable=True)
            rank = torch.empty_like(by_id)
            rank[by_id] = _rank(state.ids[by_id])
            at = (torch.searchsorted(index["ids"], state.ids) + rank).clamp(
                max=len(index["ids"]) - 1)
            found = index["ids"][at] == state.ids
            slot = index["slot_of_id"][at]
            sent_key = torch.where(found, index["slot_keys"][slot], sent_key)
            # It stays there while that is a leaf and it is within the margin.
            side = index["slot_side"][slot][:, None]
            low = index["slot_coords"][slot].float() * side - o.margin * side
            high = low + (1 + 2 * o.margin) * side
            stay = found & _member(self._leaf_tensor(device), sent_key) & \
                ((state.means >= low) & (state.means < high)).all(1)
            out = torch.where(stay, sent_key, out)
        rest = out < 0
        if bool(rest.any()):
            out[rest] = self._leaf_of(state.means[rest])

        # Split the leaves that hold too many.
        while n:
            keys, inverse, counts = _unique(out)
            levels = keys >> _LEVEL_SHIFT
            full = (counts > o.capacity) & (levels > 0)
            if not bool(full.any()):
                break
            big = keys[full].tolist()
            self._set_leaves(big, [c for k in big for c in self._children(k)])
            rows = full[inverse]
            out[rows] = self._leaf_of(state.means[rows])

        # Merge eight leaves that together hold less than a quarter of it.
        if n:
            keys, inverse, counts = _unique(out)
            held = dict(zip(keys.tolist(), counts.tolist()))
        else:
            held = {}
        parents = {}
        for k in self.leaves:
            level, x, y, z = chunk_cube(k)
            if level < o.levels:
                parent = (level + 1, x >> 1, y >> 1, z >> 1)
                count, total = parents.get(parent, (0, 0))
                parents[parent] = (count + 1, total + held.get(k, 0))
        merged = []
        for (level, x, y, z), (count, total) in parents.items():
            if count == 8 and total < o.capacity // 4:
                merged.append(int(chunk_key(level, torch.tensor([x, y, z]))))
        if merged:
            children = [c for k in merged for c in self._children(k)]
            self._set_leaves(children, merged)
            child = _member(torch.tensor(sorted(children), device=device), out)
            levels = (out[child] >> _LEVEL_SHIFT) + 1
            side = o.chunk_size * torch.exp2(levels.float())
            coords = torch.floor(state.means[child] / side[:, None]).long()
            out[child] = chunk_key(0, coords) | (levels << _LEVEL_SHIFT)
        return out

    @torch.no_grad()
    def plan(self, state, focus=None, budget=None, bytes_per_gaussian=1.0,
             snapshot=False):
        """The next revision.

        focus: a point [3] the nearest chunks are sent first around, the robot
        say; budget: the bytes the revision may take, estimated as
        bytes_per_gaussian per Gaussian, or None for no limit; snapshot: send
        every chunk.
        """
        o = self.options
        device = state.means.device
        n = len(state)
        if self._index is not None and self._index["ids"].device != device:
            self._index = {k: v.to(device) for k, v in self._index.items()}
        index = self._index
        attributes = state.attributes()
        want_key = self._assign(state)

        # Rows sorted by chunk, then id; rows sharing an id keep their order,
        # and are told apart by their rank among those rows.
        unique, inverse, counts = _unique(want_key)
        unique_keys = unique.tolist()
        slot_of_unique = torch.tensor([self._slot(k) for k in unique_keys], dtype=torch.long,
                                      device=device)
        want = slot_of_unique[inverse] if n else want_key
        u = len(unique_keys)

        if snapshot:
            chunks = self._chunks(state, want, set(slot_of_unique.tolist()))
            self.sent = {self.slots[c.key]: (state.ids[c.rows], attributes[c.rows])
                         for c in chunks}
            self.waited = {}
            self._reindex(device)
            return Plan(True, chunks, [], len(chunks), 0)

        # What changed in each chunk, against what was sent of it.
        sent_n = torch.zeros(u, dtype=torch.long, device=device)
        hits = torch.zeros(u, dtype=torch.long, device=device)
        changed = torch.zeros(n, dtype=torch.bool, device=device)
        sent_slot = torch.full((n,), -1, dtype=torch.long, device=device)
        if index is not None and n:
            composite = (want << _ID_BITS) | state.ids
            order = torch.argsort(composite, stable=True)
            rank = torch.empty_like(order)
            rank[order] = _rank(composite[order])
            m = len(index["composite"])
            # The k-th row of a chunk with an id matches the k-th sent one.
            at = (torch.searchsorted(index["composite"], composite) + rank).clamp(max=m - 1)
            match = index["composite"][at] == composite
            changed = match & self._changed(attributes, index["attributes"][at], state)
            hit = torch.zeros(m, dtype=torch.bool, device=device)
            hit[at[match]] = True
            per_slot = torch.zeros(len(self.slot_keys), dtype=torch.long, device=device)
            per_slot.index_add_(0, index["slot_of_composite"][hit],
                                torch.ones(int(hit.sum()), dtype=torch.long, device=device))
            hits = per_slot[slot_of_unique]
            # Where each row is held now: rows matched in their own chunk are
            # held there; the others pair with the sent rows left over, by id,
            # the k-th with the k-th. Each sent row pairs with one row at
            # most, so a move can never leave a Gaussian held twice.
            sent_slot = torch.where(match, want, sent_slot)
            left = ~hit
            if bool(left.any()) and not bool(match.all()):
                left_ids = index["composite"][left] & ((1 << _ID_BITS) - 1)
                left_slots = index["slot_of_composite"][left]
                by_id = torch.argsort(left_ids, stable=True)
                left_ids, left_slots = left_ids[by_id], left_slots[by_id]
                rows = torch.nonzero(~match).flatten()
                ids = state.ids[rows]
                order = torch.argsort(ids, stable=True)
                r = torch.empty_like(order)
                r[order] = _rank(ids[order])
                k = (torch.searchsorted(left_ids, ids) + r).clamp(max=len(left_ids) - 1)
                paired = left_ids[k] == ids
                sent_slot[rows[paired]] = left_slots[k[paired]]
            counts_by_slot = torch.zeros(len(self.slot_keys), dtype=torch.long, device=device)
            counts_by_slot[:len(index["sent_count"])] = index["sent_count"]
            sent_n = counts_by_slot[slot_of_unique]
        changed_c = torch.zeros(u, dtype=torch.long, device=device).index_add_(
            0, inverse, changed.long()) if n else sent_n
        # Membership is unchanged when every row matches a distinct sent row
        # and every sent row is matched. Rows beyond the matched ones are new,
        # moved in, or clones sharing an id; sent rows not matched are gone.
        extra = counts - hits
        gone = sent_n - hits
        threshold = torch.clamp((o.dirty_fraction * counts).ceil().long(), min=1)
        dirty = (sent_n == 0) | (extra > 0) | (gone > 0) | (changed_c >= threshold)
        score = torch.where(sent_n == 0, counts, extra + gone + changed_c)

        info = {}  # slot -> (score, Gaussians, centre)
        for i, (s, d, sc, c) in enumerate(zip(slot_of_unique.tolist(), dirty.tolist(),
                                              score.tolist(), counts.tolist())):
            if d:
                info[s] = (sc, c, self._centre(unique_keys[i]))
        current = set(slot_of_unique.tolist())
        for s in self.sent:
            if s not in current:  # sent, and nothing belongs to it now
                info[s] = (int(self.sent[s][0].shape[0]), int(self.sent[s][0].shape[0]),
                           self._centre(self.slot_keys[s]))

        # The moves between chunks, as (from, to) slots: rows held in one
        # chunk that belong to another.
        moving = (sent_slot >= 0) & (sent_slot != want)
        moves = set()
        if bool(moving.any()):
            moves = set(map(tuple, torch.stack([sent_slot[moving], want[moving]], 1).tolist()))

        focus = None if focus is None else [float(v) for v in focus]

        def priority(s):
            score_s, _, centre = info[s]
            distance = 0.0 if focus is None else math.dist(focus, centre)
            return score_s * (1 + self.waited.get(s, 0)) / (1 + distance / o.chunk_size)

        def cost(s):
            return info[s][1] * bytes_per_gaussian + 64

        partners = {}
        for a, b in moves:
            partners.setdefault(a, set()).add(b)
            partners.setdefault(b, set()).add(a)
        chosen, spent = set(), 0.0
        for s in sorted(info, key=priority, reverse=True):
            if not chosen:
                # The first goes even over the budget, with the chunks its
                # moves lead to or come from, so that every revision makes
                # progress and a move waits at most until its chunk comes
                # first.
                for t in {s} | {p for p in partners.get(s, ()) if p in info}:
                    chosen.add(t)
                    spent += cost(t)
            elif budget is None or spent + cost(s) <= budget:
                chosen.add(s)
                spent += cost(s)
        # Then the other ends of moves out of or into a chosen chunk, while
        # they fit, so that those Gaussians can move now.
        ends = {b if a in chosen else a for a, b in moves if (a in chosen) != (b in chosen)}
        for s in sorted((e for e in ends if e in info), key=priority, reverse=True):
            if budget is None or spent + cost(s) <= budget:
                chosen.add(s)
                spent += cost(s)

        # A move happens only when both its chunks are sent.
        final = want.clone()
        if moves:
            chosen_mask = torch.zeros(len(self.slot_keys), dtype=torch.bool, device=device)
            chosen_mask[torch.tensor(sorted(chosen), dtype=torch.long, device=device)] = True
            stay = moving & ~(chosen_mask[sent_slot.clamp(min=0)] & chosen_mask[want])
            final = torch.where(stay, sent_slot, want)
        chunks = self._chunks(state, final, chosen)
        removed = [self.slot_keys[s] for s in sorted(chosen)
                   if s in self.sent and s not in {self.slots[c.key] for c in chunks}]
        for c in chunks:
            self.sent[self.slots[c.key]] = (state.ids[c.rows], attributes[c.rows])
        for k in removed:
            del self.sent[self.slots[k]]
        for s in chosen:
            self.waited.pop(s, None)
        for s in info:
            if s not in chosen:
                self.waited[s] = self.waited.get(s, 0) + 1
        for s in list(self.waited):
            if s not in info:
                del self.waited[s]  # clean again without being sent: it changed back
        if chosen:
            self._reindex(device)
        return Plan(False, chunks, removed, len(info), len(info) - len(chosen))

    def _chunks(self, state, slot_of_row, chosen):
        """The rows of each chosen chunk, sorted by id, rows sharing one in order."""
        if not chosen or len(state) == 0:
            return []
        device = state.means.device
        mask = torch.zeros(len(self.slot_keys), dtype=torch.bool, device=device)
        mask[torch.tensor(sorted(chosen), dtype=torch.long, device=device)] = True
        rows = torch.nonzero(mask[slot_of_row]).flatten()
        composite = (slot_of_row[rows] << _ID_BITS) | state.ids[rows]
        rows = rows[torch.argsort(composite, stable=True)]
        slots, _, counts = _unique(slot_of_row[rows])
        out, start = [], 0
        for s, c in zip(slots.tolist(), counts.tolist()):
            out.append(PlannedChunk(self.slot_keys[s], rows[start:start + c]))
            start += c
        return out

    def _centre(self, key):
        level, x, y, z = chunk_cube(key)
        side = self._side(level)
        return ((x + 0.5) * side, (y + 0.5) * side, (z + 0.5) * side)

    def _changed(self, now, before, state):
        """Rows that changed by more than the tolerances: [n] bool."""
        o = self.options
        s = state.scales.shape[1]
        r = state.sh_rest.shape[1]
        i = 0
        means, i = slice(i, i + 3), i + 3
        scales, i = slice(i, i + s), i + s
        quats, i = slice(i, i + 4), i + 4
        opacity, i = i, i + 1
        colours = slice(i, i + 3 + r)
        moved = (now[:, means] - before[:, means]).abs().amax(1) > \
            o.move * before[:, scales].amax(1)
        rescaled = (torch.log(now[:, scales].clamp_min(1e-12)) -
                    torch.log(before[:, scales].clamp_min(1e-12))).abs().amax(1) > o.scale
        turned = (now[:, quats] * before[:, quats]).sum(1).abs() < \
            math.cos(math.radians(o.rotation_deg) / 2)
        faded = (now[:, opacity] - before[:, opacity]).abs() > o.opacity
        recoloured = (now[:, colours] - before[:, colours]).abs().amax(1) > o.colour
        return moved | rescaled | turned | faded | recoloured

    def _reindex(self, device):
        if not self.sent:
            self._index = None
            return
        slots = sorted(self.sent)
        ids = torch.cat([self.sent[s][0] for s in slots])
        attributes = torch.cat([self.sent[s][1] for s in slots])
        sizes = torch.tensor([self.sent[s][0].shape[0] for s in slots], device=device)
        slot_of_row = torch.repeat_interleave(torch.tensor(slots, device=device), sizes)
        by_id = torch.argsort(ids, stable=True)
        composite = (slot_of_row << _ID_BITS) | ids
        by_composite = torch.argsort(composite, stable=True)
        sent_count = torch.zeros(len(self.slot_keys), dtype=torch.long, device=device)
        sent_count[torch.tensor(slots, device=device)] = sizes
        cubes = [chunk_cube(k) for k in self.slot_keys]
        self._index = {
            "ids": ids[by_id], "slot_of_id": slot_of_row[by_id],
            "composite": composite[by_composite],
            "slot_of_composite": slot_of_row[by_composite],
            "attributes": attributes[by_composite],
            "sent_count": sent_count,
            "slot_keys": torch.tensor(self.slot_keys, dtype=torch.long, device=device),
            "slot_coords": torch.tensor([c[1:] for c in cubes], dtype=torch.long, device=device),
            "slot_side": torch.tensor([self._side(c[0]) for c in cubes], device=device),
        }


# ---------------------------------------------------------------------------
# The subscriber's side

class ChunkedMapAssembler:
    """Applies revisions as docs/chunked_splat_streaming.md specifies.

    feed() takes each GaussianSplatsChunks as it arrives and returns the
    revisions it applied. needs_snapshot says when the subscriber should ask
    for a snapshot: it joined mid-session, or a revision did not arrive.
    """

    def __init__(self, ahead_limit=8):
        self.ahead_limit = ahead_limit
        self.session = None
        self.revision = None   # the last revision applied; None: no base
        self.chunks = {}       # chunk id -> GaussianSplats
        self.pending = {}      # revision -> dict
        self.needs_snapshot = False
        self.errors = []

    def feed(self, msg):
        if msg.session != self.session:
            self.session = msg.session
            # Revision 1 applies to the empty map, revision 0; a subscriber
            # that joins later has no base until a snapshot.
            self.revision = 0 if msg.revision == 1 else None
            self.chunks = {}
            self.pending = {}
            self.needs_snapshot = self.revision is None
        if self.revision is not None and msg.revision <= self.revision:
            return []  # already applied, or older than what is held
        if len(msg.ids) != len(msg.chunks):
            self.errors.append(f"revision {msg.revision}: {len(msg.ids)} ids for "
                               f"{len(msg.chunks)} chunks")
            return []
        p = self.pending.setdefault(msg.revision, {
            "snapshot": msg.snapshot, "expected": msg.revision_chunks, "seen": set(),
            "chunks": {}, "removed": set(), "header": msg.header})
        for cid, chunk in zip(msg.ids, msg.chunks):
            if cid in p["seen"]:
                self.errors.append(f"revision {msg.revision} repeats chunk {cid}")
                continue
            p["seen"].add(cid)
            p["chunks"][cid] = chunk
        for cid in msg.removed_ids:
            if cid in p["seen"]:
                self.errors.append(f"revision {msg.revision} repeats chunk {cid}")
                continue
            p["seen"].add(cid)
            p["removed"].add(cid)
        return self._apply()

    def _complete(self, p):
        return len(p["seen"]) >= p["expected"]

    def _apply(self):
        applied = []
        while True:
            ready = [r for r, p in self.pending.items() if self._complete(p) and (
                p["snapshot"] or (self.revision is not None and r == self.revision + 1))]
            if not ready:
                break
            # A complete snapshot overrides the patches before it.
            r = max(ready) if any(self.pending[x]["snapshot"] for x in ready) else min(ready)
            p = self.pending.pop(r)
            if p["snapshot"]:
                self.chunks = dict(p["chunks"])
                self.needs_snapshot = False
            else:
                for cid in p["removed"]:
                    self.chunks.pop(cid, None)
                self.chunks.update(p["chunks"])
            self.revision = r
            for old in [x for x in self.pending if x <= r]:
                del self.pending[old]
            applied.append(r)
        ahead = [r for r in self.pending if self.revision is None or r > self.revision + 1]
        if len(ahead) > self.ahead_limit:
            self.needs_snapshot = True
            for r in sorted(ahead)[:-self.ahead_limit]:
                if not self.pending[r]["snapshot"]:
                    del self.pending[r]
        return applied

    def count(self):
        return sum(len(c.opacities) for c in self.chunks.values())

    def arrays(self):
        """The map held, as numpy arrays in GaussianSplats' layout, by field."""
        out = {}
        for field in MapState.FIELDS:
            parts = [np.asarray(getattr(c, field), dtype=np.float32)
                     for c in self.chunks.values()]
            out[field] = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        return out


# ---------------------------------------------------------------------------
# The publisher

def _f32(tensor):
    """A float32 tensor as array.array('f'), which rclpy takes in one copy."""
    import array
    a = array.array("f")
    a.frombytes(np.ascontiguousarray(tensor.numpy(), dtype=np.float32).tobytes())
    return a


def build_messages(plan, state, *, session, revision, stamp, frame_id, sh_degree,
                   splat_type=0, rasterize_mode=1, eps2d=0.3, bytes_per_gaussian=1.0,
                   message_bytes=4e6):
    """A plan's GaussianSplatsChunks messages, each with its estimated size.

    Chunks are bundled in the plan's order until a message would exceed
    message_bytes; a chunk larger than that goes alone. The removed ids go in
    the first message.
    """
    from gaussian_splatting_msgs.msg import GaussianSplats, GaussianSplatsChunks

    # One copy to the host for the whole revision.
    if plan.chunks:
        rows = torch.cat([c.rows for c in plan.chunks])
        host = {f: getattr(state, f)[rows].float().cpu() for f in MapState.FIELDS}
    total = len(plan.chunks) + len(plan.removed)

    def start():
        m = GaussianSplatsChunks()
        m.header.stamp = stamp
        m.header.frame_id = frame_id
        m.session = session
        m.revision = revision
        m.revision_chunks = total
        m.snapshot = plan.snapshot
        return m

    messages = []
    current = start()
    current.removed_ids = [int(k) for k in plan.removed]
    current_bytes = 8.0 * len(plan.removed)
    offset = 0
    for c in plan.chunks:
        n = c.rows.shape[0]
        size = n * bytes_per_gaussian + 64
        if len(current.ids) and current_bytes + size > message_bytes:
            messages.append((current, current_bytes))
            current, current_bytes = start(), 0.0
        g = GaussianSplats()
        g.header.stamp = stamp
        g.header.frame_id = frame_id
        g.type = splat_type
        g.rasterize_mode = rasterize_mode
        g.eps2d = float(eps2d)
        g.sh_degree = sh_degree
        for f in MapState.FIELDS:
            setattr(g, f, _f32(host[f][offset:offset + n].reshape(-1)))
        offset += n
        current.ids.append(int(c.key))
        current.chunks.append(g)
        current_bytes += size
    messages.append((current, current_bytes))
    return messages


class ChunkedSplatPublisher:
    """Publishes a changing map as GaussianSplatsChunks through the transport.

    The caller asks ready() and, when it is True, hands over a MapState with
    submit(). A thread of this class's plans the revision, builds its
    messages and publishes them within the budget. A new revision is only
    planned once the last one has gone out, so a snapshot holds back the
    patches after it rather than overtaking them.

    The node must be spun by the caller, for the snapshot service on
    <topic>/request_snapshot.
    """

    def __init__(self, node, topic, *, frame_id, sh_degree, options, splat_type=0,
                 rasterize_mode=1, eps2d=0.3, budget=0.0, message_bytes=4e6,
                 revision_every=1.0, snapshot_every=60.0, log_every=10.0):
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from std_srvs.srv import Trigger
        from gaussian_splatting_msgs.msg import GaussianSplats, GaussianSplatsChunks
        import gaussian_splatting_transport as gst

        self.node = node
        self.GaussianSplats, self.GaussianSplatsChunks = GaussianSplats, GaussianSplatsChunks
        # Its history must hold a revision: every message is kept until it
        # has been delivered.
        qos = QoSProfile(history=HistoryPolicy.KEEP_ALL,
                         reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE)
        self.pub = gst.Publisher(node, GaussianSplatsChunks, topic, qos)
        self.service = node.create_service(
            Trigger, self.pub.topic_name + "/request_snapshot", self._on_request)
        self.planner = ChunkPlanner(options)
        self.frame_id, self.sh_degree = frame_id, sh_degree
        self.splat_type, self.rasterize_mode, self.eps2d = splat_type, rasterize_mode, eps2d
        self.budget = float(budget)            # bytes per second; 0: no limit
        self.message_bytes = float(message_bytes)
        self.revision_every = revision_every
        self.snapshot_every = snapshot_every
        self.session = int.from_bytes(os.urandom(8), "little")
        self.revision = 0

        self._lock = threading.Condition()
        self._pending = None                   # (state, focus)
        self._outbox = deque()                 # (message, estimated bytes)
        self._busy = False
        self._snapshot_wanted = True           # the first revision is a snapshot
        self._next_revision = 0.0
        self._last_snapshot = time.monotonic()
        self._tokens = 0.0
        self._tokens_at = time.monotonic()
        self._closing = False
        self.stats = {"revisions": 0, "snapshots": 0, "messages": 0, "bytes": 0.0,
                      "chunks": 0, "removed": 0, "plan_s": 0.0, "build_s": 0.0,
                      "publish_s": 0.0}
        self._logged = dict(self.stats)
        self._log_every, self._log_at = log_every, time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # -- the caller's side ---------------------------------------------------

    def ready(self):
        """Whether a new state is wanted now."""
        with self._lock:
            if self._pending is not None or self._busy or self._outbox:
                return False
            if self.pub.get_subscription_count() == 0:
                # Nobody gets the patches, so whoever subscribes next starts
                # from a snapshot.
                self._snapshot_wanted = True
                return False
            return time.monotonic() >= self._next_revision

    def submit(self, state, focus=None):
        with self._lock:
            self._pending = (state, focus)
            self._lock.notify_all()

    def request_snapshot(self):
        with self._lock:
            self._snapshot_wanted = True

    def close(self, wait=True, timeout=60.0):
        """Stop, after what is planned has gone out if wait."""
        deadline = time.monotonic() + timeout
        if wait:
            while time.monotonic() < deadline:
                with self._lock:
                    if self._pending is None and not self._busy and not self._outbox:
                        break
                time.sleep(0.01)
        with self._lock:
            self._closing = True
            self._lock.notify_all()
        self._thread.join(timeout=5)

    def _on_request(self, request, response):
        self.request_snapshot()
        response.success = True
        response.message = "the next revision is a snapshot"
        return response

    # -- the thread ----------------------------------------------------------

    def _bytes_per_gaussian(self):
        rest = 3 * ((self.sh_degree + 1) ** 2 - 1)
        scales = 2 if self.splat_type == 1 else 3
        raw = 4.0 * (3 + scales + 4 + 1 + 3 + rest)
        compressed = self.pub.publishers.get("compressed")
        if compressed is not None and compressed.get_subscription_count() > 0:
            # What crosses a link: about 8 and 1.2 times smaller
            # (docs/splat_compression.md).
            lossy = self.pub.compression_options().format == "int-step-zstd"
            return raw / (8.0 if lossy else 1.2)
        return raw

    def _run(self):
        while True:
            with self._lock:
                while not self._closing and self._pending is None and not self._outbox:
                    self._lock.wait(0.1)
                if self._closing:
                    return
                job = self._pending
                self._pending = None
                if job is not None:
                    self._busy = True
                    snapshot = self._snapshot_wanted or (
                        self.snapshot_every > 0 and
                        time.monotonic() - self._last_snapshot >= self.snapshot_every)
                    self._snapshot_wanted = False
            if job is not None:
                try:
                    self._plan(job[0], job[1], snapshot)
                except Exception as e:  # keep publishing what follows
                    self.node.get_logger().error(f"chunked publisher: {e!r}")
                    with self._lock:
                        self._snapshot_wanted = True
                finally:
                    with self._lock:
                        self._busy = False
                        self._next_revision = time.monotonic() + self.revision_every
            self._pump()
            self._log()

    def _plan(self, state, focus, snapshot):
        t0 = time.monotonic()
        per_gaussian = self._bytes_per_gaussian()
        budget = self.budget * self.revision_every if self.budget > 0 else None
        plan = self.planner.plan(state, focus=focus, budget=budget,
                                 bytes_per_gaussian=per_gaussian, snapshot=snapshot)
        if not plan.snapshot and not plan.chunks and not plan.removed:
            self.stats["plan_s"] += time.monotonic() - t0
            return
        t1 = time.monotonic()
        self.stats["plan_s"] += t1 - t0
        self.revision += 1
        messages = build_messages(
            plan, state, session=self.session, revision=self.revision,
            stamp=self.node.get_clock().now().to_msg(), frame_id=self.frame_id,
            sh_degree=self.sh_degree, splat_type=self.splat_type,
            rasterize_mode=self.rasterize_mode, eps2d=self.eps2d,
            bytes_per_gaussian=per_gaussian, message_bytes=self.message_bytes)
        with self._lock:
            self._outbox.extend(messages)
            if plan.snapshot:
                self._last_snapshot = time.monotonic()
        s = self.stats
        s["revisions"] += 1
        s["snapshots"] += int(plan.snapshot)
        s["chunks"] += len(plan.chunks)
        s["removed"] += len(plan.removed)
        s["build_s"] += time.monotonic() - t1

    def _pump(self):
        """Publish from the outbox as far as the budget allows."""
        while True:
            now = time.monotonic()
            if self.budget > 0:
                # At most a second's worth saved up.
                self._tokens = min(self._tokens + (now - self._tokens_at) * self.budget,
                                   self.budget)
            self._tokens_at = now
            # A message goes out while the balance is not negative, and may
            # take it below zero; the next one waits until it is repaid.
            if self.budget > 0 and self._tokens < 0:
                time.sleep(min(-self._tokens / self.budget, 0.05))
                continue
            with self._lock:
                if not self._outbox or self._closing:
                    return
                message, size = self._outbox.popleft()
            t0 = time.monotonic()
            if not self.node.context.ok():
                return  # shutting down: what is left has nobody to go to
            try:
                self.pub.publish(message)
            except Exception:
                if self.node.context.ok():
                    raise
                return  # the context went while it was publishing
            self.stats["publish_s"] += time.monotonic() - t0
            self.stats["messages"] += 1
            self.stats["bytes"] += size
            self._tokens -= size

    def _log(self):
        now = time.monotonic()
        if not self._log_every or now - self._log_at < self._log_every:
            return
        s, last = self.stats, self._logged
        d = {k: s[k] - last[k] for k in s}
        if d["revisions"]:
            r = d["revisions"]
            self.node.get_logger().info(
                f"{r} revisions ({d['snapshots']} snapshots) to revision {self.revision}: "
                f"{d['chunks']} chunks, {d['removed']} removed, {d['messages']} messages, "
                f"{d['bytes'] / 1e6 / (now - self._log_at):.1f} MB/s estimated; per revision "
                f"plan {1e3 * d['plan_s'] / r:.0f} ms, build {1e3 * d['build_s'] / r:.0f} ms, "
                f"publish {1e3 * d['publish_s'] / r:.0f} ms")
        self._logged = dict(s)
        self._log_at = now


# ---------------------------------------------------------------------------
# Probe

def probe(args):
    import rclpy
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from std_srvs.srv import Trigger
    from gaussian_splatting_msgs.msg import GaussianSplatsChunks
    import gaussian_splatting_transport as gst

    rclpy.init()
    node = rclpy.create_node("splat_chunks_probe")
    assembler = ChunkedMapAssembler()
    client = node.create_client(Trigger, node.resolve_topic_name(args.topic) + "/request_snapshot")
    stats = {"messages": 0, "revisions": 0, "latency": [], "asked": 0.0}

    def on_message(msg):
        stats["messages"] += 1
        applied = assembler.feed(msg)
        if applied:
            stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
            now = node.get_clock().now().nanoseconds * 1e-9
            stats["latency"].append(now - stamp)
            stats["revisions"] += len(applied)
        if assembler.needs_snapshot and time.monotonic() - stats["asked"] > 5.0 and \
                client.service_is_ready():
            stats["asked"] = time.monotonic()
            client.call_async(Trigger.Request())
            node.get_logger().info("asked for a snapshot")

    qos = QoSProfile(history=HistoryPolicy.KEEP_ALL, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.VOLATILE)
    sub = gst.Subscriber(node, GaussianSplatsChunks, args.topic, on_message, qos,
                         transport=args.transport)
    start = time.monotonic()
    last = start
    try:
        while rclpy.ok() and (not args.duration or time.monotonic() - start < args.duration):
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.monotonic() - last >= args.every:
                last = time.monotonic()
                lat = stats["latency"]
                node.get_logger().info(
                    f"{stats['messages']} messages, {stats['revisions']} revisions applied, "
                    f"holding revision {assembler.revision}: {len(assembler.chunks)} chunks, "
                    f"{assembler.count()} Gaussians; stamp to applied "
                    f"{1e3 * np.median(lat) if lat else float('nan'):.0f} ms median; "
                    f"errors {len(assembler.errors)}")
                stats["latency"] = []
    except KeyboardInterrupt:
        pass
    for e in assembler.errors[:10]:
        node.get_logger().error(e)
    sub.destroy()
    node.destroy_node()
    rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description="Probe a chunked splat topic.")
    parser.add_argument("--topic", default="/gaussian_splats")
    parser.add_argument("--transport", default="raw", choices=["raw", "compressed"])
    parser.add_argument("--every", type=float, default=5.0, help="seconds between reports")
    parser.add_argument("--duration", type=float, default=0.0, help="seconds; 0: until Ctrl-C")
    probe(parser.parse_args())


if __name__ == "__main__":
    main()
