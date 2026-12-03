"""Tests of splat_chunks.py: the planner, the messages, and the assembler.

    python3 -m pytest tools/test_splat_chunks.py

The planner tests run on the CPU, and once more on the GPU (CUDA or Apple's
MPS) where there is one. The last test publishes through ROS and the
transport, so it needs gaussian_splatting_transport on the path.
"""

import math
import os
import sys
import threading
import time

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import splat_chunks as sc  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + \
    (["mps"] if torch.backends.mps.is_available() else [])


def grid(size=2.0, **kw):
    """Options for a plain grid of cubes of side size: an octree of one level."""
    return sc.ChunkOptions(chunk_size=size, levels=0, **kw)


def cube_key(coords):
    return sc.chunk_key(0, coords)


def coords_of(k):
    return sc.chunk_cube(k)[1:]


def make_state(n, seed=0, extent=8.0, device="cpu", sh_degree=3, first_id=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=1)
    state = sc.MapState(
        ids=torch.arange(first_id, first_id + n, dtype=torch.long),
        means=torch.rand(n, 3, generator=g) * extent,
        scales=torch.rand(n, 3, generator=g) * 0.05 + 0.01,
        quats=q,
        opacities=torch.rand(n, generator=g),
        sh_dc=torch.randn(n, 3, generator=g),
        sh_rest=torch.randn(n, 3 * ((sh_degree + 1) ** 2 - 1), generator=g) * 0.2)
    return to(state, device)


def to(state, device):
    return sc.MapState(**{f.name: getattr(state, f.name).to(device)
                          for f in sc.dataclasses.fields(state)})


def select(state, keep):
    return sc.MapState(**{f.name: getattr(state, f.name)[keep]
                          for f in sc.dataclasses.fields(state)})


def concat(a, b):
    return sc.MapState(**{f.name: torch.cat([getattr(a, f.name), getattr(b, f.name)])
                          for f in sc.dataclasses.fields(a)})


def copy(state):
    return sc.MapState(**{f.name: getattr(state, f.name).clone()
                          for f in sc.dataclasses.fields(state)})


def rows(state):
    """The map as a sorted array of rows, to compare maps whatever their order."""
    a = state.attributes().cpu().numpy().astype(np.float32)
    return a[np.lexsort(a.T[::-1])]


def assembled_rows(assembler):
    arrays = assembler.arrays()
    n = len(arrays["opacities"])
    if n == 0:
        return np.zeros((0, 0), np.float32)
    a = np.concatenate([arrays["means"].reshape(n, -1), arrays["scales"].reshape(n, -1),
                        arrays["quats"].reshape(n, -1), arrays["opacities"].reshape(n, 1),
                        arrays["sh_dc"].reshape(n, -1), arrays["sh_rest"].reshape(n, -1)], 1)
    return a[np.lexsort(a.T[::-1])]


class Link:
    """Planner, messages and assembler, without ROS."""

    def __init__(self, options=None, message_bytes=4e6, bytes_per_gaussian=1.0):
        self.planner = sc.ChunkPlanner(options or grid(2.0))
        self.assembler = sc.ChunkedMapAssembler()
        self.revision = 0
        self.message_bytes = message_bytes
        self.bytes_per_gaussian = bytes_per_gaussian
        self.messages = []

    def send(self, state, snapshot=False, budget=None, focus=None, drop=False):
        plan = self.planner.plan(state, focus=focus, budget=budget, snapshot=snapshot,
                                 bytes_per_gaussian=self.bytes_per_gaussian)
        if not plan.snapshot and not plan.chunks and not plan.removed:
            return plan, []
        self.revision += 1
        from builtin_interfaces.msg import Time
        messages = sc.build_messages(
            plan, state, session=7, revision=self.revision, stamp=Time(sec=self.revision),
            frame_id="map", sh_degree=3, bytes_per_gaussian=self.bytes_per_gaussian,
            message_bytes=self.message_bytes)
        self.messages = [m for m, _ in messages]
        if not drop:
            for m in self.messages:
                self.assembler.feed(m)
        return plan, self.messages


def test_chunk_keys_round_trip():
    coords = torch.tensor([[0, 0, 0], [-3, 5, 1000], [-(1 << 19), (1 << 19) - 1, 7]])
    for level in (0, 3, 7):
        keys = sc.chunk_key(level, coords)
        assert [sc.chunk_cube(int(k)) for k in keys] == \
            [(level, *c) for c in coords.tolist()]
        assert (keys >= 0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_first_plan_sends_every_chunk_and_nothing_twice(device):
    state = make_state(5000, device=device)
    planner = sc.ChunkPlanner(grid(2.0))
    plan = planner.plan(state)
    assert not plan.snapshot and not plan.removed
    assert len(plan.chunks) == 64  # an 8 m cube in 2 m chunks
    sent = torch.cat([c.rows for c in plan.chunks]).sort().values
    assert torch.equal(sent.cpu(), torch.arange(5000))
    for c in plan.chunks:
        lo = torch.tensor(coords_of(c.key), dtype=torch.float32) * 2.0
        m = state.means[c.rows].cpu()
        assert ((m >= lo) & (m < lo + 2.0)).all()
    again = planner.plan(state)
    assert not again.chunks and not again.removed and again.dirty == 0


@pytest.mark.parametrize("device", DEVICES)
def test_small_changes_wait_and_large_ones_send(device):
    state = make_state(4000, device=device)
    planner = sc.ChunkPlanner(grid(2.0, dirty_fraction=0.05))
    planner.plan(state)
    # Below every tolerance: nothing to send.
    quiet = copy(state)
    quiet.opacities += 0.01
    quiet.sh_dc += 0.03
    assert planner.plan(quiet).dirty == 0
    # Recolour 10% of one chunk's Gaussians: that chunk alone.
    target = planner.plan(state).chunks  # nothing, state is back within tolerance
    assert not target
    key = cube_key(torch.floor(state.means / 2.0).long())
    in_chunk = torch.nonzero(key == key[0]).flatten()
    loud = copy(state)
    loud.sh_dc[in_chunk[:max(1, len(in_chunk) // 10)]] += 0.5
    plan = planner.plan(loud)
    assert [c.key for c in plan.chunks] == [int(key[0])]
    # 2% of a chunk is below the dirty fraction.
    few = copy(loud)
    few.sh_dc[in_chunk[:1]] -= 0.5
    assert len(in_chunk) > 50
    assert planner.plan(few).dirty == 0


@pytest.mark.parametrize("device", DEVICES)
def test_a_gaussian_moves_only_with_both_its_chunks(device):
    state = make_state(3000, device=device)
    link = Link(grid(2.0))
    link.send(state)
    moved = copy(state)
    before = int(cube_key(torch.floor(state.means[:1] / 2.0).long()))
    moved.means[0, 0] += 2.0 if moved.means[0, 0] < 6.0 else -2.0
    after = int(cube_key(torch.floor(moved.means[:1] / 2.0).long()))
    # Another chunk changes more, and the budget fits one chunk: that one
    # goes, and the Gaussian stays held where it was.
    other = int(cube_key(torch.floor(state.means / 2.0).long())[
        (cube_key(torch.floor(state.means / 2.0).long()) != before) &
        (cube_key(torch.floor(state.means / 2.0).long()) != after)][0])
    in_other = cube_key(torch.floor(moved.means / 2.0).long()) == other
    moved.sh_dc[in_other] += 1.0
    plan, _ = link.send(moved, budget=1.0)
    assert [c.key for c in plan.chunks] == [other]
    assert len(link.assembler.arrays()["opacities"]) == len(moved)
    # When one of its chunks comes first, the other comes along, and it moves.
    plan, _ = link.send(moved, budget=1.0)
    assert sorted(c.key for c in plan.chunks) == sorted([before, after])
    assert 0 in {c.key: c.rows.tolist() for c in plan.chunks}[after]
    np.testing.assert_array_equal(assembled_rows(link.assembler), rows(moved))


@pytest.mark.parametrize("device", DEVICES)
def test_a_gaussian_within_the_margin_stays_in_its_chunk(device):
    state = make_state(10, device=device)
    state.means[0] = torch.tensor([1.9, 1.0, 1.0], device=device)
    planner = sc.ChunkPlanner(grid(2.0, move=1e9))
    first = planner.plan(state)
    home = [c.key for c in first.chunks if 0 in c.rows.tolist()][0]
    nudged = copy(state)
    nudged.means[0, 0] = 2.1  # over the boundary, within 10% of 2 m
    assert not planner.plan(nudged).chunks
    nudged.means[0, 0] = 2.3  # past the margin
    plan = planner.plan(nudged)
    assert home in [c.key for c in plan.chunks] + plan.removed


@pytest.mark.parametrize("device", DEVICES)
def test_pruned_cloned_and_emptied_chunks(device):
    state = make_state(3000, device=device)
    link = Link()
    link.send(state)
    key = cube_key(torch.floor(state.means / 2.0).long())
    # Prune one Gaussian: its chunk alone.
    pruned = select(state, torch.arange(len(state), device=device) != 5)
    plan, _ = link.send(pruned)
    assert [c.key for c in plan.chunks] == [int(key[5])]
    # Clone one, keeping its id as densification does: its chunk alone.
    clone = select(pruned, torch.tensor([0], device=device))
    cloned = concat(pruned, clone)
    plan, _ = link.send(cloned)
    assert [c.key for c in plan.chunks] == [int(key[0])]
    # Empty a chunk: it is removed.
    emptied = select(cloned, cube_key(torch.floor(cloned.means / 2.0).long()) != key[1])
    plan, _ = link.send(emptied)
    assert plan.removed == [int(key[1])] and not plan.chunks
    np.testing.assert_array_equal(assembled_rows(link.assembler), rows(emptied))


def test_budget_sends_the_nearest_first_and_the_rest_later():
    state = make_state(6400, extent=8.0)
    planner = sc.ChunkPlanner(grid(2.0))
    plan = planner.plan(state, focus=(0.0, 0.0, 0.0), budget=1000.0)
    # About 100 Gaussians a chunk: a 1000-byte budget at a byte each is ten.
    assert 5 <= len(plan.chunks) <= 11
    first = coords_of(plan.chunks[0].key)
    centres = [np.add(coords_of(c.key), 0.5) * 2.0 for c in plan.chunks]
    assert max(np.linalg.norm(c) for c in centres) < 8.0
    assert plan.waiting == 64 - len(plan.chunks)
    assert min(first) >= 0
    total = len(plan.chunks)
    while plan.waiting:
        plan = planner.plan(state, focus=(0.0, 0.0, 0.0), budget=1000.0)
        total += len(plan.chunks)
    assert total == 64


def test_waiting_chunks_are_not_starved():
    state = make_state(6400, extent=8.0)
    planner = sc.ChunkPlanner(grid(2.0))
    planner.plan(state)
    far = cube_key(torch.tensor([[3, 3, 3]]))
    near_mask = (state.means < 4.0).all(1)
    far_mask = (torch.floor(state.means / 2.0).long() == 3).all(1)
    for step in range(30):
        # The near chunks change all the time; a far one once.
        changed = copy(state)
        changed.sh_dc[near_mask] += 0.5 * (1 + step % 2)
        if step == 0:
            changed.sh_dc[far_mask] += 0.5
        plan = planner.plan(changed, focus=(0.0, 0.0, 0.0), budget=400.0)
        if int(far) in [c.key for c in plan.chunks]:
            break
        state = changed
    else:
        pytest.fail("the far chunk was never sent")


@pytest.mark.parametrize("device", DEVICES)
def test_random_edits_assemble_to_the_map(device):
    """Unlimited budget: after every revision the subscriber holds the map."""
    g = torch.Generator().manual_seed(1)
    state = make_state(4000, device=device)
    next_id = 4000
    link = Link(grid(2.0, move=0.0, scale=0.0, rotation_deg=0.0, opacity=0.0, colour=0.0,
                     dirty_fraction=0.0),
                message_bytes=2000.0)
    link.send(state, snapshot=True)
    for step in range(25):
        n = len(state)
        keep = torch.rand(n, generator=g) > 0.03
        state = select(state, keep.to(device))
        n = len(state)
        moving = (torch.rand(n, generator=g) < 0.05).to(device)
        state.means[moving] += (torch.randn(int(moving.sum()), 3, generator=g) * 0.7).to(device)
        state.opacities[(torch.rand(n, generator=g) < 0.05).to(device)] *= 0.5
        clones = torch.nonzero(torch.rand(n, generator=g) < 0.02).flatten().to(device)
        twins = select(state, clones)
        twins.means += 0.01
        fresh = make_state(50, seed=100 + step, device=device, first_id=next_id)
        next_id += 50
        state = concat(concat(state, twins), fresh)
        plan, messages = link.send(state, snapshot=step % 10 == 9)
        assert link.assembler.revision == link.revision
        assert not link.assembler.errors
        np.testing.assert_array_equal(assembled_rows(link.assembler), rows(state))
        for m in messages:
            assert len(m.ids) == len(m.chunks)
            assert m.revision_chunks == len(plan.chunks) + len(plan.removed)


def test_with_a_budget_nothing_shows_twice_or_goes_missing():
    """A Gaussian that moved between chunks is in exactly one of them."""
    g = torch.Generator().manual_seed(2)
    state = make_state(4000)
    link = Link(grid(2.0))
    link.send(state)
    for step in range(30):
        n = len(state)
        moving = torch.rand(n, generator=g) < 0.02
        state = copy(state)
        state.means[moving] += torch.randn(int(moving.sum()), 3, generator=g)
        link.send(state, budget=300.0, focus=(0.0, 0.0, 0.0))
        held = link.assembler.arrays()
        assert len(held["opacities"]) == len(state)  # no Gaussian twice, none lost
    # Once nothing changes, the rest drains and the map is exact.
    for _ in range(100):
        plan, _ = link.send(state, budget=300.0)
        if not plan.chunks and not plan.removed:
            break
    np.testing.assert_array_equal(assembled_rows(link.assembler), rows(state))


def held_ids(assembler):
    rest = assembler.arrays()["sh_rest"].reshape(-1, 45)
    return np.unique(rest[:, -1].astype(np.int64), return_counts=True)


def tagged(state):
    """The state with each Gaussian's id in its last coefficient, to see who is held."""
    state = copy(state)
    state.sh_rest[:, -1] = state.ids.float()
    return state


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("unique", [True, False])
def test_under_a_budget_every_gaussian_is_held_once(device, unique):
    """Moves, clones and octree splits under a tight budget: never held twice.

    With unique ids, as the online map gives them, the rest then drains and
    the subscriber holds the map exactly. Clones that keep sharing their
    parent's id are held once too, but may trade places for ever.
    """
    g = torch.Generator().manual_seed(6)
    state = tagged(make_state(3000, device=device))
    next_id = 3000
    link = Link(sc.ChunkOptions(chunk_size=0.25, levels=5, capacity=400), message_bytes=500.0)
    link.send(state, snapshot=True)
    for step in range(40):
        n = len(state)
        state = copy(state)
        moving = (torch.rand(n, generator=g) < 0.05).to(device)
        state.means[moving] += (torch.randn(int(moving.sum()), 3, generator=g) * 1.5).to(device)
        if step % 4 == 3:  # clones, sharing their parent's id
            twins = select(state, torch.nonzero(torch.rand(n, generator=g) < 0.03
                                                ).flatten().to(device))
            twins.means += 0.3
            state = concat(state, twins)
            if unique:
                rows_, new, next_id = sc.deduplicate_ids(state.ids, next_id)
                state.ids[rows_] = new
                state.sh_rest[rows_, -1] = new.float()
        link.send(state, budget=400.0, focus=(4.0, 4.0, 4.0))
        ids, held = held_ids(link.assembler)
        want_ids, want = np.unique(state.ids.cpu().numpy(), return_counts=True)
        have = dict(zip(ids.tolist(), held.tolist()))
        for i, c in zip(want_ids.tolist(), want.tolist()):
            assert have.get(i, 0) <= c, f"step {step}: id {i} held {have[i]} times for {c}"
        if step % 4 != 3:
            # Without new rows waiting, exactly the map's Gaussians are held,
            # or the clones still on their way.
            assert sum(have.values()) <= len(state)
    if not unique:
        return
    for _ in range(200):
        plan, _ = link.send(state, budget=400.0)
        if not plan.chunks and not plan.removed:
            break
    np.testing.assert_array_equal(assembled_rows(link.assembler), rows(state))


def test_empty_map_snapshot_is_one_message_without_chunks():
    link = Link()
    plan, messages = link.send(make_state(0), snapshot=True)
    assert len(messages) == 1
    m = messages[0]
    assert m.snapshot and m.revision_chunks == 0 and not m.ids and not m.removed_ids
    assert link.assembler.revision == 1 and link.assembler.count() == 0


def test_messages_are_bundled_within_the_size():
    state = make_state(6400)
    link = Link(message_bytes=1000.0, bytes_per_gaussian=1.0)
    plan, messages = link.send(state, snapshot=True)
    assert len(messages) > 5
    for m in messages:
        size = sum(len(c.opacities) for c in m.chunks) + 64 * len(m.chunks)
        assert size <= 1000 or len(m.chunks) == 1
        assert m.revision_chunks == 64


def test_assembler_waits_for_a_snapshot_when_joining_late():
    state = make_state(2000)
    sender = Link()
    sender.send(state, snapshot=True)
    late = sc.ChunkedMapAssembler()
    changed = copy(state)
    changed.sh_dc += 1.0
    _, messages = sender.send(changed)
    for m in messages:
        assert late.feed(m) == []
    assert late.needs_snapshot and late.revision is None
    _, messages = sender.send(changed, snapshot=True)
    for m in messages:
        late.feed(m)
    assert late.revision == sender.revision and not late.needs_snapshot
    np.testing.assert_array_equal(assembled_rows(late), rows(changed))


def test_assembler_holds_an_incomplete_revision_and_asks_after_a_gap():
    state = make_state(2000)
    link = Link(message_bytes=500.0)
    link.send(state, snapshot=True)
    changed = copy(state)
    changed.sh_dc += 1.0
    _, messages = link.send(changed, drop=True)
    assert len(messages) > 1
    for m in messages[:-1]:
        assert link.assembler.feed(m) == []  # incomplete: nothing applied
    assert link.assembler.revision == 1
    # The rest of that revision never comes; later ones pile up.
    for i in range(10):
        changed = copy(changed)
        changed.sh_dc += 1.0
        link.send(changed)
    assert link.assembler.revision == 1 and link.assembler.needs_snapshot
    link.send(changed, snapshot=True)
    assert link.assembler.revision == link.revision
    np.testing.assert_array_equal(assembled_rows(link.assembler), rows(changed))


def test_assembler_rejects_malformed_messages():
    from gaussian_splatting_msgs.msg import GaussianSplatsChunks
    a = sc.ChunkedMapAssembler()
    m = GaussianSplatsChunks(session=1, revision=1, revision_chunks=1, snapshot=True)
    m.ids = [3]
    assert a.feed(m) == [] and a.errors
    b = sc.ChunkedMapAssembler()
    m.ids = [3, 3]
    from gaussian_splatting_msgs.msg import GaussianSplats
    m.chunks = [GaussianSplats(), GaussianSplats()]
    b.feed(m)
    assert any("repeats" in e for e in b.errors)


@pytest.mark.parametrize("device", DEVICES)
def test_octree_splits_full_leaves_and_merges_empty_ones(device):
    options = sc.ChunkOptions(chunk_size=0.125, levels=4, capacity=500)
    planner = sc.ChunkPlanner(options)
    # A dense cluster in a sparse spread.
    g = torch.Generator().manual_seed(3)
    state = make_state(4000, extent=8.0, device=device)
    state.means[:3000] = (torch.rand(3000, 3, generator=g) * 0.8 + 1.0).to(device)
    plan = planner.plan(state)
    sizes = {c.key: len(c.rows) for c in plan.chunks}
    assert max(sizes.values()) <= 500
    levels = {sc.chunk_cube(k)[0] for k in sizes}
    assert min(levels) < 4 and 4 in levels  # small leaves where dense, top ones where sparse
    for c in plan.chunks:  # every Gaussian lies in its leaf's cube
        level, x, y, z = sc.chunk_cube(c.key)
        side = 0.125 * 2 ** level
        lo = torch.tensor([x, y, z], dtype=torch.float32) * side
        m = state.means[c.rows].cpu()
        assert ((m >= lo) & (m < lo + side)).all()
    # Thin the cluster out: its leaves merge back.
    sparse = select(state, torch.arange(len(state), device=device) >= 2900)
    link = Link(options)
    link.planner = planner
    link.assembler = sc.ChunkedMapAssembler()
    link.send(sparse, snapshot=True)
    assert len(planner.leaves) < len({sc.chunk_cube(k) for k in sizes}) + 64
    after = {sc.chunk_cube(k)[0] for k in planner.leaves}
    assert min(after) > min(levels)
    np.testing.assert_array_equal(assembled_rows(link.assembler), rows(sparse))


def test_octree_edits_assemble_to_the_map():
    """Leaves split and merge while the map changes; the subscriber keeps up."""
    g = torch.Generator().manual_seed(5)
    state = make_state(3000)
    next_id = 3000
    link = Link(sc.ChunkOptions(chunk_size=0.25, levels=5, capacity=300, move=0.0, scale=0.0,
                                rotation_deg=0.0, opacity=0.0, colour=0.0), message_bytes=3000.0)
    link.send(state, snapshot=True)
    for step in range(20):
        n = len(state)
        state = select(state, torch.rand(n, generator=g) > 0.05)
        n = len(state)
        state.means[torch.rand(n, generator=g) < 0.1] *= 0.9  # drift inwards: denser
        fresh = make_state(200, seed=200 + step, extent=2.0, first_id=next_id)
        next_id += 200
        state = concat(state, fresh)
        link.send(state)
        np.testing.assert_array_equal(assembled_rows(link.assembler), rows(state))
        assert not link.assembler.errors


# ---------------------------------------------------------------------------
# Through ROS

def spin_until(node, done, timeout):
    import rclpy
    deadline = time.monotonic() + timeout
    while not done() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.02)
    return done()


@pytest.mark.parametrize("transport", ["raw", "compressed"])
def test_publisher_through_the_transport(transport):
    rclpy = pytest.importorskip("rclpy")
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from std_srvs.srv import Trigger
    from gaussian_splatting_msgs.msg import GaussianSplatsChunks
    import gaussian_splatting_transport as gst

    rclpy.init()
    try:
        topic = f"/test_splat_chunks_{os.getpid()}_{transport}"
        node = rclpy.create_node(f"test_splat_chunks_{os.getpid()}")
        # Lossless, so that the map can be compared exactly.
        params = [rclpy.parameter.Parameter(
            topic[1:] + ".compressed.format", value="float32-shuffle-zstd")]
        publisher_node = rclpy.create_node(
            f"test_splat_chunks_pub_{os.getpid()}",
            parameter_overrides=params)
        pub = sc.ChunkedSplatPublisher(
            publisher_node, topic, frame_id="map", sh_degree=3,
            options=grid(2.0), message_bytes=200e3,
            revision_every=0.05, snapshot_every=0.0, log_every=0.0)
        assembler = sc.ChunkedMapAssembler()
        received = []

        def on_message(m):
            received.append(m)
            assembler.feed(m)

        qos = QoSProfile(history=HistoryPolicy.KEEP_ALL, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE)
        sub = gst.Subscriber(node, GaussianSplatsChunks, topic, on_message, qos,
                             transport=transport)
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(publisher_node)
        spinner = threading.Thread(target=executor.spin, daemon=True)
        spinner.start()

        state = make_state(20000)
        assert spin_until(node, pub.ready, 10.0), "the publisher never saw the subscriber"
        pub.submit(state, focus=(0.0, 0.0, 0.0))
        assert spin_until(node, lambda: assembler.revision == 1, 20.0)
        assert received[0].snapshot and len(received) > 1  # bundled into several messages
        np.testing.assert_array_equal(assembled_rows(assembler), rows(state))

        # A patch.
        changed = copy(state)
        changed.sh_dc[:2000] += 1.0
        assert spin_until(node, pub.ready, 10.0)
        pub.submit(changed)
        assert spin_until(node, lambda: assembler.revision == 2, 20.0)
        assert not received[-1].snapshot
        np.testing.assert_array_equal(assembled_rows(assembler), rows(changed))

        # A snapshot on request.
        client = node.create_client(Trigger, topic + "/request_snapshot")
        assert client.wait_for_service(timeout_sec=5.0)
        future = client.call_async(Trigger.Request())
        assert spin_until(node, future.done, 5.0) and future.result().success
        assert spin_until(node, pub.ready, 10.0)
        pub.submit(changed)
        assert spin_until(node, lambda: assembler.revision == 3, 20.0)
        assert received[-1].snapshot
        np.testing.assert_array_equal(assembled_rows(assembler), rows(changed))
        assert not assembler.errors

        pub.close()
        sub.destroy()
        executor.shutdown()
        publisher_node.destroy_node()
        node.destroy_node()
    finally:
        rclpy.try_shutdown()


@pytest.mark.parametrize("device", DEVICES[1:])
def test_device_and_cpu_plan_alike(device):
    """The same edits planned on the GPU and the CPU send the same chunks."""
    a, b = sc.ChunkPlanner(sc.ChunkOptions()), sc.ChunkPlanner(sc.ChunkOptions())
    state = make_state(20000, seed=4)
    for step in range(5):
        pa = a.plan(to(state, device), focus=(1.0, 2.0, 3.0), budget=5000.0)
        pb = b.plan(state, focus=(1.0, 2.0, 3.0), budget=5000.0)
        assert [c.key for c in pa.chunks] == [c.key for c in pb.chunks]
        assert pa.removed == pb.removed
        state = copy(state)
        state.means[step::7] += 0.3
    assert math.isfinite(pa.dirty)
