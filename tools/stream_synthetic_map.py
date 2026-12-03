#!/usr/bin/env python3
"""Grow a synthetic splat map and publish it in chunks, to try a subscriber.

A camera flies a lawnmower path over rippled ground. At every step it maps
the ground under it, as an online map does: it adds Gaussians around itself,
refines some of those already nearby (colour and opacity change), and prunes
a few. The map goes out through splat_chunks.ChunkedSplatPublisher as
GaussianSplatsChunks revisions, on <topic> and <topic>/compressed, with the
snapshot service on <topic>/request_snapshot, as online_splat_map.py
--publish-chunks publishes a real one.

    # 10,000 Gaussians a step, 2 steps a second, up to 2 million
    stream_synthetic_map.py --topic /splat_map

    # within 5 MB/s, as across a link, planned on the GPU
    stream_synthetic_map.py --topic /splat_map --budget 5 --device cuda

    # the reference subscriber, which checks what it holds
    splat_chunks.py --topic /splat_map --transport compressed

In RViz, add a GaussianSplattingChunks display on /splat_map or
/splat_map/compressed, with the fixed frame "map".
"""

import argparse
import math
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import splat_chunks as sc  # noqa: E402

SH_C0 = 0.28209479177387814


class SyntheticMap:
    """The map, as tensors on one device, and the camera that grows it."""

    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.generator = torch.Generator(device=self.device).manual_seed(args.seed)
        self.rest = 3 * ((args.sh_degree + 1) ** 2 - 1)
        d = self.device
        self.ids = torch.zeros(0, dtype=torch.int64, device=d)
        self.means = torch.zeros(0, 3, device=d)
        self.scales = torch.zeros(0, 3, device=d)
        self.quats = torch.zeros(0, 4, device=d)
        self.opacities = torch.zeros(0, device=d)
        self.sh_dc = torch.zeros(0, 3, device=d)
        self.sh_rest = torch.zeros(0, self.rest, device=d)
        self.next_id = 0
        self.step_index = 0

    def rand(self, *shape):
        return torch.rand(*shape, generator=self.generator, device=self.device)

    def randn(self, *shape):
        return torch.randn(*shape, generator=self.generator, device=self.device)

    def camera(self):
        """A lawnmower path over the area: rows along x, 2 m apart along y."""
        a = self.args
        travelled = self.step_index * a.speed / a.rate
        row = int(travelled // a.area)
        along = travelled % a.area
        x = along if row % 2 == 0 else a.area - along
        y = (row * 2.0) % a.area
        return torch.tensor([x, y, 3.0], device=self.device)

    @staticmethod
    def ground(xy):
        return 0.3 * torch.sin(xy[:, 0]) * torch.cos(0.7 * xy[:, 1])

    def near(self, centre, radius):
        return ((self.means[:, :2] - centre[:2]).norm(dim=1) < radius).nonzero().squeeze(1)

    def step(self):
        a = self.args
        centre = self.camera()
        # Refine and prune around the camera first, then add.
        nearby = self.near(centre, 2.0 * a.radius)
        if nearby.numel():
            pick = nearby[self.rand(nearby.numel()) < a.refine]
            self.sh_dc[pick] += 0.3 * self.randn(pick.numel(), 3)
            self.opacities[pick] = (self.opacities[pick] + 0.1 * self.randn(pick.numel())
                                    ).clamp(0.05, 0.99)
            drop = nearby[self.rand(nearby.numel()) < a.prune]
            keep = torch.ones(len(self.ids), dtype=torch.bool, device=self.device)
            keep[drop] = False
            for name in ("ids", "means", "scales", "quats", "opacities", "sh_dc", "sh_rest"):
                setattr(self, name, getattr(self, name)[keep])

        n = min(a.per_step, max(0, a.max_count - len(self.ids)))
        if n:
            angle = 2 * math.pi * self.rand(n)
            r = a.radius * self.rand(n).sqrt()
            xy = centre[:2] + torch.stack([r * torch.cos(angle), r * torch.sin(angle)], 1)
            z = self.ground(xy) + 0.01 * self.randn(n)
            height = (z + 0.3) / 0.6
            rgb = torch.stack([0.3 + 0.4 * height, 0.5 - 0.2 * height, 0.2 + 0.1 * height], 1)
            rgb = (rgb + 0.05 * self.randn(n, 3)).clamp(0, 1)
            scales = 0.02 + 0.05 * self.rand(n, 3)
            scales[:, 2] *= 0.2
            quats = self.randn(n, 4)
            quats = quats / quats.norm(dim=1, keepdim=True)
            self.ids = torch.cat([self.ids, torch.arange(self.next_id, self.next_id + n,
                                                         device=self.device)])
            self.next_id += n
            self.means = torch.cat([self.means, torch.cat([xy, z[:, None]], 1)])
            self.scales = torch.cat([self.scales, scales])
            self.quats = torch.cat([self.quats, quats])
            self.opacities = torch.cat([self.opacities, 0.6 + 0.35 * self.rand(n)])
            self.sh_dc = torch.cat([self.sh_dc, (rgb - 0.5) / SH_C0])
            self.sh_rest = torch.cat([self.sh_rest, 0.05 * self.randn(n, self.rest)])
        self.step_index += 1
        return centre

    def state(self):
        """A copy the publisher's thread can plan on while the map changes."""
        return sc.MapState(self.ids.clone(), self.means.clone(), self.scales.clone(),
                           self.quats.clone(), self.opacities.clone(), self.sh_dc.clone(),
                           self.sh_rest.clone())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--topic", default="/splat_map")
    parser.add_argument("--frame-id", default="map")
    parser.add_argument("--rate", type=float, default=2.0, help="mapping steps per second")
    parser.add_argument("--duration", type=float, default=0.0, help="seconds; 0: until stopped")
    parser.add_argument("--per-step", type=int, default=10000, help="Gaussians added per step")
    parser.add_argument("--max-count", type=int, default=2000000,
                        help="stop adding at this many; refining and pruning go on")
    parser.add_argument("--area", type=float, default=30.0, help="side of the area, m")
    parser.add_argument("--speed", type=float, default=1.0, help="camera speed, m/s")
    parser.add_argument("--radius", type=float, default=1.5, help="mapped around the camera, m")
    parser.add_argument("--refine", type=float, default=0.05,
                        help="fraction of nearby Gaussians changed per step")
    parser.add_argument("--prune", type=float, default=0.005,
                        help="fraction of nearby Gaussians removed per step")
    parser.add_argument("--sh-degree", type=int, default=1, choices=range(0, 4))
    parser.add_argument("--chunk-size", type=float, default=0.5, help="smallest chunk side, m")
    parser.add_argument("--chunk-capacity", type=int, default=65536)
    parser.add_argument("--budget", type=float, default=0.0, help="MB/s; 0: no limit")
    parser.add_argument("--message-size", type=float, default=4.0, help="MB")
    parser.add_argument("--publish-every", type=float, default=1.0, help="seconds per revision")
    parser.add_argument("--snapshot-every", type=float, default=60.0, help="seconds")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu",
                        help="where the map lives and the chunks are planned, e.g. cuda")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    import rclpy
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor

    rclpy.init()
    node = rclpy.create_node("stream_synthetic_map")
    options = sc.ChunkOptions(chunk_size=args.chunk_size, capacity=args.chunk_capacity)
    publisher = sc.ChunkedSplatPublisher(
        node, args.topic, frame_id=args.frame_id, sh_degree=args.sh_degree, options=options,
        budget=args.budget * 1e6, message_bytes=args.message_size * 1e6,
        revision_every=args.publish_every, snapshot_every=args.snapshot_every)
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin():
        try:
            executor.spin()
        except ExternalShutdownException:
            pass

    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()
    print(f"publishing on {publisher.pub.topic_name}; snapshots on "
          f"{publisher.pub.topic_name}/request_snapshot")

    world = SyntheticMap(args)
    start = time.monotonic()
    next_step = start
    last_log = start
    try:
        while rclpy.ok() and (args.duration <= 0 or time.monotonic() - start < args.duration):
            focus = world.step()
            if publisher.ready():
                publisher.submit(world.state(), focus)
            now = time.monotonic()
            if now - last_log >= 10.0:
                print(f"{now - start:6.1f} s: {len(world.ids):,} Gaussians")
                last_log = now
            next_step += 1.0 / args.rate
            time.sleep(max(0.0, next_step - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        publisher.close(wait=False)
        executor.shutdown()
        # Before the node goes: on Humble, a spin still in progress then aborts.
        spinner.join(timeout=5)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
