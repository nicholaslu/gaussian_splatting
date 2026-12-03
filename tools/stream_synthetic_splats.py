#!/usr/bin/env python3
"""Stream splats shaped like a feed-forward model's output, to measure timing.

A pixel-aligned feed-forward model (pixelSplat, MVSplat, DepthSplat, Depth
Anything 3's Gaussian head, ...) predicts one Gaussian per input pixel, so a
reconstruction from V views of H x W pixels is always V*H*W splats, replaced
wholesale by the next one. This publishes messages of that shape at a fixed
rate: each view's pixels are unprojected onto a rippling surface in front of a
virtual camera, and the ripple moves every message so that every message
differs. Each message is stamped just before it is published, so a subscriber
can measure the transport from header.stamp.

    # DepthSplat's two-view 256x256 setting, at 10 Hz for 20 s
    stream_synthetic_splats.py --views 2 --height 256 --width 256 --rate 10

    # the same stream as a subscriber sees it: rate, size and latency
    stream_synthetic_splats.py --probe

    # a count that changes every message, as an optimised map's does
    stream_synthetic_splats.py --views 32 --height 252 --width 252 --vary-count 0.02

    # received compressed, as across a link; the streamer encodes only while
    # something subscribes to <topic>/compressed
    stream_synthetic_splats.py --probe --transport compressed

Building a message is timed separately from publishing it, since a real
model's node pays both after inference. Publishing goes through
gaussian_splatting_transport, so its time includes encoding whenever the
compressed topic has a subscriber.
"""

import argparse
import array
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy)

from gaussian_splatting_msgs.msg import GaussianSplats
import gaussian_splatting_transport as gst
from rclpy.parameter import Parameter

SH_C0 = 0.28209479177387814


def f32(a):
    """array('f') from a numpy array, by its bytes; see publish_gaussian_ply.py."""
    contiguous = np.ascontiguousarray(a, dtype=np.float32).reshape(-1)
    result = array.array("f")
    result.frombytes(memoryview(contiguous).cast("B"))
    return result


class Scene:
    """The parts of the stream that do not change from message to message."""

    def __init__(self, views, height, width, sh_degree, fov_deg=60.0):
        self.views = views
        self.height = height
        self.width = width
        self.sh_degree = sh_degree
        n = views * height * width
        tan_half = math.tan(math.radians(fov_deg) / 2.0)
        v, u = np.meshgrid(
            (np.arange(height) + 0.5) / height * 2.0 - 1.0,
            (np.arange(width) + 0.5) / width * 2.0 - 1.0, indexing="ij")
        # A ray per pixel in a camera looking along +x, z up, as REP-103 has it.
        rays = np.stack(
            [np.ones_like(u), -u * tan_half, -v * tan_half * height / width], axis=-1)
        self.rays = []
        self.yaws = []
        for k in range(views):
            yaw = (k - (views - 1) / 2.0) * math.radians(fov_deg) * 0.8
            c, s = math.cos(yaw), math.sin(yaw)
            rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            self.rays.append((rays @ rot.T).reshape(-1, 3).astype(np.float32))
            self.yaws.append(yaw)
        self.u = np.tile(u.reshape(-1), views).astype(np.float32)
        self.v = np.tile(v.reshape(-1), views).astype(np.float32)
        # About a pixel's footprint at unit depth, scaled by depth per message.
        self.pixel_angle = 2.0 * tan_half / width
        self.quats = np.tile(np.array([0.0, 0.0, 0.0, 1.0], np.float32), (n, 1))
        self.opacities = np.full(n, 0.9, np.float32)
        rgb = np.stack(
            [0.5 + 0.5 * self.u, 0.5 + 0.5 * self.v, np.full(n, 0.6, np.float32)], axis=-1)
        self.sh_dc = ((rgb - 0.5) / SH_C0).astype(np.float32)
        coefficients = (sh_degree + 1) ** 2 - 1
        self.sh_rest = np.zeros((n, coefficients, 3), np.float32)
        self.count = n

    def message(self, t, frame_id, count=None):
        """The message at time t, of its first `count` splats (default: all)."""
        n = self.count if count is None else count
        depth = 3.0 + 0.4 * np.sin(4.0 * self.u[:n] + 2.0 * t) * np.cos(3.0 * self.v[:n] - t)
        rays = np.concatenate(self.rays, axis=0)[:n]
        means = rays * depth[:, None]
        scale = (depth * self.pixel_angle * 0.7).astype(np.float32)
        msg = GaussianSplats()
        msg.header.frame_id = frame_id
        msg.type = GaussianSplats.TYPE_3DGS
        msg.rasterize_mode = GaussianSplats.RASTERIZE_MODE_CLASSIC
        msg.eps2d = 0.3
        msg.sh_degree = self.sh_degree
        msg.means = f32(means)
        msg.scales = f32(np.repeat(scale[:, None], 3, axis=1))
        msg.quats = f32(self.quats[:n])
        msg.opacities = f32(self.opacities[:n])
        msg.sh_dc = f32(self.sh_dc[:n])
        msg.sh_rest = f32(self.sh_rest[:n])
        return msg

    def message_bytes(self):
        coefficients = (self.sh_degree + 1) ** 2
        return self.count * 4 * (3 + 3 + 4 + 1 + 3 * coefficients)


def qos_profile(args):
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST, depth=args.depth,
        reliability=(ReliabilityPolicy.BEST_EFFORT if args.best_effort
                     else ReliabilityPolicy.RELIABLE),
        durability=DurabilityPolicy.VOLATILE)


def percentile(values, q):
    return float(np.percentile(np.asarray(values), q)) if values else float("nan")


class Streamer(Node):

    def __init__(self, args):
        super().__init__("synthetic_splat_streamer")
        self.args = args
        self.scene = Scene(args.views, args.height, args.width, args.sh_degree)
        self.rng = np.random.default_rng(0)
        self.publisher = gst.Publisher(self, GaussianSplats, args.topic, qos_profile(args))
        if args.format:
            prefix = gst.parameter_prefix(self, self.publisher.topic_name)
            self.set_parameters([Parameter(f"{prefix}.compressed.format", value=args.format)])
        self.get_logger().info(
            f"{self.scene.count} splats per message, {self.scene.message_bytes() / 1e6:.1f} MB, "
            f"at {args.rate} Hz on {args.topic}")

    def run(self):
        period = 1.0 / self.args.rate
        start = time.monotonic()
        next_tick = start
        builds, publishes, sent = [], [], 0
        report = start + 1.0
        while rclpy.ok() and time.monotonic() - start < self.args.duration:
            now = time.monotonic()
            if now < next_tick:
                time.sleep(next_tick - now)
            next_tick += period
            # Running late drops ticks rather than bursting to catch up.
            next_tick = max(next_tick, time.monotonic())
            t0 = time.monotonic()
            count = None
            if self.args.vary_count > 0:
                # A different count every message, as a growing and pruned map
                # sends: the display reallocates for each one.
                drop = int(self.rng.integers(1, max(2, int(self.scene.count * self.args.vary_count))))
                count = self.scene.count - drop
            msg = self.scene.message(t0 - start, self.args.frame_id, count)
            t1 = time.monotonic()
            msg.header.stamp = self.get_clock().now().to_msg()
            self.publisher.publish(msg)
            t2 = time.monotonic()
            builds.append((t1 - t0) * 1e3)
            publishes.append((t2 - t1) * 1e3)
            sent += 1
            if t2 >= report:
                self.get_logger().info(
                    f"{sent} sent; build {np.mean(builds):.1f} ms, "
                    f"publish {np.mean(publishes):.1f} ms (p95 {percentile(publishes, 95):.1f})")
                builds, publishes, sent = [], [], 0
                report = t2 + 1.0


class Probe(Node):

    def __init__(self, args):
        super().__init__("synthetic_splat_probe")
        self.latencies = []
        self.sizes = []
        self.subscriber = gst.Subscriber(
            self, GaussianSplats, args.topic, self.on_message, qos_profile(args),
            transport=args.transport)
        self.create_timer(1.0, self.report)

    def on_message(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        now = self.get_clock().now().nanoseconds * 1e-9
        self.latencies.append((now - stamp) * 1e3)
        self.sizes.append(len(msg.means) // 3)

    def report(self):
        if not self.latencies:
            self.get_logger().info("no messages")
            return
        self.get_logger().info(
            f"{len(self.latencies)} received, {self.sizes[-1]} splats; stamp to callback "
            f"median {percentile(self.latencies, 50):.1f} ms, "
            f"p95 {percentile(self.latencies, 95):.1f} ms")
        self.latencies, self.sizes = [], []


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--topic", default="/gaussian_splats")
    parser.add_argument("--frame-id", default="map")
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--sh-degree", type=int, default=2, choices=range(0, 4))
    parser.add_argument("--rate", type=float, default=10.0, help="messages per second")
    parser.add_argument("--duration", type=float, default=20.0, help="seconds")
    parser.add_argument("--depth", type=int, default=1, help="QoS history depth")
    parser.add_argument("--best-effort", action="store_true")
    parser.add_argument("--vary-count", type=float, default=0.0,
                        help="drop a random 1 to this fraction of the splats from each message, "
                             "so that every message has a different count; 0: constant")
    parser.add_argument("--probe", action="store_true",
                        help="subscribe and report timing instead of publishing")
    parser.add_argument("--transport", default="raw", choices=("raw", "compressed"),
                        help="the transport the probe subscribes through")
    parser.add_argument("--format", choices=(gst.INT_STEP_ZSTD, gst.FLOAT32_SHUFFLE_ZSTD),
                        help="the compressed transport's format; int-step-zstd by default")
    args = parser.parse_args()

    rclpy.init()
    try:
        if args.probe:
            rclpy.spin(Probe(args))
        else:
            Streamer(args).run()
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
