#!/usr/bin/env python3
"""Run ReSplat over a posed image sequence and publish each reconstruction.

This stands in for a camera on a moving robot: a window slides along a COLMAP
sequence, and each step reconstructs the window's views with ReSplat
(https://github.com/cvg/resplat, MIT) and publishes the Gaussians as a
gaussian_splatting_msgs/GaussianSplats message, as fast as inference allows or
at --rate. Each stage is timed, and a CSV row is written per message.

ReSplat itself is imported from --resplat-root at run time; nothing of it is
copied here. It needs ReSplat's Python environment with ROS on the path:

    source /opt/ros/humble/setup.bash
    source <workspace>/install/setup.bash        # gaussian_splatting_msgs
    source ~/ff-resplat/venv/bin/activate
    python resplat_stream.py --resplat-root ~/ff-resplat/resplat \\
        --scene ~/ff-resplat/data/dl3dv-colmap-demo/<scene>

Frames. ReSplat works relative to the middle context camera, and its
renderer reads the spherical harmonics in that frame. So the Gaussians are
published untouched in frame --frame-id, and a transform stamped with the
message places that frame at the middle camera's pose in --world-frame, the
COLMAP world. Moving the data instead would mean rotating the harmonics
too. A static transform from --map-frame to the COLMAP world puts the
cameras' mean up direction along +z and their centre at the origin, so
RViz's orbit view works.

What is published is exactly what ReSplat's gsplat decoder draws:
- world covariances, decomposed into scales and a rotation;
- degree 3 harmonics, read as world-frame (ReSplat sets no_rotate_sh);
- linear opacities;
- RASTERIZE_MODE_ANTIALIASED with eps2d 0.1, as its rasterisation call has.
"""

import argparse
import array
import csv
import importlib
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
import torch
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from gaussian_splatting_msgs.msg import GaussianSplats

PRESETS = {
    # name: (experiment, checkpoint, overrides, views, max_resolution)
    "small8": ("dl3dv", "pretrained/resplat-small-dl3dv-256x448-view8-548993fe.pth",
               ["model.encoder.monodepth_vit_type=vits",
                "model.encoder.gaussian_regressor_channels=256"], 8, 448),
    "base8": ("dl3dv", "pretrained/resplat-base-dl3dv-256x448-view8-1934a04c.pth",
              [], 8, 448),
    # Trained without the refinement stage: run it with --num-refine 0.
    "large8": ("dl3dv", "pretrained/resplat-large-dl3dv-256x448-view8-62f1703a.pth",
               ["model.encoder.monodepth_vit_type=vitl",
                "model.encoder.gaussian_regressor_channels=768"], 8, 448),
    "base32": ("dl3dv", "pretrained/resplat-base-dl3dv-256x448-view32-439b63a6.pth",
               [], 32, 448),
    "re10k2": ("re10k", "pretrained/resplat-base-re10k-256x256-view2-b90d1b53.pth",
               [], 2, 256),
}


def f32(a):
    contiguous = np.ascontiguousarray(a, dtype=np.float32).reshape(-1)
    result = array.array("f")
    result.frombytes(memoryview(contiguous).cast("B"))
    return result


def matrix_to_quat_xyzw(m):
    """Rotation matrices [..., 3, 3] to unit quaternions [..., 4], x y z w."""
    m00, m11, m22 = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    q = torch.stack([
        1.0 + m00 - m11 - m22,
        1.0 - m00 + m11 - m22,
        1.0 - m00 - m11 + m22,
        1.0 + m00 + m11 + m22,
    ], dim=-1).clamp_min(0.0).sqrt() * 0.5
    # Signs from the off-diagonal terms, relative to w; w >= 0 throughout.
    q[..., 0] = torch.copysign(q[..., 0], m[..., 2, 1] - m[..., 1, 2])
    q[..., 1] = torch.copysign(q[..., 1], m[..., 0, 2] - m[..., 2, 0])
    q[..., 2] = torch.copysign(q[..., 2], m[..., 1, 0] - m[..., 0, 1])
    return q / q.norm(dim=-1, keepdim=True)


def gaussians_to_arrays(g):
    """ReSplat's Gaussians (batch 1) as the message's definitional arrays."""
    cov = g.covariances[0].float()
    cov = 0.5 * (cov + cov.transpose(-1, -2))
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    scales = eigenvalues.clamp_min(1e-12).sqrt()
    flip = torch.linalg.det(eigenvectors) < 0
    eigenvectors[flip, :, 2] *= -1.0
    quats = matrix_to_quat_xyzw(eigenvectors)
    harmonics = g.harmonics[0].float()               # [G, 3, d_sh]
    sh_dc = harmonics[..., 0]                         # [G, 3]
    sh_rest = harmonics[..., 1:].permute(0, 2, 1)     # [G, d_sh - 1, 3]
    out = {
        "means": g.means[0].float(), "scales": scales, "quats": quats,
        "opacities": g.opacities[0].float().reshape(-1), "sh_dc": sh_dc, "sh_rest": sh_rest,
    }
    return {k: v.contiguous().cpu().numpy() for k, v in out.items()}, harmonics.shape[-1]


def quat_xyzw_to_matrix(q):
    x, y, z, w = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)


def covariance_error(g, arrays):
    """Largest error of R diag(s^2) R^T against ReSplat's covariances, relative."""
    cov = g.covariances[0].double()
    r = quat_xyzw_to_matrix(torch.from_numpy(arrays["quats"]).double().to(cov.device))
    s = torch.from_numpy(arrays["scales"]).double().to(cov.device)
    rebuilt = r @ torch.diag_embed(s * s) @ r.transpose(-1, -2)
    scale = cov.abs().amax(dim=(-1, -2)).clamp_min(1e-30)
    return float(((rebuilt - cov).abs().amax(dim=(-1, -2)) / scale).max())


def transform_msg(stamp, parent, child, matrix):
    t = TransformStamped()
    t.header.stamp = stamp
    t.header.frame_id = parent
    t.child_frame_id = child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (
        float(v) for v in matrix[:3, 3])
    q = matrix_to_quat_xyzw(torch.tensor(matrix[:3, :3], dtype=torch.float64)).numpy()
    t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, \
        t.transform.rotation.w = (float(v) for v in q)
    return t


def alignment(c2w):
    """map <- COLMAP world: the cameras' mean up along +z, their centre at 0."""
    up = -c2w[:, :3, 1].mean(axis=0)
    up /= np.linalg.norm(up)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(up, z)
    s, c = np.linalg.norm(axis), float(np.dot(up, z))
    if s < 1e-8:
        r = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = axis / s
        kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        r = np.eye(3) + s * kx + (1 - c) * kx @ kx
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = -r @ c2w[:, :3, 3].mean(axis=0)
    return m


class ReSplatStream(Node):

    def __init__(self, args):
        super().__init__("resplat_stream")
        self.args = args
        root = Path(args.resplat_root).resolve()
        sys.path.insert(0, str(root / "scripts"))
        sys.path.insert(0, str(root))
        self.ic = importlib.import_module("infer_colmap")
        experiment, checkpoint, overrides, views, max_resolution = PRESETS[args.preset]
        self.views = args.views or views

        scene = self.ic.load_colmap_scene(args.scene, "sparse/0", args.images_dir)
        self.c2w = scene["c2w"].astype(np.float32)
        self.K = scene["intrinsics"].astype(np.float32)
        first = self.ic.Image.open(scene["image_paths"][0])
        self.shape = self.ic.compute_target_shape(
            first.size[1], first.size[0], args.max_resolution or max_resolution)
        t0 = time.monotonic()
        # Decoded once up front: a camera delivers frames in memory.
        self.images = self.ic.load_and_preprocess_images(scene["image_paths"], *self.shape)
        self.get_logger().info(
            f"{len(self.images)} frames at {self.shape[0]}x{self.shape[1]} "
            f"loaded in {time.monotonic() - t0:.1f} s")

        cwd = Path.cwd()
        try:
            os.chdir(root)  # checkpoints and configs are relative to the repository
            self.encoder, self.decoder, self.data_shim = self.ic.build_model(
                experiment, checkpoint, args.num_refine, self.shape, overrides, "cuda:0")
        finally:
            os.chdir(cwd)

        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.RELIABLE,
                         durability=(DurabilityPolicy.TRANSIENT_LOCAL if args.hold
                                     else DurabilityPolicy.VOLATILE))
        self.publisher = self.create_publisher(GaussianSplats, args.topic, qos)
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self.map_transform = transform_msg(
            self.get_clock().now().to_msg(), args.map_frame, args.world_frame,
            alignment(self.c2w))
        self.static_tf.sendTransform(self.map_transform)
        self.log = open(args.csv, "w", newline="") if args.csv else None
        self.writer = csv.writer(self.log) if self.log else None
        if self.writer:
            self.writer.writerow(["step", "start", "gaussians", "mb", "encoder_ms", "refine_ms",
                                  "convert_ms", "message_ms", "publish_ms", "total_ms"])

    @torch.no_grad()
    def reconstruct(self, indices):
        ic = self.ic
        c2w = torch.from_numpy(self.c2w[indices])
        K = torch.from_numpy(self.K[indices])
        images = self.images[indices]
        batch = ic.build_batch(images, images, c2w, c2w, K, K, self.args.near, self.args.far,
                               "stream", "cuda:0")
        batch = self.data_shim(batch)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        out = self.encoder(batch["context"], global_step=0, deterministic=False,
                           visualization_dump=None)
        gaussians, features = (out["gaussians"], out.get("condition_features")) \
            if isinstance(out, dict) else (out, None)
        torch.cuda.synchronize()
        t1 = time.monotonic()
        if self.args.num_refine > 0 and features is not None:
            refined = self.encoder.forward_update(
                batch["context"], batch["target"], features, gaussians, self.decoder, None)
            gaussians = refined["gaussian"][-1]
        torch.cuda.synchronize()
        t2 = time.monotonic()
        arrays, d_sh = gaussians_to_arrays(gaussians)
        t3 = time.monotonic()
        if not getattr(self, "checked", False):
            self.checked = True
            self.get_logger().info(
                f"scales and rotations reproduce the covariances to "
                f"{covariance_error(gaussians, arrays):.2e} relative")
        return arrays, d_sh, (t1 - t0, t2 - t1, t3 - t2)

    def run(self):
        a = self.args
        n = len(self.images)
        starts = list(range(0, n - a.window + 1, a.stride))
        period = 1.0 / a.rate if a.rate > 0 else 0.0
        next_tick = time.monotonic()
        for step in range(a.steps or len(starts) * a.loops):
            if not rclpy.ok():
                break
            start = starts[step % len(starts)]
            indices = np.linspace(start, start + a.window - 1, self.views).round().astype(int)
            if period:
                time.sleep(max(0.0, next_tick - time.monotonic()))
                next_tick = max(next_tick + period, time.monotonic())
            t_begin = time.monotonic()
            arrays, d_sh, (t_enc, t_ref, t_conv) = self.reconstruct(indices)
            t4 = time.monotonic()
            msg = GaussianSplats()
            msg.header.frame_id = a.frame_id
            msg.type = GaussianSplats.TYPE_3DGS
            msg.rasterize_mode = GaussianSplats.RASTERIZE_MODE_ANTIALIASED
            msg.eps2d = 0.1
            msg.sh_degree = int(math.isqrt(d_sh)) - 1
            for field in ("means", "scales", "quats", "opacities", "sh_dc", "sh_rest"):
                setattr(msg, field, f32(arrays[field]))
            t5 = time.monotonic()
            stamp = self.get_clock().now().to_msg()
            msg.header.stamp = stamp
            pivot = self.c2w[indices[len(indices) // 2]]
            pivot_transform = transform_msg(stamp, a.world_frame, a.frame_id, pivot)
            if a.hold:
                # Latched with the message, so the pair outlives the stamp's
                # moment in RViz's tf cache. One message carries both, since
                # /tf_static keeps only the latest for late subscribers.
                self.static_tf.sendTransform([self.map_transform, pivot_transform])
            else:
                self.tf.sendTransform(pivot_transform)
            self.publisher.publish(msg)
            t6 = time.monotonic()
            count = len(arrays["opacities"])
            mb = sum(v.nbytes for v in arrays.values()) / 1e6
            row = [step, start, count, round(mb, 2)] + [round(1e3 * t, 2) for t in (
                t_enc, t_ref, t_conv, t5 - t4, t6 - t5, t6 - t_begin)]
            if self.writer:
                self.writer.writerow(row)
                self.log.flush()
            if step % 10 == 0:
                o = arrays["opacities"]
                self.get_logger().info(
                    f"step {step} frames {indices[0]}-{indices[-1]}: {count} Gaussians, "
                    f"{mb:.1f} MB; encoder {1e3 * t_enc:.0f} ms, refine {1e3 * t_ref:.0f} ms, "
                    f"convert {1e3 * t_conv:.0f} ms, message {1e3 * (t5 - t4):.0f} ms, "
                    f"publish {1e3 * (t6 - t5):.0f} ms; opacity {o.min():.3f}..{o.max():.3f}")
        if a.hold and rclpy.ok():
            # The last reconstruction stays latched; the model's memory is
            # not needed to serve it.
            del self.encoder, self.decoder
            torch.cuda.empty_cache()
            self.get_logger().info("holding the last reconstruction; Ctrl-C to stop")
            rclpy.spin(self)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--resplat-root", required=True)
    parser.add_argument("--scene", required=True, help="COLMAP scene directory")
    parser.add_argument("--images-dir", default="images_4")
    parser.add_argument("--preset", default="small8", choices=sorted(PRESETS))
    parser.add_argument("--views", type=int, help="context views; the preset's by default")
    parser.add_argument("--max-resolution", type=int)
    parser.add_argument("--num-refine", type=int, default=4)
    parser.add_argument("--window", type=int, default=60, help="frames spanned by the views")
    parser.add_argument("--stride", type=int, default=3, help="frames advanced per step")
    parser.add_argument("--steps", type=int, default=0, help="0: --loops passes")
    parser.add_argument("--loops", type=int, default=1)
    parser.add_argument("--rate", type=float, default=0.0, help="0: as fast as possible")
    parser.add_argument("--near", type=float, default=0.01)
    parser.add_argument("--far", type=float, default=200.0)
    parser.add_argument("--topic", default="/gaussian_splats")
    parser.add_argument("--frame-id", default="resplat_pivot")
    parser.add_argument("--world-frame", default="colmap")
    parser.add_argument("--map-frame", default="map")
    parser.add_argument("--csv", help="write a row of timings per message")
    parser.add_argument("--hold", action="store_true",
                        help="latch the last reconstruction and keep serving it")
    args = parser.parse_args()

    rclpy.init()
    try:
        ReSplatStream(args).run()
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
