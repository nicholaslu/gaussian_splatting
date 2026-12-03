#!/usr/bin/env python3
"""Build a Gaussian map online from a posed image stream, and keep improving it.

This stands in for a robot that sends posed images as it moves. The frames of a
COLMAP scene arrive in order at --fps, and one gsplat optimisation loop runs
the whole time over every frame received so far. New parts of the scene enter
the map in one of two ways (--init):

- feedforward: every --ff-every frames, ReSplat (https://github.com/cvg/resplat,
  MIT) reconstructs --ff-views of the frames so far: the latest, or spread
  over all of them (--ff-select). ReSplat predicts a Gaussian per 4x4 pixels
  of each view, so each newly arrived view contributes the Gaussians of the
  cells where the map, drawn from that view's camera, is mostly transparent
  (--alpha-threshold) or wrong (--error-threshold). With --pose-opt and
  --ff-refresh, each call is redone once every one of its views has had
  --settle-updates pose updates: its Gaussians, and those densified from
  them, are replaced by ReSplat's reconstruction from the corrected poses.
- sparse: each frame adds the COLMAP points it observes that the map does not
  have yet, initialised as gsplat's simple_trainer initialises SfM points. A
  SLAM system's landmarks would play this part on a robot (COLMAP's points,
  from a global bundle adjustment, are better than those).

- random: each frame adds --random-per-frame points scattered through its
  view at random depths, coloured from the image: no geometric prior at all.

--sparse-keep and --sparse-noise thin and perturb the COLMAP points, and
--pose-noise-deg and --pose-noise-trans jitter every pose (training, scoring
and ReSplat alike), for conditions closer to a robot's. --poses instead takes
the poses of the frames it covers from a tracker's output, an .npz with
`frames` and camera-to-world `c2w` already in the COLMAP frame; frames it
does not cover (the held-out ones, say) keep COLMAP's.

--pose-stream replays a tracker's poses as they changed: an .npz with the
moments `snap_t` (seconds) and `poses` [moments, frames, 4, 4], every
frame's best camera-to-world pose at that moment (NaN before it had one).
Frames arrive when they first have a pose, in that order. With
--pose-stream-live each later change is applied as it comes, and with
--pose-follow the Gaussians built from a frame (each carries its source
frame) move rigidly with it; otherwise frames keep their first pose.

While frames are still arriving, --recent-fraction of the steps are drawn
from the --recent newest frames, so that a new view is fitted soon after it
comes; once the last frame is in, every received frame is drawn alike. With
--fps 0 every frame is there from the start, so this is ordinary offline 3DGS
training: the reference the online map should approach. Densification is gsplat's 3DGS strategy, which stops growing at
--max-gaussians so that the iteration rate holds up.

The original 3DGS schedules its optimiser by step: the position rate decays,
opacities are reset, densification stops, SH degrees are added. The first
three are switches here, on the map's one step count:

- --means-lr-decay N: the position rate falls 100x over N steps
  (simple_trainer: 30000), but not below --means-lr-floor of where it
  started. A map that keeps growing has to go on fitting new places however
  long it runs, which a rate that keeps falling stops it doing. A decay of 1
  step is a constant rate of floor times the initial one.
- --reset-until N: every --reset-every steps until step N, every opacity is
  reset (simple_trainer resets every 3000 steps until 15000). gsplat's own
  reset is switched off, whatever its version: in 1.5.3 its test
  `step % reset_every == 0 & step > 0` is always false, and a release with
  the fix would otherwise reset behind this switch's back.
- --refine-stop N: densifying and pruning stop at step N (simple_trainer:
  15000). By default neither stops, and --max-gaussians bounds the count.

SH degrees are all drawn from the start, since the feed-forward
initialisation has them already; adding them over time scored 0.17 dB worse
offline. Scheduling the position rate by each Gaussian's age instead of the
map's step did no better either (Garden, frames over the whole 600 s: 25.94
dB against 25.92).

Every --test-every'th frame is held out. Every --eval-every seconds the map is
scored on the held-out frames, both those inside the stretch of the trajectory
received so far ("seen") and all of them; the clock pauses while it is scored.
The newest held-out frame passed so far is the "frontier": how good the map is
where the robot has just been. The scores go to <out>/metrics.csv, one row
per evaluation, and the final ones, with LPIPS, to <out>/summary.txt.

ReSplat is imported from --resplat-root at run time, as in resplat_stream.py,
and also reads the scene, in both modes. Run it in ReSplat's environment:

    python online_splat_map.py --resplat-root ~/ff-resplat/resplat \\
        --scene <colmap scene> --init feedforward --out results/online_ff

With --publish, the map also goes out as gaussian_splatting_msgs/GaussianSplats
on --topic every --publish-every seconds, in frame --frame-id (the COLMAP
world, aligned as resplat_stream.py aligns it); that needs ROS on the path.
With --publish-chunks it goes out as GaussianSplatsChunks instead
(gaussian_splatting_transport.chunks, docs/chunked_splat_streaming.md): every --publish-every
seconds a revision with the chunks that changed, the nearest to the newest
frame first, within --publish-budget. Chunks are the cubes of an octree, split
where they would hold more than --chunk-capacity Gaussians. Both go through
gaussian_splatting_transport, so a viewer on another machine subscribes to
<topic>/compressed.
"""

import argparse
import csv
import dataclasses
import importlib
import multiprocessing as mp
import math
import os
import queue
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.optimizers import SelectiveAdam
import gsplat.strategy.default
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import _update_param_with_optimizer, remove

# gsplat's own opacity reset, in DefaultStrategy.step_post_backward, is off;
# CappedStrategy resets instead (see --reset-until).
gsplat.strategy.default.reset_opa = lambda **kwargs: None

PRESETS = {
    # name: (experiment, checkpoint, overrides)
    "small8": ("dl3dv", "pretrained/resplat-small-dl3dv-256x448-view8-548993fe.pth",
               ["model.encoder.monodepth_vit_type=vits",
                "model.encoder.gaussian_regressor_channels=256"]),
    "base8": ("dl3dv", "pretrained/resplat-base-dl3dv-256x448-view8-1934a04c.pth", []),
    "base32": ("dl3dv", "pretrained/resplat-base-dl3dv-256x448-view32-439b63a6.pth", []),
}

SH_C0 = 0.28209479177387814


# ---------------------------------------------------------------------------
# Real spherical harmonics up to degree 3, in the 3DGS ordering, and their
# rotation. Coefficients c in one frame give the colour Y(d) . c for a
# direction d; in a frame rotated by R the same colour field has coefficients
# M c, where Y(d) M = Y(R^T d) for every d. M is found by least squares over
# many directions, which is exact since each degree's span is closed under
# rotation.

def sh_basis(d):
    x, y, z = d.unbind(-1)
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    return torch.stack([
        torch.full_like(x, SH_C0),
        -0.4886025119029199 * y, 0.4886025119029199 * z, -0.4886025119029199 * x,
        1.0925484305920792 * xy, -1.0925484305920792 * yz,
        0.31539156525252005 * (2.0 * zz - xx - yy), -1.0925484305920792 * xz,
        0.5462742152960396 * (xx - yy),
        -0.5900435899266435 * y * (3.0 * xx - yy), 2.890611442640554 * xy * z,
        -0.4570457994644658 * y * (4.0 * zz - xx - yy),
        0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
        -0.4570457994644658 * x * (4.0 * zz - xx - yy),
        1.445305721320277 * z * (xx - yy), -0.5900435899266435 * x * (xx - 3.0 * yy),
    ], dim=-1)


def sh_rotation(r):
    """[16, 16] M with Y(d) M = Y(r^T d): coefficients' change under rotation r."""
    g = torch.Generator().manual_seed(0)
    d = F.normalize(torch.randn(4096, 3, generator=g, dtype=torch.float64), dim=-1)
    r = torch.as_tensor(r, dtype=torch.float64)
    return torch.linalg.lstsq(sh_basis(d), sh_basis(d @ r)).solution


# ---------------------------------------------------------------------------
# Scene loading

def so3_exp(omega):
    """Rotation matrices [..., 3, 3] from axis-angle vectors [..., 3]."""
    theta = (omega * omega).sum(-1, keepdim=True).add(1e-12).sqrt()[..., None]
    x, y, z = omega.unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*omega.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device).expand_as(k)
    return eye + torch.sin(theta) / theta * k + (1 - torch.cos(theta)) / theta ** 2 * (k @ k)


def rotation_angle_deg(r):
    cos = ((r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    return torch.rad2deg(torch.acos(cos))


def read_points3d(path):
    """COLMAP points3D.bin as {point id: (xyz, rgb)}."""
    points = {}
    with open(path, "rb") as f:
        (count,) = struct.unpack("<Q", f.read(8))
        for _ in range(count):
            pid, x, y, z, r, g, b, _error, track = struct.unpack("<Q3d3BdQ", f.read(51))
            f.seek(8 * track, os.SEEK_CUR)
            points[pid] = ((x, y, z), (r, g, b))
    return points


# Per-Gaussian labels kept with the parameters, not trained: the ReSplat call,
# the source frame, and an id for --publish-chunks (int64, copied to the
# Gaussians densification splits or clones from it).
TAGS = ("chunk", "source", "uid")


def quat_multiply(a, b):
    """Hamilton product of wxyz quaternions."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], -1)


def matrix_to_quat_wxyz(m):
    m00, m11, m22 = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    q = torch.stack([1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22,
                     1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22],
                    dim=-1).clamp_min(0.0).sqrt() * 0.5
    q[..., 1] = torch.copysign(q[..., 1], m[..., 2, 1] - m[..., 1, 2])
    q[..., 2] = torch.copysign(q[..., 2], m[..., 0, 2] - m[..., 2, 0])
    q[..., 3] = torch.copysign(q[..., 3], m[..., 1, 0] - m[..., 0, 1])
    return F.normalize(q, dim=-1)


def ssim(a, b):
    """Mean SSIM of [1, 3, H, W] images, 11x11 Gaussian window of sigma 1.5."""
    k = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / (2 * 1.5 ** 2))
    k = (k / k.sum()).to(a.dtype)
    # The window is separable: blur the five maps together, rows then columns.
    x = torch.cat([a, b, a * a, b * b, a * b], 1)
    x = F.conv2d(x, k.view(1, 1, 1, 11).expand(15, 1, 1, 11), groups=15)
    x = F.conv2d(x, k.view(1, 1, 11, 1).expand(15, 1, 11, 1), groups=15)
    mu_a, mu_b, aa, bb, ab = x.split(3, 1)
    var_a = aa - mu_a ** 2
    var_b = bb - mu_b ** 2
    cov = ab - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / (
        (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return s.mean()


@dataclasses.dataclass
class CappedStrategy(DefaultStrategy):
    """gsplat's 3DGS densification, which stops growing at max_gaussians.

    Every reset_every steps before reset_until, every opacity is reset as the
    original 3DGS resets them; gsplat's own reset is off (see the imports).
    """

    max_gaussians: int = 0
    reset_until: int = 0

    def _grow_gs(self, params, optimizers, state, step):
        if self.max_gaussians and len(params["means"]) >= self.max_gaussians:
            return 0, 0
        return super()._grow_gs(params, optimizers, state, step)

    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        super().step_post_backward(params, optimizers, state, step, info, packed=packed)
        if 0 < step < self.reset_until and step % self.reset_every == 0:
            self.reset_opacities(params, optimizers)

    @torch.no_grad()
    def reset_opacities(self, params, optimizers):
        """gsplat's reset_opa: opacities down to twice the pruning threshold,
        and their optimiser moments cleared."""
        p = params["opacities"]
        cap = torch.logit(torch.tensor(self.prune_opa * 2.0, device=p.device))
        p.data.clamp_(max=cap)
        for key, v in optimizers["opacities"].state[p].items():
            if key != "step":
                v.zero_()


class Clock:
    """Stream time: wall time minus the time spent scoring."""

    def __init__(self):
        self.start = time.monotonic()
        self.paused = 0.0

    def now(self):
        return time.monotonic() - self.start - self.paused

    def pause(self):
        clock = self

        class Pause:
            def __enter__(self):
                torch.cuda.current_stream().synchronize()
                self.t = time.monotonic()

            def __exit__(self, *exc):
                torch.cuda.current_stream().synchronize()
                clock.paused += time.monotonic() - self.t

        return Pause()


# ---------------------------------------------------------------------------

class ReSplatRunner:
    """ReSplat's model and inference, from --resplat-root."""

    def __init__(self, root, preset, num_refine, image_paths, full_shape, device):
        sys.path.insert(0, str(Path(root) / "scripts"))
        sys.path.insert(0, root)
        self.ic = importlib.import_module("infer_colmap")
        self.device = device
        self.num_refine = num_refine
        experiment, checkpoint, overrides = PRESETS[preset]
        self.shape = self.ic.compute_target_shape(*full_shape, 448)
        cwd = Path.cwd()
        try:
            os.chdir(root)  # checkpoints and configs are relative to the repository
            self.encoder, self.decoder, self.data_shim = self.ic.build_model(
                experiment, checkpoint, num_refine, self.shape, overrides, device)
        finally:
            os.chdir(cwd)
        self.images = self.ic.load_and_preprocess_images(image_paths, *self.shape)
        self.K_norm = None

    @torch.no_grad()
    def run(self, indices, c2w, K_norm=None):
        ic = self.ic
        K = (K_norm if K_norm is not None else self.K_norm)[indices]
        images = self.images[indices]
        # ReSplat's point operations launch on the default stream whatever the
        # current one is, so ReSplat always runs there.
        with torch.cuda.stream(torch.cuda.default_stream()):
            batch = ic.build_batch(images, images, c2w, c2w, K, K, 0.01, 200.0, "online",
                                   self.device)
            batch = self.data_shim(batch)
            out = self.encoder(batch["context"], global_step=0, deterministic=False,
                               visualization_dump=None)
            gaussians, features = (out["gaussians"], out.get("condition_features")) \
                if isinstance(out, dict) else (out, None)
            if self.num_refine > 0 and features is not None:
                refined = self.encoder.forward_update(
                    batch["context"], batch["target"], features, gaussians, self.decoder, None)
                gaussians = refined["gaussian"][-1]

            # ReSplat works in the frame of the middle context camera.
            pivot = c2w[len(indices) // 2].to(self.device).double()
            r, t = pivot[:3, :3], pivot[:3, 3]
            means = (gaussians.means[0].double() @ r.T + t).float()
            cov = r @ gaussians.covariances[0].double() @ r.T
            cov = 0.5 * (cov + cov.transpose(-1, -2))
            eigenvalues, eigenvectors = torch.linalg.eigh(cov)
            flip = torch.linalg.det(eigenvectors) < 0
            eigenvectors[flip, :, 2] *= -1.0
            harmonics = gaussians.harmonics[0].double()  # [G, 3, 16]
            # The coefficients into the world frame.
            harmonics = harmonics @ sh_rotation(r.cpu()).to(self.device).T
            harmonics = harmonics.permute(0, 2, 1).float()  # [G, 16, 3]
            out = {
                "means": means,
                "quats": matrix_to_quat_wxyz(eigenvectors).float(),
                "scales": eigenvalues.clamp_min(1e-14).sqrt().log().float(),
                "opacities": torch.logit(
                    gaussians.opacities[0].float().clamp(1e-4, 1 - 1e-4)),
                "sh0": harmonics[:, :1].contiguous(),
                "shN": harmonics[:, 1:].contiguous(),
            }
        torch.cuda.synchronize()
        return out


def resplat_worker(spec, requests, results):
    """--ff-async: ReSplat in a process of its own, serving (frames, poses)."""
    root, preset, num_refine, image_paths, full_shape, K_norm = spec
    runner = ReSplatRunner(root, preset, num_refine, image_paths, full_shape, "cuda:0")
    runner.K_norm = torch.from_numpy(K_norm)
    results.put("ready")
    while True:
        request = requests.get()
        if request is None:
            return
        indices, c2w = request
        t0 = time.monotonic()
        g = runner.run(indices, torch.from_numpy(c2w))
        results.put(({k: v.cpu().numpy() for k, v in g.items()},
                     (time.monotonic() - t0) * 1e3))


class OnlineMap:

    def __init__(self, args):
        # Scripts building their own Namespace may predate these switches.
        for name, default in (("rasterize_mode", "antialiased"), ("means_lr_decay", 0),
                              ("means_lr_floor", 0.01), ("reset_until", 0),
                              ("refine_stop", 0)):
            if not hasattr(args, name):
                setattr(args, name, default)
        self.args = args
        self.device = "cuda:0"
        root = Path(args.resplat_root).resolve()
        sys.path.insert(0, str(root / "scripts"))
        sys.path.insert(0, str(root))
        self.ic = importlib.import_module("infer_colmap")
        scene = self.ic.load_colmap_scene(args.scene, "sparse/0", args.images_dir)
        n = len(scene["image_paths"])
        self.image_paths = scene["image_paths"]
        self.names = scene["image_names"]
        self.c2w = torch.from_numpy(scene["c2w"]).float()
        self.K_norm = torch.from_numpy(scene["intrinsics"]).float()
        self.point_ids = scene["point3D_ids"]

        # Images at full --images-dir resolution, for optimisation and scoring,
        # kept on the GPU as bytes.
        t0 = time.monotonic()
        images = []
        for path in scene["image_paths"]:
            images.append(torch.from_numpy(np.asarray(self.ic.Image.open(path).convert("RGB"))))
        images = torch.stack(images)  # [N, H, W, 3] uint8
        self.full_shape = tuple(images.shape[1:3])
        if args.downscale > 1:
            images = torch.cat([
                (F.interpolate(chunk.to(self.device).permute(0, 3, 1, 2).float(),
                               scale_factor=1.0 / args.downscale, mode="area")
                 .round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu())
                for chunk in images.split(16)])
        self.images = images.to(self.device)
        self.height, self.width = self.images.shape[1:3]
        k = self.K_norm.clone()
        k[:, 0] *= self.width
        k[:, 1] *= self.height
        self.Ks = k.to(self.device)
        print(f"{n} frames at {self.width}x{self.height} in {time.monotonic() - t0:.1f} s")

        self.test = [i for i in range(n) if i % args.test_every == 0]
        self.train = [i for i in range(n) if i % args.test_every != 0]
        centres = self.c2w[:, :3, 3]
        self.scene_scale = float(
            (centres - centres.mean(0)).norm(dim=-1).max()) * 1.1
        print(f"{len(self.train)} streamed, {len(self.test)} held out; "
              f"scene scale {self.scene_scale:.2f}")
        self.c2w_true = self.c2w.clone()
        if args.pose_noise_deg > 0 or args.pose_noise_trans > 0:
            # Independent jitter on every pose, as a tracker's per-frame error;
            # everything downstream, scoring included, sees only these poses.
            g = torch.Generator().manual_seed(args.seed + 1)
            omega = torch.randn(n, 3, generator=g) * math.radians(args.pose_noise_deg)
            angle = omega.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            k = omega / angle
            kx = torch.zeros(n, 3, 3)
            kx[:, 0, 1], kx[:, 0, 2], kx[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
            kx = kx - kx.transpose(1, 2)
            a = angle[:, :, None]
            rot = torch.eye(3) + a.sin() * kx + (1 - a.cos()) * kx @ kx
            self.c2w[:, :3, :3] = self.c2w[:, :3, :3] @ rot
            self.c2w[:, :3, 3] += torch.randn(n, 3, generator=g) * (
                args.pose_noise_trans * self.scene_scale)
            print(f"poses jittered by {args.pose_noise_deg} deg and "
                  f"{args.pose_noise_trans * self.scene_scale:.3f} units (1 sigma)")
        if getattr(args, "poses", ""):  # scripts building their own Namespace omit it
            z = np.load(args.poses)
            self.c2w[torch.as_tensor(z["frames"]).long()] = torch.as_tensor(z["c2w"]).float()
            print(f"poses of {len(z['frames'])} frames from {args.poses}")
        self.pose_stream = None
        if getattr(args, "pose_stream", ""):
            z = np.load(args.pose_stream)
            self.ps_t = z["snap_t"].astype(np.float64)
            self.ps_poses = torch.as_tensor(z["poses"])
            posed = torch.isfinite(self.ps_poses[:, :, 0, 0])
            self.ps_first = {}
            for f in range(n):
                k = torch.nonzero(posed[:, f])
                if len(k):
                    k = int(k[0])
                    self.ps_first[f] = float(self.ps_t[k])
                    self.c2w[f] = self.ps_poses[k, f]
            self.ps_applied = -1
            self.pose_stream = True
            print(f"pose stream of {len(self.ps_t)} moments from {args.pose_stream}; "
                  f"{len(self.ps_first)} frames posed")
        # The tracker's poses. With --pose-opt each received frame but the
        # first gets a correction, a rotation and a translation in its own
        # camera frame, optimised with the map; the first frame fixes the
        # gauge. Held-out frames get corrections only to be scored
        # (--align-test), fitted to the frozen map.
        self.c2w_dev = self.c2w.to(self.device)
        self.pose_delta = {}
        self.pose_optimizer = None
        self.test_delta = {}
        self.pose_updates = {}
        self.ff_calls = []

        if args.init == "feedforward":
            self.load_resplat(root)
        else:
            self.added_points = set()
            self.sfm_xyz = None
        if args.init == "sparse":
            self.points = read_points3d(os.path.join(args.scene, "sparse/0/points3D.bin"))
            if args.sparse_keep < 1.0 or args.sparse_noise > 0:
                # Fewer and noisier, as a SLAM system's landmarks would be.
                rng = np.random.default_rng(args.seed + 2)
                ids = sorted(self.points)
                kept = [p for p, u in zip(ids, rng.random(len(ids))) if u < args.sparse_keep]
                noise = rng.normal(0.0, args.sparse_noise * self.scene_scale, (len(kept), 3))
                self.points = {p: (tuple(np.add(self.points[p][0], e)), self.points[p][1])
                               for p, e in zip(kept, noise)}
                print(f"kept {len(kept)} of {len(ids)} SfM points, moved by "
                      f"{args.sparse_noise * self.scene_scale:.3f} units (1 sigma)")

        self.params = None
        self.optimizers = None
        self.strategy = CappedStrategy(
            refine_start_iter=args.refine_start,
            refine_stop_iter=args.refine_stop or 10 ** 9,
            reset_every=args.reset_every, refine_every=100,
            prune_scale3d=args.prune_scale3d, max_gaussians=args.max_gaussians,
            reset_until=args.reset_until)
        self.strategy_state = self.strategy.initialize_state(scene_scale=self.scene_scale)
        self.received = []
        self.streaming = True  # frames still to come
        self.step = 0
        self.next_uid = 0
        self.lock = threading.Lock()  # guards the parameters against the publisher

    # -- feed-forward initialisation -----------------------------------------

    def load_resplat(self, root):
        a = self.args
        self.ff_shape = self.ic.compute_target_shape(*self.full_shape, 448)
        # At ReSplat's size, averaged over each Gaussian's 4x4 pixels, to
        # compare the map against.
        self.ff_cells = F.avg_pool2d(
            self.ic.load_and_preprocess_images(self.image_paths, *self.ff_shape), 4)
        self.ff_times = []
        self.ff_pending = None
        spec = (str(root), a.preset, a.num_refine, self.image_paths, self.full_shape)
        k_norm = self.K_norm.numpy()
        if a.ff_async:
            # A process of its own: a thread would share Python's lock with
            # the optimisation, and ReSplat's many small launches starve it.
            ctx = mp.get_context("spawn")
            self.ff_requests, self.ff_results = ctx.Queue(), ctx.Queue()
            self.ff_process = ctx.Process(target=resplat_worker, daemon=True,
                                          args=(spec + (k_norm,), self.ff_requests,
                                                self.ff_results))
            self.ff_process.start()
            assert self.ff_results.get() == "ready"
            self.runner = None
        else:
            self.runner = ReSplatRunner(*spec, self.device)
            self.runner.K_norm = self.K_norm

    @torch.no_grad()
    def ff_poses(self, indices):
        if self.args.ff_oracle_poses:
            return self.c2w_true[indices]  # a control: ReSplat sees no pose error
        return torch.stack([self.pose(i).detach() for i in indices]).cpu()

    def resplat(self, indices, c2w=None):
        """ReSplat's Gaussians for frames `indices`, in the COLMAP world."""
        if c2w is None:
            c2w = self.ff_poses(indices)
        if self.runner is not None:
            return self.runner.run(indices, c2w)
        self.ff_requests.put((list(indices), c2w.numpy()))
        arrays, _ = self.ff_results.get()
        return {k: torch.from_numpy(v).to(self.device) for k, v in arrays.items()}

    @torch.no_grad()
    def feedforward_insert(self, new_frames, window=None, chunk=None):
        """ReSplat over the latest frames; the newest add where the map is thin.

        The Gaussians are tagged with the call's chunk, so that a later call
        on corrected poses can replace them (refresh_feedforward).
        """
        a = self.args
        if window is None and a.ff_select == "latest":
            window = self.received[-a.ff_views:]
        elif window is None:
            picks = np.linspace(0, len(self.received) - 1, min(a.ff_views, len(self.received)))
            window = [self.received[i] for i in np.unique(picks.round().astype(int))]
        if chunk is None:
            chunk = len(self.ff_calls)
            self.ff_calls.append({"window": list(window), "views": sorted(new_frames),
                                  "refreshed": False})
        torch.cuda.synchronize()
        t0 = time.monotonic()
        g = self.resplat(window)
        torch.cuda.synchronize()
        ms = (time.monotonic() - t0) * 1e3
        added = self.insert_resplat(g, window, new_frames, chunk)
        torch.cuda.empty_cache()
        self.ff_times.append(ms)
        return added, ms

    @torch.no_grad()
    def insert_resplat(self, g, window, new_frames, chunk, sent=None):
        """Add each new view's Gaussians where the map, seen from it, is thin.

        `sent`: the poses ReSplat was given, if they may have changed since
        (an asynchronous call under --pose-stream-live); each view's
        Gaussians are then moved from its sent pose to its current one.
        """
        a = self.args
        per_view = g["means"].shape[0] // len(window)
        source = torch.repeat_interleave(
            torch.as_tensor(window, dtype=torch.float32, device=self.device), per_view)
        if sent is not None:
            current = torch.stack([self.pose(f).detach() for f in window])
            moves = current @ torch.linalg.inv(sent.to(self.device))
            g = self.moved(g, moves, torch.repeat_interleave(
                torch.arange(len(window), device=self.device), per_view))
        h, w = self.ff_shape
        gh, gw = h // 4, w // 4
        assert per_view == gh * gw, (per_view, gh, gw)
        keep = torch.zeros(g["means"].shape[0], dtype=torch.bool, device=self.device)
        for slot, frame in enumerate(window):
            if frame not in new_frames:
                continue
            rows = slice(slot * per_view, (slot + 1) * per_view)
            if self.params is None:
                keep[rows] = True
                continue
            # The map drawn at this view's grid of Gaussians: they are added
            # where it is mostly transparent, or wrong.
            K = self.K_norm[frame].clone().to(self.device)
            K[0] *= gw
            K[1] *= gh
            image, alpha, _ = self.render(frame, gw, gh, K=K)
            error = (image.clamp(0, 1) - self.ff_cells[frame].to(self.device).permute(1, 2, 0)
                     ).abs().mean(-1)
            keep[rows] = ((alpha < a.alpha_threshold) | (error > a.error_threshold)).reshape(-1)
        return self.append({k: v[keep] for k, v in g.items()}, chunk=chunk,
                           source=source[keep])

    @staticmethod
    def moved(g, moves, index):
        """Gaussians `g` moved rigidly, each by moves[index] (4x4). The SH
        coefficients are left as they are: the moves are fractions of a
        degree."""
        r, t = moves[index, :3, :3], moves[index, :3, 3]
        out = dict(g)
        out["means"] = (r @ g["means"][..., None])[..., 0] + t
        out["quats"] = quat_multiply(matrix_to_quat_wxyz(r), g["quats"])
        return out

    def submit_resplat(self, new_frames):
        """--ff-async: ask the ReSplat process for the latest frames, on the
        poses as they are now; finish_resplat inserts the result."""
        a = self.args
        window = self.received[-a.ff_views:]
        chunk = len(self.ff_calls)
        self.ff_calls.append({"window": list(window), "views": sorted(new_frames),
                              "refreshed": False})
        sent = self.ff_poses(window)
        self.ff_requests.put((list(window), sent.numpy()))
        self.ff_pending = (window, set(new_frames), chunk, sent)

    def finish_resplat(self, wait=False):
        """Insert a finished ReSplat call; (chunk, added, ms) or None."""
        if self.ff_pending is None:
            return None
        try:
            arrays, ms = self.ff_results.get(block=wait)
        except queue.Empty:
            return None
        window, new_frames, chunk, sent = self.ff_pending
        self.ff_pending = None
        g = {k: torch.from_numpy(v).to(self.device) for k, v in arrays.items()}
        live = self.pose_stream and self.args.pose_stream_live and not self.args.ff_oracle_poses
        added = self.insert_resplat(g, window, new_frames, chunk, sent=sent if live else None)
        self.ff_times.append(ms)
        return chunk, added, ms

    def ff_busy(self):
        return self.ff_pending is not None

    def settled(self, frame):
        return frame not in self.pose_delta or \
            self.pose_updates.get(frame, 0) >= self.args.settle_updates

    @torch.no_grad()
    def refresh_feedforward(self):
        """Redo the oldest ReSplat call whose views' poses have all settled.

        Its Gaussians, and whatever densification grew from them, were built
        from the tracker's poses; they make way for ReSplat's reconstruction
        from the corrected ones. Returns (chunk, removed, added, ms) or None.
        """
        for chunk, call in enumerate(self.ff_calls):
            if call["refreshed"]:
                continue
            if not all(self.settled(f) for f in call["window"]):
                return None  # calls settle in order; wait for this one
            call["refreshed"] = True
            with self.lock:
                mask = self.params["chunk"] == chunk
                removed = int(mask.sum())
                if removed:
                    remove(params=self.params, optimizers=self.optimizers,
                           state=self.strategy_state, mask=mask)
            added, ms = self.feedforward_insert(set(call["views"]), window=call["window"],
                                                chunk=chunk)
            return chunk, removed, added, ms
        return None

    # -- sparse initialisation -----------------------------------------------

    @torch.no_grad()
    def sparse_insert(self, frame):
        ids = [p for p in self.point_ids[frame] if p not in self.added_points and p in self.points]
        if not ids:
            return 0
        self.added_points.update(ids)
        xyz = torch.tensor([self.points[p][0] for p in ids], dtype=torch.float32,
                           device=self.device)
        rgb = torch.tensor([self.points[p][1] for p in ids], dtype=torch.float32,
                           device=self.device) / 255.0
        # Scale from the three nearest of the points added so far, as
        # simple_trainer does over the whole SfM cloud.
        self.sfm_xyz = xyz if self.sfm_xyz is None else torch.cat([self.sfm_xyz, xyz])
        dist = torch.cat([torch.cdist(chunk, self.sfm_xyz).topk(4, largest=False).values[:, 1:]
                          for chunk in xyz.split(4096)])
        scale = dist.pow(2).mean(-1).sqrt().clamp_min(1e-7)
        n = len(ids)
        return self.append({
            "means": xyz,
            "quats": F.normalize(torch.rand(n, 4, device=self.device), dim=-1),
            "scales": scale.log()[:, None].repeat(1, 3),
            "opacities": torch.logit(torch.full((n,), 0.1, device=self.device)),
            "sh0": ((rgb - 0.5) / SH_C0)[:, None],
            "shN": torch.zeros(n, 15, 3, device=self.device),
        })

    @torch.no_grad()
    def random_insert(self, frame):
        """Points scattered through the frame's view, with no idea of depth."""
        n = self.args.random_per_frame
        u = torch.rand(n, device=self.device) * self.width
        v = torch.rand(n, device=self.device) * self.height
        near, far = 0.05 * self.scene_scale, 4.0 * self.scene_scale
        depth = 1.0 / (1.0 / far + torch.rand(n, device=self.device) * (1.0 / near - 1.0 / far))
        K = self.Ks[frame]
        cam = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1],
                           torch.ones_like(u)], -1) * depth[:, None]
        c2w = self.pose(frame).detach()
        xyz = cam @ c2w[:3, :3].T + c2w[:3, 3]
        rgb = self.target(frame)[v.long().clamp(max=self.height - 1),
                                 u.long().clamp(max=self.width - 1)]
        spacing = math.sqrt(self.width * self.height / n) / float(K[0, 0])
        return self.append({
            "means": xyz,
            "quats": F.normalize(torch.rand(n, 4, device=self.device), dim=-1),
            "scales": (depth * spacing).log()[:, None].repeat(1, 3),
            "opacities": torch.logit(torch.full((n,), 0.1, device=self.device)),
            "sh0": ((rgb - 0.5) / SH_C0)[:, None],
            "shN": torch.zeros(n, 15, 3, device=self.device),
        })

    # -- the map -------------------------------------------------------------

    def learning_rates(self):
        return {"means": 1.6e-4 * self.scene_scale, "scales": 5e-3, "quats": 1e-3,
                "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}

    @torch.no_grad()
    def append(self, new, chunk=-1, source=None):
        n = new["means"].shape[0]
        if n == 0:
            return 0
        # Which ReSplat call each Gaussian came from (-1: none), and from which
        # frame's view (-1: none). gsplat's densification copies both to split
        # and cloned Gaussians.
        if source is None:
            source = torch.full((n,), -1.0, device=self.device)
        new = dict(new, chunk=torch.full((n,), float(chunk), device=self.device),
                   source=source.float().to(self.device),
                   uid=torch.arange(self.next_uid, self.next_uid + n, device=self.device))
        self.next_uid += n
        with self.lock:
            if self.params is None:
                self.params = torch.nn.ParameterDict(
                    {k: torch.nn.Parameter(v.contiguous(), requires_grad=k not in TAGS)
                     for k, v in new.items()})
                adam = SelectiveAdam if self.args.selective_adam else torch.optim.Adam
                self.optimizers = {
                    k: adam([{"params": self.params[k], "lr": lr, "name": k}],
                            eps=1e-15, betas=(0.9, 0.999))
                    for k, lr in self.learning_rates().items()}
            else:
                _update_param_with_optimizer(
                    lambda name, p: torch.nn.Parameter(torch.cat([p, new[name]]),
                                                       requires_grad=p.requires_grad),
                    lambda key, v: torch.cat([v, torch.zeros((n, *v.shape[1:]), device=v.device,
                                                             dtype=v.dtype)]),
                    self.params, self.optimizers)
                for key in ("grad2d", "count", "radii"):
                    if self.strategy_state.get(key) is not None:
                        v = self.strategy_state[key]
                        self.strategy_state[key] = torch.cat([v, v.new_zeros(n)])
        return n

    # -- poses ---------------------------------------------------------------

    def pose(self, frame, delta=None):
        """camera-to-world of `frame`: the tracker's, with its correction."""
        base = self.c2w_dev[frame]
        if delta is None:
            delta = self.pose_delta.get(frame)
            if delta is None:
                delta = self.test_delta.get(frame)
        if delta is None:
            return base
        r = base[:3, :3] @ so3_exp(delta[:3])
        t = base[:3, 3] + base[:3, :3] @ (delta[3:] * self.scene_scale)
        return torch.cat([torch.cat([r, t[:, None]], 1), base[3:]], 0)

    def viewmat(self, frame, delta=None):
        c2w = self.pose(frame, delta)
        r, t = c2w[:3, :3], c2w[:3, 3]
        return torch.cat([torch.cat([r.T, (-r.T @ t)[:, None]], 1), c2w[3:]], 0)

    def add_pose(self, frame):
        if not self.args.pose_opt or not self.received or frame == self.received[0]:
            return
        delta = torch.nn.Parameter(torch.zeros(6, device=self.device))
        self.pose_delta[frame] = delta
        if self.pose_optimizer is None:
            self.pose_optimizer = torch.optim.Adam([delta], lr=self.args.pose_lr)
        else:
            self.pose_optimizer.add_param_group({"params": [delta]})

    @torch.no_grad()
    def pose_errors(self, frames):
        """Mean rotation (deg) and translation error of `frames` against the
        true poses, after the one rigid motion that best maps truth onto them."""
        est = torch.stack([self.pose(f).detach() for f in frames]).double().cpu()
        true = self.c2w_true[frames].double()
        u, _, vt = torch.linalg.svd((est[:, :3, :3] @ true[:, :3, :3].transpose(1, 2)).sum(0))
        d = torch.ones(3, dtype=torch.float64)
        d[2] = torch.sign(torch.det(u @ vt))
        rg = u @ torch.diag(d) @ vt
        tg = (est[:, :3, 3] - true[:, :3, 3] @ rg.T).mean(0)
        rot = rotation_angle_deg(est[:, :3, :3] @ (rg @ true[:, :3, :3]).transpose(1, 2))
        trans = (est[:, :3, 3] - (true[:, :3, 3] @ rg.T + tg)).norm(dim=-1)
        return float(rot.mean()), float(trans.mean())

    def align_test(self, frame):
        """Fit a held-out frame's pose to the frozen map before scoring it."""
        warm = frame in self.test_delta
        delta = torch.nn.Parameter(self.test_delta.get(
            frame, torch.zeros(6, device=self.device)).clone())
        steps = self.args.align_steps
        self.fit_pose(frame, delta, steps // 4 if warm else steps)
        self.test_delta[frame] = delta.detach()

    @torch.no_grad()
    def apply_pose_stream(self, now):
        """--pose-stream-live: take the tracker's poses as of `now`. Returns
        (frames moved, largest rotation change in degrees) or None."""
        k = int(np.searchsorted(self.ps_t, now, side="right")) - 1
        if k <= self.ps_applied:
            return None
        self.ps_applied = k
        new = self.ps_poses[k].to(self.device)
        ok = torch.isfinite(new[:, 0, 0])
        old = self.c2w_dev
        moves = torch.eye(4, device=self.device).repeat(len(old), 1, 1)
        moves[ok] = new[ok] @ torch.linalg.inv(old[ok])
        angle = rotation_angle_deg(moves[:, :3, :3])
        changed = ok & ((angle > 1e-4) | (moves[:, :3, 3].norm(dim=-1) > 1e-6 * self.scene_scale))
        if not bool(changed.any()):
            return None
        with self.lock:
            if self.args.pose_follow and self.params is not None:
                source = self.params["source"].long()
                hit = source >= 0
                hit[hit.clone()] = changed[source[hit]]
                if bool(hit.any()):
                    g = {k: self.params[k][hit] for k in ("means", "quats")}
                    g = self.moved(g, moves, source[hit])
                    self.params["means"][hit] = g["means"]
                    self.params["quats"][hit] = g["quats"]
            # A correction (--pose-opt) stays as it was, in the camera's frame.
            self.c2w_dev = torch.where(changed[:, None, None], new, old)
        return int(changed.sum()), float(angle[changed].max())

    def track(self, frame):
        """Fit a newly received frame's pose to the map as it stands, before
        anything is built from it, as a SLAM system's tracking does."""
        delta = self.pose_delta.get(frame)
        if delta is None or self.params is None:
            return
        with self.lock:
            self.fit_pose(frame, delta, self.args.track_steps, self.args.track_downscale)

    def fit_pose(self, frame, delta, steps, downscale=None):
        """Adam on `delta` alone against the frozen map, at reduced size."""
        a = self.args
        opt = torch.optim.Adam([delta], lr=a.pose_lr)
        f = downscale or a.align_downscale
        K = self.Ks[frame].clone()
        K[:2] /= f
        w, h = self.width // f, self.height // f
        target = F.avg_pool2d(self.target(frame).permute(2, 0, 1)[None], f)[0].permute(1, 2, 0)
        target = target[:h, :w]
        for _ in range(steps):
            # Unpacked: with a pose gradient, gsplat's packed backward is
            # several times slower.
            image = self.render(frame, w, h, K=K, viewmat=self.viewmat(frame, delta),
                                detach=True, packed=False)[0]
            loss = (image - target).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        delta.grad = None

    def render(self, frame, width=None, height=None, K=None, viewmat=None, detach=False,
               packed=None):
        p = self.params
        g = (lambda v: v.detach()) if detach else (lambda v: v)
        colors = torch.cat([g(p["sh0"]), g(p["shN"])], 1)
        if viewmat is None:
            with torch.no_grad():
                viewmat = self.viewmat(frame)
        image, alpha, info = rasterization(
            g(p["means"]), g(p["quats"]), torch.exp(g(p["scales"])),
            torch.sigmoid(g(p["opacities"])), colors, viewmat[None],
            (self.Ks[frame] if K is None else K)[None],
            width or self.width, height or self.height, sh_degree=3,
            rasterize_mode=self.args.rasterize_mode, eps2d=self.args.eps2d,
            packed=self.args.packed if packed is None else packed)
        return image[0], alpha[0, ..., 0], info

    def target(self, frame):
        return self.images[frame].float() / 255.0

    def train_step(self):
        a = self.args
        recent = self.received[-a.recent:]
        # Only while the stream lasts: after it, the newest frames are no
        # newer than the rest.
        share = a.recent_fraction if self.streaming else 0.0
        pool = recent if (np.random.rand() < share) else self.received
        frame = pool[np.random.randint(len(pool))]
        delta = self.pose_delta.get(frame) if self.step >= a.pose_opt_start else None
        packed = a.packed and delta is None  # see fit_pose
        with self.lock:
            image, _, info = self.render(
                frame, viewmat=self.viewmat(frame) if delta is not None else None, packed=packed)
            self.strategy.step_pre_backward(self.params, self.optimizers,
                                            self.strategy_state, self.step, info)
            target = self.target(frame)
            l1 = (image - target).abs().mean()
            loss = 0.8 * l1 + 0.2 * (1.0 - ssim(image.permute(2, 0, 1)[None],
                                                target.permute(2, 0, 1)[None]))
            if delta is not None:
                loss = loss + a.pose_prior * (delta * delta).sum()
            loss.backward()
            if a.selective_adam:
                # Only the Gaussians this view drew move, as in Taming 3DGS.
                n = self.params["means"].shape[0]
                if packed:
                    visible = torch.zeros(n, dtype=torch.bool, device=self.device)
                    visible[info["gaussian_ids"]] = True
                else:
                    visible = (info["radii"] > 0).all(-1).any(0)
            if a.means_lr_decay:
                f = max(a.means_lr_floor, 0.01 ** (self.step / a.means_lr_decay))
                for group in self.optimizers["means"].param_groups:
                    group["lr"] = self.learning_rates()["means"] * f
            for opt in self.optimizers.values():
                if a.selective_adam:
                    opt.step(visible)
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
            if delta is not None:
                self.pose_optimizer.step()
                self.pose_optimizer.zero_grad(set_to_none=True)
                self.pose_updates[frame] = self.pose_updates.get(frame, 0) + 1
            self.strategy.step_post_backward(self.params, self.optimizers,
                                             self.strategy_state, self.step, info,
                                             packed=packed)
        self.step += 1

    def score(self, frames, align=(), lpips=None):
        """{frame: (PSNR, SSIM, LPIPS)}; frames in `align` are aligned first."""
        out = {}
        for f in frames:
            if self.args.align_test and f in align:
                self.align_test(f)
            with torch.no_grad():
                image = self.render(f)[0].clamp(0, 1)
                target = self.target(f)
                a, b = image.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None]
                out[f] = (float(-10 * torch.log10(((image - target) ** 2).mean())),
                          float(ssim(a, b)),
                          float(lpips(a * 2 - 1, b * 2 - 1)) if lpips is not None else float("nan"))
        return out

    @torch.no_grad()
    def save_map(self, path):
        """The map, with every frame's current pose, for offline analysis."""
        torch.save({"params": {k: v.detach().cpu() for k, v in self.params.items()},
                    "c2w": torch.stack([self.pose(f).detach() for f in range(len(self.c2w))]).cpu(),
                    "received": list(self.received), "step": self.step}, path)

    @staticmethod
    def mean(scores, frames, k):
        v = [scores[f][k] for f in frames]
        return float(np.mean(v)) if v else float("nan")

    # -- the stream ------------------------------------------------------------

    def run(self):
        a = self.args
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        log = open(out / "metrics.csv", "w", newline="")
        writer = csv.writer(log)
        writer.writerow(["time_s", "step", "received", "gaussians", "seen_test",
                         "psnr_seen", "ssim_seen", "psnr_all", "ssim_all", "frontier_view",
                         "psnr_frontier", "iters_per_s", "rot_err_deg", "trans_err"])
        publisher = Publisher(self, a) if a.publish or a.publish_chunks else None

        try:
            return self.stream_loop(a, out, log, writer, publisher)
        finally:
            if a.init == "feedforward" and a.ff_async:
                self.ff_requests.put(None)
                self.ff_process.join(timeout=10)

    def stream_loop(self, a, out, log, writer, publisher):
        save_at = sorted(a.save_map_at)
        clock = Clock()
        stream = list(self.train)
        arrival = [0.0 if a.fps <= 0 else k / a.fps for k in range(len(stream))]
        if self.pose_stream:
            # Frames come when the tracker first has a pose for them.
            stream = sorted((f for f in self.train if f in self.ps_first),
                            key=lambda f: (self.ps_first[f], f))
            arrival = [self.ps_first[f] for f in stream]
        end = arrival[-1] + a.tail
        pending = []
        next_eval = 0.0
        last_eval_step, last_eval_time = 0, 0.0
        while True:
            now = clock.now()
            while stream and arrival[len(self.received)] <= now:
                frame = stream.pop(0)
                self.add_pose(frame)
                if a.track_steps and self.step >= a.pose_opt_start:
                    self.track(frame)
                self.received.append(frame)
                pending.append(frame)
                if a.init == "sparse":
                    self.sparse_insert(frame)
                elif a.init == "random":
                    self.random_insert(frame)
                if not stream:
                    break
            self.streaming = bool(stream)
            if self.pose_stream and a.pose_stream_live:
                moved = self.apply_pose_stream(now)
                if moved and moved[1] > 0.05:
                    print(f"[{now:6.1f} s] tracker moved {moved[0]} poses, up to {moved[1]:.3f} deg")
            if a.init == "feedforward" and a.ff_async:
                done = self.finish_resplat()
                if done:
                    print(f"[{clock.now():6.1f} s] ReSplat call {done[0]}: {done[2]:.0f} ms "
                          f"beside the optimisation, added {done[1]}, "
                          f"map {self.params['means'].shape[0]}")
            ready = a.init == "feedforward" and pending and len(self.received) >= min(
                a.ff_views, len(self.train)) and (len(pending) >= a.ff_every or not stream)
            if ready and a.ff_async and self.params is not None:
                if not self.ff_busy():
                    self.submit_resplat(pending)
                    pending = []
            elif ready:
                added, ms = self.feedforward_insert(set(pending))
                print(f"[{clock.now():6.1f} s] ReSplat: "
                      f"{ms:.0f} ms, added {added}, map {self.params['means'].shape[0]}")
                pending = []
            elif a.init != "feedforward":
                pending = []
            if a.init == "feedforward" and a.ff_refresh and self.params is not None:
                done = self.refresh_feedforward()
                if done:
                    chunk, removed, added, ms = done
                    print(f"[{clock.now():6.1f} s] ReSplat call {chunk} redone on corrected "
                          f"poses: {ms:.0f} ms, removed {removed}, added {added}, "
                          f"map {self.params['means'].shape[0]}")

            now = clock.now()
            if self.params is not None and (now >= next_eval or now >= end):
                with clock.pause():
                    seen = [t for t in self.test if t <= self.received[-1]]
                    scores = self.score(self.test, align=seen)
                    ps, ss = self.mean(scores, seen, 0), self.mean(scores, seen, 1)
                    pa, sa = self.mean(scores, self.test, 0), self.mean(scores, self.test, 1)
                    frontier = seen[-1] if seen else -1
                    pf = scores[frontier][0] if seen else float("nan")
                    rate = (self.step - last_eval_step) / max(now - last_eval_time, 1e-6)
                    rot_err, trans_err = self.pose_errors(self.received)
                    row = [round(now, 2), self.step, len(self.received),
                           self.params["means"].shape[0], len(seen), round(ps, 3), round(ss, 4),
                           round(pa, 3), round(sa, 4), frontier, round(pf, 3), round(rate, 1),
                           round(rot_err, 4), round(trans_err, 5)]
                    writer.writerow(row)
                    log.flush()
                    print(f"[{now:6.1f} s] step {self.step}, {len(self.received)} frames, "
                          f"{self.params['means'].shape[0]} Gaussians, {rate:.0f} it/s; "
                          f"PSNR seen {ps:.2f} ({len(seen)} views), all {pa:.2f}, "
                          f"frontier {pf:.2f} (frame {frontier}); pose error "
                          f"{rot_err:.3f} deg, {trans_err:.4f}")
                last_eval_step, last_eval_time = self.step, now
                next_eval += a.eval_every
                if now >= end:
                    for t in save_at:  # times at or past the end
                        self.save_map(out / f"map_{t:g}s.pt")
                    break
            if save_at and now >= save_at[0]:
                with clock.pause():
                    self.save_map(out / f"map_{save_at.pop(0):g}s.pt")
            if publisher:
                publisher.maybe_publish(now)
            if self.params is not None:
                self.train_step()
            else:
                time.sleep(0.005)

        if a.init == "feedforward" and a.ff_async:
            self.finish_resplat(wait=True)
        with clock.pause():
            import lpips as lpips_module
            lp = lpips_module.LPIPS(net="vgg", verbose=False).to(self.device)
            scores = self.score(self.test, align=self.test, lpips=lp)
            p, s, l = (self.mean(scores, self.test, k) for k in range(3))
            rot_err, trans_err = self.pose_errors(self.received)
            rot0 = float(rotation_angle_deg(
                self.c2w[self.received, :3, :3] @ self.c2w_true[self.received, :3, :3]
                .transpose(1, 2)).mean())
        summary = (f"final after {clock.now():.1f} s, {self.step} steps, "
                   f"{self.params['means'].shape[0]} Gaussians: PSNR {p:.3f} SSIM {s:.4f} "
                   f"LPIPS {l:.4f}; training poses off by {rot_err:.3f} deg, {trans_err:.4f} "
                   f"(tracker: {rot0:.3f} deg)")
        if a.init == "feedforward" and self.ff_times:
            summary += f"; ReSplat {np.mean(self.ff_times):.0f} ms per call, " \
                       f"{len(self.ff_times)} calls"
        print(summary)
        (out / "summary.txt").write_text(summary + "\n")
        log.close()
        if publisher:
            publisher.finish()


class Publisher:
    """Sends the map to RViz from a thread, so optimisation keeps going.

    Whole maps go out as GaussianSplats, latched. With --publish-chunks the map
    goes out as GaussianSplatsChunks revisions instead (gaussian_splatting_transport.chunks). Both
    through gaussian_splatting_transport.
    """

    def __init__(self, online, args):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from tf2_ros import StaticTransformBroadcaster
        from gaussian_splatting_msgs.msg import GaussianSplats
        import gaussian_splatting_transport as gst
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        rs = importlib.import_module("resplat_stream")
        from gaussian_splatting_transport import chunks
        self.sc = chunks
        self.rs, self.msg_type, self.rclpy = rs, GaussianSplats, rclpy
        rclpy.init()
        self.node = rclpy.create_node("online_splat_map")
        self.static_tf = StaticTransformBroadcaster(self.node)
        self.static_tf.sendTransform(rs.transform_msg(
            self.node.get_clock().now().to_msg(), args.map_frame, args.frame_id,
            rs.alignment(online.c2w.numpy())))
        self.online, self.args = online, args
        self.next_time = 0.0
        self.thread = None
        self.times = []
        self.last_whole = None
        self.chunked = self.pub = None
        mode = (GaussianSplats.RASTERIZE_MODE_ANTIALIASED
                if args.rasterize_mode == "antialiased" else GaussianSplats.RASTERIZE_MODE_CLASSIC)
        if args.publish_chunks:
            size = args.chunk_size or online.scene_scale / 16
            options = self.sc.ChunkOptions(chunk_size=size, capacity=args.chunk_capacity)
            self.chunked = self.sc.ChunkedSplatPublisher(
                self.node, args.topic, frame_id=args.frame_id, sh_degree=args.publish_sh_degree,
                options=options, rasterize_mode=mode,
                eps2d=args.eps2d, budget=args.publish_budget * 1e6,
                message_bytes=args.message_size * 1e6, revision_every=args.publish_every,
                snapshot_every=args.snapshot_every)
            print(f"publishing chunks of {size:.3g} to {size * 2 ** options.levels:.3g} units "
                  f"on {self.chunked.pub.topic_name}")
        else:
            qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.pub = gst.Publisher(self.node, GaussianSplats, args.topic, qos)
        # Spun for the snapshot service, and the transport's parameters.
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.spinner = threading.Thread(target=self.spin, daemon=True)
        self.spinner.start()

    def spin(self):
        from rclpy.executors import ExternalShutdownException
        try:
            self.executor.spin()
        except ExternalShutdownException:
            pass  # SIGINT or SIGTERM: rclpy's handler shut the context down

    @torch.no_grad()
    def map_state(self):
        """The map in GaussianSplats' conventions, copied on the GPU.

        A Gaussian densification split or cloned from another carries its id;
        it gets a fresh one here, kept from then on.
        """
        p = self.online.params
        rest = (self.args.publish_sh_degree + 1) ** 2 - 1
        n = p["means"].shape[0]
        rows, new, self.online.next_uid = self.sc.deduplicate_ids(
            p["uid"].data, self.online.next_uid)
        if rows.numel():
            p["uid"].data[rows] = new
        return self.sc.MapState(
            ids=p["uid"].detach().clone(),
            means=p["means"].detach().clone(),
            scales=p["scales"].detach().exp(),
            quats=F.normalize(p["quats"].detach(), dim=-1)[:, [1, 2, 3, 0]],
            opacities=torch.sigmoid(p["opacities"].detach()),
            sh_dc=p["sh0"].detach()[:, 0].clone(),
            sh_rest=p["shN"].detach()[:, :rest].reshape(n, -1).clone())

    def focus(self):
        """Where the robot is: the newest frame's camera centre."""
        with torch.no_grad():
            return self.online.pose(self.online.received[-1])[:3, 3].tolist()

    def maybe_publish(self, now):
        if self.online.params is None:
            return
        if self.chunked is not None:
            if self.chunked.ready():
                with self.online.lock:
                    state = self.map_state()
                self.chunked.submit(state, self.focus())
            return
        if now < self.next_time:
            return
        if self.thread is not None and self.thread.is_alive():
            return
        self.next_time = now + self.args.publish_every
        with self.online.lock, torch.no_grad():
            p = self.online.params
            d = self.args.publish_sh_degree
            shN = p["shN"].detach()
            snapshot = {
                "means": p["means"].detach().cpu(), "scales": p["scales"].detach().exp().cpu(),
                "quats": p["quats"].detach().cpu(),
                "opacities": torch.sigmoid(p["opacities"].detach()).cpu(),
                "sh_dc": p["sh0"].detach()[:, 0].cpu(),
                "sh_rest": shN[:, :(d + 1) ** 2 - 1].cpu(),
            }
        self.thread = threading.Thread(target=self.publish, args=(snapshot,), daemon=True)
        self.thread.start()

    def publish(self, s):
        t0 = time.monotonic()
        msg = self.msg_type()
        msg.header.frame_id = self.args.frame_id
        msg.type = self.msg_type.TYPE_3DGS
        msg.rasterize_mode = (self.msg_type.RASTERIZE_MODE_ANTIALIASED
                              if self.args.rasterize_mode == "antialiased"
                              else self.msg_type.RASTERIZE_MODE_CLASSIC)
        msg.eps2d = self.args.eps2d
        msg.sh_degree = self.args.publish_sh_degree
        q = F.normalize(s["quats"], dim=-1)
        s["quats"] = q[:, [1, 2, 3, 0]]  # gsplat's w x y z to the message's x y z w
        for field in ("means", "scales", "quats", "opacities", "sh_dc", "sh_rest"):
            setattr(msg, field, self.rs.f32(s[field].numpy()))
        msg.header.stamp = self.node.get_clock().now().to_msg()
        self.pub.publish(msg)
        self.last_whole = msg
        self.times.append(time.monotonic() - t0)

    def finish(self):
        if self.thread is not None:
            self.thread.join()
        if self.chunked is not None and self.online.params is not None:
            # The final map, if anyone takes it.
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline and self.chunked.pub.get_subscription_count():
                if self.chunked.ready():
                    self.chunked.submit(self.map_state(), self.focus())
                    break
                time.sleep(0.05)
        if self.times:
            print(f"published {len(self.times)} maps, {1e3 * np.mean(self.times):.0f} ms each")
        if self.args.hold:
            print("holding the final map; Ctrl-C to stop")
            state = self.map_state() if self.chunked is not None else None
            subscribers = 0
            try:
                while self.rclpy.ok():
                    if self.chunked is not None:
                        # Nothing changes, so revisions are snapshots for new
                        # subscribers and on request.
                        if self.chunked.ready():
                            self.chunked.submit(state, self.focus())
                    elif self.last_whole is not None:
                        # The transport publishes only to subscribers there
                        # are, so a new one gets the map again.
                        count = self.pub.get_subscription_count()
                        if count > subscribers:
                            self.pub.publish(self.last_whole)
                        subscribers = count
                    time.sleep(0.2)
            except KeyboardInterrupt:
                pass
        if self.chunked is not None:
            self.chunked.close()
        self.executor.shutdown()
        self.rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--resplat-root", required=True)
    parser.add_argument("--scene", required=True, help="COLMAP scene directory")
    parser.add_argument("--images-dir", default="images_4")
    parser.add_argument("--downscale", type=int, default=1,
                        help="optimise and score at this fraction of --images-dir")
    parser.add_argument("--max-gaussians", type=int, default=0,
                        help="stop densifying at this many Gaussians; 0: no limit")
    parser.add_argument("--out", required=True, help="directory for metrics.csv")
    parser.add_argument("--init", choices=["feedforward", "sparse", "random"],
                        default="feedforward")
    parser.add_argument("--sparse-keep", type=float, default=1.0,
                        help="share of the SfM points that exist")
    parser.add_argument("--sparse-noise", type=float, default=0.0,
                        help="SfM point position noise, a fraction of the scene scale")
    parser.add_argument("--random-per-frame", type=int, default=2000)
    parser.add_argument("--pose-noise-deg", type=float, default=0.0,
                        help="rotation jitter per pose, degrees, 1 sigma per axis")
    parser.add_argument("--pose-noise-trans", type=float, default=0.0,
                        help="translation jitter per pose, a fraction of the scene scale")
    parser.add_argument("--poses", default="",
                        help="an .npz of frames and camera-to-world c2w (COLMAP frame) "
                             "to use in place of those frames' COLMAP poses")
    parser.add_argument("--pose-stream", default="",
                        help="an .npz of a tracker's poses over time (snap_t, poses)")
    parser.add_argument("--pose-stream-live", action="store_true",
                        help="apply the tracker's later corrections as they come")
    parser.add_argument("--pose-follow", action="store_true",
                        help="move each frame's Gaussians with its pose corrections")
    parser.add_argument("--pose-opt", action="store_true",
                        help="optimise each received frame's pose with the map")
    parser.add_argument("--pose-lr", type=float, default=1e-3,
                        help="Adam rate for pose corrections: radians, scene scales")
    parser.add_argument("--pose-prior", type=float, default=1e-3,
                        help="weight pulling corrections back to the tracker's pose")
    parser.add_argument("--pose-opt-start", type=int, default=300,
                        help="map steps before poses start to move")
    parser.add_argument("--track-steps", type=int, default=0,
                        help="with --pose-opt, pose-only steps on each frame as it arrives")
    parser.add_argument("--track-downscale", type=int, default=4)
    parser.add_argument("--ff-refresh", action="store_true",
                        help="redo each ReSplat call once its views' poses have settled")
    parser.add_argument("--ff-oracle-poses", action="store_true",
                        help="a control: give ReSplat the true poses, unjittered")
    parser.add_argument("--settle-updates", type=int, default=15,
                        help="joint pose updates, after tracking, that settle a frame's pose")
    parser.add_argument("--align-test", action="store_true",
                        help="fit each held-out pose to the map before scoring it")
    parser.add_argument("--align-steps", type=int, default=100,
                        help="steps the first time a view is aligned; a quarter after")
    parser.add_argument("--align-downscale", type=int, default=2)
    parser.add_argument("--fps", type=float, default=2.0,
                        help="frames per second; 0: all at the start (offline)")
    parser.add_argument("--tail", type=float, default=120.0,
                        help="seconds to keep optimising after the last frame")
    parser.add_argument("--test-every", type=int, default=8)
    parser.add_argument("--eval-every", type=float, default=10.0, help="seconds")
    parser.add_argument("--recent", type=int, default=8)
    parser.add_argument("--recent-fraction", type=float, default=0.5,
                        help="share of steps drawn from the --recent newest frames, while "
                             "frames are still arriving")
    parser.add_argument("--eps2d", type=float, default=0.1)
    parser.add_argument("--rasterize-mode", choices=["antialiased", "classic"],
                        default="antialiased",
                        help="gsplat's rasteriser; the original 3DGS is classic with --eps2d 0.3")
    parser.add_argument("--packed", action="store_true",
                        help="gsplat's packed rasterisation: only visible Gaussians' gradients")
    parser.add_argument("--selective-adam", action="store_true",
                        help="update only the Gaussians each view draws")
    parser.add_argument("--ff-async", action="store_true",
                        help="run ReSplat in a process of its own, beside the optimisation")
    parser.add_argument("--refine-start", type=int, default=500)
    parser.add_argument("--reset-every", type=int, default=3000,
                        help="also when oversized Gaussians start being pruned")
    parser.add_argument("--prune-scale3d", type=float, default=0.1)
    parser.add_argument("--means-lr-decay", type=int, default=0,
                        help="steps over which the position rate falls 100x; 0: constant")
    parser.add_argument("--means-lr-floor", type=float, default=0.01,
                        help="the lowest position rate, a fraction of the initial one")
    parser.add_argument("--refine-stop", type=int, default=0,
                        help="stop densifying and pruning at this step; 0: never")
    parser.add_argument("--reset-until", type=int, default=0,
                        help="reset every opacity every --reset-every steps until this step; "
                             "0: never")
    parser.add_argument("--preset", default="base32", choices=sorted(PRESETS))
    parser.add_argument("--ff-views", type=int, default=8)
    parser.add_argument("--ff-every", type=int, default=4, help="new frames per ReSplat call")
    parser.add_argument("--ff-select", choices=["latest", "spread"], default="latest",
                        help="ReSplat's views: the newest frames, or spread over all so far")
    parser.add_argument("--num-refine", type=int, default=4)
    parser.add_argument("--alpha-threshold", type=float, default=0.5)
    parser.add_argument("--error-threshold", type=float, default=0.1,
                        help="mean absolute error, per Gaussian cell, that also adds")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-map-at", type=float, nargs="*", default=[],
                        help="stream times (s) at which to save the map to <out>/map_<t>s.pt")
    parser.add_argument("--publish", action="store_true",
                        help="publish the whole map as GaussianSplats")
    parser.add_argument("--publish-chunks", action="store_true",
                        help="publish the map as GaussianSplatsChunks revisions instead")
    parser.add_argument("--chunk-size", type=float, default=0.0,
                        help="--publish-chunks: side of the smallest chunk's cube; 0: a "
                             "sixteenth of the scene scale")
    parser.add_argument("--chunk-capacity", type=int, default=65536,
                        help="--publish-chunks: Gaussians above which a chunk is split")
    parser.add_argument("--publish-budget", type=float, default=0.0,
                        help="--publish-chunks: MB per second as sent; 0: no limit")
    parser.add_argument("--message-size", type=float, default=4.0,
                        help="--publish-chunks: MB per message as sent")
    parser.add_argument("--snapshot-every", type=float, default=60.0,
                        help="--publish-chunks: seconds between snapshots; 0: only on "
                             "request and for new subscribers")
    parser.add_argument("--publish-every", type=float, default=2.0)
    parser.add_argument("--publish-sh-degree", type=int, default=3, choices=range(4))
    parser.add_argument("--topic", default="/gaussian_splats")
    parser.add_argument("--frame-id", default="colmap")
    parser.add_argument("--map-frame", default="map")
    parser.add_argument("--hold", action="store_true",
                        help="with --publish or --publish-chunks, keep serving the final map")
    args = parser.parse_args()
    # Line by line, so that a log written to a file is current.
    sys.stdout.reconfigure(line_buffering=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    OnlineMap(args).run()


if __name__ == "__main__":
    main()
