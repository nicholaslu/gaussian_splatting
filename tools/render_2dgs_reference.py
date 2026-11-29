#!/usr/bin/env python3
"""Render a synthetic 2DGS scene with the reference rasteriser, for comparison.

Writes a scene of random discs and the image that the 2DGS reference's own
CUDA rasteriser (diff_surfel_rasterization, from hbb1/2d-gaussian-splatting)
renders of it, for tools/compare_2dgs_reference.cpp to check the display's
CPU reference against. It needs a Python environment where that package is
installed. It imports the package; no reference code is copied here.

    render_2dgs_reference.py scene.bin [--seed N] [--count N]

The camera follows the reference's conventions: x right, y down, z forward,
and pixel row 0 at the top. scene.bin is little-endian:

    char[4]    "S2DG"
    int32      width, height, disc count
    float32    tan_fovx, tan_fovy, znear, zfar
    float32    world_to_camera[16], row-major
    float32    per disc: mean[3], scale[2], quat[4] (w, x, y, z, normalised),
               opacity, rgb[3]
    float32    image[height][width][3], then alpha[height][width]
"""

import argparse
import math
import struct

import numpy as np
import torch
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer


def random_rotations(rng, count):
    q = rng.normal(size=(count, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def rotation_between(a, b):
    """A (w, x, y, z) quaternion rotating unit vector a onto unit vector b."""
    v = np.cross(a, b)
    q = np.array([1.0 + float(np.dot(a, b)), *v])
    return q / np.linalg.norm(q)


def make_scene(rng, count):
    means = np.stack([
        rng.uniform(-2.0, 2.0, count),
        rng.uniform(-1.5, 1.5, count),
        rng.uniform(1.5, 7.0, count)], axis=1)
    scales = np.exp(rng.uniform(np.log(0.004), np.log(0.4), (count, 2)))
    quats = random_rotations(rng, count)
    opacities = rng.uniform(0.05, 0.99, count)
    colours = rng.uniform(0.0, 1.0, (count, 3))

    # The cases the filter and the box exist for, in camera space before the
    # scene is moved: discs seen exactly and nearly edge-on, discs smaller
    # than a pixel, and large discs seen face-on and obliquely.
    special = []
    for i, (x, y, z) in enumerate([(-1.0, 0.0, 3.0), (0.0, 0.5, 4.0), (1.0, -0.5, 2.5)]):
        to_disc = np.array([x, y, z]) / np.linalg.norm([x, y, z])
        side = np.cross(to_disc, [0.0, 1.0, 0.0])
        side /= np.linalg.norm(side)
        tilt = [0.0, 1e-3, 0.05][i]
        normal = side * math.cos(tilt) + to_disc * math.sin(tilt)
        facing = rotation_between(np.array([0.0, 0.0, 1.0]), normal)
        special.append(([x, y, z], [0.3, 0.1], facing))
    for x, y, z in [(0.3, 0.3, 5.0), (-0.4, -0.2, 6.0), (0.8, 0.9, 3.5)]:
        special.append(([x, y, z], [0.0008, 0.0005], random_rotations(rng, 1)[0]))
    special.append(([0.0, 0.0, 6.5], [0.8, 0.6], np.array([1.0, 0.0, 0.0, 0.0])))
    special.append(([1.2, 0.6, 3.0], [0.5, 0.2], random_rotations(rng, 1)[0]))
    for j, (mean, scale, quat) in enumerate(special):
        means[j], scales[j], quats[j] = mean, scale, quat
        opacities[j] = 0.9
    return means, scales, quats, opacities, colours


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    means, scales, quats, opacities, colours = make_scene(rng, args.count)

    # A camera turned a little off the axes, so that every term of the
    # matrices takes part; the scene moves with it, so it stays in view.
    tilt = rng.uniform(-0.2, 0.2, 3)
    cx, sx = math.cos(tilt[0]), math.sin(tilt[0])
    cy, sy = math.cos(tilt[1]), math.sin(tilt[1])
    cz, sz = math.cos(tilt[2]), math.sin(tilt[2])
    rotation = (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @
                np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @
                np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))
    translation = rng.uniform(-0.5, 0.5, 3)
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = rotation
    world_to_camera[:3, 3] = translation
    camera_to_world = np.linalg.inv(world_to_camera)
    means = means @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
    for i in range(len(quats)):
        w, x, y, z = quats[i]
        r = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        world = camera_to_world[:3, :3] @ r
        # Back to a quaternion; the trace form is enough away from 180 degrees,
        # and the fallback handles the rest.
        trace = np.trace(world)
        if trace > -0.9:
            qw = math.sqrt(1.0 + trace) / 2.0
            quats[i] = [qw, (world[2, 1] - world[1, 2]) / (4 * qw),
                        (world[0, 2] - world[2, 0]) / (4 * qw),
                        (world[1, 0] - world[0, 1]) / (4 * qw)]
        else:
            k = int(np.argmax(np.diag(world)))
            a, b = (k + 1) % 3, (k + 2) % 3
            s = math.sqrt(1.0 + world[k, k] - world[a, a] - world[b, b]) * 2.0
            q = np.zeros(4)
            q[0] = (world[b, a] - world[a, b]) / s
            q[1 + k] = s / 4.0
            q[1 + a] = (world[a, k] + world[k, a]) / s
            q[1 + b] = (world[b, k] + world[k, b]) / s
            quats[i] = q
        quats[i] /= np.linalg.norm(quats[i])

    tan_fovx = math.tan(math.radians(70.0) / 2.0)
    tan_fovy = tan_fovx * args.height / args.width
    znear, zfar = 0.01, 100.0
    projection = np.zeros((4, 4))
    projection[0, 0] = 1.0 / tan_fovx
    projection[1, 1] = 1.0 / tan_fovy
    projection[3, 2] = 1.0
    projection[2, 2] = zfar / (zfar - znear)
    projection[2, 3] = -(zfar * znear) / (zfar - znear)

    def cuda(a):
        return torch.tensor(np.asarray(a), dtype=torch.float32, device="cuda")

    # The reference passes its matrices transposed, for row vectors.
    settings = GaussianRasterizationSettings(
        image_height=args.height, image_width=args.width,
        tanfovx=tan_fovx, tanfovy=tan_fovy,
        bg=cuda([0.0, 0.0, 0.0]), scale_modifier=1.0,
        viewmatrix=cuda(world_to_camera.T),
        projmatrix=cuda((projection @ world_to_camera).T),
        sh_degree=0, campos=cuda(camera_to_world[:3, 3]),
        prefiltered=False, debug=False)
    means_cuda = cuda(means)
    image, radii, extra = GaussianRasterizer(raster_settings=settings)(
        means3D=means_cuda, means2D=torch.zeros_like(means_cuda),
        opacities=cuda(opacities[:, None]), colors_precomp=cuda(colours),
        scales=cuda(scales), rotations=cuda(quats))
    image = image.permute(1, 2, 0).contiguous().cpu().numpy()
    alpha = extra[1].contiguous().cpu().numpy()  # ALPHA_OFFSET

    with open(args.output, "wb") as f:
        f.write(b"S2DG")
        f.write(struct.pack("<3i", args.width, args.height, len(means)))
        f.write(struct.pack("<4f", tan_fovx, tan_fovy, znear, zfar))
        f.write(np.asarray(world_to_camera, "<f4").tobytes())
        discs = np.concatenate(
            [means, scales, quats, opacities[:, None], colours], axis=1)
        f.write(np.asarray(discs, "<f4").tobytes())
        f.write(np.asarray(image, "<f4").tobytes())
        f.write(np.asarray(alpha, "<f4").tobytes())
    print(f"{len(means)} discs, {int((radii > 0).sum())} drawn by the reference, "
          f"mean alpha {alpha.mean():.3f}")


if __name__ == "__main__":
    main()
