#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace gaussian_splatting_rviz_plugins
{

// The per-view preparation contract. The display's CPU path runs prepareSplat()
// below, the Metal kernels in gsplat_prepare.metal mirror these layouts and
// this arithmetic, and test/verify_gpu_preparation.mm runs both on the same
// ViewParameters. A CPU/GPU disagreement can therefore only come from the
// kernels, which is exactly what the verifier checks.

// One splat as the vertex shader reads it from the data texture, laid out as
// whole texels so a row of the texture is a whole number of splats. Colour is
// absent because it is view dependent; it arrives per instance instead.
struct SplatRecord
{
  float position[3];
  float opacity;
  float scale[3];
  float pad0;
  float quat[4];
};
static_assert(sizeof(SplatRecord) == 12 * sizeof(float), "three texels per splat");

// What each drawn instance carries: which splat, and the colour its
// spherical harmonics give for this view. Sixteen bytes, against the 56 the
// whole record used to cost per camera move.
//
// Float rather than a packed byte colour: the reference rasteriser keeps
// max(sh, 0) with no upper bound and only clamps after blending, and on this
// scene 7.5% of opaque splats have a channel above 1.0, reaching 3.5. Those
// are the specular highlights, so clamping them per splat flattens exactly
// the surfaces the higher order coefficients exist to reproduce.
struct DrawInstance
{
  float index;
  float colour[3];
};
static_assert(sizeof(DrawInstance) == 16, "index plus an unclamped colour");

// ViewParameters::flags.
constexpr std::uint32_t kViewCulling = 1u;
constexpr std::uint32_t kViewPerspective = 2u;

// The far plane's index in Ogre's FrustumPlane order, which frustum_planes
// follows. A far clip distance of zero means an infinite frustum, and
// Frustum::isVisible() skips that plane.
constexpr int kFrustumPlaneFar = 1;

// Everything per-splat preparation needs from the camera and the display, as
// plain values. Matrices are row-major, so a transform is the same row dot
// products Ogre performs; frustum planes are (normal, d). Mirrored by
// ViewParameters in gsplat_prepare.metal.
struct alignas (16) ViewParameters
{
  float world_rows[16];
  float view_rows[16];
  float frustum_planes[24];
  float local_camera[4];
  float local_sort_direction[4];
  float world_scale;
  float focal_y;
  float near_clip;
  float far_clip;
  float ortho_scale;
  float sigma_radius;
  float min_screen_radius;
  float eps2d;
  std::uint32_t count;
  std::uint32_t viewport_height;
  std::uint32_t sh_coefficients;
  std::uint32_t flags;
};
static_assert(sizeof(ViewParameters) == 304, "Metal parameter layout changed");

// Spherical harmonics basis constants, as used by the 3DGS reference
// implementation. Degree 0 alone gives rgb = sh_dc * kSHC0 + 0.5; the rest add
// the view dependence that a specular surface is almost entirely made of.
constexpr float kSHC0 = 0.28209479177387814f;
constexpr std::uint8_t kMaxShDegree = 3;
constexpr float kSHC1 = 0.4886025119029199f;
constexpr float kSHC2[5] = {
  1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f,
  -1.0925484305920792f, 0.5462742152960396f,
};
constexpr float kSHC3[7] = {
  -0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f,
  0.3731763325901154f, -0.4570457994644658f, 1.445305721320277f,
  -0.5900435899266435f,
};

// Maps a float onto a uint32 whose unsigned order matches the float's ordering,
// so depths can be sorted by their bits: flip the sign bit for positives, and
// invert everything for negatives, whose magnitude ordering runs backwards.
// This also gives NaN a defined place, which the old comparator did not.
inline std::uint32_t depthKey(float depth)
{
  std::uint32_t bits;
  std::memcpy(&bits, &depth, sizeof(bits));
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Evaluates the spherical harmonics for one splat along a unit view direction.
// This is eval_sh() from the 3DGS reference implementation, degree for degree;
// `rest` is laid out coefficient major, matching sh_rest in GaussianSplats.msg.
// Like the reference it clamps below at zero and not above, leaving highlights
// brighter than white to be resolved by blending.
inline void evaluateColour(
  const float * dc, const float * rest, std::size_t coefficients, const float view[3],
  float * colour)
{
  float channel[3];
  for (int c = 0; c < 3; ++c) {
    channel[c] = kSHC0 * dc[c] + 0.5f;
  }

  const float x = view[0];
  const float y = view[1];
  const float z = view[2];

  if (coefficients >= 3) {
    for (int c = 0; c < 3; ++c) {
      channel[c] += -kSHC1 * y * rest[c] + kSHC1 * z * rest[3 + c] - kSHC1 * x * rest[6 + c];
    }
  }
  if (coefficients >= 8) {
    const float xx = x * x, yy = y * y, zz = z * z;
    const float xy = x * y, yz = y * z, xz = x * z;
    for (int c = 0; c < 3; ++c) {
      channel[c] +=
        kSHC2[0] * xy * rest[9 + c] +
        kSHC2[1] * yz * rest[12 + c] +
        kSHC2[2] * (2.0f * zz - xx - yy) * rest[15 + c] +
        kSHC2[3] * xz * rest[18 + c] +
        kSHC2[4] * (xx - yy) * rest[21 + c];
    }
  }
  if (coefficients >= 15) {
    const float xx = x * x, yy = y * y, zz = z * z, xy = x * y;
    for (int c = 0; c < 3; ++c) {
      channel[c] +=
        kSHC3[0] * y * (3.0f * xx - yy) * rest[24 + c] +
        kSHC3[1] * xy * z * rest[27 + c] +
        kSHC3[2] * y * (4.0f * zz - xx - yy) * rest[30 + c] +
        kSHC3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * rest[33 + c] +
        kSHC3[4] * x * (4.0f * zz - xx - yy) * rest[36 + c] +
        kSHC3[5] * z * (xx - yy) * rest[39 + c] +
        kSHC3[6] * x * (xx - 3.0f * yy) * rest[42 + c];
    }
  }

  for (int c = 0; c < 3; ++c) {
    colour[c] = std::max(0.0f, channel[c]);
  }
}

// Ogre's VectorBase::dotProduct(), statement for statement. The form matters,
// not only the value: under the default floating-point contraction each `+=`
// becomes a fused multiply-add, while a single a*x + b*y + c*z expression fuses
// differently. Written that way, 10% of depth keys and 5% of colours stopped
// being bit-identical to the Ogre-based loop this replaced. Kept in Ogre's
// form, the CPU path is exactly what it was, and the Metal dot() matches it.
inline float dotProduct(float ax, float ay, float az, float bx, float by, float bz)
{
  float result = 0.0f;
  result += ax * bx;
  result += ay * by;
  result += az * bz;
  return result;
}

// Culls one splat against the view and, if it survives, writes its colour and
// depth key; `sh_rest` points at this splat's coefficients, or is null at
// degree 0. This is the body of the CPU path's cull loop and the reference the
// GPU kernels are checked against. The arithmetic is Frustum::isVisible(Sphere),
// Plane::getDistance(), Vector3::normalise() and Matrix4 * Vector3 written out
// in Ogre's own evaluation order. Matrix4 * Vector3 also multiplies by 1/w,
// which is exactly 1 for the affine node and view transforms passed in here.
inline bool prepareSplat(
  const ViewParameters & p, const SplatRecord & record,
  const float * sh_dc, const float * sh_rest, float * colour, std::uint32_t & key)
{
  const float alpha_cutoff = 1.0f / 255.0f;
  if (record.opacity < alpha_cutoff) {
    return false;
  }
  const bool culling_enabled = (p.flags & kViewCulling) != 0u;
  const bool perspective = (p.flags & kViewPerspective) != 0u;

  const float x = record.position[0];
  const float y = record.position[1];
  const float z = record.position[2];
  const float visible_radius = std::min(
    p.sigma_radius, std::sqrt(2.0f * std::log(record.opacity / alpha_cutoff)));
  const float max_sigma = std::max(record.scale[0], std::max(record.scale[1], record.scale[2]));
  const float world_radius = visible_radius * max_sigma * p.world_scale;
  const float wx =
    p.world_rows[0] * x + p.world_rows[1] * y + p.world_rows[2] * z + p.world_rows[3];
  const float wy =
    p.world_rows[4] * x + p.world_rows[5] * y + p.world_rows[6] * z + p.world_rows[7];
  const float wz = p.world_rows[8] * x + p.world_rows[9] * y + p.world_rows[10] * z +
    p.world_rows[11];

  if (culling_enabled) {
    for (int plane = 0; plane < 6; ++plane) {
      if (plane == kFrustumPlaneFar && p.far_clip == 0.0f) {
        continue;
      }
      const float * n = &p.frustum_planes[plane * 4];
      if (dotProduct(n[0], n[1], n[2], wx, wy, wz) + n[3] < -world_radius) {
        return false;
      }
    }
  }

  if (culling_enabled && p.min_screen_radius > 0.0f && p.viewport_height > 0u) {
    float screen_radius = 0.0f;
    if (perspective) {
      const float depth =
        -(p.view_rows[8] * wx + p.view_rows[9] * wy + p.view_rows[10] * wz + p.view_rows[11]);
      if (depth <= 0.0f) {
        return false;
      }
      screen_radius = p.focal_y * world_radius / std::max(depth - world_radius, p.near_clip);
    } else {
      screen_radius = p.ortho_scale * world_radius;
    }

    // eps2d adds this minimum variance in screen space before rasterisation.
    const float blur_radius = visible_radius * std::sqrt(std::max(p.eps2d, 0.0f));
    screen_radius = std::sqrt(screen_radius * screen_radius + blur_radius * blur_radius);
    if (screen_radius < p.min_screen_radius) {
      return false;
    }
  }

  // Vector3::normalise(), guard included: a splat exactly at the camera keeps
  // a zero direction, where an unguarded normalise would make it NaN.
  float view[3] = {x - p.local_camera[0], y - p.local_camera[1], z - p.local_camera[2]};
  const float length =
    std::sqrt(dotProduct(view[0], view[1], view[2], view[0], view[1], view[2]));
  if (length > 0.0f) {
    const float inverse = 1.0f / length;
    view[0] *= inverse;
    view[1] *= inverse;
    view[2] *= inverse;
  }
  evaluateColour(sh_dc, sh_rest, p.sh_coefficients, view, colour);

  key = depthKey(
    dotProduct(
      x, y, z, p.local_sort_direction[0], p.local_sort_direction[1], p.local_sort_direction[2]));
  return true;
}

// The per-view projection the splat vertex program used to derive from Ogre's
// auto parameters, once per vertex: worldview_matrix, worldviewproj_matrix with
// the render system's depth range, viewport_size of the viewport being
// rasterised, and fov. GPU preparation computes it once per splat in
// gather_instances instead, and the vertex program only places the corners.
// Mirrored by ProjectionParameters in gsplat_prepare.metal.
struct alignas (16) ProjectionParameters
{
  float worldview_rows[16];
  float worldviewproj_rows[16];
  float viewport_size[4];
  float fovy;
  // The screen-space filter's variance in square pixels, and the part of it the
  // stored opacities already allow for; see trainedFilter().
  float eps2d;
  float fitted_variance;
  float sigma_radius;
  // Splats whose whole footprint adds up to less than this many fully opaque
  // pixels are not drawn; 0 draws every splat. See splatContribution().
  float min_contribution;
  // The camera's near clip distance. 2D Gaussian splats are culled by their
  // centre's view depth against it; see projectSurfel().
  float near_clip;
  float pad[2];
};
static_assert(sizeof(ProjectionParameters) == 176, "Metal projection layout changed");

// What a projected splat adds to the image, measured in fully opaque pixels:
// its opacity integrated over its screen footprint, alpha 2 pi sigma1 sigma2,
// from the eigenvalues of its screen covariance in square pixels. Occlusion is
// ignored. On the full Garden scene seen from its training cameras at
// 2940x1905, a third of the visible splats add less than half a pixel.
inline float splatContribution(float alpha, float lambda1, float lambda2)
{
  return alpha * 6.28318530718f * std::sqrt(lambda1 * lambda2);
}

// One splat projected to the screen: everything gsplat_projected_vp needs to
// place and shade its quad. A splat behind the camera, or faded below the alpha
// cutoff, sits outside the clip volume with no extent and rasterises nothing.
struct ProjectedInstance
{
  float centre[3];       // normalised device coordinates, depth included
  float visible_radius;  // in standard deviations
  float axes[4];         // the ellipse's two scaled axes in NDC: x1, y1, x2, y2
  float colour[4];       // rgb, and opacity after the antialiasing compensation
};
static_assert(sizeof(ProjectedInstance) == 48, "four float quadruples");

// One survivor of a draw order as GPU preparation keeps it, in draw order:
// the splat's record, its colour for the view the order was built for, its
// depth key and its index. Every frame of incremental preparation projects
// these in sequence. Mirrored by DrawnSplat in gsplat_prepare.metal.
struct DrawnSplat
{
  float position_opacity[4];
  float scale_red[4];
  float quat[4];
  float green_blue[2];
  std::uint32_t key;
  std::uint32_t splat;
};
static_assert(sizeof(DrawnSplat) == 64, "four quadruples");

// gsplat_vp from gsplat.metal for one splat, less the corner displacement: the
// reference the projection in gather_instances is checked against.
inline void projectSplat(
  const ProjectionParameters & q, const SplatRecord & splat, const float colour[3],
  ProjectedInstance & out)
{
  out = ProjectedInstance{{0.0f, 0.0f, 2.0f}, 0.0f, {0.0f, 0.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, 0.0f, 0.0f}};

  const float x = splat.position[0];
  const float y = splat.position[1];
  const float z = splat.position[2];
  const auto row = [x, y, z](const float * rows, int r) {
      return rows[r * 4] * x + rows[r * 4 + 1] * y + rows[r * 4 + 2] * z + rows[r * 4 + 3];
    };

  // Behind the camera the perspective divide would wrap the splat onto the
  // opposite side of the screen.
  const float clip_w = row(q.worldviewproj_rows, 3);
  if (clip_w <= 0.0f) {
    return;
  }

  // Sigma = M M^T with M = R diag(s).
  const float qx = splat.quat[0];
  const float qy = splat.quat[1];
  const float qz = splat.quat[2];
  const float qw = splat.quat[3];
  const float rotation[3][3] = {
    {1.0f - 2.0f * (qy * qy + qz * qz), 2.0f * (qx * qy - qw * qz),
      2.0f * (qx * qz + qw * qy)},
    {2.0f * (qx * qy + qw * qz), 1.0f - 2.0f * (qx * qx + qz * qz),
      2.0f * (qy * qz - qw * qx)},
    {2.0f * (qx * qz - qw * qy), 2.0f * (qy * qz + qw * qx),
      1.0f - 2.0f * (qx * qx + qy * qy)},
  };
  float m[3][3];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      m[r][c] = rotation[r][c] * splat.scale[c];
    }
  }
  float sigma[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      sigma[i][j] = m[i][0] * m[j][0] + m[i][1] * m[j][1] + m[i][2] * m[j][2];
    }
  }

  // EWA: the rows of J W, with J the Jacobian of the perspective projection at
  // the splat, clamped to 1.3x the field of view as in the reference, and W the
  // linear part of worldview.
  const float width = q.viewport_size[0];
  const float height = q.viewport_size[1];
  const float tan_fovy = std::tan(q.fovy * 0.5f);
  const float tan_fovx = tan_fovy * width / height;
  const float focal_y = height / (2.0f * tan_fovy);
  const float focal_x = width / (2.0f * tan_fovx);
  const float tz = row(q.worldview_rows, 2);
  const float limit_x = 1.3f * tan_fovx;
  const float limit_y = 1.3f * tan_fovy;
  const float tx = std::min(limit_x, std::max(-limit_x, row(q.worldview_rows, 0) / tz)) * tz;
  const float ty = std::min(limit_y, std::max(-limit_y, row(q.worldview_rows, 1) / tz)) * tz;
  const float j0x = focal_x / tz;
  const float j0z = -(focal_x * tx) / (tz * tz);
  const float j1y = focal_y / tz;
  const float j1z = -(focal_y * ty) / (tz * tz);
  float t0[3];
  float t1[3];
  for (int c = 0; c < 3; ++c) {
    t0[c] = j0x * q.worldview_rows[c] + j0z * q.worldview_rows[8 + c];
    t1[c] = j1y * q.worldview_rows[4 + c] + j1z * q.worldview_rows[8 + c];
  }
  const auto quadratic = [&sigma](const float * u, const float * v) {
      float result = 0.0f;
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          result += u[i] * sigma[i][j] * v[j];
        }
      }
      return result;
    };
  float a = quadratic(t0, t0);
  const float b = quadratic(t0, t1);
  float c = quadratic(t1, t1);

  // A filter wider than the opacities allow for spreads the splat over more
  // pixels, so its opacity is lowered to keep what it adds to the image.
  const float det_fitted = (a + q.fitted_variance) * (c + q.fitted_variance) - b * b;
  a += q.eps2d;
  c += q.eps2d;
  const float det_filtered = a * c - b * b;
  const float compensation = q.fitted_variance < q.eps2d ?
    std::sqrt(std::max(det_fitted / det_filtered, 0.0f)) : 1.0f;
  const float alpha = splat.opacity * compensation;
  const float alpha_cutoff = 1.0f / 255.0f;
  if (alpha < alpha_cutoff) {
    return;
  }

  const float visible_radius =
    std::min(q.sigma_radius, std::sqrt(2.0f * std::log(alpha / alpha_cutoff)));
  // The eigen decomposition as in gsplat_vp, whose comments say why its
  // formulas avoid cancellation.
  const float mid = 0.5f * (a + c);
  const float half_difference = 0.5f * (a - c);
  const float root = std::sqrt(half_difference * half_difference + b * b);
  const float lambda1 = std::max(mid + root, 0.01f);
  const float lambda2 = std::max(mid - root, 0.01f);
  if (q.min_contribution > 0.0f &&
    splatContribution(alpha, lambda1, lambda2) < q.min_contribution)
  {
    return;
  }
  float axis_x = half_difference >= 0.0f ? half_difference + root : b;
  float axis_y = half_difference >= 0.0f ? b : root - half_difference;
  const float axis_length = std::sqrt(axis_x * axis_x + axis_y * axis_y);
  if (axis_length > 0.0f) {
    axis_x /= axis_length;
    axis_y /= axis_length;
  } else {
    axis_x = 1.0f;
    axis_y = 0.0f;
  }
  const float radius1 = visible_radius * std::sqrt(lambda1);
  const float radius2 = visible_radius * std::sqrt(lambda2);

  out.centre[0] = row(q.worldviewproj_rows, 0) / clip_w;
  out.centre[1] = row(q.worldviewproj_rows, 1) / clip_w;
  out.centre[2] = row(q.worldviewproj_rows, 2) / clip_w;
  out.visible_radius = visible_radius;
  out.axes[0] = axis_x * radius1 * 2.0f / width;
  out.axes[1] = axis_y * radius1 * 2.0f / height;
  out.axes[2] = -axis_y * radius2 * 2.0f / width;
  out.axes[3] = axis_x * radius2 * 2.0f / height;
  out.colour[0] = colour[0];
  out.colour[1] = colour[1];
  out.colour[2] = colour[2];
  out.colour[3] = alpha;
}

// One 2D Gaussian splat (TYPE_2DGS) projected for drawing. A disc is drawn as
// a screen-aligned box, and each pixel inside intersects its ray with the
// disc, as the 2DGS reference rasteriser does; see docs/2dgs_rendering.md.
// Pixel coordinates put pixel centres on integers, x = (x_ndc + 1) * width / 2
// - 0.5 and y likewise, upwards: gl_FragCoord less a half.
struct ProjectedSurfel
{
  // Rows T_u, T_v and T_w. For the disc point (u, v), in standard deviations
  // along its two axes, (T_u, T_v, T_w) . (u, v, 1) are its homogeneous pixel
  // coordinates, and T_w . (u, v, 1) is its view depth under a perspective
  // camera.
  float transform[9];
  // Where the screen-space filter is centred, in pixels: the centre of the
  // disc's bounding box at three standard deviations, as in the reference,
  // which under perspective is not quite the projected centre of the disc.
  float filter_centre[2];
  float box_min[2];  // the pixels to draw, inclusive
  float box_max[2];
  float depth;       // the centre's normalised device depth
  float colour[4];   // rgb and opacity
};
static_assert(sizeof(ProjectedSurfel) == 80, "five float quadruples");

// The 2DGS reference rasteriser's bounding box of a disc's ellipse out to
// `cutoff` standard deviations, from the rows of its transform: with
// t = (k^2, k^2, -1) and d = t . (T_w * T_w), the conic's centre and
// half-extents. Returns d. The ellipse is bounded only where d < 0; at d >= 0
// it reaches the plane through the camera and projects to a hyperbola, for
// which the centre is still defined (d != 0) but the extents are not.
inline float surfelConic(
  const float * transform, float cutoff, float centre[2], float half_extent[2])
{
  const float * tu = transform;
  const float * tv = transform + 3;
  const float * tw = transform + 6;
  const float kk = cutoff * cutoff;
  const float d = kk * tw[0] * tw[0] + kk * tw[1] * tw[1] - tw[2] * tw[2];
  if (d == 0.0f) {
    return d;
  }
  const float f[3] = {kk / d, kk / d, -1.0f / d};
  centre[0] = f[0] * tu[0] * tw[0] + f[1] * tu[1] * tw[1] + f[2] * tu[2] * tw[2];
  centre[1] = f[0] * tv[0] * tw[0] + f[1] * tv[1] * tw[1] + f[2] * tv[2] * tw[2];
  const float hx =
    centre[0] * centre[0] - (f[0] * tu[0] * tu[0] + f[1] * tu[1] * tu[1] + f[2] * tu[2] * tu[2]);
  const float hy =
    centre[1] * centre[1] - (f[0] * tv[0] * tv[0] + f[1] * tv[1] * tv[1] + f[2] * tv[2] * tv[2]);
  half_extent[0] = std::sqrt(std::max(hx, 1e-4f));
  half_extent[1] = std::sqrt(std::max(hy, 1e-4f));
  return d;
}

// The screen-space filter that draws splats as they were trained. Training adds
// eps2d to every splat's projected covariance in its own pixels, and fits the
// opacities with that. A display's pixels are finer or coarser by ratio, its
// focal length over the training images', and the filter has to follow:
//
//   finer    The training filter covers more of them. Left at eps2d the splats
//            come out thinner than what was fitted, with gaps between them.
//   coarser  The training filter covers less than one, and eps2d is still what
//            stops splats from slipping between them. It spreads each splat
//            wider than what was fitted, so its opacity has to come down, or
//            the splats grow over each other.
//
// variance is what to add, and fitted the part the opacities allow for: all of
// it as trained in the classic mode, none in the antialiased one, which always
// compensates. training_focal is in pixels of the training images; 0, for not
// known, gives the filter as trained.
struct ScreenFilter
{
  float variance;
  float fitted;
};
inline ScreenFilter trainedFilter(
  float eps2d, bool antialiased, float focal, float training_focal)
{
  ScreenFilter filter{eps2d, antialiased ? 0.0f : eps2d};
  if (!(training_focal > 0.0f) || !(focal > 0.0f)) {
    return filter;
  }
  const float ratio = focal / training_focal;
  const float scaled = eps2d * ratio * ratio;
  if (ratio > 1.0f) {
    filter.variance = scaled;
  }
  if (!antialiased) {
    filter.fitted = scaled;
  }
  return filter;
}

// What a projected disc adds to the image, in fully opaque pixels, as
// splatContribution() measures a 3D splat: its opacity integrated over its
// footprint, occlusion ignored. The disc's own Gaussian, of unit variance in
// (u, v), covers |det J| square pixels per unit area, J being the Jacobian of
// the map from (u, v) to pixels at the disc's centre; the screen-space filter
// covers eps2d. Where the disc's value is the larger of the two the larger
// integral is the closer, and a disc seen edge-on keeps the filter's.
inline float surfelContribution(float alpha, const float * transform, float eps2d)
{
  const float * tu = transform;
  const float * tv = transform + 3;
  const float * tw = transform + 6;
  const float x = tu[2] / tw[2];
  const float y = tv[2] / tw[2];
  const float determinant =
    ((tu[0] - x * tw[0]) * (tv[1] - y * tw[1]) - (tu[1] - x * tw[1]) * (tv[0] - y * tw[0])) /
    (tw[2] * tw[2]);
  return alpha * 6.28318530718f * std::max(std::fabs(determinant), eps2d);
}

// Projects a TYPE_2DGS splat, whose record holds its two scales and a zero
// third. Returns false for a splat that draws nothing - its centre no farther
// than q.near_clip in view depth, an opacity below the cutoff, a transform
// with no defined filter centre, or a contribution below q.min_contribution
// (see surfelContribution()) - and leaves it an empty box outside the clip
// volume, as projectSplat() leaves a rejected 3D splat.
//
// Departures from the reference, all deliberate and in
// docs/2dgs_rendering.md: the near distance is the camera's rather than a
// fixed 0.2; the box reaches as far as alpha can reach the cutoff, out to
// Splat Cutoff, instead of three standard deviations rounded out to 16-pixel
// tiles; and a disc whose ellipse reaches the plane through the camera gets
// the whole viewport rather than the reference's collapsed box.
inline bool projectSurfel(
  const ProjectionParameters & q, const SplatRecord & splat, const float colour[3],
  ProjectedSurfel & out)
{
  out = ProjectedSurfel{};
  out.depth = 2.0f;
  const float alpha_cutoff = 1.0f / 255.0f;
  const float alpha = splat.opacity;
  if (alpha < alpha_cutoff) {
    return false;
  }

  const float x = splat.position[0];
  const float y = splat.position[1];
  const float z = splat.position[2];
  const auto row = [x, y, z](const float * rows, int r) {
      return rows[r * 4] * x + rows[r * 4 + 1] * y + rows[r * 4 + 2] * z + rows[r * 4 + 3];
    };
  // Ogre's cameras look down -z.
  const float view_depth = -row(q.worldview_rows, 2);
  const float clip_w = row(q.worldviewproj_rows, 3);
  if (view_depth <= q.near_clip || clip_w <= 0.0f) {
    return false;
  }

  const float qx = splat.quat[0];
  const float qy = splat.quat[1];
  const float qz = splat.quat[2];
  const float qw = splat.quat[3];
  // The first two columns of the rotation, scaled: the disc's axes.
  const float axis_u[3] = {
    (1.0f - 2.0f * (qy * qy + qz * qz)) * splat.scale[0],
    2.0f * (qx * qy + qw * qz) * splat.scale[0],
    2.0f * (qx * qz - qw * qy) * splat.scale[0],
  };
  const float axis_v[3] = {
    2.0f * (qx * qy - qw * qz) * splat.scale[1],
    (1.0f - 2.0f * (qx * qx + qz * qz)) * splat.scale[1],
    2.0f * (qy * qz + qw * qx) * splat.scale[1],
  };

  // World to homogeneous pixels: x_h = x_clip * width / 2 + w_clip * (width / 2
  // - 0.5), so that x_h / w_h = (x_ndc + 1) * width / 2 - 0.5; y likewise.
  const float width = q.viewport_size[0];
  const float height = q.viewport_size[1];
  const float * clip = q.worldviewproj_rows;
  float pixel_rows[3][4];
  for (int c = 0; c < 4; ++c) {
    pixel_rows[0][c] = 0.5f * width * clip[c] + (0.5f * width - 0.5f) * clip[12 + c];
    pixel_rows[1][c] = 0.5f * height * clip[4 + c] + (0.5f * height - 0.5f) * clip[12 + c];
    pixel_rows[2][c] = clip[12 + c];
  }
  for (int r = 0; r < 3; ++r) {
    const float * p = pixel_rows[r];
    out.transform[r * 3] = p[0] * axis_u[0] + p[1] * axis_u[1] + p[2] * axis_u[2];
    out.transform[r * 3 + 1] = p[0] * axis_v[0] + p[1] * axis_v[1] + p[2] * axis_v[2];
    out.transform[r * 3 + 2] = p[0] * x + p[1] * y + p[2] * z + p[3];
  }

  const auto reject = [&out]() {
      out = ProjectedSurfel{};
      out.depth = 2.0f;
      return false;
    };
  float reference_extent[2];
  if (surfelConic(out.transform, 3.0f, out.filter_centre, reference_extent) == 0.0f) {
    return reject();
  }
  if (q.min_contribution > 0.0f &&
    surfelContribution(alpha, out.transform, std::max(q.eps2d, 0.0f)) < q.min_contribution)
  {
    return reject();
  }

  // Alpha reaches the cutoff where rho = 2 ln(alpha / cutoff), and rho is the
  // smaller of the disc's term and the filter's: the box covers both regions.
  const float visible_radius =
    std::min(q.sigma_radius, std::sqrt(2.0f * std::log(alpha / alpha_cutoff)));
  float centre[2] = {0.0f, 0.0f};
  float half_extent[2] = {0.0f, 0.0f};
  if (surfelConic(out.transform, visible_radius, centre, half_extent) < 0.0f) {
    out.box_min[0] = centre[0] - half_extent[0];
    out.box_min[1] = centre[1] - half_extent[1];
    out.box_max[0] = centre[0] + half_extent[0];
    out.box_max[1] = centre[1] + half_extent[1];
  } else {
    out.box_min[0] = -0.5f;
    out.box_min[1] = -0.5f;
    out.box_max[0] = width - 0.5f;
    out.box_max[1] = height - 0.5f;
  }
  if (q.eps2d > 0.0f) {
    const float filter_radius = visible_radius * std::sqrt(q.eps2d);
    for (int i = 0; i < 2; ++i) {
      out.box_min[i] = std::min(out.box_min[i], out.filter_centre[i] - filter_radius);
      out.box_max[i] = std::max(out.box_max[i], out.filter_centre[i] + filter_radius);
    }
  }

  out.depth = row(q.worldviewproj_rows, 2) / clip_w;
  out.colour[0] = colour[0];
  out.colour[1] = colour[1];
  out.colour[2] = colour[2];
  out.colour[3] = alpha;
  return true;
}

// The opacity a projected disc gives pixel (x, y), as the 2DGS reference
// computes it. The pixel's ray meets the disc's plane at (u, v), the cross
// product of the planes x T_w - T_u and y T_w - T_v, and the screen-space
// filter of variance eps2d around filter_centre takes over where its value is
// the larger. Zero where the ray runs parallel to the disc, where the
// intersection is nearer than near_depth (pass -infinity under an orthographic
// camera, where T_w gives no depth), or below the alpha cutoff.
inline float surfelAlpha(
  const ProjectedSurfel & s, float x, float y, float eps2d, float near_depth)
{
  const float * tu = s.transform;
  const float * tv = s.transform + 3;
  const float * tw = s.transform + 6;
  const float k[3] = {x * tw[0] - tu[0], x * tw[1] - tu[1], x * tw[2] - tu[2]};
  const float l[3] = {y * tw[0] - tv[0], y * tw[1] - tv[1], y * tw[2] - tv[2]};
  const float p[3] = {
    k[1] * l[2] - k[2] * l[1],
    k[2] * l[0] - k[0] * l[2],
    k[0] * l[1] - k[1] * l[0],
  };
  if (p[2] == 0.0f) {
    return 0.0f;
  }
  const float u = p[0] / p[2];
  const float v = p[1] / p[2];
  float rho = u * u + v * v;
  if (eps2d > 0.0f) {
    const float dx = s.filter_centre[0] - x;
    const float dy = s.filter_centre[1] - y;
    rho = std::min(rho, (dx * dx + dy * dy) / eps2d);
  }
  const float depth = u * tw[0] + v * tw[1] + tw[2];
  if (depth < near_depth) {
    return 0.0f;
  }
  const float alpha = std::min(0.99f, s.colour[3] * std::exp(-0.5f * rho));
  return alpha < 1.0f / 255.0f ? 0.0f : alpha;
}

}  // namespace gaussian_splatting_rviz_plugins
