// Scenes, views and the CPU reference shared by the offline verifiers of GPU
// view preparation: verify_gpu_preparation.mm drives the Metal core and
// verify_gl_preparation.cpp the OpenGL one, on the same cases, against the
// display's CPU path in splat_view.hpp.

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gaussian_splatting_rviz_plugins/splat_view.hpp"

namespace gaussian_splatting_rviz_plugins
{
namespace verification
{

constexpr std::uint32_t kIndexCount = 6;
constexpr int kSkipped = 77;  // CTest's skip code, for a machine with no GPU to test
constexpr std::uint32_t kGardenCount = 5834784;

struct DrawIndexedArguments
{
  std::uint32_t index_count;
  std::uint32_t instance_count;
  std::uint32_t index_start;
  std::int32_t base_vertex;
  std::uint32_t base_instance;
};

inline double milliseconds(std::chrono::steady_clock::duration duration)
{
  return std::chrono::duration<double, std::milli>(duration).count();
}

inline double median(std::vector<double> values)
{
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

inline std::uint64_t random_state = 0x9E3779B97F4A7C15ull;

inline std::uint64_t next64()
{
  std::uint64_t x = random_state;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  return random_state = x;
}

inline float uniform(float low, float high)
{
  return low + (high - low) * static_cast<float>((next64() >> 40) & 0xFFFFFFu) / float(0xFFFFFF);
}

enum class Layout { kRandom, kGrid, kFarField };

struct Scene
{
  std::uint32_t count = 0;
  std::uint32_t coefficients = 0;
  std::vector<SplatRecord> records;
  std::vector<float> dc;
  std::vector<float> rest;
};

// kGrid puts every splat on one of 12 depths along the axis the views sort on,
// so almost every key ties and the order is decided by stability alone.
// kFarField reaches past the far plane at z = -100.
inline Scene makeScene(std::uint32_t count, std::uint32_t coefficients, Layout layout)
{
  Scene scene;
  scene.count = count;
  scene.coefficients = coefficients;
  scene.records.resize(count);
  scene.dc.resize(std::size_t(count) * 3);
  const std::size_t stride = std::size_t(coefficients) * 3;
  scene.rest.resize(std::size_t(count) * stride);
  for (std::uint32_t i = 0; i < count; ++i) {
    float x, y, z;
    if (layout == Layout::kGrid) {
      x = float(int(next64() % 9) - 4);
      y = float(int(next64() % 9) - 4);
      z = -float(1 + next64() % 12);
    } else if (layout == Layout::kFarField) {
      x = uniform(-5, 5);
      y = uniform(-5, 5);
      z = uniform(-300, 1);
    } else {
      x = uniform(-5, 5);
      y = uniform(-5, 5);
      z = uniform(-12, 1);
    }
    // One splat in ten sits below the alpha cutoff.
    const float opacity = next64() % 10 == 0 ? uniform(0.0f, 0.0039f) : uniform(0.004f, 1.0f);
    scene.records[i] = SplatRecord{{x, y, z}, opacity,
      {uniform(0.001f, 0.2f), uniform(0.001f, 0.2f), uniform(0.001f, 0.2f)}, 0.0f, {0, 0, 0, 1}};
    for (int c = 0; c < 3; ++c) {
      scene.dc[std::size_t(i) * 3 + c] = uniform(-1.5f, 1.5f);
    }
    for (std::size_t k = 0; k < stride; ++k) {
      scene.rest[i * stride + k] = uniform(-0.5f, 0.5f);
    }
  }
  return scene;
}

// A camera at the origin looking down -z, with a frustum `half_width` either
// side, near at 0.1 and far at 100. A far_clip of 0 declares the frustum
// infinite, so the far plane is skipped although it is present.
inline ViewParameters makeView(
  const Scene & scene, std::uint32_t flags, float far_clip,
  float dx, float dy, float dz, float half_width = 3.0f)
{
  ViewParameters view{};
  for (int r = 0; r < 4; ++r) {
    view.world_rows[r * 5] = 1.0f;
    view.view_rows[r * 5] = 1.0f;
  }
  // Ogre's FrustumPlane order - near, far, left, right, top, bottom - as (normal, d).
  const float planes[24] = {
    0, 0, -1, -0.1f, 0, 0, 1, 100.0f,
    1, 0, 0, half_width, -1, 0, 0, half_width,
    0, -1, 0, half_width, 0, 1, 0, half_width};
  std::memcpy(view.frustum_planes, planes, sizeof(planes));
  const float length = std::sqrt(dx * dx + dy * dy + dz * dz);
  view.local_sort_direction[0] = dx / length;
  view.local_sort_direction[1] = dy / length;
  view.local_sort_direction[2] = dz / length;
  view.world_scale = 1.0f;
  view.focal_y = 800.0f;
  view.near_clip = 0.1f;
  view.far_clip = far_clip;
  view.ortho_scale = 400.0f;
  view.sigma_radius = 3.0f;
  view.min_screen_radius = 1.5f;
  view.eps2d = 0.3f;
  view.count = scene.count;
  view.viewport_height = 1600;
  view.sh_coefficients = scene.coefficients;
  view.flags = flags;
  return view;
}

// The filters a message can ask for, classic and antialiased, and both in
// pixels twice as fine as the training images' and half as fine.
inline const ScreenFilter kFilters[6] = {
  trainedFilter(0.3f, false, 0.0f, 0.0f), trainedFilter(0.3f, true, 0.0f, 0.0f),
  trainedFilter(0.3f, false, 2.0f, 1.0f), trainedFilter(0.3f, true, 2.0f, 1.0f),
  trainedFilter(0.3f, false, 1.0f, 2.0f), trainedFilter(0.3f, true, 1.0f, 2.0f)};

// A 1280x720 perspective camera at the origin looking down -z, near 0.1 and
// far 100, with a [0, 1] depth range as getProjectionMatrixWithRSDepth() gives
// it on Metal. The GPU is checked against projectSplat() with the same matrix,
// so the range does not matter to the checks. The node and view transforms are identity, so worldview is too.
inline ProjectionParameters makeProjection(ScreenFilter filter)
{
  ProjectionParameters projection{};
  const float width = 1280.0f;
  const float height = 720.0f;
  const float fovy = 1.0f;
  const float near_clip = 0.1f;
  const float far_clip = 100.0f;
  const float focal = 1.0f / std::tan(fovy * 0.5f);
  const float rows[16] = {
    focal * height / width, 0, 0, 0,
    0, focal, 0, 0,
    0, 0, far_clip / (near_clip - far_clip), far_clip * near_clip / (near_clip - far_clip),
    0, 0, -1, 0};
  for (int r = 0; r < 4; ++r) {
    projection.worldview_rows[r * 5] = 1.0f;
  }
  std::memcpy(projection.worldviewproj_rows, rows, sizeof(rows));
  projection.viewport_size[0] = width;
  projection.viewport_size[1] = height;
  projection.viewport_size[2] = 1.0f / width;
  projection.viewport_size[3] = 1.0f / height;
  projection.fovy = fovy;
  projection.eps2d = filter.variance;
  projection.fitted_variance = filter.fitted;
  projection.sigma_radius = 3.0f;
  projection.near_clip = near_clip;
  return projection;
}

// The same camera for 2D Gaussian splats: the 2DGS reference's filter
// variance, and no antialiasing compensation, which 2DGS does not have.
inline ProjectionParameters makeSurfelProjection()
{
  ProjectionParameters projection = makeProjection(kFilters[0]);
  projection.eps2d = 0.5f;
  return projection;
}

// The same viewport under an orthographic camera, 6 m tall, with the depth
// range [0, 1]. Clip w is 1 everywhere, so T_w gives no depth.
inline ProjectionParameters makeOrthographicSurfelProjection()
{
  ProjectionParameters projection = makeSurfelProjection();
  const float half_height = 3.0f;
  const float aspect = projection.viewport_size[0] / projection.viewport_size[1];
  const float near_clip = projection.near_clip;
  const float far_clip = 100.0f;
  const float rows[16] = {
    1.0f / (half_height * aspect), 0, 0, 0,
    0, 1.0f / half_height, 0, 0,
    0, 0, 1.0f / (near_clip - far_clip), near_clip / (near_clip - far_clip),
    0, 0, 0, 1};
  std::memcpy(projection.worldviewproj_rows, rows, sizeof(rows));
  return projection;
}

// The near depth surfelAlpha() is given, as the display gives it: the near
// clip under perspective, and none under an orthographic camera, whose
// projection has a constant clip w.
inline float surfelNearDepth(const ProjectionParameters & projection)
{
  const float * w = projection.worldviewproj_rows + 12;
  return w[0] == 0.0f && w[1] == 0.0f && w[2] == 0.0f ? -1e30f : projection.near_clip;
}

// A random unit quaternion, (x, y, z, w).
inline void randomQuaternion(float * quat)
{
  float length = 0.0f;
  do {
    length = 0.0f;
    for (int i = 0; i < 4; ++i) {
      quat[i] = uniform(-1.0f, 1.0f);
      length += quat[i] * quat[i];
    }
  } while (length < 0.01f || length > 1.0f);
  length = std::sqrt(length);
  for (int i = 0; i < 4; ++i) {
    quat[i] /= length;
  }
}

// makeScene() as 2D Gaussian splats: discs at random orientations, with the
// third scale zero as the display stores them. The first few are the cases
// the 2DGS projection treats specially: discs seen exactly and nearly
// edge-on, discs a fraction of a pixel across, and discs whose ellipse
// reaches the plane through the camera, which are drawn over the viewport.
inline Scene makeSurfelScene(std::uint32_t count, std::uint32_t coefficients, Layout layout)
{
  Scene scene = makeScene(count, coefficients, layout);
  for (SplatRecord & record : scene.records) {
    randomQuaternion(record.quat);
    record.scale[2] = 0.0f;
  }
  // Disc normals are the rotation's third column; (x, y, z, w) below.
  const float half = 0.70710678f;
  const struct
  {
    float position[3];
    float scale[2];
    float quat[4];
  } special[] = {
    // Normal along +x, seen edge-on from the camera on the -z axis.
    {{0.0f, 0.5f, -3.0f}, {0.2f, 0.1f}, {0.0f, half, 0.0f, half}},
    // Nearly edge-on.
    {{0.4f, -0.3f, -4.0f}, {0.15f, 0.15f}, {0.0f, 0.70f, 0.0f, 0.714f}},
    // Far smaller than a pixel.
    {{0.2f, 0.1f, -6.0f}, {0.0005f, 0.0003f}, {0.0f, 0.0f, 0.0f, 1.0f}},
    {{-0.5f, 0.4f, -9.0f}, {0.0008f, 0.0002f}, {0.3f, 0.1f, 0.2f, 0.93f}},
    // Face-on, a little in front of the camera: its ellipse reaches the
    // camera's plane only when tilted, as the next one is.
    {{0.0f, 0.0f, -0.6f}, {0.3f, 0.3f}, {0.0f, 0.0f, 0.0f, 1.0f}},
    {{0.1f, 0.0f, -0.5f}, {0.4f, 0.2f}, {0.0f, half, 0.0f, half}},
  };
  const std::size_t specials = std::min<std::size_t>(count, sizeof(special) / sizeof(special[0]));
  for (std::size_t i = 0; i < specials; ++i) {
    SplatRecord & record = scene.records[i];
    std::memcpy(record.position, special[i].position, sizeof(record.position));
    record.scale[0] = special[i].scale[0];
    record.scale[1] = special[i].scale[1];
    record.scale[2] = 0.0f;
    float length = 0.0f;
    for (int c = 0; c < 4; ++c) {
      length += special[i].quat[c] * special[i].quat[c];
    }
    for (int c = 0; c < 4; ++c) {
      record.quat[c] = special[i].quat[c] / std::sqrt(length);
    }
    record.opacity = 0.9f;
  }
  return scene;
}

struct Reference
{
  std::vector<std::uint64_t> order;
  std::vector<float> colours;
};

// The display's CPU path: prepareSplat() per splat, then the packed
// (key << 32 | index) words sorted. Every word is unique, so any correct sort
// of them gives the order the display's stable radix produces.
inline Reference cpuReference(const Scene & scene, const ViewParameters & view)
{
  Reference reference;
  reference.colours.assign(std::size_t(scene.count) * 3, 0.0f);
  const std::size_t stride = std::size_t(scene.coefficients) * 3;
  for (std::uint32_t i = 0; i < scene.count; ++i) {
    std::uint32_t key = 0;
    if (prepareSplat(
        view, scene.records[i], &scene.dc[std::size_t(i) * 3],
        stride > 0 ? &scene.rest[i * stride] : nullptr,
        &reference.colours[std::size_t(i) * 3], key))
    {
      reference.order.push_back((std::uint64_t(key) << 32) | i);
    }
  }
  std::sort(reference.order.begin(), reference.order.end());
  return reference;
}

// Splat `i`'s colour seen from `view`'s camera, whether or not the view keeps
// it: the colour arithmetic of prepareSplat(), for checking colours evaluated
// for one camera on survivors culled for another.
inline void splatColour(
  const Scene & scene, const ViewParameters & view, std::uint32_t i, float * colour)
{
  const SplatRecord & record = scene.records[i];
  float direction[3] = {record.position[0] - view.local_camera[0],
    record.position[1] - view.local_camera[1], record.position[2] - view.local_camera[2]};
  const float length = std::sqrt(
    dotProduct(
      direction[0], direction[1], direction[2], direction[0], direction[1], direction[2]));
  if (length > 0.0f) {
    const float inverse = 1.0f / length;
    direction[0] *= inverse;
    direction[1] *= inverse;
    direction[2] *= inverse;
  }
  const std::size_t stride = std::size_t(scene.coefficients) * 3;
  evaluateColour(
    &scene.dc[std::size_t(i) * 3], stride > 0 ? &scene.rest[i * stride] : nullptr,
    scene.coefficients, direction, colour);
}

// Whether a splat's contribution is too close to the projection's minimum for
// the CPU and the GPU to be expected to agree on culling it: within float
// rounding of the threshold, where either answer is right.
inline bool nearContributionThreshold(
  const ProjectionParameters & projection, const SplatRecord & record, const float colour[3])
{
  if (projection.min_contribution <= 0.0f) {
    return false;
  }
  ProjectionParameters all = projection;
  all.min_contribution = 0.0f;
  ProjectedInstance full;
  projectSplat(all, record, colour, full);
  if (full.visible_radius <= 0.0f) {
    return false;
  }
  // The axes are sqrt(lambda) visible radii long, in NDC.
  const double x1 = full.axes[0] * 0.5 * projection.viewport_size[0];
  const double y1 = full.axes[1] * 0.5 * projection.viewport_size[1];
  const double x2 = full.axes[2] * 0.5 * projection.viewport_size[0];
  const double y2 = full.axes[3] * 0.5 * projection.viewport_size[1];
  const double r = full.visible_radius;
  const double contribution = full.colour[3] * 6.28318530718 *
    std::sqrt(x1 * x1 + y1 * y1) * std::sqrt(x2 * x2 + y2 * y2) / (r * r);
  return std::fabs(contribution - projection.min_contribution) <=
         1e-3 * projection.min_contribution;
}

// nearContributionThreshold() for a disc.
inline bool nearSurfelContributionThreshold(
  const ProjectionParameters & projection, const SplatRecord & record, const float colour[3])
{
  if (projection.min_contribution <= 0.0f) {
    return false;
  }
  ProjectionParameters all = projection;
  all.min_contribution = 0.0f;
  ProjectedSurfel full;
  if (!projectSurfel(all, record, colour, full)) {
    return false;
  }
  const float contribution =
    surfelContribution(full.colour[3], full.transform, std::max(projection.eps2d, 0.0f));
  return std::fabs(contribution - projection.min_contribution) <=
         1e-3 * projection.min_contribution;
}

// How far two projected quads disagree, in units of what float rounding can
// explain: above 1 is a real difference. Centres are measured in pixels, and
// the ellipses through a1 a1^T + a2 a2^T in square pixels, which does not care
// which way either axis points. Opacity carries the antialiasing compensation.
inline double scaledError(double got, double want, double absolute, double relative)
{
  return std::fabs(got - want) /
         (absolute + relative * std::max(std::fabs(got), std::fabs(want)));
}

inline double quadDifference(
  const ProjectedInstance & got, const ProjectedInstance & want,
  const ProjectionParameters & projection)
{
  const double half_width = 0.5 * projection.viewport_size[0];
  const double half_height = 0.5 * projection.viewport_size[1];
  const auto form = [half_width, half_height](const ProjectedInstance & q) {
      const double x1 = q.axes[0] * half_width, y1 = q.axes[1] * half_height;
      const double x2 = q.axes[2] * half_width, y2 = q.axes[3] * half_height;
      return std::array<double, 3>{x1 * x1 + x2 * x2, x1 * y1 + x2 * y2, y1 * y1 + y2 * y2};
    };
  const auto g = form(got);
  const auto w = form(want);
  const double trace = std::max(g[0] + g[2], w[0] + w[2]);
  double worst = 0.0;
  worst = std::max(
    worst, scaledError(
      got.centre[0] * half_width, want.centre[0] * half_width, 1e-2, 1e-5));
  worst = std::max(
    worst, scaledError(
      got.centre[1] * half_height, want.centre[1] * half_height, 1e-2, 1e-5));
  worst = std::max(worst, scaledError(got.centre[2], want.centre[2], 1e-5, 1e-5));
  for (int i = 0; i < 3; ++i) {
    worst = std::max(worst, std::fabs(g[i] - w[i]) / (1e-2 + 1e-4 * trace));
  }
  // The compensation divides ac - b^2 by its blurred counterpart, both small
  // differences of large numbers for a thin ellipse, so opacity - and the
  // visible radius taken from it - round further apart than the rest: a few
  // parts in 10^4, still some forty times below one 8-bit alpha step.
  worst = std::max(worst, scaledError(got.visible_radius, want.visible_radius, 1e-5, 1e-4));
  worst = std::max(worst, scaledError(got.colour[3], want.colour[3], 1e-5, 1e-3));
  return worst;
}

inline bool emptySurfel(const ProjectedSurfel & s)
{
  ProjectedSurfel empty{};
  empty.depth = 2.0f;
  return std::memcmp(&s, &empty, sizeof(s)) == 0;
}

// How far two projected discs disagree, in units of what float rounding can
// explain, as quadDifference() for 3D splats. What a disc draws is checked
// directly: surfelAlpha() at a grid of pixels over the part of the expected
// box inside the viewport, so that the transform rows, which scale with depth,
// are compared by their effect where it is seen. Off screen, a disc close to
// the camera and seen obliquely meets the rays at grazing angles, where its
// alpha is as sensitive to rounding as it is irrelevant. An alpha within
// rounding of the cutoff may land either side of it. The box and the filter
// centre are compared in pixels; the box comes from the square root of a
// difference, and its faint edge draws next to nothing.
// How well (u, v) is determined at pixel (x, y): the sine of the angle
// between the screen-space traces of the planes x T_w - T_u and y T_w - T_v.
inline double intersectionSine(const ProjectedSurfel & s, float x, float y)
{
  const float * t = s.transform;
  const double dx = x;
  const double dy = y;
  const double k[2] = {dx * t[6] - t[0], dx * t[7] - t[1]};
  const double l[2] = {dy * t[6] - t[3], dy * t[7] - t[4]};
  const double length = std::hypot(k[0], k[1]) * std::hypot(l[0], l[1]);
  return length > 0.0 ? std::fabs(k[0] * l[1] - k[1] * l[0]) / length : 0.0;
}

// Alpha samples surfelDifference() has skipped as ill-conditioned, reported
// by the verifier so a change that made many discs so cannot pass unseen.
inline std::size_t & illConditionedSamples()
{
  static std::size_t count = 0;
  return count;
}

inline double surfelDifference(
  const ProjectedSurfel & got, const ProjectedSurfel & want,
  const ProjectionParameters & projection)
{
  if (emptySurfel(got) || emptySurfel(want)) {
    return emptySurfel(got) == emptySurfel(want) ? 0.0 : 1e9;
  }
  // Positions are compared as far as they can matter: the box within the
  // viewport, and the filter centre within its reach of the viewport. A disc
  // whose ellipse nearly touches the camera's plane has a nearly singular
  // conic, and its filter centre can land millions of pixels away, rounding
  // in proportion.
  double worst = 0.0;
  const float reach = projection.sigma_radius * std::sqrt(std::max(projection.eps2d, 0.0f)) + 1.0f;
  for (int i = 0; i < 2; ++i) {
    const float size = projection.viewport_size[i];
    const auto onScreen = [size](float v, float margin) {
        return std::min(std::max(v, -1.0f - margin), size + margin);
      };
    worst = std::max(
      worst, scaledError(
        onScreen(got.filter_centre[i], reach), onScreen(want.filter_centre[i], reach),
        1e-2, 1e-4));
    // Each edge is the conic's centre plus or minus its half-extent, so an
    // edge on screen can be the difference of two numbers far larger: a box
    // reaching from -2.7e6 px to 65 px had its near edge rounded to 1/8 px.
    const double spread =
      1e-6 * std::max(std::fabs(want.box_min[i]), std::fabs(want.box_max[i]));
    worst = std::max(
      worst, scaledError(
        onScreen(got.box_min[i], 0.0f), onScreen(want.box_min[i], 0.0f),
        5e-2 + spread, 1e-3));
    worst = std::max(
      worst, scaledError(
        onScreen(got.box_max[i], 0.0f), onScreen(want.box_max[i], 0.0f),
        5e-2 + spread, 1e-3));
  }
  worst = std::max(worst, scaledError(got.depth, want.depth, 1e-5, 1e-5));
  worst = std::max(worst, scaledError(got.colour[3], want.colour[3], 1e-6, 1e-6));
  const float cutoff_band = 2.0f / 255.0f;
  const float low[2] = {
    std::max(want.box_min[0], 0.0f), std::max(want.box_min[1], 0.0f)};
  const float high[2] = {
    std::min(want.box_max[0], projection.viewport_size[0] - 1.0f),
    std::min(want.box_max[1], projection.viewport_size[1] - 1.0f)};
  if (low[0] > high[0] || low[1] > high[1]) {
    return worst;
  }
  for (int gy = 0; gy <= 4; ++gy) {
    for (int gx = 0; gx <= 4; ++gx) {
      const float x = std::round(low[0] + (high[0] - low[0]) * static_cast<float>(gx) / 4.0f);
      const float y = std::round(low[1] + (high[1] - low[1]) * static_cast<float>(gy) / 4.0f);
      const float a = surfelAlpha(got, x, y, projection.eps2d, surfelNearDepth(projection));
      const float b = surfelAlpha(want, x, y, projection.eps2d, surfelNearDepth(projection));
      if (a <= cutoff_band && b <= cutoff_band) {
        continue;
      }
      // Where the disc is seen nearly edge-on, the two planes whose crossing
      // is the pixel's ray meet the disc at almost the same line, and (u, v)
      // moves by percent when T is rounded once differently: a disc whose
      // planes met at a sine of 2e-4 had rho 5.74 and 6.11 for transforms a
      // last digit apart. Float on either side cannot settle alpha there.
      if (intersectionSine(want, x, y) < 1e-3) {
        ++illConditionedSamples();
        continue;
      }
      worst = std::max(worst, std::fabs(static_cast<double>(a) - b) / 2e-3);
    }
  }
  return worst;
}

inline void printSurfel(const char * label, const ProjectedSurfel & s)
{
  std::printf(
    "    %s T (%.7g %.7g %.7g | %.7g %.7g %.7g | %.7g %.7g %.7g) filter (%.7g, %.7g) "
    "box (%.7g, %.7g)-(%.7g, %.7g) depth %.7g rgba (%.5g, %.5g, %.5g, %.5g)\n", label,
    s.transform[0], s.transform[1], s.transform[2], s.transform[3], s.transform[4],
    s.transform[5], s.transform[6], s.transform[7], s.transform[8], s.filter_centre[0],
    s.filter_centre[1], s.box_min[0], s.box_min[1], s.box_max[0], s.box_max[1], s.depth,
    s.colour[0], s.colour[1], s.colour[2], s.colour[3]);
}

inline void printQuad(const char * label, const ProjectedInstance & q)
{
  std::printf(
    "    %s centre (%.7g, %.7g, %.7g) radius %.7g axes (%.7g, %.7g | %.7g, %.7g) rgba (%.5g, %.5g, "
    "%.5g, %.5g)\n", label, q.centre[0], q.centre[1], q.centre[2], q.visible_radius, q.axes[0],
    q.axes[1], q.axes[2], q.axes[3], q.colour[0], q.colour[1], q.colour[2], q.colour[3]);
}

struct Case
{
  const char * name;
  std::uint32_t count, coefficients, flags;
  Layout layout;
  float far_clip, dx, dy, dz;
};

inline std::vector<Case> standardCases()
{
  const std::uint32_t both = kViewCulling | kViewPerspective;
  return {
    {"random, degree 3", 200000, 15, both, Layout::kRandom, 100, 0.1f, 0.2f, 1.0f},
    {"ties on 12 depths, degree 3", 300000, 15, both, Layout::kGrid, 100, 0, 0, 1},
    {"culling off, degree 1", 150000, 3, 0, Layout::kRandom, 100, 0.1f, 0.2f, 1.0f},
    {"orthographic, degree 2", 150000, 8, kViewCulling, Layout::kRandom, 100, 0.1f, 0.2f, 1.0f},
    {"infinite far plane, degree 0", 150000, 0, both, Layout::kFarField, 0, 0.1f, 0.2f, 1.0f},
    {"N=1", 1, 15, 0, Layout::kRandom, 100, 0.1f, 0.2f, 1.0f},
    {"N=31", 31, 15, both, Layout::kRandom, 100, 0.1f, 0.2f, 1.0f},
    {"N=1023", 1023, 15, both, Layout::kRandom, 100, 0.1f, 0.2f, 1.0f},
    {"N=1025", 1025, 15, both, Layout::kRandom, 100, 0.1f, 0.2f, 1.0f},
    {"1,000,003 with ties, degree 3", 1000003, 15, both, Layout::kGrid, 100, 0, 0, 1},
    {"garden-sized, degree 3", kGardenCount, 15, both, Layout::kRandom, 100, 0.1f, 0.2f, 1.0f},
  };
}

}  // namespace verification
}  // namespace gaussian_splatting_rviz_plugins
