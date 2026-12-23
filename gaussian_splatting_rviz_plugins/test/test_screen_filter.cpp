// trainedFilter(): a splat has to cover the same part of the view, with the
// same weight, in a display's pixels as in the training images' - and nothing
// may change while the training focal length is not known.

#include <cmath>
#include <cstdio>

#include "gaussian_splatting_rviz_plugins/splat_view.hpp"

namespace gsplat = gaussian_splatting_rviz_plugins;

namespace
{

int failures = 0;

void expectNear(const char * what, float actual, float wanted, float tolerance)
{
  if (!(std::fabs(actual - wanted) <= tolerance)) {
    std::fprintf(stderr, "%s: %g, expected %g\n", what, actual, wanted);
    ++failures;
  }
}

// A square view of a splat thinner than a training pixel, 200 pixels
// high in training and ratio times that here.
gsplat::ProjectedInstance project(float ratio, bool antialiased, bool focal_known)
{
  constexpr float kFovy = 1.0f;
  const float height = 200.0f * ratio;
  const float focal = 0.5f / std::tan(kFovy * 0.5f);
  gsplat::ProjectionParameters q{};
  for (int i = 0; i < 4; ++i) {
    q.worldview_rows[i * 5] = 1.0f;
  }
  q.worldviewproj_rows[0] = 2.0f * focal;
  q.worldviewproj_rows[5] = 2.0f * focal;
  q.worldviewproj_rows[10] = -1.0f;
  q.worldviewproj_rows[14] = -1.0f;
  q.viewport_size[0] = q.viewport_size[1] = height;
  q.viewport_size[2] = q.viewport_size[3] = 1.0f / height;
  q.fovy = kFovy;
  q.sigma_radius = 3.0f;
  q.near_clip = 0.01f;
  const gsplat::ScreenFilter filter = gsplat::trainedFilter(
    0.3f, antialiased, height * focal, focal_known ? 200.0f * focal : 0.0f);
  q.eps2d = filter.variance;
  q.fitted_variance = filter.fitted;
  gsplat::SplatRecord splat{};
  splat.position[2] = -2.0f;
  splat.opacity = 0.9f;
  splat.scale[0] = 0.02f;
  splat.scale[1] = 0.004f;
  splat.scale[2] = 0.004f;
  splat.quat[3] = 1.0f;
  const float colour[3] = {1.0f, 1.0f, 1.0f};
  gsplat::ProjectedInstance out;
  gsplat::projectSplat(q, splat, colour, out);
  return out;
}

float area(const gsplat::ProjectedInstance & p)
{
  const float radius = p.visible_radius * p.visible_radius;
  return std::fabs(p.axes[0] * p.axes[3] - p.axes[1] * p.axes[2]) / radius;
}

}  // namespace

int main()
{
  // Unknown focal length: the filter as the message has it, bit for bit.
  for (const float focal : {0.0f, 100.0f, 5000.0f}) {
    const gsplat::ScreenFilter classic = gsplat::trainedFilter(0.3f, false, focal, 0.0f);
    const gsplat::ScreenFilter antialiased = gsplat::trainedFilter(0.3f, true, focal, 0.0f);
    if (classic.variance != 0.3f || classic.fitted != 0.3f ||
      antialiased.variance != 0.3f || antialiased.fitted != 0.0f)
    {
      std::fprintf(stderr, "focal %g: the filter changed without a training focal length\n", focal);
      ++failures;
    }
  }

  for (const bool antialiased : {false, true}) {
    const gsplat::ProjectedInstance trained = project(1.0f, antialiased, false);
    expectNear("alpha at the training resolution", project(1.0f, antialiased, true).colour[3],
      trained.colour[3], 0.0f);
    // Finer pixels: the same ellipse on screen, equally opaque.
    for (const float ratio : {2.0f, 4.0f}) {
      const gsplat::ProjectedInstance finer = project(ratio, antialiased, true);
      expectNear("alpha in finer pixels", finer.colour[3], trained.colour[3], 1e-4f);
      for (int i = 0; i < 4; ++i) {
        expectNear("axis in finer pixels", finer.axes[i], trained.axes[i], 1e-5f);
      }
    }
    // Coarser pixels: a wider ellipse, with the same alpha times area.
    const gsplat::ProjectedInstance coarser = project(0.5f, antialiased, true);
    expectNear("weight in coarser pixels", coarser.colour[3] * area(coarser),
      trained.colour[3] * area(trained), 1e-3f * trained.colour[3] * area(trained));
    if (!(area(coarser) > 1.2f * area(trained))) {
      std::fprintf(stderr, "the splat did not widen in coarser pixels\n");
      ++failures;
    }
  }

  // The checks above have to be able to fail: without the focal length the
  // splat is thinner in finer pixels.
  if (!(area(project(2.0f, false, false)) < 0.8f * area(project(1.0f, false, false)))) {
    std::fprintf(stderr, "the test splat does not show the problem\n");
    ++failures;
  }

  if (failures == 0) {
    std::printf("trainedFilter: all checks passed\n");
  }
  return failures == 0 ? 0 : 1;
}
