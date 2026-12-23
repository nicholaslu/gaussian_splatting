// convertColor(), the CPU reference of the composite shaders, against values
// the standards give and against what the window has always shown for sRGB.

#include <array>
#include <cmath>
#include <cstdio>

#include "gaussian_splatting_rviz_plugins/color_conversion.hpp"

namespace gsplat = gaussian_splatting_rviz_plugins;
using Pixel = std::array<float, 4>;

namespace
{

int failures = 0;

void expectNear(const char * what, const Pixel & actual, const Pixel & wanted, float tolerance)
{
  for (int i = 0; i < 4; ++i) {
    if (!(std::fabs(actual[i] - wanted[i]) <= tolerance)) {
      std::fprintf(
        stderr, "%s: (%g, %g, %g, %g), expected (%g, %g, %g, %g)\n", what,
        actual[0], actual[1], actual[2], actual[3], wanted[0], wanted[1], wanted[2], wanted[3]);
      ++failures;
      return;
    }
  }
}

Pixel grey(float v, float alpha = 1.0f) {return {v * alpha, v * alpha, v * alpha, alpha};}

gsplat::ColorConversion conversion(
  std::uint8_t encoding, std::uint8_t primaries = gsplat::kColorPrimariesBt709,
  float stops = 0.0f, bool shoulder = false, float headroom = 0.0f)
{
  return gsplat::makeColorConversion(encoding, primaries, 203.0f, stops, shoulder, headroom);
}

}  // namespace

int main()
{
  using namespace gaussian_splatting_rviz_plugins;  // NOLINT

  // sRGB with BT.709 primaries is what the window takes, whatever the settings.
  const auto srgb = makeColorConversion(
    kColorEncodingSrgb, kColorPrimariesBt709, 203.0f, 3.0f, true, 4.0f);
  expectNear("sRGB passes through", convertColor(srgb, {0.1f, 0.2f, 0.3f, 0.5f}),
    {0.1f, 0.2f, 0.3f, 0.5f}, 0.0f);
  expectNear("sRGB saturates", convertColor(srgb, {1.5f, -0.1f, 0.3f, 1.0f}),
    {1.0f, 0.0f, 0.3f, 1.0f}, 0.0f);

  // Reference white is the window's white: 203 nit is a PQ signal of 0.5807
  // and an HLG signal of 0.75 (BT.2408), with every set of primaries.
  for (const std::uint8_t p : {kColorPrimariesBt709, kColorPrimariesP3D65, kColorPrimariesBt2020}) {
    expectNear("PQ white", convertColor(conversion(kColorEncodingPq, p), grey(0.58069f)),
      grey(1.0f), 2e-3f);
    expectNear("HLG white", convertColor(conversion(kColorEncodingHlg, p), grey(0.75f)),
      grey(1.0f), 2e-3f);
    expectNear("linear white", convertColor(conversion(kColorEncodingLinear, p), grey(1.0f)),
      grey(1.0f), 1e-4f);
    expectNear("sRGB grey", convertColor(conversion(kColorEncodingSrgb, p), grey(0.5f)),
      grey(0.5f), 1e-4f);
  }
  expectNear("PQ 100 nit", convertColor(conversion(kColorEncodingPq), grey(0.50808f)),
    grey(linearToSrgb(100.0f / 203.0f)), 1e-3f);

  // Alpha is divided out before decoding.
  expectNear("translucent PQ white", convertColor(conversion(kColorEncodingPq),
    grey(0.58069f, 0.25f)), grey(1.0f, 0.25f), 1e-3f);
  expectNear("transparent", convertColor(conversion(kColorEncodingPq), {0, 0, 0, 0}),
    {0, 0, 0, 0}, 0.0f);

  // One stop doubles the light.
  expectNear("exposure", convertColor(
      conversion(kColorEncodingLinear, kColorPrimariesBt709, 1.0f), grey(0.25f)),
    grey(linearToSrgb(0.5f)), 1e-4f);

  // Highlights: clipped or rolled off below white, or above it with headroom.
  expectNear("clip", convertColor(conversion(kColorEncodingLinear), grey(8.0f)), grey(1.0f), 1e-6f);
  const auto shoulder = conversion(kColorEncodingLinear, kColorPrimariesBt709, 0.0f, true);
  const float at_1 = convertColor(shoulder, grey(1.0f))[0];
  const float at_2 = convertColor(shoulder, grey(1.5f))[0];
  if (!(at_1 < at_2 && at_2 < 1.0f)) {
    std::fprintf(stderr, "shoulder: %g at 1.0 and %g at 1.5\n", at_1, at_2);
    ++failures;
  }
  // Bright warm light goes towards white without losing its order: not the
  // orange that keeping (1.0, 0.6, 0.34) gives, nor plain white.
  const Pixel warm = convertColor(shoulder, {3.2f, 1.92f, 1.09f, 1.0f});
  if (!(warm[0] > warm[1] && warm[1] > warm[2] && warm[2] > linearToSrgb(0.6f) &&
    warm[2] < linearToSrgb(0.9f)))
  {
    std::fprintf(stderr, "warm highlight: (%g, %g, %g)\n", warm[0], warm[1], warm[2]);
    ++failures;
  }
  expectNear("below the shoulder", convertColor(shoulder, grey(0.5f)),
    grey(linearToSrgb(0.5f)), 1e-6f);
  expectNear("headroom", convertColor(
      conversion(kColorEncodingLinear, kColorPrimariesBt709, 0.0f, false, 2.0f), grey(1.5f)),
    grey(linearToSrgb(1.5f)), 1e-5f);

  // BT.2020 red is outside BT.709: green and blue go negative, which only a
  // window with extended range can take.
  const Pixel red{1.0f, 0.0f, 0.0f, 1.0f};
  const Pixel sdr = convertColor(conversion(kColorEncodingLinear, kColorPrimariesBt2020), red);
  expectNear("BT.2020 red, SDR", sdr, {1.0f, 0.0f, 0.0f, 1.0f}, 1e-6f);
  const Pixel edr = convertColor(
    conversion(kColorEncodingLinear, kColorPrimariesBt2020, 0.0f, false, 2.0f), red);
  expectNear("BT.2020 red, extended", edr,
    {linearToSrgb(1.6604910f), linearToSrgb(-0.1245505f), linearToSrgb(-0.0181508f), 1.0f}, 1e-5f);

  if (failures == 0) {
    std::printf("color conversion: all checks passed\n");
  }
  return failures == 0 ? 0 : 1;
}
