#ifndef COMPOSITE_TEST_CASES_HPP_
#define COMPOSITE_TEST_CASES_HPP_

// Pixels and conversions the composite shaders are checked with, and the
// comparison with convertColor().

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

#include "gaussian_splatting_rviz_plugins/color_conversion.hpp"

namespace gaussian_splatting_rviz_plugins::verification
{

inline std::vector<std::array<float, 4>> compositePixels()
{
  std::vector<std::array<float, 4>> pixels;
  const float levels[] = {0.0f, 0.02f, 0.2f, 0.5f, 0.58f, 0.75f, 1.0f, 3.0f};
  for (const float alpha : {0.0f, 0.03f, 0.5f, 1.0f}) {
    for (const float r : levels) {
      for (const float g : levels) {
        for (const float b : levels) {
          pixels.push_back({r * alpha, g * alpha, b * alpha, alpha});
        }
      }
    }
  }
  return pixels;
}

inline std::vector<ColorConversion> compositeConversions()
{
  std::vector<ColorConversion> all;
  for (std::uint8_t encoding = 0; encoding <= kColorEncodingHlg; ++encoding) {
    for (std::uint8_t primaries = 0; primaries <= kColorPrimariesBt2020; ++primaries) {
      for (const bool shoulder : {false, true}) {
        for (const float headroom : {0.0f, 2.0f}) {
          all.push_back(
            makeColorConversion(encoding, primaries, 203.0f, shoulder ? -1.5f : 0.0f, shoulder,
            headroom));
        }
      }
    }
  }
  return all;
}

// Returns the largest difference, and reports pixels past the tolerance.
inline float compareComposite(
  const ColorConversion & conversion, const std::vector<std::array<float, 4>> & in,
  const std::vector<std::array<float, 4>> & out, int & failures)
{
  constexpr float kTolerance = 2.0f / 255.0f / 4.0f;
  float worst = 0.0f;
  bool reported = false;
  for (std::size_t i = 0; i < in.size(); ++i) {
    const std::array<float, 4> wanted = convertColor(conversion, in[i]);
    for (int c = 0; c < 4; ++c) {
      const float difference = std::fabs(out[i][c] - wanted[c]);
      worst = std::max(worst, difference);
      if (!(difference <= kTolerance)) {
        ++failures;
        if (!reported) {
          reported = true;
          std::fprintf(
            stderr, "encoding %g, extended %g, shoulder %g: (%g, %g, %g, %g) gives "
            "(%g, %g, %g, %g), expected (%g, %g, %g, %g)\n",
            conversion.encoding, conversion.extended, conversion.shoulder,
            in[i][0], in[i][1], in[i][2], in[i][3], out[i][0], out[i][1], out[i][2], out[i][3],
            wanted[0], wanted[1], wanted[2], wanted[3]);
        }
      }
    }
  }
  return worst;
}

}  // namespace gaussian_splatting_rviz_plugins::verification

#endif  // COMPOSITE_TEST_CASES_HPP_
