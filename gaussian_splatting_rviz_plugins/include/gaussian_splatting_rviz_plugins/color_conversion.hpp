#ifndef GAUSSIAN_SPLATTING_RVIZ_PLUGINS__COLOR_CONVERSION_HPP_
#define GAUSSIAN_SPLATTING_RVIZ_PLUGINS__COLOR_CONVERSION_HPP_

// The conversion of the blended splat image to the window, for the color
// encodings and primaries GaussianSplats.msg defines. The composite shaders
// (gsplat_composite.metal and .frag) do this per pixel; convertColor() below is
// the same arithmetic on the CPU, which the shaders are tested against.
//
// Splats are blended in their encoding, as in training, so a pixel is
//   divided by its alpha -> decoded to linear light, 1.0 being reference white
//   -> converted to BT.709 primaries -> exposed -> tone mapped to the ceiling
//   -> sRGB encoded -> multiplied by its alpha again.
// The window takes sRGB-encoded values, which is what every other display
// writes. A window with extended range takes them past 1.0 and below 0.0.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace gaussian_splatting_rviz_plugins
{

// GaussianSplats.msg's COLOR_ENCODING_* and COLOR_PRIMARIES_*, here so that the
// arithmetic can be tested without ROS.
constexpr std::uint8_t kColorEncodingSrgb = 0;
constexpr std::uint8_t kColorEncodingLinear = 1;
constexpr std::uint8_t kColorEncodingPq = 2;
constexpr std::uint8_t kColorEncodingHlg = 3;
constexpr std::uint8_t kColorPrimariesBt709 = 0;
constexpr std::uint8_t kColorPrimariesP3D65 = 1;
constexpr std::uint8_t kColorPrimariesBt2020 = 2;

// How much of the shoulder keeps the hue; the rest acts on each component. The
// shaders have the same number.
constexpr float kHuePreserved = 0.4f;

// Laid out as the shaders' uniforms.
struct ColorConversion
{
  // Rows of the matrix from the data's primaries to BT.709, in linear light.
  float to_bt709_r[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  float to_bt709_g[4] = {0.0f, 1.0f, 0.0f, 0.0f};
  float to_bt709_b[4] = {0.0f, 0.0f, 1.0f, 0.0f};
  // Luminance of the data's primaries, for HLG's OOTF.
  float luminance[4] = {0.2126f, 0.7152f, 0.0722f, 0.0f};
  // 0 passes the image through, saturated as an 8-bit window saturates it.
  float convert = 0.0f;
  float encoding = 0.0f;
  // 1 / reference_white_nits.
  float nits_scale = 1.0f / 203.0f;
  // Linear gain.
  float exposure = 1.0f;
  // The brightest linear value the window shows, 1.0 being SDR white.
  float ceiling = 1.0f;
  // Whether values near the ceiling are rolled off rather than clipped.
  float shoulder = 0.0f;
  // Whether the window takes values outside [0, 1].
  float extended = 0.0f;
  float padding = 0.0f;
};

inline bool needsColorConversion(std::uint8_t encoding, std::uint8_t primaries)
{
  return (encoding != kColorEncodingSrgb && encoding <= kColorEncodingHlg) ||
         (primaries != kColorPrimariesBt709 && primaries <= kColorPrimariesBt2020);
}

// `headroom` is the window's brightest linear value over SDR white, or 0 for a
// window without extended range. Unknown encodings and primaries are taken as
// sRGB and BT.709.
inline ColorConversion makeColorConversion(
  std::uint8_t encoding, std::uint8_t primaries, float reference_white_nits,
  float exposure_stops, bool shoulder, float headroom)
{
  ColorConversion c;
  if (!needsColorConversion(encoding, primaries)) {
    return c;
  }
  const auto set = [](float (& row)[4], float x, float y, float z) {
      row[0] = x;
      row[1] = y;
      row[2] = z;
    };
  if (primaries == kColorPrimariesP3D65) {
    set(c.to_bt709_r, 1.2249402f, -0.2249402f, 0.0f);
    set(c.to_bt709_g, -0.0420570f, 1.0420570f, 0.0f);
    set(c.to_bt709_b, -0.0196376f, -0.0786361f, 1.0982736f);
    set(c.luminance, 0.2289746f, 0.6917385f, 0.0792869f);
  } else if (primaries == kColorPrimariesBt2020) {
    set(c.to_bt709_r, 1.6604910f, -0.5876411f, -0.0728499f);
    set(c.to_bt709_g, -0.1245505f, 1.1328999f, -0.0083494f);
    set(c.to_bt709_b, -0.0181508f, -0.1005789f, 1.1187297f);
    set(c.luminance, 0.2627f, 0.6780f, 0.0593f);
  }
  c.convert = 1.0f;
  c.encoding = encoding <= kColorEncodingHlg ? static_cast<float>(encoding) : 0.0f;
  c.nits_scale = 1.0f / (reference_white_nits > 0.0f ? reference_white_nits : 203.0f);
  c.extended = headroom > 0.0f ? 1.0f : 0.0f;
  // sRGB data is SDR whatever its primaries: it has no highlights to expose,
  // roll off or show brighter than white.
  if (encoding != kColorEncodingSrgb && encoding <= kColorEncodingHlg) {
    c.exposure = std::exp2(exposure_stops);
    c.shoulder = shoulder ? 1.0f : 0.0f;
    c.ceiling = std::max(1.0f, headroom);
  }
  return c;
}

inline float srgbToLinear(float v)
{
  v = std::max(v, 0.0f);
  return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

// Mirrored for negative values, which carry colors outside BT.709.
inline float linearToSrgb(float v)
{
  const float x = std::fabs(v);
  const float y = x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
  return v < 0.0f ? -y : y;
}

// SMPTE ST 2084, to nit.
inline float pqToNits(float v)
{
  const float p = std::pow(std::min(std::max(v, 0.0f), 1.0f), 1.0f / 78.84375f);
  const float linear = std::max(p - 0.8359375f, 0.0f) / (18.8515625f - 18.6875f * p);
  return 10000.0f * std::pow(linear, 1.0f / 0.1593017578125f);
}

// BT.2100 HLG's inverse OETF, to scene light in [0, 1].
inline float hlgToScene(float v)
{
  v = std::min(std::max(v, 0.0f), 1.0f);
  return v <= 0.5f ? v * v / 3.0f :
         (std::exp((v - 0.55991073f) / 0.17883277f) + 0.28466892f) / 12.0f;
}

// One pixel of the blended image, premultiplied, to what the composite writes.
inline std::array<float, 4> convertColor(const ColorConversion & c, const std::array<float, 4> & in)
{
  const auto saturate = [](float v) {return std::min(std::max(v, 0.0f), 1.0f);};
  const float alpha = saturate(in[3]);
  if (c.convert < 0.5f) {
    return {saturate(in[0]), saturate(in[1]), saturate(in[2]), alpha};
  }
  if (alpha < 1e-4f) {
    return {0.0f, 0.0f, 0.0f, alpha};
  }
  std::array<float, 3> v{in[0] / alpha, in[1] / alpha, in[2] / alpha};
  if (c.encoding < 0.5f) {
    for (float & x : v) {
      x = srgbToLinear(x);
    }
  } else if (c.encoding > 2.5f) {
    for (float & x : v) {
      x = hlgToScene(x);
    }
    // The OOTF for a nominal peak of 1000 nit, system gamma 1.2.
    const float y = c.luminance[0] * v[0] + c.luminance[1] * v[1] + c.luminance[2] * v[2];
    const float gain = 1000.0f * std::pow(std::max(y, 1e-6f), 0.2f) * c.nits_scale;
    for (float & x : v) {
      x *= gain;
    }
  } else if (c.encoding > 1.5f) {
    for (float & x : v) {
      x = pqToNits(x) * c.nits_scale;
    }
  }
  const auto row = [&](const float * r) {
      return (r[0] * v[0] + r[1] * v[1] + r[2] * v[2]) * c.exposure;
    };
  std::array<float, 3> rgb{row(c.to_bt709_r), row(c.to_bt709_g), row(c.to_bt709_b)};
  // Scaling all three by what the largest needs keeps the hue, but turns bright
  // light that is only slightly warm into a saturated orange. Rolling each off
  // by itself fades it to white, and loses what is in it. This is between them.
  const float peak = std::max(rgb[0], std::max(rgb[1], rgb[2]));
  const float knee = 0.8f * c.ceiling;
  if (c.shoulder > 0.5f && peak > knee) {
    const float range = c.ceiling - knee;
    const auto roll = [&](float x) {
        return x > knee ? knee + range * (1.0f - std::exp((knee - x) / range)) : x;
      };
    const float scale = roll(peak) / peak;
    for (float & x : rgb) {
      x = kHuePreserved * x * scale + (1.0f - kHuePreserved) * roll(x);
    }
  }
  std::array<float, 4> out{0.0f, 0.0f, 0.0f, alpha};
  for (int i = 0; i < 3; ++i) {
    float x = std::min(rgb[i], c.ceiling);
    if (c.extended < 0.5f) {
      x = std::max(x, 0.0f);
    }
    out[i] = linearToSrgb(x) * alpha;
  }
  return out;
}

}  // namespace gaussian_splatting_rviz_plugins

#endif  // GAUSSIAN_SPLATTING_RVIZ_PLUGINS__COLOR_CONVERSION_HPP_
