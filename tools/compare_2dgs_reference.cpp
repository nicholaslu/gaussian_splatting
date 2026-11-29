// Checks the display's 2DGS CPU reference against the 2DGS reference
// rasteriser. Reads a scene and the reference's image of it, written by
// tools/render_2dgs_reference.py, renders the scene through projectSurfel()
// and surfelAlpha() in splat_view.hpp, and reports how far the two images are
// apart.
//
//   g++ -std=c++17 -O2 -I gaussian_splatting_rviz_plugins/include
//     tools/compare_2dgs_reference.cpp -o compare_2dgs_reference
//   compare_2dgs_reference scene.bin [--boxes] [--eps2d V] [--ppm out.ppm]
//
// By default each disc is evaluated over the 16x16 tiles the reference would
// visit, so the comparison isolates the per-pixel arithmetic. --boxes uses the
// display's own boxes instead, which reach as far as alpha can and therefore
// draw a little more than the reference at the edges of large, opaque discs.
// --eps2d replaces the reference's filter variance, 0.5, as a negative control.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "gaussian_splatting_rviz_plugins/splat_view.hpp"

namespace gs = gaussian_splatting_rviz_plugins;

namespace
{

struct Disc
{
  float mean[3];
  float scale[2];
  float quat[4];  // w, x, y, z
  float opacity;
  float rgb[3];
};
static_assert(sizeof(Disc) == 13 * sizeof(float), "the file's disc record");

struct Drawn
{
  gs::ProjectedSurfel surfel;
  float view_depth;
  int tile_min[2];  // the reference's tile rectangle, rows counted from the top
  int tile_max[2];
};

template<typename T>
bool readAll(std::ifstream & in, T * data, std::size_t count)
{
  in.read(reinterpret_cast<char *>(data), static_cast<std::streamsize>(sizeof(T) * count));
  return static_cast<bool>(in);
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s scene.bin [--boxes] [--eps2d V] [--ppm out.ppm]\n", argv[0]);
    return 2;
  }
  bool boxes = false;
  float eps2d = 0.5f;  // the reference's FilterInvSquare = 2
  std::string ppm;
  for (int i = 2; i < argc; ++i) {
    if (std::strcmp(argv[i], "--boxes") == 0) {
      boxes = true;
    } else if (std::strcmp(argv[i], "--eps2d") == 0 && i + 1 < argc) {
      eps2d = std::strtof(argv[++i], nullptr);
    } else if (std::strcmp(argv[i], "--ppm") == 0 && i + 1 < argc) {
      ppm = argv[++i];
    }
  }

  std::ifstream in(argv[1], std::ios::binary);
  char magic[4];
  std::int32_t header[3];
  float camera[4];
  float view[16];
  if (!readAll(in, magic, 4) || std::memcmp(magic, "S2DG", 4) != 0 ||
    !readAll(in, header, 3) || !readAll(in, camera, 4) || !readAll(in, view, 16))
  {
    std::fprintf(stderr, "%s is not a scene from render_2dgs_reference.py\n", argv[1]);
    return 2;
  }
  const int width = header[0];
  const int height = header[1];
  std::vector<Disc> discs(static_cast<std::size_t>(header[2]));
  std::vector<float> reference(static_cast<std::size_t>(width) * height * 3);
  std::vector<float> reference_alpha(static_cast<std::size_t>(width) * height);
  if (!readAll(in, discs.data(), discs.size()) ||
    !readAll(in, reference.data(), reference.size()) ||
    !readAll(in, reference_alpha.data(), reference_alpha.size()))
  {
    std::fprintf(stderr, "%s is truncated\n", argv[1]);
    return 2;
  }
  const float tan_fovx = camera[0];
  const float tan_fovy = camera[1];
  const float znear = camera[2];
  const float zfar = camera[3];

  // An Ogre camera looks down -z with y up: the reference's camera, x right,
  // y down, z forward, with y and z negated. Its projection is OpenGL's, so
  // clip w is the view depth for both, and image rows run the other way.
  gs::ProjectionParameters q{};
  for (int c = 0; c < 4; ++c) {
    q.worldview_rows[c] = view[c];
    q.worldview_rows[4 + c] = -view[4 + c];
    q.worldview_rows[8 + c] = -view[8 + c];
    q.worldview_rows[12 + c] = view[12 + c];
  }
  const float projection[16] = {
    1.0f / tan_fovx, 0.0f, 0.0f, 0.0f,
    0.0f, 1.0f / tan_fovy, 0.0f, 0.0f,
    0.0f, 0.0f, -(zfar + znear) / (zfar - znear), -2.0f * zfar * znear / (zfar - znear),
    0.0f, 0.0f, -1.0f, 0.0f,
  };
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      float sum = 0.0f;
      for (int k = 0; k < 4; ++k) {
        sum += projection[r * 4 + k] * q.worldview_rows[k * 4 + c];
      }
      q.worldviewproj_rows[r * 4 + c] = sum;
    }
  }
  q.viewport_size[0] = static_cast<float>(width);
  q.viewport_size[1] = static_cast<float>(height);
  q.eps2d = eps2d;
  q.sigma_radius = 1e9f;   // bounded by the alpha cutoff alone
  q.near_clip = 0.2f;      // the reference's fixed near plane
  const float near_distance = q.near_clip;

  const int tiles_x = (width + 15) / 16;
  const int tiles_y = (height + 15) / 16;
  std::vector<Drawn> drawn;
  for (const Disc & disc : discs) {
    gs::SplatRecord record{};
    std::memcpy(record.position, disc.mean, sizeof(record.position));
    record.opacity = disc.opacity;
    record.scale[0] = disc.scale[0];
    record.scale[1] = disc.scale[1];
    record.quat[0] = disc.quat[1];
    record.quat[1] = disc.quat[2];
    record.quat[2] = disc.quat[3];
    record.quat[3] = disc.quat[0];
    Drawn d{};
    if (!gs::projectSurfel(q, record, disc.rgb, d.surfel)) {
      continue;
    }
    d.view_depth = -(q.worldview_rows[8] * disc.mean[0] + q.worldview_rows[9] * disc.mean[1] +
      q.worldview_rows[10] * disc.mean[2] + q.worldview_rows[11]);
    // The reference's rectangle: its box at three standard deviations, at
    // least 3 sqrt(2) / 2 pixels, rounded out to whole tiles.
    float centre[2];
    float extent[2];
    gs::surfelConic(d.surfel.transform, 3.0f, centre, extent);
    const float radius = std::ceil(std::max(std::max(extent[0], extent[1]), 3.0f * 0.707106f));
    const float px = d.surfel.filter_centre[0];
    const float py = static_cast<float>(height - 1) - d.surfel.filter_centre[1];
    d.tile_min[0] = std::min(tiles_x, std::max(0, static_cast<int>((px - radius) / 16.0f)));
    d.tile_min[1] = std::min(tiles_y, std::max(0, static_cast<int>((py - radius) / 16.0f)));
    d.tile_max[0] = std::min(tiles_x, std::max(0, static_cast<int>((px + radius + 15.0f) / 16.0f)));
    d.tile_max[1] = std::min(tiles_y, std::max(0, static_cast<int>((py + radius + 15.0f) / 16.0f)));
    if ((d.tile_max[0] - d.tile_min[0]) * (d.tile_max[1] - d.tile_min[1]) == 0) {
      continue;
    }
    drawn.push_back(d);
  }
  std::stable_sort(
    drawn.begin(), drawn.end(),
    [](const Drawn & a, const Drawn & b) {return a.view_depth < b.view_depth;});

  std::vector<float> ours(reference.size(), 0.0f);
  std::vector<float> ours_alpha(reference_alpha.size(), 0.0f);
  for (int row = 0; row < height; ++row) {
    const int y = height - 1 - row;  // upwards, as the display counts
    for (int x = 0; x < width; ++x) {
      float transmittance = 1.0f;
      float colour[3] = {0.0f, 0.0f, 0.0f};
      for (const Drawn & d : drawn) {
        if (boxes) {
          const gs::ProjectedSurfel & s = d.surfel;
          const bool inside = x >= s.box_min[0] && x <= s.box_max[0] &&
            y >= s.box_min[1] && y <= s.box_max[1];
          if (!inside) {
            continue;
          }
        } else if (x / 16 < d.tile_min[0] || x / 16 >= d.tile_max[0] ||
          row / 16 < d.tile_min[1] || row / 16 >= d.tile_max[1])
        {
          continue;
        }
        const float alpha = gs::surfelAlpha(
          d.surfel, static_cast<float>(x), static_cast<float>(y), q.eps2d, near_distance);
        if (alpha == 0.0f) {
          continue;
        }
        const float next = transmittance * (1.0f - alpha);
        if (next < 0.0001f) {
          break;
        }
        for (int c = 0; c < 3; ++c) {
          colour[c] += d.surfel.colour[c] * alpha * transmittance;
        }
        transmittance = next;
      }
      const std::size_t pixel = static_cast<std::size_t>(row) * width + x;
      for (int c = 0; c < 3; ++c) {
        ours[pixel * 3 + c] = colour[c];
      }
      ours_alpha[pixel] = 1.0f - transmittance;
    }
  }

  double sum = 0.0;
  float worst = 0.0f;
  std::size_t worst_pixel = 0;
  std::size_t over[3] = {0, 0, 0};
  const float thresholds[3] = {1.0f / 255.0f, 0.01f, 0.05f};
  for (std::size_t i = 0; i < ours.size(); ++i) {
    const float diff = std::fabs(ours[i] - reference[i]);
    sum += diff;
    if (diff > worst) {
      worst = diff;
      worst_pixel = i / 3;
    }
    for (int t = 0; t < 3; ++t) {
      over[t] += diff > thresholds[t] ? 1u : 0u;
    }
  }
  float worst_alpha = 0.0f;
  for (std::size_t i = 0; i < ours_alpha.size(); ++i) {
    worst_alpha = std::max(worst_alpha, std::fabs(ours_alpha[i] - reference_alpha[i]));
  }
  std::printf(
    "%d x %d, %zu discs, %zu drawn, %s\n"
    "colour: mean abs diff %.2e, max %.2e at (%zu, %zu)\n"
    "channels over 1/255: %zu, over 0.01: %zu, over 0.05: %zu of %zu\n"
    "alpha: max abs diff %.2e\n",
    width, height, discs.size(), drawn.size(),
    boxes ? "display boxes" : "reference tiles",
    sum / static_cast<double>(ours.size()), worst,
    worst_pixel % static_cast<std::size_t>(width), worst_pixel / static_cast<std::size_t>(width),
    over[0], over[1], over[2], ours.size(), worst_alpha);

  if (!ppm.empty()) {
    // Ours, the reference, and their difference times ten, side by side.
    std::ofstream out(ppm, std::ios::binary);
    out << "P6\n" << width * 3 << " " << height << "\n255\n";
    const auto byte = [](float v) {
        return static_cast<char>(static_cast<unsigned char>(
                 std::lround(std::min(1.0f, std::max(0.0f, v)) * 255.0f)));
      };
    for (int row = 0; row < height; ++row) {
      for (int panel = 0; panel < 3; ++panel) {
        for (int x = 0; x < width; ++x) {
          const std::size_t pixel = static_cast<std::size_t>(row) * width + x;
          for (int c = 0; c < 3; ++c) {
            const float a = ours[pixel * 3 + c];
            const float b = reference[pixel * 3 + c];
            out << byte(panel == 0 ? a : panel == 1 ? b : 10.0f * std::fabs(a - b));
          }
        }
      }
    }
  }
  return 0;
}
