#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include <OgreHardwareVertexBuffer.h>

#include "gaussian_splatting_rviz_plugins/splat_view.hpp"

namespace Ogre
{
class Renderable;
class RenderSystem;
}

namespace gaussian_splatting_rviz_plugins
{

// Renderer-neutral contract for preparing one camera view entirely on the
// GPU. Metal, OpenGL compute and a future CUDA/OpenGL interop implementation
// all produce the same ProjectedInstance stream and indirect draw arguments,
// or for 2D discs the same ProjectedSurfel stream.
class GpuViewPreparation
{
public:
  struct StageTimes
  {
    double cull_ms = 0.0;
    double shade_ms = 0.0;
    double sort_ms = 0.0;
    double gather_ms = 0.0;
  };

  virtual ~GpuViewPreparation() = default;

  virtual const char * backendName() const = 0;

  // Selects what the next configure() prepares: ProjectedInstance for 3D
  // Gaussians, or ProjectedSurfel for 2D discs (TYPE_2DGS). A backend that
  // cannot prepare discs returns false, changing nothing.
  virtual bool setSurfels(bool surfels) {return !surfels;}

  // Sizes everything for up to `capacity` primitives, written as instances
  // into `instance_buffer` (of that many) and drawn by `renderable`. Holds no
  // scene, and prepares nothing, until data is uploaded.
  virtual bool configure(
    std::size_t capacity, std::uint32_t index_count,
    const Ogre::HardwareVertexBufferSharedPtr & instance_buffer,
    const Ogre::Renderable * renderable) = 0;

  // Replaces the scene: `record_count` primitives, at most the capacity,
  // become primitives [0, record_count) and the count prepared.
  virtual bool uploadStaticData(
    const SplatRecord * records, std::size_t record_count,
    const float * sh_dc, std::size_t sh_dc_floats,
    const float * sh_rest, std::size_t sh_rest_floats) = 0;

  // Overwrites primitives [first, first + count), with `sh_coefficients`
  // harmonic coefficients beyond the constant term each, the same for every
  // primitive held. The count prepared is left alone.
  virtual bool uploadRange(
    std::size_t first, const SplatRecord * records, std::size_t count,
    const float * sh_dc, const float * sh_rest, std::uint32_t sh_coefficients) = 0;

  // Copies primitives [source, source + count) over [destination, destination
  // + count), which must not overlap them.
  virtual bool moveRange(std::size_t source, std::size_t destination, std::size_t count) = 0;

  // Primitives [0, count) are what is culled, sorted and drawn; the rest of
  // the capacity is slack that preparation never touches.
  virtual bool setCount(std::size_t count) = 0;

  // A new capacity, at least the count, keeping the primitives held, with
  // `instance_buffer` of the new size in place of the old one.
  virtual bool resize(
    std::size_t capacity, const Ogre::HardwareVertexBufferSharedPtr & instance_buffer) = 0;

  // One preparation. A full one builds a draw order for `parameters` and
  // draws from it. An incremental one takes one step of building the next
  // order, started for `parameters` if none is under way, and draws the newest
  // complete order projected with `projection`: much cheaper per frame, while
  // the order lags the camera by a few frames. Its colours lag with it unless
  // `colour_parts` is 1, which evaluates them all again for `parameters`
  // first, or 2, which does half of them in turn. The first preparation after
  // configure() or an upload is always full.
  virtual bool encode(
    const ViewParameters & parameters, const ProjectionParameters & projection,
    bool incremental, std::uint32_t colour_parts) = 0;

  // Implementations may update this asynchronously. A negative value means
  // that no completed preparation has reported a count yet.
  virtual std::int64_t lastVisibleCount() const = 0;

  // True when the renderer cannot take the instance count from the GPU-written
  // draw arguments, so every instance is drawn and those past the visible count
  // are written as empty quads. The display then draws all of them rather than
  // the visible count, which arrives frames late.
  virtual bool drawsEveryInstance() const {return false;}

  // The view the order drawn from was built for, whose frustum planes it was
  // culled with, or null if there is no complete order or the backend does
  // not say.
  virtual const ViewParameters * drawnView() const {return nullptr;}

  virtual bool profiling() const = 0;
  virtual StageTimes lastStageTimes() const = 0;

  virtual void clear() = 0;
  virtual const std::string & error() const = 0;
};

// Selects a compiled backend for the active Ogre renderer. The optional
// GSPLAT_GPU_BACKEND value is auto, metal, opengl, cuda, or cpu. CUDA is a
// reserved factory slot: enabling it later does not change the display-facing
// contract or the Metal/OpenGL implementations.
std::unique_ptr<GpuViewPreparation> makeGpuViewPreparation(
  Ogre::RenderSystem * render_system, const std::string & shader_root,
  std::string & fallback_reason);

}  // namespace gaussian_splatting_rviz_plugins
