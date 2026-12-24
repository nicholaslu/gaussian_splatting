#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <QString>

#include <OgreAxisAlignedBox.h>
#include <OgreFrameListener.h>
#include <OgreHardwareVertexBuffer.h>
#include <OgreMaterial.h>
#include <OgreMatrix4.h>
#include <OgrePrerequisites.h>
#include <OgreQuaternion.h>
#include <OgreRenderTargetListener.h>
#include <OgreTexture.h>
#include <OgreVector.h>

#include "gaussian_splatting_msgs/msg/gaussian_splats.hpp"
#include "gaussian_splatting_rviz_plugins/chunk_layout.hpp"
#include "gaussian_splatting_rviz_plugins/color_conversion.hpp"
#include "gaussian_splatting_rviz_plugins/splat_view.hpp"
#include "rviz_common/config.hpp"
#include "rviz_common/properties/property.hpp"
#include "rviz_common/properties/status_property.hpp"

namespace Ogre
{
class Rectangle2D;
}

namespace rviz_common
{
class Display;
class DisplayContext;
namespace properties
{
class BoolProperty;
class EnumProperty;
class FloatProperty;
}  // namespace properties
}  // namespace rviz_common

namespace gaussian_splatting_rviz_plugins
{

class DepthSchemeResolver;
class GaussianSplatRenderable;
class GpuViewPreparation;
class MetalUpscaler;

// Everything a Gaussian splat display does below its messages: the rendering
// properties, the buffers, GPU and CPU view preparation, the depth sort, the
// offscreen target and the draw. A display hands it primitives as chunks,
// each replaced or removed as a whole; one that shows a single message at a
// time uses one chunk.
//
// The buffers are allocated by capacity, and the chunks are packed into them
// by a ChunkLayout, so preparation culls, sorts and draws the primitives of
// every chunk together and never the slack. Capacity is allocated exactly
// for the first content, grows with 25% headroom when the content outgrows
// it, and shrinks once the content has stayed below half of it for a while.
// A stream whose count changes therefore stops reallocating once it has
// grown into its buffers.
//
// Statuses are set on the display that owns it, under the names the display
// had before the renderer was split out of it.
class SplatRenderer : public Ogre::RenderTargetListener, public Ogre::FrameListener
{
public:
  using GaussianSplats = gaussian_splatting_msgs::msg::GaussianSplats;
  using ChunkId = ChunkLayout::Id;

  // Adds the rendering properties to `display`, after those it already has.
  explicit SplatRenderer(rviz_common::Display * display);
  ~SplatRenderer() override;

  // From the display's load(), after its base class's: takes settings saved
  // under the names and in the groups they had before, unless `config` has them
  // under their present ones too.
  void loadOldSettings(const rviz_common::Config & config);

  void initialize(rviz_common::DisplayContext * context, Ogre::SceneManager * scene_manager);
  // From the display's update(): the offscreen target, shader parameters and
  // statuses.
  void update();

  // Checks a message against the size invariants of GaussianSplats.msg and
  // the limits of this renderer, saying what is wrong with it in the display's
  // "Message" status, which is left alone otherwise.
  bool validate(const GaussianSplats & msg, std::size_t & count);

  // Replaces chunk `id` with the primitives of `msg`, which validate()
  // accepted, adding the chunk if it is new; an empty message removes it.
  // Every chunk held has to share the type and the harmonic degree; when
  // `msg` changes either, it replaces everything if it is the only chunk, and
  // is refused otherwise. eps2d and the rasterize mode come from the latest
  // chunk. The message is not kept.
  bool replaceChunk(ChunkId id, const GaussianSplats & msg);
  void removeChunk(ChunkId id);
  void clear();
  // Defers what follows each replaceChunk() and removeChunk() until
  // commitChanges(): the count prepared, the CPU path's data texture and the
  // bounds. Changing many chunks at once, as a revision of a chunked map
  // does, then pays for them once rather than once per chunk.
  void beginChanges();
  bool commitChanges();
  // Prepares the current view now, rather than when the next frame starts.
  void prepare();

  // The pose of the frame the primitives are expressed in.
  void setPose(const Ogre::Vector3 & position, const Ogre::Quaternion & orientation);

  // Whether the environment asks for sizes and timings in the status.
  bool diagnostics() const {return diagnostics_;}

  // Primitives held, the room for them, and the chunks they are in.
  std::size_t count() const {return splat_count_;}
  std::size_t capacity() const {return capacity_;}
  std::size_t chunks() const {return layout_.chunks();}

  // Called once the first frame that draws content changed by replaceChunk()
  // or removeChunk() has been encoded: where that content counts as drawn.
  void setDrawnCallback(std::function<void()> callback) {drawn_callback_ = std::move(callback);}
  // True once after GPU preparation failed with content the renderer no
  // longer holds the source of; it has been cleared, and the display should
  // have it sent again.
  bool takeResendRequest();

  // Splats are drawn only while the offscreen target is being filled, and the
  // compositing quad only while the main window is. Ogre renders textures
  // (priority 2) before windows (priority 4), so the target is always ready.
  void preRenderTargetUpdate(const Ogre::RenderTargetEvent & event) override;
  void postRenderTargetUpdate(const Ogre::RenderTargetEvent & event) override;
  void preViewportUpdate(const Ogre::RenderTargetViewportEvent & event) override;

  // View preparation and the offscreen redraw decision. Run here rather than in
  // update(): RViz moves the camera in the view controller's update, which comes
  // after every display's, and it also renders frames from Qt redraw requests
  // with no display update at all. frameStarted() precedes every render target
  // update of every frame, with the camera already where it will be drawn.
  bool frameStarted(const Ogre::FrameEvent & event) override;
  // After every render target of the frame has been drawn, before the swap:
  // where changed content counts as drawn.
  bool frameRenderingQueued(const Ogre::FrameEvent & event) override;

private:
  void registerOgreResources();
  // Drops the content, the layout included, and every buffer.
  void clearMesh();
  // Drops every buffer and what preparation derived from them, but not the
  // layout; for reallocating with nothing to keep.
  void releaseMesh();

  // Room for `needed` primitives, keeping what is held: allocates, grows or
  // shrinks the buffers as the capacity policy above says.
  bool reserve(std::size_t needed);
  // Allocates the mesh and its buffers for `capacity` primitives, dropping
  // any content; the layout must be empty.
  bool allocateMesh(std::size_t capacity);
  // A new capacity, keeping the primitives held.
  bool resizeMesh(std::size_t capacity);
  Ogre::HardwareVertexBufferSharedPtr createInstanceBuffer(std::size_t capacity) const;
  // Applies the layout's moves to the data held, on the GPU or the CPU.
  bool applyMoves(const std::vector<ChunkLayout::Move> & moves);
  // Writes a chunk's primitives into `ranges`, which hold msg's count.
  bool writeChunk(
    const std::vector<ChunkLayout::Range> & ranges, const GaussianSplats & msg,
    Ogre::AxisAlignedBox & bounds);
  // Sets the count prepared after the layout changed, and what follows.
  bool contentChanged();
  // contentChanged(), or a note that it is due when changes are deferred.
  bool changed();
  void updateBounds();

  // The per-splat record lives in a texture the vertex shader reads by index,
  // so a depth sort only has to rewrite 4 bytes per splat instead of moving
  // the whole record. Sized for the capacity and filled whenever the content
  // changes; the draw order never touches it.
  void createSplatDataTexture(std::size_t capacity);
  void writeSplatDataTexture();
  // The viewport that rasterises the splats: the offscreen target when there is
  // one, the window otherwise.
  Ogre::Viewport * rasterViewport() const;
  // The screen-space filter in pixels of rasterViewport(): the message's, scaled
  // as Training Focal Length asks.
  ScreenFilter screenFilter() const;
  void applyShaderParams();
  void writeSortedInstances(const ProjectionParameters & projection);
  void sortIndexBuffer();

  // Offscreen rendering at a fraction of the viewport resolution. Splat cost is
  // dominated by fill rate, so this trades splat sharpness for roughly the
  // square of the scale factor in fragments.
  Ogre::Viewport * mainViewport() const;
  void updateRenderTarget();
  // Gives the composite the conversion of the map's colors to the window, and
  // asks the window for extended range while the map can use it.
  void applyColorConversion();
  void setExtendedRangeTarget(Ogre::RenderTarget * target);
  void updateColorStatus();
  // Sizes and timings, for whoever is profiling.
  void updateDiagnostics();
  // Hides the settings that do nothing for the splats shown. Hidden ones keep
  // their value, and are saved and loaded like the others.
  void updateSettingVisibility();
  void destroyRenderTarget();
  void setSplatsVisible(bool visible);
  // Decides whether this frame redraws the offscreen splat image or reuses the
  // last one, and activates the offscreen target accordingly.
  void updateOffscreenReuse();
  // What the vertex program used to receive as auto parameters, for the
  // viewport that rasterises the splats.
  ProjectionParameters makeProjectionParameters(Ogre::Camera * camera, float sigma_radius);
  void applySurfelShaderParams(const ProjectionParameters & projection, bool perspective);
  // Drops GPU preparation after it failed and continues on the CPU path. The
  // content it held only on the GPU is gone: it is rebuilt from `msg` when
  // that is the whole of it, and asked for again otherwise.
  void fallBackToCpuPreparation(ChunkId id = 0, const GaussianSplats * msg = nullptr);
  void warnGpu(const char * what);

  void setStatus(
    rviz_common::properties::StatusProperty::Level level, const QString & name,
    const QString & text);
  void deleteStatus(const QString & name);

  rviz_common::Display * display_ = nullptr;
  rviz_common::DisplayContext * context_ = nullptr;
  Ogre::SceneManager * scene_manager_ = nullptr;

  rviz_common::properties::FloatProperty * sigma_radius_property_ = nullptr;
  rviz_common::properties::BoolProperty * culling_property_ = nullptr;
  rviz_common::properties::BoolProperty * incremental_property_ = nullptr;
  rviz_common::properties::EnumProperty * color_update_property_ = nullptr;
  rviz_common::properties::FloatProperty * min_screen_radius_property_ = nullptr;
  rviz_common::properties::FloatProperty * min_contribution_property_ = nullptr;
  rviz_common::properties::FloatProperty * render_scale_property_ = nullptr;
  rviz_common::properties::EnumProperty * antialiasing_property_ = nullptr;
  rviz_common::properties::EnumProperty * precision_property_ = nullptr;
  rviz_common::properties::EnumProperty * upscaling_property_ = nullptr;
  rviz_common::properties::FloatProperty * static_refresh_property_ = nullptr;
  rviz_common::properties::FloatProperty * training_focal_property_ = nullptr;
  // The group of the three below.
  rviz_common::properties::Property * hdr_property_ = nullptr;
  rviz_common::properties::FloatProperty * exposure_property_ = nullptr;
  rviz_common::properties::EnumProperty * tone_mapping_property_ = nullptr;
  // Only where RViz can give the window extended range.
  rviz_common::properties::BoolProperty * hdr_output_property_ = nullptr;

  Ogre::SceneNode * splat_node_ = nullptr;
  std::unique_ptr<GaussianSplatRenderable> renderable_;
  std::unique_ptr<GpuViewPreparation> gpu_view_preparation_;
  Ogre::MaterialPtr material_;
  // Draws instances GPU preparation has already projected; see allocateMesh().
  Ogre::MaterialPtr projected_material_;
  // Draws 2D discs (TYPE_2DGS) GPU preparation has projected as ProjectedSurfel.
  Ogre::MaterialPtr surfel_material_;
  Ogre::HardwareVertexBufferSharedPtr instance_buffer_;

  // The splats are drawn into a target of their own and composited, except
  // where GSPLAT_DIRECT_RENDERING asks for the window and nothing needs the
  // target, or where the composite's material did not load, which the error
  // then says.
  bool force_direct_ = false;
  QString offscreen_error_;
  Ogre::TexturePtr splat_texture_;
  Ogre::TexturePtr splat_data_texture_;
  Ogre::Viewport * depth_viewport_ = nullptr;
  Ogre::Viewport * rtt_viewport_ = nullptr;
  Ogre::RenderTarget * main_target_ = nullptr;
  Ogre::Rectangle2D * composite_rect_ = nullptr;
  Ogre::SceneNode * composite_node_ = nullptr;
  Ogre::MaterialPtr composite_material_;
  // MetalFX upscaling of a reduced-resolution target: its output, the
  // composite that reads it, and the upscaler.
  Ogre::TexturePtr upscaled_texture_;
  Ogre::MaterialPtr composite_upscaled_material_;
  std::unique_ptr<MetalUpscaler> upscaler_;
  std::unique_ptr<DepthSchemeResolver> depth_scheme_resolver_;
  unsigned int rtt_width_ = 0;
  unsigned int rtt_height_ = 0;
  // Samples asked of the offscreen target, and the samples it has.
  unsigned int rtt_requested_samples_ = 0;
  unsigned int rtt_samples_ = 0;
  // Whether a half float target was asked for, and whether the target is one.
  bool rtt_requested_half_ = false;
  bool rtt_requested_upscale_ = false;
  bool rtt_half_ = false;

  // Offscreen image reuse. The image is redrawn when anything it depends on
  // changes, and otherwise only every Idle Update Interval, which is what
  // picks up other displays moving relative to the splats.
  bool offscreen_image_dirty_ = true;
  Ogre::Matrix4 last_drawn_view_ = Ogre::Matrix4::IDENTITY;
  Ogre::Matrix4 last_drawn_projection_ = Ogre::Matrix4::IDENTITY;
  Ogre::Matrix4 last_drawn_node_transform_ = Ogre::Matrix4::IDENTITY;
  float last_drawn_sigma_radius_ = -1.0f;
  float last_drawn_eps2d_ = -1.0f;
  float last_drawn_fitted_variance_ = -1.0f;
  std::chrono::steady_clock::time_point last_offscreen_draw_;
  std::deque<std::chrono::steady_clock::time_point> recent_offscreen_draws_;

  // Content changed and not yet drawn, for the display's message timing.
  bool content_undrawn_ = false;
  bool content_drawn_this_frame_ = false;
  std::function<void()> drawn_callback_;
  // GSPLAT_PROFILE_GPU or GSPLAT_PROFILE_CPU is set.
  bool diagnostics_ = false;
  bool resend_requested_ = false;
  // Between beginChanges() and commitChanges(), and whether anything changed.
  bool deferring_ = false;
  bool deferred_change_ = false;
  // Whether the display was enabled at the last frame. A disabled display
  // keeps its content but draws none of it.
  bool shown_ = true;

  double last_upload_ms_ = 0.0;
  double last_sort_ms_ = 0.0;
  double last_setup_ms_ = 0.0;
  double last_cull_sh_ms_ = 0.0;
  double last_merge_ms_ = 0.0;
  double last_radix_ms_ = 0.0;
  double last_gather_ms_ = 0.0;
  double last_instance_upload_ms_ = 0.0;

  // Where each chunk's primitives sit, and each chunk's bounds.
  ChunkLayout layout_;
  std::unordered_map<ChunkId, Ogre::AxisAlignedBox> chunk_bounds_;
  // The primitives prepared, which is the layout's size, and the room for
  // them in every buffer.
  std::size_t splat_count_ = 0;
  std::size_t capacity_ = 0;
  // Since when the content has needed less than half the capacity.
  std::optional<std::chrono::steady_clock::time_point> below_half_since_;
  std::size_t visible_splat_count_ = 0;

  // The CPU path's copy of the scene, packed as the layout says and sized for
  // the capacity: records, and spherical harmonics, of which sh_coefficients_
  // is K-1, the count beyond the constant term, so 0, 3, 8 or 15. GPU
  // preparation holds its own copy, and these stay empty.
  std::vector<SplatRecord> records_;
  std::vector<float> sh_dc_;
  std::vector<float> sh_rest_;
  std::size_t sh_coefficients_ = 0;
  std::vector<DrawInstance> draw_instances_;
  // The CPU path's draw stream for 2D discs, projected as GPU preparation does.
  std::vector<ProjectedSurfel> surfel_instances_;

  // Per-worker output for the cull pass, kept between frames so that a frame
  // does not allocate. Each worker fills its own vector and the results are
  // concatenated in worker order, which keeps the draw order deterministic.
  std::vector<std::vector<std::uint64_t>> cull_partitions_;

  // Three floats per splat index, filled for the splats that survive culling.
  std::vector<float> colours_;

  // Depth-sorted draw order, one word per surviving splat: the view depth as an
  // order-preserving key in the high 32 bits, the splat index in the low 32.
  // Packing them lets a single radix pass sort and permute at once, and keeps
  // the depth out of the comparator, where recomputing it was chasing a random
  // load per comparison.
  std::vector<std::uint64_t> order_;
  std::vector<std::uint64_t> order_scratch_;

  // Rasterisation convention carried by the most recent chunk.
  float eps2d_ = 0.3f;
  std::uint8_t color_encoding_ = kColorEncodingSrgb;
  std::uint8_t color_primaries_ = kColorPrimariesBt709;
  float reference_white_nits_ = 203.0f;
  // The window asked for extended range, and what it shows now: its brightest
  // linear value over SDR white, or 0 without extended range.
  Ogre::RenderTarget * extended_range_target_ = nullptr;
  float headroom_ = 0.0f;
  bool antialiased_ = false;

  Ogre::Vector3 last_camera_position_ = Ogre::Vector3::ZERO;
  Ogre::Vector3 last_camera_direction_ = Ogre::Vector3::ZERO;
  // The camera's position in the last frames, newest last, for how far it
  // moves while an incremental order is drawn from.
  std::deque<Ogre::Vector3> recent_camera_positions_;
  unsigned int last_viewport_width_ = 0;
  unsigned int last_viewport_height_ = 0;
  float last_sigma_radius_ = -1.0f;
  ScreenFilter last_filter_{-1.0f, -1.0f};
  float last_min_screen_radius_ = -1.0f;
  bool last_culling_enabled_ = false;
  bool using_gpu_preparation_ = false;
  // Whether the draw order was built for the current camera, rather than for
  // one a few frames back by incremental preparation.
  bool order_exact_ = false;
  // The mesh holds ProjectedInstance records rather than DrawInstance ones.
  bool gpu_projected_ = false;
  // The splats are 2D discs, and the mesh holds ProjectedSurfel records,
  // written by GPU preparation or, on the CPU path, by writeSortedInstances().
  bool surfels_ = false;
  ProjectionParameters last_projection_{};
  bool sort_dirty_ = true;
  std::string mesh_name_;
  std::string material_name_;
  bool resources_registered_ = false;
};

}  // namespace gaussian_splatting_rviz_plugins
