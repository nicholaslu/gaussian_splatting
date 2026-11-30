#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include <OgreFrameListener.h>
#include <OgreHardwareVertexBuffer.h>
#include <OgreMaterial.h>
#include <OgreMatrix4.h>
#include <OgrePrerequisites.h>
#include <OgreRenderTargetListener.h>
#include <OgreTexture.h>
#include <OgreVector.h>

#include "gaussian_splatting_msgs/msg/gaussian_splats.hpp"
#include "gaussian_splatting_rviz_plugins/splat_view.hpp"
#include "rviz_common/message_filter_display.hpp"
#include "rviz_common/properties/bool_property.hpp"
#include "rviz_common/properties/enum_property.hpp"
#include "rviz_common/properties/float_property.hpp"

namespace Ogre
{
class Rectangle2D;
}

namespace gaussian_splatting_rviz_plugins
{

class DepthSchemeResolver;
class GaussianSplatRenderable;
class GpuViewPreparation;
class MetalUpscaler;

class GaussianSplattingDisplay
  : public rviz_common::MessageFilterDisplay<gaussian_splatting_msgs::msg::GaussianSplats>,
  public Ogre::RenderTargetListener,
  public Ogre::FrameListener
{
public:
  GaussianSplattingDisplay();
  ~GaussianSplattingDisplay() override;

  void onInitialize() override;
  void reset() override;
  void update(float wall_dt, float ros_dt) override;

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
  // where a message's content counts as drawn for the message timing.
  bool frameRenderingQueued(const Ogre::FrameEvent & event) override;

private:
  using GaussianSplats = gaussian_splatting_msgs::msg::GaussianSplats;

  void processMessage(GaussianSplats::ConstSharedPtr msg) override;
  void registerOgreResources();
  void clearMesh();

  // Returns false and sets the display status when the message violates the
  // array size invariants documented in GaussianSplats.msg.
  bool validate(const GaussianSplats & msg, std::size_t & count);

  // Allocates the mesh and its buffers for the given primitive count. Only
  // called when the count changes; a stream of equally sized messages reuses
  // the existing buffers via uploadSplats().
  bool allocateMesh(std::size_t count);
  void uploadSplats(const GaussianSplats & msg, std::size_t count);

  // The per-splat record lives in a texture the vertex shader reads by index,
  // so a depth sort only has to rewrite 4 bytes per splat instead of moving
  // the whole record. Sized for the current splat count and filled once per
  // message; the draw order never touches it.
  void createSplatDataTexture(std::size_t count);
  void writeSplatDataTexture();
  void applyShaderParams();
  void writeSortedInstances(const ProjectionParameters & projection);
  void sortIndexBuffer();

  // Offscreen rendering at a fraction of the viewport resolution. Splat cost is
  // dominated by fill rate, so this trades splat sharpness for roughly the
  // square of the scale factor in fragments.
  Ogre::Viewport * mainViewport() const;
  void updateRenderTarget();
  void destroyRenderTarget();
  void setSplatsVisible(bool visible);
  // Decides whether this frame redraws the offscreen splat image or reuses the
  // last one, and activates the offscreen target accordingly.
  void updateOffscreenReuse();
  // What the vertex program used to receive as auto parameters, for the
  // viewport that rasterises the splats.
  ProjectionParameters makeProjectionParameters(Ogre::Camera * camera, float sigma_radius);
  void applySurfelShaderParams(const ProjectionParameters & projection, bool perspective);
  // Rebuilds the mesh in the CPU path's format and prepares it there, for when
  // GPU preparation fails with projected instances already allocated.
  void fallBackToCpuPreparation();

  rviz_common::properties::FloatProperty * sigma_radius_property_ = nullptr;
  rviz_common::properties::BoolProperty * culling_property_ = nullptr;
  rviz_common::properties::BoolProperty * incremental_property_ = nullptr;
  rviz_common::properties::EnumProperty * colour_refresh_property_ = nullptr;
  rviz_common::properties::FloatProperty * min_screen_radius_property_ = nullptr;
  rviz_common::properties::FloatProperty * min_contribution_property_ = nullptr;
  rviz_common::properties::BoolProperty * offscreen_property_ = nullptr;
  rviz_common::properties::FloatProperty * render_scale_property_ = nullptr;
  rviz_common::properties::EnumProperty * antialiasing_property_ = nullptr;
  rviz_common::properties::EnumProperty * precision_property_ = nullptr;
  rviz_common::properties::EnumProperty * upscaling_property_ = nullptr;
  rviz_common::properties::FloatProperty * static_refresh_property_ = nullptr;

  Ogre::SceneNode * splat_node_ = nullptr;
  std::unique_ptr<GaussianSplatRenderable> renderable_;
  std::unique_ptr<GpuViewPreparation> gpu_view_preparation_;
  Ogre::MaterialPtr material_;
  // Draws instances GPU preparation has already projected; see allocateMesh().
  Ogre::MaterialPtr projected_material_;
  // Draws 2D discs (TYPE_2DGS) GPU preparation has projected as ProjectedSurfel.
  Ogre::MaterialPtr surfel_material_;
  Ogre::HardwareVertexBufferSharedPtr instance_buffer_;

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
  // changes, and otherwise only every Static Refresh Interval, which is what
  // picks up other displays moving relative to the splats.
  bool offscreen_image_dirty_ = true;
  Ogre::Matrix4 last_drawn_view_ = Ogre::Matrix4::IDENTITY;
  Ogre::Matrix4 last_drawn_projection_ = Ogre::Matrix4::IDENTITY;
  Ogre::Matrix4 last_drawn_node_transform_ = Ogre::Matrix4::IDENTITY;
  float last_drawn_sigma_radius_ = -1.0f;
  float last_drawn_eps2d_ = -1.0f;
  float last_drawn_antialiased_ = -1.0f;
  std::chrono::steady_clock::time_point last_offscreen_draw_;
  std::deque<std::chrono::steady_clock::time_point> recent_offscreen_draws_;
  double last_upload_ms_ = 0.0;

  // Message timing, for streaming sources such as feed-forward models. Times
  // are measured from header.stamp on the system clock, so they include the
  // transport and the wait in RViz's queues, and are only meaningful when the
  // publisher stamps with the time it published (and, across machines, when
  // the clocks agree). A message counts as drawn when the first frame that
  // draws it has been encoded, not when the GPU finishes it.
  struct MessageTiming
  {
    std::int64_t stamp_ns = 0;
    std::size_t count = 0;
    double arrival_ms = 0.0;     // stamp to processMessage()
    double processing_ms = 0.0;  // processMessage() itself
    double drawn_ms = -1.0;      // stamp to drawn; -1 if superseded first
    std::chrono::steady_clock::time_point at;
  };
  void recordMessageTiming(const MessageTiming & timing);
  void updateMessageTimingStatus();
  bool message_undrawn_ = false;
  bool message_drawn_this_frame_ = false;
  MessageTiming undrawn_message_;
  std::deque<MessageTiming> recent_message_timings_;
  // GSPLAT_TIMING_LOG names a CSV file that gets a row per message.
  std::FILE * timing_log_ = nullptr;
  double last_sort_ms_ = 0.0;
  double last_setup_ms_ = 0.0;
  double last_cull_sh_ms_ = 0.0;
  double last_merge_ms_ = 0.0;
  double last_radix_ms_ = 0.0;
  double last_gather_ms_ = 0.0;
  double last_instance_upload_ms_ = 0.0;

  std::size_t splat_count_ = 0;
  std::size_t visible_splat_count_ = 0;

  // Under GPU preparation the records exist only until they are uploaded.
  std::vector<SplatRecord> records_;
  std::vector<DrawInstance> draw_instances_;
  // The CPU path's draw stream for 2D discs, projected as GPU preparation does.
  std::vector<ProjectedSurfel> surfel_instances_;

  // Per-worker output for the cull pass, kept between frames so that a frame
  // does not allocate. Each worker fills its own vector and the results are
  // concatenated in worker order, which keeps the draw order deterministic.
  std::vector<std::vector<std::uint64_t>> cull_partitions_;

  // Spherical harmonics, needed until the camera stops moving rather than only
  // during processMessage, so the message is held and pointed into instead of
  // copied out of: at degree 3 the coefficients are 180 bytes a splat, and
  // copying them measured 6 ms against a memory bandwidth that leaves nothing
  // for threads to win. sh_coefficients_ is K-1, the count beyond the constant
  // term, so it is 0, 3, 8 or 15. Once GPU preparation holds its own copy the
  // message is let go, and the pointers are null.
  GaussianSplats::ConstSharedPtr message_;
  // Set when GPU preparation failed after the message was let go: the next
  // update() subscribes again, so that a Transient Local topic delivers it anew.
  bool resubscribe_pending_ = false;
  const float * sh_dc_ = nullptr;
  const float * sh_rest_ = nullptr;
  std::size_t sh_coefficients_ = 0;

  // Three floats per splat index, filled for the splats that survive culling.
  std::vector<float> colours_;

  // Depth-sorted draw order, one word per surviving splat: the view depth as an
  // order-preserving key in the high 32 bits, the splat index in the low 32.
  // Packing them lets a single radix pass sort and permute at once, and keeps
  // the depth out of the comparator, where recomputing it was chasing a random
  // load per comparison.
  std::vector<std::uint64_t> order_;
  std::vector<std::uint64_t> order_scratch_;

  // Rasterisation convention carried by the most recent message.
  float eps2d_ = 0.3f;
  float antialiased_ = 0.0f;

  Ogre::Vector3 last_camera_position_ = Ogre::Vector3::ZERO;
  Ogre::Vector3 last_camera_direction_ = Ogre::Vector3::ZERO;
  unsigned int last_viewport_width_ = 0;
  unsigned int last_viewport_height_ = 0;
  float last_sigma_radius_ = -1.0f;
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
