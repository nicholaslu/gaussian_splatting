#include "gaussian_splatting_rviz_plugins/splat_renderer.hpp"
// Unconditional: the renderer holds unique_ptrs to these interfaces, and
// destroying one needs the complete type in every renderer build.
#include "gaussian_splatting_rviz_plugins/gpu_view_preparation.hpp"
#include "gaussian_splatting_rviz_plugins/metal_upscaler.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <OgreAxisAlignedBox.h>
#include <OgreCamera.h>
#include <OgreGpuProgramParams.h>
#include <OgreHardwarePixelBuffer.h>
#include <OgreHardwareBufferManager.h>
#include <OgreMaterialManager.h>
#include <OgrePass.h>
#include <OgrePixelFormat.h>
#include <OgreRectangle2D.h>
#include <OgreRenderSystem.h>
#include <OgreRenderTexture.h>
#include <OgreResourceGroupManager.h>
#include <OgreRoot.h>
#include <OgreSceneManager.h>
#include <OgreSceneNode.h>
#include <OgreSimpleRenderable.h>
#include <OgreSphere.h>
#include <OgreTechnique.h>
#include <OgreTextureManager.h>
#include <OgreVertexIndexData.h>
#include <OgreViewport.h>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "rclcpp/logging.hpp"
#include "rviz_common/display.hpp"
#include "rviz_common/display_context.hpp"
#include "rviz_common/frame_manager_iface.hpp"
#include "rviz_common/view_controller.hpp"
#include "rviz_common/render_panel.hpp"
#include "rviz_common/properties/bool_property.hpp"
#include "rviz_common/properties/enum_property.hpp"
#include "rviz_common/properties/float_property.hpp"
#include "rviz_common/view_manager.hpp"
#include "rviz_rendering/render_window.hpp"
// Not in upstream RViz: a window that shows colors brighter than white.
#if __has_include(<rviz_rendering/extended_dynamic_range.hpp>)
#include <rviz_rendering/extended_dynamic_range.hpp>
#define GSPLAT_HAS_EXTENDED_DYNAMIC_RANGE
#endif

namespace gaussian_splatting_rviz_plugins
{
namespace
{

constexpr const char * kResourceGroup = "GaussianSplattingRviz";
constexpr const char * kMaterialName = "GaussianSplatting/RViz";
constexpr const char * kProjectedMaterialName = "GaussianSplatting/RVizProjected";
constexpr const char * kSurfelMaterialName = "GaussianSplatting/RVizSurfel";
constexpr const char * kCompositeMaterialName = "GaussianSplatting/Composite";
constexpr const char * kCompositeUpscaledMaterialName = "GaussianSplatting/CompositeUpscaled";
constexpr const char * kDepthMaterialName = "GaussianSplatting/DepthOnly";
constexpr const char * kDepthMaterialScheme = "GaussianDepthOnly";

// Splats get a render queue of their own so the offscreen pass can be told to
// draw that queue and nothing else. Sitting just after RENDER_QUEUE_MAIN keeps
// them on top of the opaque scene, which is where an alpha blended cloud
// belongs anyway.
constexpr Ogre::uint8 kSplatRenderQueue = Ogre::RENDER_QUEUE_MAIN + 1;
// Splats with an offscreen target are in a queue apart from those another
// display draws straight into the window, which stay visible while the offscreen
// passes run: they would be drawn into this display's target as well.
constexpr Ogre::uint8 kOffscreenSplatRenderQueue = kSplatRenderQueue + 1;

// ViewParameters carries the frustum planes in Ogre's order.
static_assert(kFrustumPlaneFar == Ogre::FRUSTUM_PLANE_FAR, "frustum plane order");

// Each splat is expanded from one instance record and a shared quad. RViz's
// patched Ogre Metal render system maps instance buffers to
// MTLVertexStepFunctionPerInstance; OpenGL uses the same Ogre declaration.
//
// This was an octagon for a while. Both shapes circumscribe the circle at
// which the fragment shader's alpha cutoff bites, so neither clips anything
// the shader would keep and the two render identically; the octagon only
// removes 17.2% of the square's dead corner area, which is a fill-rate trade.
// Measurement says that trade is the wrong way round here. Frame time against
// visible splats, on a 5.8 million splat scene:
//
//   octagon   13.8 ms + 31.4 ms per million
//   quad      16.0 ms + 20.3 ms per million
//
// 1.55x cheaper per splat, and Render Scale does not move either of them - the
// corners the octagon saves are free, while its 8 vertices and 6 triangles per
// splat against the quad's 4 and 2 are not, since the whole per-splat
// projection below runs once per vertex.
//
// The per-splat record is read from a texture rather than streamed per
// instance, so a depth sort rewrites one index and one colour per splat rather
// than the whole record. Three RGBA32F texels hold it, and the width is a
// whole number of splats so that a splat never straddles a row.
//
// The width is chosen per scene rather than fixed. A fixed 768 holds 256
// splats per row, so the texture grows in height alone: 5.8 million splats ask
// for 22,793 rows, which Metal refuses on a Mac and accepts on an M5 iPad -
// Apple GPU family 10 allows a 32,768 side where families 7 to 9 allow 16,384,
// and the failure is an aborted process, not a returned error. A square-ish
// layout grows as the square root instead, so the same scene is 4,185 x 4,183
// and no limit is anywhere near. Small scenes keep the old width, which is
// already square enough for them.
constexpr std::size_t kTexelsPerSplat = 3;
constexpr unsigned int kMinSplatDataWidth = 768;
static_assert(
  kMinSplatDataWidth % kTexelsPerSplat == 0, "a texture row must hold whole splats");

// The smallest 2D texture side among the render systems this runs on: Metal on
// Apple GPU families 7 to 9, and OpenGL 3.3, both 16,384. Ogre 1.12 does not
// report the device's own limit, so this is a constant rather than a query -
// affordable because the square layout above only reaches it at 89 million
// splats, which is 4 GB of texture and unreachable for other reasons first.
constexpr unsigned int kMaxTextureDimension = 16384;

// GLSL 120 has no integer texel fetch, so the OpenGL path addresses the data
// texture in floats and is exact only below 2^24 texels.
constexpr std::size_t kMaxGlslExactTexels = 1u << 24;
// An incremental draw order is drawn from up to this many frames after the
// camera it was culled for (it takes five to build, and is replaced once the
// next is complete), and the camera may speed up meanwhile, as zooming does.
constexpr std::size_t kIncrementalLifetimeFrames = 8;
constexpr float kIncrementalMotionSafety = 1.5f;
// How much wider than the view an incremental order is culled.
constexpr float kIncrementalMargin = 1.15f;

// The smallest whole number of splats' worth of texels that is at least wanted.
unsigned int roundUpToWholeSplats(std::size_t wanted)
{
  const std::size_t rounded =
    (wanted + kTexelsPerSplat - 1) / kTexelsPerSplat * kTexelsPerSplat;
  return static_cast<unsigned int>(rounded);
}

unsigned int splatDataWidth(std::size_t count)
{
  const auto texels = static_cast<double>(count * kTexelsPerSplat);
  const auto square = static_cast<std::size_t>(std::ceil(std::sqrt(texels)));
  return std::max(kMinSplatDataWidth, roundUpToWholeSplats(square));
}

unsigned int splatDataRows(std::size_t count)
{
  const std::size_t texels = count * kTexelsPerSplat;
  const std::size_t width = splatDataWidth(count);
  return static_cast<unsigned int>((texels + width - 1) / width);
}

constexpr std::size_t kVerticesPerSplat = 4;
constexpr std::size_t kIndicesPerSplat = 6;
constexpr float kCorners[kVerticesPerSplat][2] = {
  {-1.0f, -1.0f},
  {1.0f, -1.0f},
  {1.0f, 1.0f},
  {-1.0f, 1.0f},
};

bool usesMetalRenderSystem()
{
  Ogre::RenderSystem * render_system = Ogre::Root::getSingleton().getRenderSystem();
  return render_system && render_system->getName().find("Metal") != std::string::npos;
}

template<typename T>
T clamp(T value, T low, T high)
{
  return std::max(low, std::min(value, high));
}

// Splits [0, count) across the calling thread and a few others, calling
// body(begin, end, worker). Threads are created per call rather than pooled:
// at tens of microseconds each that is a fraction of a percent of the work
// being split, and it keeps the display free of a pool's lifetime and
// shutdown handling. Below the threshold the split costs more than it saves,
// so the body runs inline as worker 0.
constexpr std::size_t kParallelThreshold = 32768;

std::size_t workerCount(std::size_t items)
{
  if (items < kParallelThreshold) {
    return 1;
  }
  const unsigned hardware = std::thread::hardware_concurrency();
  return std::max<std::size_t>(1, std::min<std::size_t>(hardware, 8));
}

template<typename Body>
void parallelFor(std::size_t count, std::size_t workers, Body && body)
{
  if (workers <= 1 || count == 0) {
    body(0, count, 0);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(workers - 1);
  for (std::size_t worker = 1; worker < workers; ++worker) {
    pool.emplace_back(
      [&body, count, workers, worker] {
        body(count * worker / workers, count * (worker + 1) / workers, worker);
      });
  }
  body(0, count / workers, 0);
  for (std::thread & thread : pool) {
    thread.join();
  }
}


// A message's primitives as the records preparation reads, written to `out`,
// and their bounds. Each worker writes a disjoint range of records and keeps
// its own bounds, so the reduction needs no lock.
Ogre::AxisAlignedBox packRecords(
  const gaussian_splatting_msgs::msg::GaussianSplats & msg, SplatRecord * out, bool surfels)
{
  const std::size_t count = msg.means.size() / 3;
  const std::size_t workers = workerCount(count);
  std::vector<Ogre::AxisAlignedBox> worker_bounds(workers);
  parallelFor(
    count, workers, [&](std::size_t begin, std::size_t end, std::size_t worker) {
      Ogre::AxisAlignedBox local;
      local.setNull();
      for (std::size_t i = begin; i < end; ++i) {
        const Ogre::Vector3 position(msg.means[i * 3], msg.means[i * 3 + 1], msg.means[i * 3 + 2]);
        local.merge(position);

        SplatRecord & record = out[i];
        std::copy_n(&msg.means[i * 3], 3, record.position);
        record.opacity = clamp(msg.opacities[i], 0.0f, 1.0f);
        if (surfels) {
          // A disc's two scales, and none along its normal.
          record.scale[0] = msg.scales[i * 2];
          record.scale[1] = msg.scales[i * 2 + 1];
          record.scale[2] = 0.0f;
        } else {
          std::copy_n(&msg.scales[i * 3], 3, record.scale);
        }
        std::copy_n(&msg.quats[i * 4], 4, record.quat);
        record.pad0 = 0.0f;
      }
      worker_bounds[worker] = local;
    });

  Ogre::AxisAlignedBox bounds;
  bounds.setNull();
  for (const Ogre::AxisAlignedBox & local : worker_bounds) {
    bounds.merge(local);
  }
  return bounds;
}

// How long the content has to stay below half the capacity before the
// buffers shrink to fit it.
constexpr std::chrono::seconds kShrinkDelay{10};

}  // namespace

// Resolves the depth viewport's material scheme in three tiers:
//
// 1. A material-provided GaussianDepthOnly technique is selected by Ogre
//    before this listener is called.
// 2. Simple opaque rigid materials use a shared minimal depth-only technique.
// 3. Everything else gets a cached clone of its original technique with colour
//    writes disabled. This preserves custom vertex deformation, alpha reject,
//    and transparent/depth-write semantics for plugins unknown to us.
class DepthSchemeResolver : public Ogre::MaterialManager::Listener
{
public:
  struct Stats
  {
    std::size_t fast = 0;
    std::size_t conservative = 0;
    std::size_t unresolved = 0;
  };

  explicit DepthSchemeResolver(std::string owner_suffix)
  : owner_suffix_(std::move(owner_suffix))
  {
    depth_material_ = Ogre::MaterialManager::getSingleton().getByName(
      kDepthMaterialName, kResourceGroup);
    if (depth_material_) {
      depth_material_->load();
      fast_clockwise_ = depth_material_->getTechnique("Clockwise");
      fast_anticlockwise_ = depth_material_->getTechnique("Anticlockwise");
      fast_no_cull_ = depth_material_->getTechnique("NoCull");
      no_depth_ = depth_material_->getTechnique("NoDepth");
    }
  }

  ~DepthSchemeResolver() override
  {
    auto & manager = Ogre::MaterialManager::getSingleton();
    for (auto & entry : conservative_materials_) {
      manager.remove(entry.second->getHandle());
    }
  }

  void beginFrame()
  {
    stats_ = {};
  }

  Stats stats() const
  {
    return stats_;
  }

  Ogre::Technique * handleSchemeNotFound(
    unsigned short,
    const Ogre::String & scheme_name,
    Ogre::Material * original_material,
    unsigned short lod_index,
    const Ogre::Renderable *) override
  {
    if (scheme_name != kDepthMaterialScheme || !original_material) {
      ++stats_.unresolved;
      return nullptr;
    }

    Ogre::Technique * source = findSourceTechnique(original_material, lod_index);
    if (!source) {
      ++stats_.unresolved;
      return nullptr;
    }

    if (!contributesDepth(source) && no_depth_) {
      ++stats_.conservative;
      return no_depth_;
    }

    if (isFastPathSafe(source)) {
      Ogre::Technique * fast = fastTechnique(source->getPass(0)->getCullingMode());
      if (fast) {
        ++stats_.fast;
        return fast;
      }
    }

    ++stats_.conservative;
    return conservativeTechnique(original_material, source, lod_index);
  }

private:
  using CacheKey = std::pair<Ogre::ResourceHandle, unsigned short>;

  static Ogre::Technique * findSourceTechnique(
    Ogre::Material * material, unsigned short lod_index)
  {
    material->load();

    Ogre::Technique * exact = nullptr;
    Ogre::Technique * nearest_lower = nullptr;
    Ogre::Technique * first_default = nullptr;
    Ogre::Technique * first_supported = nullptr;

    for (Ogre::Technique * technique : material->getSupportedTechniques()) {
      if (!first_supported) {
        first_supported = technique;
      }
      if (technique->getSchemeName() != Ogre::MaterialManager::DEFAULT_SCHEME_NAME) {
        continue;
      }
      if (!first_default) {
        first_default = technique;
      }
      if (technique->getLodIndex() == lod_index) {
        exact = technique;
        break;
      }
      if (technique->getLodIndex() < lod_index &&
        (!nearest_lower || technique->getLodIndex() > nearest_lower->getLodIndex()))
      {
        nearest_lower = technique;
      }
    }

    if (exact) {
      return exact;
    }
    if (nearest_lower) {
      return nearest_lower;
    }
    return first_default ? first_default : first_supported;
  }

  static bool isSimpleRigidVertexProgram(const Ogre::String & name)
  {
    if (name.empty()) {
      return true;
    }

    // RViz's Metal programs below differ in colour, texture, or lighting only;
    // all transform the POSITION semantic directly by the world-view-project
    // matrix. Custom and point-cloud programs deliberately fall back.
    return name == "rviz/flat_vp" || name == "rviz/vertex_color_vp" ||
           name == "rviz/texture_vp" || name == "rviz/lit_vp" ||
           name == "rviz/lit_texture_vp" || name == "rviz/metal/depth_vp";
  }

  static bool isFastPathSafe(Ogre::Technique * technique)
  {
    if (!technique || technique->getNumPasses() != 1) {
      return false;
    }

    Ogre::Pass * pass = technique->getPass(0);
    return pass && pass->getDepthCheckEnabled() && pass->getDepthWriteEnabled() &&
           !pass->isTransparent() &&
           pass->getAlphaRejectFunction() == Ogre::CMPF_ALWAYS_PASS &&
           isSimpleRigidVertexProgram(pass->getVertexProgramName());
  }

  static bool contributesDepth(Ogre::Technique * technique)
  {
    if (!technique) {
      return false;
    }
    for (unsigned short i = 0; i < technique->getNumPasses(); ++i) {
      Ogre::Pass * pass = technique->getPass(i);
      if (pass && pass->getDepthCheckEnabled() && pass->getDepthWriteEnabled()) {
        return true;
      }
    }
    return false;
  }

  Ogre::Technique * fastTechnique(Ogre::CullingMode mode) const
  {
    switch (mode) {
      case Ogre::CULL_CLOCKWISE:
        return fast_clockwise_;
      case Ogre::CULL_ANTICLOCKWISE:
        return fast_anticlockwise_;
      case Ogre::CULL_NONE:
        return fast_no_cull_;
    }
    return nullptr;
  }

  Ogre::Technique * conservativeTechnique(
    Ogre::Material * original_material, Ogre::Technique * source, unsigned short lod_index)
  {
    const CacheKey key(original_material->getHandle(), lod_index);
    auto cached = conservative_materials_.find(key);
    if (cached != conservative_materials_.end()) {
      return cached->second->getTechnique(0);
    }

    auto & manager = Ogre::MaterialManager::getSingleton();
    const Ogre::String name =
      "GaussianSplatting/DepthFallback/" + owner_suffix_ + "/" +
      std::to_string(original_material->getHandle()) + "/" + std::to_string(lod_index);
    Ogre::MaterialPtr material = manager.create(name, kResourceGroup);
    Ogre::Technique * technique = material->createTechnique();
    *technique = *source;
    technique->setSchemeName(kDepthMaterialScheme);
    for (unsigned short i = 0; i < technique->getNumPasses(); ++i) {
      technique->getPass(i)->setColourWriteEnabled(false);
    }
    material->load();
    conservative_materials_.emplace(key, material);
    return technique;
  }

  std::string owner_suffix_;
  Ogre::MaterialPtr depth_material_;
  Ogre::Technique * fast_clockwise_ = nullptr;
  Ogre::Technique * fast_anticlockwise_ = nullptr;
  Ogre::Technique * fast_no_cull_ = nullptr;
  Ogre::Technique * no_depth_ = nullptr;
  std::map<CacheKey, Ogre::MaterialPtr> conservative_materials_;
  Stats stats_;
};

class GaussianSplatRenderable : public Ogre::SimpleRenderable
{
public:
  explicit GaussianSplatRenderable(const Ogre::String & name)
  : Ogre::SimpleRenderable(name)
  {}

  ~GaussianSplatRenderable() override
  {
    OGRE_DELETE mRenderOp.vertexData;
    OGRE_DELETE mRenderOp.indexData;
    mRenderOp.vertexData = nullptr;
    mRenderOp.indexData = nullptr;
  }

  void setGeometry(
    Ogre::VertexData * vertex_data, Ogre::IndexData * index_data, std::size_t instance_count)
  {
    mRenderOp.operationType = Ogre::RenderOperation::OT_TRIANGLE_LIST;
    mRenderOp.useIndexes = true;
    mRenderOp.vertexData = vertex_data;
    mRenderOp.indexData = index_data;
    mRenderOp.numberOfInstances = instance_count;
    mRenderOp.useGlobalInstancingVertexBufferIsAvailable = false;
    // SceneManager sets srcRenderable and then calls getRenderOperation(),
    // which copies mRenderOp over it whole, so it has to be carried here or
    // it arrives null. The Metal render system finds the GPU-written indirect
    // draw arguments by this pointer; without it the draw silently fell back to
    // numberOfInstances, a visible count reported frames late, which cut off
    // the nearest splats whenever the visible set grew.
    mRenderOp.srcRenderable = this;
  }

  void setInstanceCount(std::size_t instance_count)
  {
    mRenderOp.numberOfInstances = instance_count;
  }

  // A new instance buffer in place of the old, after a resize.
  void setInstanceBuffer(const Ogre::HardwareVertexBufferSharedPtr & buffer)
  {
    mRenderOp.vertexData->vertexBufferBinding->setBinding(0, buffer);
  }

  Ogre::Real getBoundingRadius() const override
  {
    if (mBox.isNull() || mBox.isInfinite()) {
      return 0.0f;
    }
    return Ogre::Math::Sqrt(
      std::max(
        mBox.getMaximum().squaredLength(),
        mBox.getMinimum().squaredLength()));
  }

  Ogre::Real getSquaredViewDepth(const Ogre::Camera * camera) const override
  {
    if (!camera || mBox.isNull() || mBox.isInfinite()) {
      return 0.0f;
    }
    Ogre::Vector3 centre = mBox.getCenter();
    if (getParentSceneNode()) {
      centre = getParentSceneNode()->_getFullTransform() * centre;
    }
    return (camera->getDerivedPosition() - centre).squaredLength();
  }
};

SplatRenderer::SplatRenderer(rviz_common::Display * display)
: display_(display)
{
  const std::string suffix = std::to_string(reinterpret_cast<std::uintptr_t>(this));
  mesh_name_ = "GaussianSplattingRvizMesh_" + suffix;
  material_name_ = std::string(kMaterialName) + "_" + suffix;

  sigma_radius_property_ = new rviz_common::properties::FloatProperty(
    "Sigma Radius", 3.0f,
    "Extent of the rasterised quad in standard deviations. Fill rate scales "
    "with the square of this value, so lowering it is the cheapest way to "
    "trade accuracy for speed: 3.0 matches the reference rasteriser, 2.5 "
    "truncates the Gaussian at 4% of its peak, and 2.0 at 13% while costing "
    "2.25x fewer fragments.",
    display_);
  sigma_radius_property_->setMin(0.5f);
  sigma_radius_property_->setMax(4.0f);

  culling_property_ = new rviz_common::properties::BoolProperty(
    "Visibility Culling", true,
    "Skip splats whose conservative 3D extent is fully outside the camera "
    "frustum, plus splats below the optional screen-size threshold. This also "
    "reduces the set that must be sorted and uploaded each time the camera moves.",
    display_);

  incremental_property_ = new rviz_common::properties::BoolProperty(
    "Incremental Preparation", true,
    "While the camera moves, draw every frame from the last complete draw order, "
    "projected for the current camera, and build the next order over five "
    "frames: culling, each half of the colour, and each half of the depth sort. "
    "The draw order lags the camera by four to eight frames, and splats just "
    "beyond the view's edge are kept so that turning does not uncover gaps; the "
    "first frame the camera stands still is prepared exactly. With the full "
    "Garden scene, preparation fell from 27-29 ms to at most 10 ms a frame on an "
    "Apple M3, and from 5.9 ms to at most 2.5 ms on an RTX 4090, without Colour "
    "Refresh. GPU preparation only.",
    display_);
  incremental_property_->setDisableChildrenIfFalse(true);

  colour_refresh_property_ = new rviz_common::properties::EnumProperty(
    "Colour Refresh", "Half per frame",
    "How the view-dependent colour of the splats follows a moving camera during "
    "incremental preparation. Off keeps the colours an order was built with, so "
    "they lag with the order and change in a step, most visibly on specular "
    "highlights, each time a new order takes over. Every frame evaluates every "
    "visible splat's spherical harmonics again for the current camera; half per "
    "frame does half of them in turn, so a colour is at most a frame old, for "
    "half the cost. On an Apple M3 with the full Garden scene, refreshing every "
    "colour costs about as much as the colour step of a build.",
    incremental_property_);
  colour_refresh_property_->addOption("Off", 0);
  colour_refresh_property_->addOption("Half per frame", 2);
  colour_refresh_property_->addOption("Every frame", 1);

  min_screen_radius_property_ = new rviz_common::properties::FloatProperty(
    "Minimum Screen Radius", 0.0f,
    "Cull splats whose conservative visible radius is smaller than this many "
    "pixels. Zero preserves every in-frustum splat. Values around 0.5-1.0 can "
    "reduce distant detail and overdraw in large scenes.",
    culling_property_);
  min_screen_radius_property_->setMin(0.0f);
  min_screen_radius_property_->setMax(8.0f);

  min_contribution_property_ = new rviz_common::properties::FloatProperty(
    "Minimum Contribution", 0.0f,
    "Skip splats whose whole footprint adds up to less than this many fully "
    "opaque pixels: opacity integrated over the projected Gaussian, occlusion "
    "ignored. Zero draws every splat. Many splats of a trained scene are faint "
    "and a few pixels across; on the full Garden scene at 2940x1905 an Apple M3 "
    "drew the splats about 10% faster at 0.1, with 1% of pixels more than two "
    "steps off, and about 18% faster at 0.25, with 4% (the error 8-bit blending "
    "used to make). Higher values thin fine detail and darken slightly. Close "
    "views gain little, since their cost is large splats. Checked every frame "
    "against the current projection; for 3D splats, GPU preparation only.",
    culling_property_);
  min_contribution_property_->setMin(0.0f);
  min_contribution_property_->setMax(4.0f);

  offscreen_property_ = new rviz_common::properties::BoolProperty(
    "Offscreen Rendering", true,
    "Rasterise the splats into their own target and composite the result over "
    "the scene, instead of drawing them straight into the window.\n\n"
    "This is worth switching on even at full resolution: RViz configures the "
    "window for 4x MSAA, which costs four samples per fragment and does "
    "nothing for the splats themselves, since a Gaussian has no geometric edge "
    "to antialias. Without MSAA the offscreen target measured roughly 3x "
    "faster. Every other display is still drawn into the window with its "
    "MSAA; see Antialiasing for the one place the splats can use it.\n\n"
    "The scene is drawn into the target once beforehand to lay down depth, so "
    "the splats are occluded by other displays exactly as they are when drawn "
    "straight into the window. At Render Scale below 1.0 that depth is lower "
    "resolution, so the occlusion boundary gets correspondingly coarser.",
    display_);
  // Render Scale and Antialiasing only configure the offscreen target.
  offscreen_property_->setDisableChildrenIfFalse(true);

  render_scale_property_ = new rviz_common::properties::FloatProperty(
    "Render Scale", 1.0f,
    "Fraction of the viewport resolution the splats are rasterised at. Fill "
    "rate scales with the square of this value, so 0.5 costs a quarter of the "
    "fragments in exchange for softer splats. Only the splats are affected; "
    "every other display stays sharp. 1.0 is a 1:1 composite and loses "
    "nothing.",
    offscreen_property_);
  render_scale_property_->setMin(0.25f);
  render_scale_property_->setMax(1.0f);

  antialiasing_property_ = new rviz_common::properties::EnumProperty(
    "Antialiasing", "Off",
    "Multisampling for the offscreen target. It changes nothing inside or at the "
    "soft edge of a splat, which has no geometric edge; what it smooths is the "
    "boundary where another display - a robot model, a marker, the grid - "
    "occludes the splats, which is otherwise as jagged as the target's pixels. "
    "It multiplies the splats' fill cost by about the sample count, so leave it "
    "Off unless that boundary matters.",
    offscreen_property_);
  antialiasing_property_->addOption("Off", 1);
  antialiasing_property_->addOption("2x MSAA", 2);
  antialiasing_property_->addOption("4x MSAA", 4);

  precision_property_ = new rviz_common::properties::EnumProperty(
    "Precision", "Half float",
    "Colour format of the offscreen target. A pixel blends dozens of splats, and "
    "an 8-bit target rounds after every one: layers too faint to move the value "
    "by half a step are lost, and highlights brighter than white are clipped "
    "before the splats in front of them dim them, where the reference "
    "rasteriser clips once at the end. Half float keeps both, and matches "
    "float accumulation to within 0.01% of pixels on the Garden scene, "
    "against 1-40% of pixels more than two steps off at 8 bits. It doubles the "
    "target's memory. On Apple GPUs, which blend in tile memory, it measured "
    "no slower; on an RTX 4090 it added 0.3-2.7 ms a frame.",
    offscreen_property_);
  precision_property_->addOption("8-bit", 1);
  precision_property_->addOption("Half float", 2);

  upscaling_property_ = new rviz_common::properties::EnumProperty(
    "Upscaling", "MetalFX",
    "How a target drawn below full resolution (Render Scale under 1.0) is "
    "enlarged onto the window. Bilinear filters it; MetalFX runs Apple's "
    "spatial upscaler on its colour, which keeps edges and fine detail sharper, "
    "for about 1.5 ms a frame on an Apple M3 upscaling to 2876x1524. MetalFX "
    "needs the Metal render system and falls back to bilinear elsewhere.",
    offscreen_property_);
  upscaling_property_->addOption("Bilinear", 0);
  upscaling_property_->addOption("MetalFX", 1);

  static_refresh_property_ = new rviz_common::properties::FloatProperty(
    "Static Refresh Interval", 0.5f,
    "While the camera, the splats and this display's settings stay unchanged, the "
    "offscreen splat image is reused rather than rasterised again, which leaves the "
    "GPU nearly idle and keeps a fanless machine from throttling. Any such change "
    "redraws it on the same frame.\n\n"
    "Other displays moving in front of or behind the splats cannot be detected, so "
    "their occlusion of the splats is only refreshed every this many seconds. 0 "
    "redraws every frame.",
    offscreen_property_);
  static_refresh_property_->setMin(0.0f);
  static_refresh_property_->setMax(10.0f);

  training_focal_property_ = new rviz_common::properties::FloatProperty(
    "Training Focal Length", 0.0f,
    "Focal length of the images the splats were trained on, in pixels of those "
    "images: fy in COLMAP's cameras or in cameras.json, divided by the factor the "
    "images were shrunk by for training. 0 turns this off.\n\n"
    "Training blurs every splat by a fixed part of a pixel, and fits the splats "
    "with that blur. In a window with finer pixels than the training images, which "
    "a high-density screen easily has, the same blur is too small: splats come out "
    "thin, lines break up and the picture darkens. In one with coarser pixels it "
    "is too large, and splats grow over each other. With the focal length known, "
    "splats keep the size and weight they were trained with. This adds no detail "
    "the training images did not have.\n\n"
    "It has no effect in an orthographic view, and on 2D Gaussian splats only "
    "where the window's pixels are the finer ones.",
    display_);
  training_focal_property_->setMin(0.0f);

  exposure_property_ = new rviz_common::properties::FloatProperty(
    "Exposure", 0.0f,
    "Brightness of HDR splats (color_encoding PQ, HLG or linear), in stops: +1 "
    "doubles the light, -1 halves it. At 0 the message's reference white is shown "
    "as the window's white. Lower it to see into highlights, raise it to see into "
    "shadows. sRGB splats are not affected.",
    display_);
  exposure_property_->setMin(-16.0f);
  exposure_property_->setMax(16.0f);

  tone_mapping_property_ = new rviz_common::properties::EnumProperty(
    "Tone Mapping", "Shoulder",
    "What happens to HDR splats brighter than the window can show. Shoulder "
    "leaves light below 80% of the window's maximum alone and rolls off what is "
    "above it, fading bright colors towards white; Clip cuts each channel off at "
    "the maximum. sRGB splats are not affected.",
    display_);
  tone_mapping_property_->addOption("Shoulder", 1);
  tone_mapping_property_->addOption("Clip", 0);

#ifdef GSPLAT_HAS_EXTENDED_DYNAMIC_RANGE
  hdr_output_property_ = new rviz_common::properties::BoolProperty(
    "HDR Output", true,
    "Show HDR splats brighter than white where the screen can, by switching the "
    "window to extended dynamic range while they are displayed. How much brighter "
    "depends on the screen and falls as its brightness is turned up. Without it, "
    "or on a screen that cannot, they are tone mapped to white.",
    display_);
#endif
}

SplatRenderer::~SplatRenderer()
{
  if (Ogre::Root * root = Ogre::Root::getSingletonPtr()) {
    root->removeFrameListener(this);
  }
  setExtendedRangeTarget(nullptr);
  destroyRenderTarget();

  if (depth_scheme_resolver_) {
    Ogre::MaterialManager::getSingleton().removeListener(
      depth_scheme_resolver_.get(), kDepthMaterialScheme);
    depth_scheme_resolver_.reset();
  }

  clearMesh();

  for (Ogre::MaterialPtr * material : {&material_, &projected_material_, &surfel_material_,
      &composite_material_, &composite_upscaled_material_})
  {
    if (*material) {
      Ogre::MaterialManager::getSingleton().remove(*material);
      material->reset();
    }
  }

  if (composite_node_) {
    scene_manager_->destroySceneNode(composite_node_);
    composite_node_ = nullptr;
  }
  delete composite_rect_;
  composite_rect_ = nullptr;

  if (splat_node_) {
    scene_manager_->destroySceneNode(splat_node_);
    splat_node_ = nullptr;
  }
}

void SplatRenderer::initialize(
  rviz_common::DisplayContext * context, Ogre::SceneManager * scene_manager)
{
  context_ = context;
  scene_manager_ = scene_manager;

  registerOgreResources();
  if (projected_material_ && !std::getenv("GSPLAT_DISABLE_GPU_PREPARATION")) {
    const std::string shader_root =
      ament_index_cpp::get_package_share_directory("gaussian_splatting_rviz_plugins") +
      "/ogre_media/materials/programs";
    std::string fallback_reason;
    gpu_view_preparation_ = makeGpuViewPreparation(
      Ogre::Root::getSingleton().getRenderSystem(), shader_root, fallback_reason);
    if (!gpu_view_preparation_ || !gpu_view_preparation_->error().empty()) {
      const std::string error = gpu_view_preparation_ ?
        gpu_view_preparation_->error() : fallback_reason;
      setStatus(
        rviz_common::properties::StatusProperty::Warn, "GPU preparation",
        QString::fromStdString(error + "; using CPU fallback"));
      RCLCPP_WARN(
        rclcpp::get_logger("gaussian_splatting_rviz_plugins"),
        "GPU view preparation unavailable: %s; using CPU fallback", error.c_str());
      gpu_view_preparation_.reset();
    } else {
      setStatus(
        rviz_common::properties::StatusProperty::Ok, "GPU preparation",
        QString("%1 compute pipelines loaded").arg(gpu_view_preparation_->backendName()));
    }
  }
  depth_scheme_resolver_ = std::make_unique<DepthSchemeResolver>(mesh_name_);
  Ogre::MaterialManager::getSingleton().addListener(
    depth_scheme_resolver_.get(), kDepthMaterialScheme);
  splat_node_ = scene_manager_->getRootSceneNode()->createChildSceneNode();
  Ogre::Root::getSingleton().addFrameListener(this);
}

void SplatRenderer::setStatus(
  rviz_common::properties::StatusProperty::Level level, const QString & name,
  const QString & text)
{
  display_->setStatus(level, name, text);
}

void SplatRenderer::deleteStatus(const QString & name)
{
  display_->deleteStatus(name);
}

void SplatRenderer::setPose(const Ogre::Vector3 & position, const Ogre::Quaternion & orientation)
{
  if (splat_node_) {
    splat_node_->setPosition(position);
    splat_node_->setOrientation(orientation);
  }
}

bool SplatRenderer::takeResendRequest()
{
  const bool requested = resend_requested_;
  resend_requested_ = false;
  return requested;
}

void SplatRenderer::prepare()
{
  sortIndexBuffer();
}

void SplatRenderer::warnGpu(const char * what)
{
  const std::string error = gpu_view_preparation_ ? gpu_view_preparation_->error() : "";
  setStatus(
    rviz_common::properties::StatusProperty::Warn, "GPU preparation",
    QString::fromStdString(error + "; using CPU fallback"));
  RCLCPP_WARN(
    rclcpp::get_logger("gaussian_splatting_rviz_plugins"),
    "GPU view preparation %s: %s; using CPU fallback", what, error.c_str());
}

void SplatRenderer::setExtendedRangeTarget(Ogre::RenderTarget * target)
{
#ifdef GSPLAT_HAS_EXTENDED_DYNAMIC_RANGE
  if (target == extended_range_target_) {
    return;
  }
  if (extended_range_target_) {
    rviz_rendering::releaseExtendedDynamicRange(extended_range_target_, this);
    extended_range_target_ = nullptr;
  }
  if (target && rviz_rendering::requestExtendedDynamicRange(target, this)) {
    extended_range_target_ = target;
  }
#else
  (void)target;
#endif
}

void SplatRenderer::applyColorConversion()
{
  // Read every frame: the window switches some frames after it is asked to,
  // and its headroom follows the screen's brightness.
  headroom_ = 0.0f;
#ifdef GSPLAT_HAS_EXTENDED_DYNAMIC_RANGE
  if (main_target_) {
    const auto range = rviz_rendering::getExtendedDynamicRange(main_target_);
    const bool wanted = shown_ && renderable_ && hdr_output_property_->getBool() &&
      color_encoding_ != kColorEncodingSrgb && color_encoding_ <= kColorEncodingHlg &&
      range.supported && range.potential_headroom > 1.0f;
    setExtendedRangeTarget(wanted ? main_target_ : nullptr);
    if (range.active && wanted) {
      headroom_ = std::max(1.0f, range.headroom);
    }
  } else {
    setExtendedRangeTarget(nullptr);
  }
#endif

  const ColorConversion c = makeColorConversion(
    color_encoding_, color_primaries_, reference_white_nits_, exposure_property_->getFloat(),
    tone_mapping_property_->getOptionInt() == 1, headroom_);
  for (const Ogre::MaterialPtr & material : {composite_material_, composite_upscaled_material_}) {
    if (!material || !material->isLoaded()) {
      continue;
    }
    const Ogre::GpuProgramParametersSharedPtr params =
      material->getTechnique(0)->getPass(0)->getFragmentProgramParameters();
    const auto row = [&](const char * name, const float (& v)[4]) {
        params->setNamedConstant(name, Ogre::Vector4(v[0], v[1], v[2], v[3]));
      };
    row("to_bt709_r", c.to_bt709_r);
    row("to_bt709_g", c.to_bt709_g);
    row("to_bt709_b", c.to_bt709_b);
    row("luminance", c.luminance);
    params->setNamedConstant("convert", c.convert);
    params->setNamedConstant("encoding", c.encoding);
    params->setNamedConstant("nits_scale", c.nits_scale);
    params->setNamedConstant("exposure", c.exposure);
    params->setNamedConstant("ceiling", c.ceiling);
    params->setNamedConstant("shoulder", c.shoulder);
    params->setNamedConstant("extended", c.extended);
  }
}

void SplatRenderer::updateColorStatus()
{
  if (!renderable_ || (color_encoding_ == kColorEncodingSrgb &&
    color_primaries_ == kColorPrimariesBt709))
  {
    deleteStatus("Color");
    return;
  }
  static const char * const encodings[] = {"sRGB", "linear", "PQ", "HLG"};
  static const char * const primaries[] = {"BT.709", "P3-D65", "BT.2020"};
  if (color_encoding_ > kColorEncodingHlg || color_primaries_ > kColorPrimariesBt2020) {
    setStatus(
      rviz_common::properties::StatusProperty::Warn, "Color",
      QString("Unknown color_encoding %1 or color_primaries %2; the unknown one is taken "
      "as sRGB or BT.709.").arg(color_encoding_).arg(color_primaries_));
    return;
  }
  QString text = QString("%1 with %2 primaries")
    .arg(encodings[color_encoding_]).arg(primaries[color_primaries_]);
  if (color_encoding_ != kColorEncodingSrgb) {
    text += QString(", reference white %1 nit; ").arg(reference_white_nits_);
    text += headroom_ > 0.0f ?
      QString("shown up to %1x white").arg(headroom_, 0, 'f', 2) :
      QString("tone mapped to SDR");
  }
  setStatus(rviz_common::properties::StatusProperty::Ok, "Color", text);
}

void SplatRenderer::update()
{
  updateRenderTarget();
  updateColorStatus();
  if (splat_texture_) {
    setStatus(
      rviz_common::properties::StatusProperty::Ok, "Offscreen",
      QString("splats rasterised at %1x%2, %3%4%5, redrawn %6 times in the last second")
      .arg(rtt_width_).arg(rtt_height_).arg(rtt_half_ ? "half float" : "8-bit")
      .arg(rtt_samples_ > 1 ? QString(" with %1x MSAA").arg(rtt_samples_) : QString())
      .arg(
        upscaled_texture_ ? QString(", upscaled by MetalFX to %1x%2")
        .arg(upscaled_texture_->getWidth()).arg(upscaled_texture_->getHeight()) : QString())
      .arg(recent_offscreen_draws_.size()));
    if (depth_scheme_resolver_) {
      const auto stats = depth_scheme_resolver_->stats();
      setStatus(
        rviz_common::properties::StatusProperty::Ok, "Depth materials",
        QString("%1 fast, %2 conservative, %3 unresolved")
        .arg(stats.fast).arg(stats.conservative).arg(stats.unresolved));
    }
  } else {
    deleteStatus("Offscreen");
    deleteStatus("Depth materials");
  }
  applyShaderParams();
  // Preparation and the redraw decision run from frameStarted(); the statuses
  // below report the previous frame's, which is as current as they can be here.
  if (renderable_) {
    if (using_gpu_preparation_ && gpu_view_preparation_) {
      // Refreshed every frame, moving or not, because the count arrives from a
      // completion handler after the frame that prepared it. The draw itself
      // takes its instance count from the GPU-written indirect arguments; this
      // keeps Ogre's statistics right, and bounds a draw that somehow missed
      // the indirect buffer by the last reported count rather than every splat.
      const std::int64_t visible = gpu_view_preparation_->lastVisibleCount();
      visible_splat_count_ = visible > 0 ? static_cast<std::size_t>(visible) : 0u;
      // Without GPU-driven counts the backend keeps every slot valid instead,
      // and a count from frames ago would cut off splats that became visible.
      renderable_->setInstanceCount(
        gpu_view_preparation_->drawsEveryInstance() ? splat_count_ : visible_splat_count_);
      setStatus(
        rviz_common::properties::StatusProperty::Ok, "Visible splats",
        visible < 0 ?
        QString("pending / %1 instances (GPU)").arg(splat_count_) :
        QString("%1 / %2 instances (GPU, as of the last finished frame)")
        .arg(visible).arg(splat_count_));
      if (gpu_view_preparation_->profiling()) {
        const GpuViewPreparation::StageTimes times = gpu_view_preparation_->lastStageTimes();
        setStatus(
          rviz_common::properties::StatusProperty::Ok, "GPU preparation",
          QString(
            "GPU cull+compact %1, shade+project %2, sort %3, gather %4 ms "
            "(GSPLAT_PROFILE_GPU: stages run synchronously)")
          .arg(times.cull_ms, 0, 'f', 2)
          .arg(times.shade_ms, 0, 'f', 2)
          .arg(times.sort_ms, 0, 'f', 2)
          .arg(times.gather_ms, 0, 'f', 2));
      } else {
        setStatus(
          rviz_common::properties::StatusProperty::Ok, "GPU preparation",
          QString("%1 queued in %2 ms CPU time; set GSPLAT_PROFILE_GPU to time supported backends")
          .arg(gpu_view_preparation_->backendName()).arg(last_sort_ms_, 0, 'f', 3));
      }
      deleteStatus("CPU preparation");
      deleteStatus("CPU view stages");
    } else {
      setStatus(
        rviz_common::properties::StatusProperty::Ok, "Visible splats",
        QString("%1 / %2 instances").arg(visible_splat_count_).arg(splat_count_));
      setStatus(
        rviz_common::properties::StatusProperty::Ok, "CPU preparation",
        QString("message upload %1 ms, view total %2 ms")
        .arg(last_upload_ms_, 0, 'f', 2)
        .arg(last_sort_ms_, 0, 'f', 2));
      setStatus(
        rviz_common::properties::StatusProperty::Ok, "CPU view stages",
        QString("setup %1, cull/SH %2, merge %3, radix %4, gather %5, instance upload %6 ms")
        .arg(last_setup_ms_, 0, 'f', 2)
        .arg(last_cull_sh_ms_, 0, 'f', 2)
        .arg(last_merge_ms_, 0, 'f', 2)
        .arg(last_radix_ms_, 0, 'f', 2)
        .arg(last_gather_ms_, 0, 'f', 2)
        .arg(last_instance_upload_ms_, 0, 'f', 2));
    }
  } else {
    deleteStatus("Visible splats");
    deleteStatus("CPU preparation");
    deleteStatus("CPU view stages");
  }
  if (renderable_) {
    setStatus(
      rviz_common::properties::StatusProperty::Ok, "Buffers",
      QString("%1 primitives in %2 chunk%3, room for %4")
      .arg(splat_count_).arg(layout_.chunks()).arg(layout_.chunks() == 1 ? "" : "s")
      .arg(capacity_));
  } else {
    deleteStatus("Buffers");
  }
}

bool SplatRenderer::validate(const GaussianSplats & msg, std::size_t & count)
{
  const bool surfels = msg.type == GaussianSplats::TYPE_2DGS;
  if (!surfels && msg.type != GaussianSplats::TYPE_3DGS) {
    setStatus(
      rviz_common::properties::StatusProperty::Error, "Message",
      QString("Unknown primitive type %1.").arg(msg.type));
    return false;
  }
  if (surfels && !surfel_material_) {
    setStatus(
      rviz_common::properties::StatusProperty::Error, "Message",
      QString(
        "TYPE_2DGS needs the material '%1', which was not found; see Ogre.log in "
        "the directory rviz2 was started from.").arg(kSurfelMaterialName));
    return false;
  }
  if (surfels && msg.rasterize_mode == GaussianSplats::RASTERIZE_MODE_ANTIALIASED) {
    setStatus(
      rviz_common::properties::StatusProperty::Error, "Message",
      "TYPE_2DGS has no antialiased mode; it must use RASTERIZE_MODE_CLASSIC.");
    return false;
  }

  if (msg.means.size() % 3 != 0) {
    setStatus(
      rviz_common::properties::StatusProperty::Error, "Message",
      "means length is not a multiple of 3.");
    return false;
  }

  count = msg.means.size() / 3;
  const auto expect =
    [&](const char * name, std::size_t actual, std::size_t wanted) {
      if (actual == wanted) {
        return true;
      }
      setStatus(
        rviz_common::properties::StatusProperty::Error, "Message",
        QString("%1 has %2 values, expected %3 for %4 primitives.")
        .arg(name).arg(actual).arg(wanted).arg(count));
      return false;
    };

  if (!expect("scales", msg.scales.size(), count * (surfels ? 2 : 3)) ||
    !expect("quats", msg.quats.size(), count * 4) ||
    !expect("opacities", msg.opacities.size(), count) ||
    !expect("sh_dc", msg.sh_dc.size(), count * 3))
  {
    return false;
  }

  if (msg.sh_degree > kMaxShDegree) {
    setStatus(
      rviz_common::properties::StatusProperty::Error, "Message",
      QString("sh_degree is %1; this display evaluates up to %2.")
      .arg(msg.sh_degree).arg(kMaxShDegree));
    return false;
  }

  // (degree + 1)^2 coefficients in total, of which the first is sh_dc. The
  // stride into sh_rest is derived from this, so a wrong size here would be
  // read as a different degree rather than rejected.
  const std::size_t coefficients =
    (msg.sh_degree + 1u) * (msg.sh_degree + 1u) - 1u;
  if (!expect("sh_rest", msg.sh_rest.size(), count * coefficients * 3)) {
    return false;
  }

  // Refused here rather than at createManual(): Metal reports an oversized
  // texture by aborting the process, so there is nothing to catch downstream.
  // Discs are drawn from projected instances and need no data texture.
  const unsigned int rows = splatDataRows(count);
  if (!surfels && rows > kMaxTextureDimension) {
    setStatus(
      rviz_common::properties::StatusProperty::Error, "Message",
      QString(
        "%1 splats need a %2 x %3 data texture, past the %4 this "
        "render system allows.")
      .arg(count).arg(splatDataWidth(count)).arg(rows).arg(kMaxTextureDimension));
    return false;
  }

  // The OpenGL vertex program indexes texels in floats, so past 2^24 texels it
  // reads the wrong record for some splats. Metal indexes in uint and is exact,
  // and OpenGL 4.3 preparation reads the splats from buffers, not the texture.
  if (!surfels && !usesMetalRenderSystem() && !gpu_view_preparation_ &&
    count * kTexelsPerSplat > kMaxGlslExactTexels)
  {
    setStatus(
      rviz_common::properties::StatusProperty::Warn, "Message",
      QString(
        "%1 splats: past %2, the OpenGL shader's float texel index is no "
        "longer exact and some splats will read a neighbour's record.")
      .arg(count).arg(kMaxGlslExactTexels / kTexelsPerSplat));
    return true;
  }

  setStatus(
    rviz_common::properties::StatusProperty::Ok, "Message",
    QString(surfels ? "%1 discs" : "%1 splats").arg(count));
  return true;
}


void SplatRenderer::registerOgreResources()
{
  if (resources_registered_) {
    return;
  }

  auto & rgm = Ogre::ResourceGroupManager::getSingleton();
  if (!rgm.resourceGroupExists(kResourceGroup)) {
    rgm.createResourceGroup(kResourceGroup);
  }

  // Once per process: another display has set the group up already.
  if (!rgm.isResourceGroupInitialised(kResourceGroup)) {
    const std::string share_dir =
      ament_index_cpp::get_package_share_directory("gaussian_splatting_rviz_plugins");
    const std::string media_dir = share_dir + "/ogre_media";

    const char * const scripts = usesMetalRenderSystem() ? "scriptsMetal" : "scripts";
    const char * const programs = usesMetalRenderSystem() ? "programs/Metal" : "programs/GLSL";
    rgm.addResourceLocation(media_dir + "/materials/" + scripts, "FileSystem", kResourceGroup);
    rgm.addResourceLocation(media_dir + "/materials/" + programs, "FileSystem", kResourceGroup);
    rgm.initialiseResourceGroup(kResourceGroup);
  }

  // Clone the shared material so that eps2d / rasterize_mode set from one
  // message cannot leak into another display instance.
  Ogre::MaterialPtr base =
    Ogre::MaterialManager::getSingleton().getByName(kMaterialName, kResourceGroup);
  if (!base) {
    setStatus(
      rviz_common::properties::StatusProperty::Error, "Material",
      QString(
        "Material '%1' was not found in %2. This usually means the shader "
        "failed to compile; see Ogre.log in the directory rviz2 was started from.")
      .arg(kMaterialName).arg(usesMetalRenderSystem() ? "Metal" : "GLSL"));
    resources_registered_ = true;
    return;
  }

  material_ = base->clone(material_name_, true, kResourceGroup);
  material_->load();

  // Metal and OpenGL 4.3 preparation produce the same ProjectedInstance
  // stream. Legacy OpenGL loads this material too but continues on the CPU
  // format when no compute backend is selected.
  const Ogre::MaterialPtr projected = Ogre::MaterialManager::getSingleton().getByName(
    kProjectedMaterialName, kResourceGroup);
  if (projected) {
    projected_material_ = projected->clone(material_name_ + "_Projected", true, kResourceGroup);
    projected_material_->load();
  }
  const Ogre::MaterialPtr surfel = Ogre::MaterialManager::getSingleton().getByName(
    kSurfelMaterialName, kResourceGroup);
  if (surfel) {
    surfel_material_ = surfel->clone(material_name_ + "_Surfel", true, kResourceGroup);
    surfel_material_->load();
  }
  setStatus(rviz_common::properties::StatusProperty::Ok, "Material", "loaded");

  resources_registered_ = true;
}

void SplatRenderer::clearMesh()
{
  releaseMesh();
  layout_.clear();
  chunk_bounds_.clear();
  below_half_since_.reset();
  content_undrawn_ = false;
  content_drawn_this_frame_ = false;
}

void SplatRenderer::releaseMesh()
{
  if (gpu_view_preparation_) {
    gpu_view_preparation_->clear();
  }
  if (renderable_) {
    if (splat_node_) {
      splat_node_->detachObject(renderable_.get());
    }
    renderable_.reset();
  }

  instance_buffer_.reset();

  splat_count_ = 0;
  capacity_ = 0;
  visible_splat_count_ = 0;
  // Released rather than cleared: a scene of millions of splats leaves
  // hundreds of megabytes of capacity behind.
  std::vector<std::uint64_t>().swap(order_);
  std::vector<std::uint64_t>().swap(order_scratch_);
  std::vector<SplatRecord>().swap(records_);
  std::vector<float>().swap(sh_dc_);
  std::vector<float>().swap(sh_rest_);
  std::vector<DrawInstance>().swap(draw_instances_);
  std::vector<ProjectedSurfel>().swap(surfel_instances_);
  std::vector<float>().swap(colours_);
  cull_partitions_.clear();
  if (splat_data_texture_) {
    Ogre::TextureManager::getSingleton().remove(splat_data_texture_);
    splat_data_texture_.reset();
  }
  last_camera_position_ = Ogre::Vector3::ZERO;
  last_camera_direction_ = Ogre::Vector3::ZERO;
  last_viewport_width_ = 0;
  last_viewport_height_ = 0;
  last_sigma_radius_ = -1.0f;
  last_min_screen_radius_ = -1.0f;
  last_culling_enabled_ = false;
  last_upload_ms_ = 0.0;
  last_sort_ms_ = 0.0;
  last_setup_ms_ = 0.0;
  last_cull_sh_ms_ = 0.0;
  last_merge_ms_ = 0.0;
  last_radix_ms_ = 0.0;
  last_gather_ms_ = 0.0;
  last_instance_upload_ms_ = 0.0;
  using_gpu_preparation_ = false;
  gpu_projected_ = false;
  last_projection_ = ProjectionParameters{};
  sort_dirty_ = true;

  // What was on screen has gone, so the empty result has to be drawn at least
  // once. This also runs from clear() when the display is disabled, and a
  // disabled display gets no update() calls in which to schedule that draw.
  offscreen_image_dirty_ = true;
  if (splat_texture_) {
    splat_texture_->getBuffer()->getRenderTarget()->setActive(true);
  }
}

bool SplatRenderer::allocateMesh(std::size_t capacity)
{
  releaseMesh();

  // GPU preparation writes each instance already projected, so its vertex
  // program only places the corners; the CPU path hands over an index and a
  // colour and leaves the projection to the vertex program, once per vertex.
  // Discs are the exception: the CPU path projects them too, with the
  // reference GPU preparation is checked against, and draws them the same way.
  gpu_projected_ = gpu_view_preparation_ != nullptr &&
    (surfels_ ? surfel_material_ : projected_material_);

  // GPU preparation reads only its own copy of the splats, so the CPU path's
  // arrays and the data texture its vertex program reads are left out.
  if (!gpu_projected_) {
    records_.resize(capacity);
    sh_dc_.resize(capacity * 3);
    sh_rest_.resize(capacity * sh_coefficients_ * 3);
    order_.reserve(capacity);
    order_scratch_.resize(capacity);
    colours_.assign(capacity * 3, 0.0f);
    if (surfels_) {
      surfel_instances_.resize(capacity);
    } else {
      draw_instances_.resize(capacity);
      createSplatDataTexture(capacity);
    }
  }

  auto * vertex_data = OGRE_NEW Ogre::VertexData();
  vertex_data->vertexCount = kVerticesPerSplat;

  Ogre::VertexDeclaration * declaration = vertex_data->vertexDeclaration;
  if (surfels_) {
    // Five quadruples of floats; see gsplat_surfel.vert for what each holds.
    for (std::uint16_t element = 0; element < 4; ++element) {
      declaration->addElement(
        0, element * 4 * sizeof(float), Ogre::VET_FLOAT4,
        Ogre::VES_TEXTURE_COORDINATES, element);
    }
    declaration->addElement(
      0, offsetof(ProjectedSurfel, colour), Ogre::VET_FLOAT4, Ogre::VES_DIFFUSE);
  } else if (gpu_projected_) {
    declaration->addElement(
      0, offsetof(ProjectedInstance, centre), Ogre::VET_FLOAT4, Ogre::VES_TEXTURE_COORDINATES, 0);
    declaration->addElement(
      0, offsetof(ProjectedInstance, axes), Ogre::VET_FLOAT4, Ogre::VES_TEXTURE_COORDINATES, 1);
    declaration->addElement(
      0, offsetof(ProjectedInstance, colour), Ogre::VET_FLOAT4, Ogre::VES_DIFFUSE);
  } else {
    // A float rather than an integer type: indices are exact in float32 up to
    // 2^24, far past any splat count that fits in memory, and this keeps the
    // attribute a plain float on both back ends.
    declaration->addElement(
      0, offsetof(DrawInstance, index), Ogre::VET_FLOAT1, Ogre::VES_TEXTURE_COORDINATES, 0);
    declaration->addElement(
      0, offsetof(DrawInstance, colour), Ogre::VET_FLOAT3, Ogre::VES_DIFFUSE);
  }
  declaration->addElement(
    1, 0, Ogre::VET_FLOAT2, Ogre::VES_TEXTURE_COORDINATES, surfels_ ? 4 : 2);

  auto & hbm = Ogre::HardwareBufferManager::getSingleton();
  const auto stat1c = Ogre::HardwareBuffer::HBU_STATIC_WRITE_ONLY;

  instance_buffer_ = createInstanceBuffer(capacity);
  vertex_data->vertexBufferBinding->setBinding(0, instance_buffer_);

  // The corner offsets never change, so this buffer is written once here and
  // left alone for the lifetime of the mesh.
  Ogre::HardwareVertexBufferSharedPtr corner_buffer =
    hbm.createVertexBuffer(sizeof(float) * 2, kVerticesPerSplat, stat1c);
  float corner_data[kVerticesPerSplat * 2];
  for (std::size_t corner = 0; corner < kVerticesPerSplat; ++corner) {
    corner_data[corner * 2] = kCorners[corner][0];
    corner_data[corner * 2 + 1] = kCorners[corner][1];
  }
  corner_buffer->writeData(0, corner_buffer->getSizeInBytes(), corner_data, true);
  vertex_data->vertexBufferBinding->setBinding(1, corner_buffer);

  auto * index_data = OGRE_NEW Ogre::IndexData();
  index_data->indexCount = kIndicesPerSplat;
  index_data->indexBuffer = hbm.createIndexBuffer(
    Ogre::HardwareIndexBuffer::IT_16BIT, kIndicesPerSplat, stat1c);
  const std::uint16_t quad_indices[kIndicesPerSplat] = {
    0, 1, 2,
    0, 2, 3,
  };
  index_data->indexBuffer->writeData(
    0, index_data->indexBuffer->getSizeInBytes(), quad_indices, true);

  renderable_ = std::make_unique<GaussianSplatRenderable>(mesh_name_);
  renderable_->setGeometry(vertex_data, index_data, capacity);
  renderable_->setMaterial(
    surfels_ ? surfel_material_ : gpu_projected_ ? projected_material_ : material_);
  renderable_->setBoundingBox(Ogre::AxisAlignedBox::BOX_INFINITE);
  renderable_->setVisible(!splat_texture_);
  renderable_->setRenderQueueGroup(
    splat_texture_ ? kOffscreenSplatRenderQueue : kSplatRenderQueue);
  splat_node_->attachObject(renderable_.get());
  capacity_ = capacity;

  if (gpu_projected_ && (!gpu_view_preparation_->setSurfels(surfels_) ||
    !gpu_view_preparation_->configure(
      capacity, kIndicesPerSplat, instance_buffer_, renderable_.get())))
  {
    warnGpu("could not be configured");
    // Built for projected instances, which only GPU preparation writes.
    gpu_view_preparation_.reset();
    return allocateMesh(capacity);
  }
  return true;
}

void SplatRenderer::createSplatDataTexture(std::size_t capacity)
{
  if (capacity == 0) {
    return;
  }

  auto & texture_manager = Ogre::TextureManager::getSingleton();
  splat_data_texture_ = texture_manager.createManual(
    mesh_name_ + "/data", Ogre::ResourceGroupManager::DEFAULT_RESOURCE_GROUP_NAME,
    Ogre::TEX_TYPE_2D, splatDataWidth(capacity), splatDataRows(capacity), 0,
    Ogre::PF_FLOAT32_RGBA, Ogre::TU_DYNAMIC_WRITE_ONLY);

  // The shader reads texels by integer coordinate, so this never samples and
  // never filters; the state is set anyway because a pass with a texture unit
  // gets a sampler regardless, and RGBA32F is not filterable on Apple GPUs.
  if (material_) {
    Ogre::Pass * pass = material_->getTechnique(0)->getPass(0);
    if (pass->getNumTextureUnitStates() == 0) {
      pass->createTextureUnitState();
    }
    Ogre::TextureUnitState * unit = pass->getTextureUnitState(0);
    unit->setTexture(splat_data_texture_);
    unit->setTextureFiltering(Ogre::TFO_NONE);
    unit->setTextureAddressingMode(Ogre::TextureUnitState::TAM_CLAMP);
  }

  applyShaderParams();
}

void SplatRenderer::writeSplatDataTexture()
{
  if (!splat_data_texture_ || splat_count_ == 0) {
    return;
  }

  // The last row is only partly used, so lock and fill row by row rather than
  // handing the whole buffer a short source box.
  const Ogre::HardwarePixelBufferSharedPtr buffer = splat_data_texture_->getBuffer();
  buffer->lock(Ogre::HardwareBuffer::HBL_DISCARD);
  const Ogre::PixelBox & box = buffer->getCurrentLock();
  auto * destination = reinterpret_cast<float *>(box.data);
  const std::size_t row_floats = box.rowPitch * 4;
  const std::size_t floats_per_splat = kTexelsPerSplat * 4;
  const std::size_t splats_per_row = splat_data_texture_->getWidth() / kTexelsPerSplat;

  const std::size_t rows = (splat_count_ + splats_per_row - 1) / splats_per_row;
  parallelFor(
    rows, workerCount(splat_count_), [&](std::size_t begin, std::size_t end, std::size_t) {
      for (std::size_t row = begin; row < end; ++row) {
        const std::size_t first = row * splats_per_row;
        const std::size_t here = std::min(splats_per_row, splat_count_ - first);
        std::memcpy(
          destination + row * row_floats, &records_[first],
          here * floats_per_splat * sizeof(float));
      }
    });
  buffer->unlock();
}

bool SplatRenderer::replaceChunk(ChunkId id, const GaussianSplats & msg)
{
  const std::size_t count = msg.means.size() / 3;
  if (count == 0) {
    removeChunk(id);
    return true;
  }
  const bool surfels = msg.type == GaussianSplats::TYPE_2DGS;
  const std::size_t coefficients = (msg.sh_degree + 1u) * (msg.sh_degree + 1u) - 1u;
  if (renderable_ && (surfels != surfels_ || coefficients != sh_coefficients_)) {
    // The buffers are laid out for one type and one harmonic degree.
    if (layout_.size() != layout_.count(id)) {
      setStatus(
        rviz_common::properties::StatusProperty::Error, "Message",
        "A chunk's type or sh_degree differs from the other chunks held; every chunk of a "
        "map has to share them.");
      return false;
    }
    clearMesh();
  }
  surfels_ = surfels;
  sh_coefficients_ = coefficients;
  eps2d_ = msg.eps2d;
  antialiased_ = msg.rasterize_mode == GaussianSplats::RASTERIZE_MODE_ANTIALIASED;
  color_encoding_ = msg.color_encoding;
  color_primaries_ = msg.color_primaries;
  reference_white_nits_ = msg.reference_white_nits;
  applyShaderParams();

  const auto upload_start = std::chrono::steady_clock::now();
  std::vector<ChunkLayout::Range> ranges;
  if (layout_.count(id) == count) {
    // As many primitives as before: written over the chunk's own ranges. A
    // stream of equally sized messages takes this path every time.
    ranges = layout_.ranges(id);
  } else {
    if (layout_.contains(id)) {
      chunk_bounds_.erase(id);
      if (!applyMoves(layout_.remove(id))) {
        return false;
      }
    }
    if (!reserve(layout_.size() + count)) {
      return false;
    }
    ranges.push_back(layout_.append(id, count));
  }

  Ogre::AxisAlignedBox bounds;
  if (!writeChunk(ranges, msg, bounds)) {
    warnGpu("upload failed");
    fallBackToCpuPreparation(id, &msg);
    return splat_count_ > 0;
  }
  chunk_bounds_[id] = bounds;
  if (!changed()) {
    return false;
  }
  last_upload_ms_ = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - upload_start).count();
  return true;
}

void SplatRenderer::removeChunk(ChunkId id)
{
  if (!layout_.contains(id)) {
    return;
  }
  chunk_bounds_.erase(id);
  if (applyMoves(layout_.remove(id))) {
    changed();
  }
}

void SplatRenderer::clear()
{
  clearMesh();
}

void SplatRenderer::beginChanges()
{
  deferring_ = true;
  deferred_change_ = false;
}

bool SplatRenderer::commitChanges()
{
  deferring_ = false;
  if (!deferred_change_) {
    return true;
  }
  deferred_change_ = false;
  return contentChanged();
}

bool SplatRenderer::changed()
{
  if (deferring_) {
    deferred_change_ = true;
    return true;
  }
  return contentChanged();
}

bool SplatRenderer::contentChanged()
{
  splat_count_ = layout_.size();
  if (splat_count_ == 0) {
    clearMesh();
    return true;
  }
  if (gpu_projected_) {
    if (!gpu_view_preparation_->setCount(splat_count_)) {
      warnGpu("failed");
      fallBackToCpuPreparation();
      return false;
    }
  } else if (!surfels_) {
    writeSplatDataTexture();
  }
  updateBounds();
  // A fresh depth sort, and a fresh image, now that the geometry has changed.
  sort_dirty_ = true;
  offscreen_image_dirty_ = true;
  content_undrawn_ = true;
  return true;
}

void SplatRenderer::updateBounds()
{
  Ogre::AxisAlignedBox bounds;
  bounds.setNull();
  for (const auto & chunk : chunk_bounds_) {
    bounds.merge(chunk.second);
  }
  if (renderable_) {
    renderable_->setBoundingBox(bounds);
  }
}

bool SplatRenderer::reserve(std::size_t needed)
{
  const auto now = std::chrono::steady_clock::now();
  if (capacity_ > 0 && needed * 2 < capacity_) {
    if (!below_half_since_) {
      below_half_since_ = now;
    }
  } else {
    below_half_since_.reset();
  }
  const bool shrink = below_half_since_ && now - *below_half_since_ >= kShrinkDelay;
  if (renderable_ && needed <= capacity_ && !shrink) {
    return true;
  }

  // Refused here rather than at createManual(): Metal reports an oversized
  // texture by aborting the process, so there is nothing to catch downstream.
  // validate() checks each message; this checks the chunks together.
  const auto fits = [this](std::size_t capacity) {
      return capacity <= std::numeric_limits<std::uint32_t>::max() &&
             (surfels_ || splatDataRows(capacity) <= kMaxTextureDimension);
    };
  if (!fits(needed)) {
    setStatus(
      rviz_common::properties::StatusProperty::Error, "Message",
      QString("The chunks hold %1 primitives together, more than this render system's "
      "largest data texture allows.").arg(needed));
    return false;
  }
  // Exact for the first content, so a stream of constant size allocates no
  // more than it uses; with headroom when outgrown, so a growing one does not
  // reallocate at every step; exact again when shrinking.
  std::size_t capacity = needed;
  if (renderable_ && needed > capacity_ && fits(needed + needed / 4)) {
    capacity = needed + needed / 4;
  }
  below_half_since_.reset();
  if (!renderable_ || layout_.size() == 0) {
    return allocateMesh(capacity);
  }
  return resizeMesh(capacity);
}

Ogre::HardwareVertexBufferSharedPtr SplatRenderer::createInstanceBuffer(std::size_t capacity) const
{
  const std::size_t instance_size = surfels_ ? sizeof(ProjectedSurfel) :
    gpu_projected_ ? sizeof(ProjectedInstance) : sizeof(DrawInstance);
  Ogre::HardwareVertexBufferSharedPtr buffer =
    Ogre::HardwareBufferManager::getSingleton().createVertexBuffer(
    instance_size, capacity, Ogre::HardwareBuffer::HBU_DYNAMIC_WRITE_ONLY);
  buffer->setIsInstanceData(true);
  buffer->setInstanceDataStepRate(1);
  return buffer;
}

bool SplatRenderer::resizeMesh(std::size_t capacity)
{
  Ogre::HardwareVertexBufferSharedPtr buffer = createInstanceBuffer(capacity);
  if (gpu_projected_) {
    // A resize keeps the primitives up to the count prepared, which lags the
    // layout while changes are deferred.
    if (!gpu_view_preparation_->setCount(layout_.size()) ||
      !gpu_view_preparation_->resize(capacity, buffer))
    {
      warnGpu("could not be resized");
      fallBackToCpuPreparation();
      return false;
    }
  } else {
    records_.resize(capacity);
    sh_dc_.resize(capacity * 3);
    sh_rest_.resize(capacity * sh_coefficients_ * 3);
    colours_.resize(capacity * 3, 0.0f);
    order_.reserve(capacity);
    order_scratch_.resize(capacity);
    if (surfels_) {
      surfel_instances_.resize(capacity);
    } else {
      draw_instances_.resize(capacity);
      if (splat_data_texture_) {
        Ogre::TextureManager::getSingleton().remove(splat_data_texture_);
        splat_data_texture_.reset();
      }
      // Filled by contentChanged(), which follows every resize.
      createSplatDataTexture(capacity);
    }
  }
  instance_buffer_ = buffer;
  renderable_->setInstanceBuffer(buffer);
  capacity_ = capacity;
  sort_dirty_ = true;
  return true;
}

bool SplatRenderer::applyMoves(const std::vector<ChunkLayout::Move> & moves)
{
  const std::size_t rest_stride = sh_coefficients_ * 3;
  for (const ChunkLayout::Move & move : moves) {
    if (gpu_projected_) {
      if (!gpu_view_preparation_->moveRange(move.source, move.destination, move.count)) {
        warnGpu("failed");
        fallBackToCpuPreparation();
        return false;
      }
      continue;
    }
    // The source and destination never overlap; see ChunkLayout.
    std::copy_n(&records_[move.source], move.count, &records_[move.destination]);
    std::copy_n(&sh_dc_[move.source * 3], move.count * 3, &sh_dc_[move.destination * 3]);
    if (rest_stride > 0) {
      std::copy_n(
        &sh_rest_[move.source * rest_stride], move.count * rest_stride,
        &sh_rest_[move.destination * rest_stride]);
    }
  }
  return true;
}

bool SplatRenderer::writeChunk(
  const std::vector<ChunkLayout::Range> & ranges, const GaussianSplats & msg,
  Ogre::AxisAlignedBox & bounds)
{
  const std::size_t count = msg.means.size() / 3;
  const std::size_t rest_stride = sh_coefficients_ * 3;
  const float * sh_rest = msg.sh_rest.empty() ? nullptr : msg.sh_rest.data();

  if (gpu_projected_) {
    // GPU preparation keeps its own copy, so the records exist only until
    // they are uploaded: for a whole scene of millions of splats at degree 3
    // the records and the message are another copy and a half of it, which a
    // device with unified memory pays for out of the same budget.
    std::vector<SplatRecord> records(count);
    bounds = packRecords(msg, records.data(), surfels_);
    if (ranges.size() == 1 && ranges.front().first == 0 && count == layout_.size()) {
      // The whole content, which is what a display of one message at a time
      // always sends.
      return gpu_view_preparation_->uploadStaticData(
        records.data(), count, msg.sh_dc.data(), msg.sh_dc.size(), sh_rest, msg.sh_rest.size());
    }
    std::size_t done = 0;
    for (const ChunkLayout::Range & range : ranges) {
      if (!gpu_view_preparation_->uploadRange(
          range.first, records.data() + done, range.count, msg.sh_dc.data() + done * 3,
          sh_rest ? sh_rest + done * rest_stride : nullptr,
          static_cast<std::uint32_t>(sh_coefficients_)))
      {
        return false;
      }
      done += range.count;
    }
    return true;
  }

  // The CPU path reads its own packed copy, harmonics included.
  if (ranges.size() == 1) {
    bounds = packRecords(msg, &records_[ranges.front().first], surfels_);
  } else {
    std::vector<SplatRecord> records(count);
    bounds = packRecords(msg, records.data(), surfels_);
    std::size_t done = 0;
    for (const ChunkLayout::Range & range : ranges) {
      std::copy_n(&records[done], range.count, &records_[range.first]);
      done += range.count;
    }
  }
  std::size_t done = 0;
  for (const ChunkLayout::Range & range : ranges) {
    std::copy_n(&msg.sh_dc[done * 3], range.count * 3, &sh_dc_[range.first * 3]);
    if (rest_stride > 0) {
      std::copy_n(
        &msg.sh_rest[done * rest_stride], range.count * rest_stride,
        &sh_rest_[range.first * rest_stride]);
    }
    done += range.count;
  }
  return true;
}

void SplatRenderer::fallBackToCpuPreparation(ChunkId id, const GaussianSplats * msg)
{
  // Whether `msg` is everything there is, so that the content can be rebuilt
  // from it rather than asked for again.
  const bool whole = msg && layout_.size() == layout_.count(id);
  const bool had_content = layout_.size() > 0;
  gpu_view_preparation_.reset();
  using_gpu_preparation_ = false;
  clearMesh();
  if (whole) {
    replaceChunk(id, *msg);
  } else if (had_content) {
    // The data was let go once the GPU had its own copy. The display asks for
    // it again from update() rather than from inside a frame; a Transient
    // Local publisher delivers it once more.
    resend_requested_ = true;
  }
}

Ogre::Viewport * SplatRenderer::rasterViewport() const
{
  return splat_texture_ && rtt_viewport_ ? rtt_viewport_ : mainViewport();
}

ScreenFilter SplatRenderer::screenFilter() const
{
  float focal = 0.0f;
  const float training_focal = training_focal_property_->getFloat();
  const Ogre::Viewport * raster = rasterViewport();
  const rviz_common::ViewController * view = context_->getViewManager()->getCurrent();
  const Ogre::Camera * camera = view ? view->getCamera() : nullptr;
  if (training_focal > 0.0f && raster && camera &&
    camera->getProjectionType() == Ogre::PT_PERSPECTIVE)
  {
    focal = static_cast<float>(raster->getActualHeight()) * 0.5f /
      std::tan(static_cast<float>(camera->getFOVy().valueRadians()) * 0.5f);
  }
  return trainedFilter(eps2d_, antialiased_, focal, training_focal);
}

void SplatRenderer::applyShaderParams()
{
  if (!material_) {
    return;
  }

  Ogre::Technique * technique = material_->getBestTechnique();
  if (!technique || technique->getNumPasses() == 0) {
    return;
  }

  Ogre::Pass * pass = technique->getPass(0);
  if (!pass->hasVertexProgram()) {
    return;
  }

  // Pushed every frame rather than on change: setNamedConstant is a cheap
  // write into the parameter block, and this avoids needing moc for a
  // property-changed slot.
  const Ogre::GpuProgramParametersSharedPtr params = pass->getVertexProgramParameters();
  const ScreenFilter filter = screenFilter();
  params->setNamedConstant("eps2d", filter.variance);
  params->setNamedConstant("fitted_variance", filter.fitted);
  params->setNamedConstant("sigma_radius", sigma_radius_property_->getFloat());

  // The shader turns a splat index into a texel coordinate, so it needs the
  // texture's dimensions. GLSL also needs the reciprocals, since GLSL 120 has
  // no integer texel fetch and has to sample at normalised coordinates.
  const float width = splat_data_texture_ ?
    static_cast<float>(splat_data_texture_->getWidth()) : 1.0f;
  const float height = splat_data_texture_ ?
    static_cast<float>(splat_data_texture_->getHeight()) : 1.0f;
  params->setNamedConstant(
    "splat_data_size", Ogre::Vector4(width, height, 1.0f / width, 1.0f / height));
}

void SplatRenderer::writeSortedInstances(const ProjectionParameters & projection)
{
  if (!instance_buffer_ || !renderable_) {
    return;
  }

  const auto gather_start = std::chrono::steady_clock::now();
  if (surfels_) {
    // Discs are projected here, by the reference GPU preparation is checked
    // against, into the stream it writes: one material draws both, and the
    // box is solved once per disc rather than at every corner.
    parallelFor(
      order_.size(), workerCount(order_.size()),
      [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t output = begin; output < end; ++output) {
          const auto splat = static_cast<std::uint32_t>(order_[output]);
          projectSurfel(
            projection, records_[splat], &colours_[splat * 3], surfel_instances_[output]);
        }
      });
    last_gather_ms_ = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - gather_start).count();
    visible_splat_count_ = order_.size();
    renderable_->setInstanceCount(visible_splat_count_);
    const auto upload_start = std::chrono::steady_clock::now();
    if (visible_splat_count_ > 0) {
      instance_buffer_->writeData(
        0, visible_splat_count_ * sizeof(ProjectedSurfel), surfel_instances_.data(), true);
    }
    last_instance_upload_ms_ = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - upload_start).count();
    return;
  }

  // The shader reads the record from the data texture, so only the index and
  // the view-dependent colour move: sixteen bytes per splat, not a whole
  // record. Each worker writes a disjoint range of draw_instances_.
  parallelFor(
    order_.size(), workerCount(order_.size()),
    [&](std::size_t begin, std::size_t end, std::size_t) {
      for (std::size_t output = begin; output < end; ++output) {
        const auto splat = static_cast<std::uint32_t>(order_[output]);
        DrawInstance & instance = draw_instances_[output];
        instance.index = static_cast<float>(splat);
        std::copy_n(&colours_[splat * 3], 3, instance.colour);
      }
    });
  const auto gather_end = std::chrono::steady_clock::now();
  last_gather_ms_ = std::chrono::duration<double, std::milli>(
    gather_end - gather_start).count();

  visible_splat_count_ = order_.size();
  renderable_->setInstanceCount(visible_splat_count_);
  const auto upload_start = std::chrono::steady_clock::now();
  if (visible_splat_count_ > 0) {
    instance_buffer_->writeData(
      0, visible_splat_count_ * sizeof(DrawInstance), draw_instances_.data(), true);
  }
  last_instance_upload_ms_ = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - upload_start).count();
}

namespace
{

// Least-significant-byte-first radix sort on the high word, i.e. on the depth
// key, leaving the packed index along for the ride. Four linear passes rather
// than the n log n random accesses a comparison sort spends here.
void radixSortByHighWord(
  std::vector<std::uint64_t> & values, std::vector<std::uint64_t> & scratch)
{
  const std::size_t count = values.size();
  if (count < 2) {
    return;
  }
  if (scratch.size() < count) {
    scratch.resize(count);
  }

  std::uint64_t * source = values.data();
  std::uint64_t * target = scratch.data();
  for (int shift = 32; shift < 64; shift += 8) {
    std::size_t offset[257] = {0};
    for (std::size_t i = 0; i < count; ++i) {
      ++offset[((source[i] >> shift) & 0xFF) + 1];
    }
    for (int bucket = 0; bucket < 256; ++bucket) {
      offset[bucket + 1] += offset[bucket];
    }
    for (std::size_t i = 0; i < count; ++i) {
      target[offset[(source[i] >> shift) & 0xFF]++] = source[i];
    }
    std::swap(source, target);
  }

  // Four passes is even, so the result is already back in values; the copy is
  // only here so the pass count can change without silently drawing garbage.
  if (source != values.data()) {
    std::memcpy(values.data(), source, count * sizeof(std::uint64_t));
  }
}

}  // namespace

namespace
{

// Whether everything `camera` sees lies inside the frustum `view` was culled
// with: each corner of the camera's frustum on the inner side of each plane.
// An infinite far plane is not tested, and an infinite far distance is
// cornered at Ogre's 100 km, which only a turned view can leave.
bool viewInsideCulledFrustum(const Ogre::Camera & camera, const ViewParameters & view)
{
  const auto & corners = camera.getWorldSpaceCorners();
  for (int plane = 0; plane < 6; ++plane) {
    if (plane == kFrustumPlaneFar && view.far_clip == 0.0f) {
      continue;
    }
    const float * p = &view.frustum_planes[plane * 4];
    for (int corner = 0; corner < 8; ++corner) {
      const double distance =
        static_cast<double>(p[0]) * corners[corner].x +
        static_cast<double>(p[1]) * corners[corner].y +
        static_cast<double>(p[2]) * corners[corner].z + static_cast<double>(p[3]);
      if (distance < 0.0) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace

void SplatRenderer::sortIndexBuffer()
{
  // GPU preparation holds its own copy of the splats; only the CPU path reads
  // the records and the message's harmonics.
  if (!instance_buffer_ || splat_count_ == 0 || (!gpu_projected_ && sh_dc_.empty()) || !context_ ||
    !context_->getViewManager())
  {
    return;
  }

  rviz_common::ViewController * view_controller = context_->getViewManager()->getCurrent();
  if (!view_controller) {
    return;
  }

  Ogre::Camera * camera = view_controller->getCamera();
  if (!camera) {
    return;
  }

  const Ogre::Vector3 camera_position = camera->getDerivedPosition();
  const Ogre::Vector3 camera_direction = camera->getDerivedDirection();
  recent_camera_positions_.push_back(camera_position);
  while (recent_camera_positions_.size() > kIncrementalLifetimeFrames + 1) {
    recent_camera_positions_.pop_front();
  }
  Ogre::Viewport * viewport = camera->getViewport();
  const unsigned int viewport_width = viewport ? viewport->getActualWidth() : 0;
  const unsigned int viewport_height = viewport ? viewport->getActualHeight() : 0;
  const bool culling_enabled = culling_property_->getBool();
  const float min_screen_radius = min_screen_radius_property_->getFloat();
  const float sigma_radius = sigma_radius_property_->getFloat();
  const ScreenFilter filter = screenFilter();

  // GPU preparation bakes the projection into every instance, so unlike the
  // draw order it has to follow the camera exactly: any change to what the
  // vertex program used to be handed means preparing again.
  // Discs on the CPU path are projected there, and follow the camera the
  // same way.
  const bool projected = gpu_projected_ || surfels_;
  ProjectionParameters projection{};
  if (projected) {
    projection = makeProjectionParameters(camera, sigma_radius);
  }
  if (surfels_) {
    applySurfelShaderParams(projection, camera->getProjectionType() == Ogre::PT_PERSPECTIVE);
  }
  const bool projection_changed = projected &&
    std::memcmp(&projection, &last_projection_, sizeof(projection)) != 0;

  const bool settings_changed = sort_dirty_ ||
    viewport_width != last_viewport_width_ || viewport_height != last_viewport_height_ ||
    culling_enabled != last_culling_enabled_ ||
    std::abs(min_screen_radius - last_min_screen_radius_) >= 0.0001f ||
    std::abs(sigma_radius - last_sigma_radius_) >= 0.0001f ||
    filter.variance != last_filter_.variance || filter.fitted != last_filter_.fitted;
  const bool camera_changed = projection_changed ||
    (camera_position - last_camera_position_).squaredLength() >= 0.0001f ||
    (camera_direction - last_camera_direction_).squaredLength() >= 0.000001f;
  // A moving camera is prepared incrementally: every frame draws the last
  // complete order reprojected, while the next is built a step at a time.
  // The first frame it stands still, the order it was left with is replaced
  // by an exact one.
  const bool moving = camera_changed && !settings_changed && using_gpu_preparation_ &&
    gpu_view_preparation_ && incremental_property_->getBool();
  if (!settings_changed && !camera_changed &&
    (order_exact_ || !using_gpu_preparation_ || !gpu_view_preparation_))
  {
    return;
  }

  last_camera_position_ = camera_position;
  last_camera_direction_ = camera_direction;
  last_viewport_width_ = viewport_width;
  last_viewport_height_ = viewport_height;
  last_culling_enabled_ = culling_enabled;
  last_min_screen_radius_ = min_screen_radius;
  last_sigma_radius_ = sigma_radius;
  last_filter_ = filter;
  last_projection_ = projection;
  sort_dirty_ = false;
  // Anything that needed a new draw order needs a new image too.
  offscreen_image_dirty_ = true;
  const auto sort_start = std::chrono::steady_clock::now();

  order_.clear();

  const Ogre::Vector3 local_sort_direction =
    splat_node_->_getDerivedOrientation().Inverse() * (-camera_direction);

  // Spherical harmonics are expressed in the splats' own frame, so the view
  // direction has to be taken into that frame rather than the fixed frame.
  // This is exactly why the publisher corrects a scene's orientation with a
  // transform instead of rotating the data: rotating it would need the
  // coefficients rotated too, by Wigner D matrices for degree >= 1.
  const Ogre::Vector3 local_camera =
    splat_node_->_getFullTransform().inverse() * camera_position;
  const std::size_t rest_stride = sh_coefficients_ * 3;

  const Ogre::Matrix4 world_transform = splat_node_->_getFullTransform();
  const Ogre::Vector3 derived_scale = splat_node_->_getDerivedScale();
  const float world_scale = std::max(
    std::abs(derived_scale.x),
    std::max(std::abs(derived_scale.y), std::abs(derived_scale.z)));
  const Ogre::Matrix4 view_matrix = camera->getViewMatrix(true);
  const bool perspective = camera->getProjectionType() == Ogre::PT_PERSPECTIVE;

  // Everything preparation needs from the camera and the node, taken here on
  // the render thread as plain values: getFrustumPlanes() and
  // getProjectionMatrix() update lazily cached state on first call, which
  // several workers calling at once would race on. Both paths consume this one
  // block - the CPU path through prepareSplat(), the GPU kernels through their
  // mirror of it - so they cannot be handed different views.
  ViewParameters parameters{};
  const auto copy_rows = [](const Ogre::Matrix4 & matrix, float * rows) {
      for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
          rows[row * 4 + column] = static_cast<float>(matrix[row][column]);
        }
      }
    };
  copy_rows(world_transform, parameters.world_rows);
  copy_rows(view_matrix, parameters.view_rows);
  const Ogre::Plane * frustum_planes = camera->getFrustumPlanes();
  for (int plane = 0; plane < 6; ++plane) {
    float * target = &parameters.frustum_planes[plane * 4];
    target[0] = static_cast<float>(frustum_planes[plane].normal.x);
    target[1] = static_cast<float>(frustum_planes[plane].normal.y);
    target[2] = static_cast<float>(frustum_planes[plane].normal.z);
    target[3] = static_cast<float>(frustum_planes[plane].d);
  }
  // Culling tests the splats' extent in 3D, which the screen-space filter
  // reaches beyond. eps2d's own two pixels are left out, but a filter scaled up
  // by Training Focal Length would leave a visible rim.
  Ogre::Real filter_margin_x = 1.0f;
  Ogre::Real filter_margin_y = 1.0f;
  const Ogre::Viewport * raster = rasterViewport();
  if (filter.variance > eps2d_ && raster && raster->getActualWidth() > 0) {
    const Ogre::Real reach = 2.0f * sigma_radius * std::sqrt(filter.variance);
    filter_margin_x += reach / static_cast<Ogre::Real>(raster->getActualWidth());
    filter_margin_y += reach / static_cast<Ogre::Real>(raster->getActualHeight());
  }
  if (moving || filter_margin_x > 1.0f) {
    // An incremental order is drawn from for frames after the camera it was
    // culled for has moved on, so it is culled against a frustum a little
    // wider than the view, and splats the camera turns towards are already
    // in it. The filter's reach widens it the same way. The sides are the
    // planes Ogre derives from projection * view
    // (Frustum::updateFrustumPlanesImpl), with x and y of the projection
    // scaled down to widen the frustum by the margins.
    const Ogre::Real margin_x = (moving ? kIncrementalMargin : 1.0f) * filter_margin_x;
    const Ogre::Real margin_y = (moving ? kIncrementalMargin : 1.0f) * filter_margin_y;
    Ogre::Matrix4 widened = camera->getProjectionMatrix();
    for (int column = 0; column < 4; ++column) {
      widened[0][column] /= margin_x;
      widened[1][column] /= margin_y;
    }
    // Widening turns about the camera, which covers it turning but not it
    // moving: zooming out backs the camera away, and splats near it that were
    // outside the old frustum, or behind it, come into view before the next
    // order is complete, as gaps at the edges. So the frustum's apex (and its
    // near plane) is also pulled back along the view, by as much as the camera
    // moving as it has in the last frames would need over an order's life:
    // the distance it backs away, plus its sideways movement over the
    // widened half angle. A still camera pulls nothing back.
    Ogre::Matrix4 culled_view = view_matrix;
    if (moving && perspective && recent_camera_positions_.size() > 1) {
      const Ogre::Vector3 moved =
        (camera_position - recent_camera_positions_.front()) *
        (static_cast<Ogre::Real>(kIncrementalLifetimeFrames) /
        static_cast<Ogre::Real>(recent_camera_positions_.size() - 1));
      const Ogre::Quaternion orientation = camera->getDerivedOrientation();
      const Ogre::Real tan_y =
        std::tan(camera->getFOVy().valueRadians() * 0.5f) * kIncrementalMargin;
      const Ogre::Real tan_x = tan_y * camera->getAspectRatio();
      const Ogre::Real back = std::max<Ogre::Real>(0.0f, -moved.dotProduct(camera_direction));
      const Ogre::Real sideways = std::max(
        std::abs(moved.dotProduct(orientation.xAxis())) / tan_x,
        std::abs(moved.dotProduct(orientation.yAxis())) / tan_y);
      const Ogre::Real pull = kIncrementalMotionSafety * (back + sideways);
      if (pull > 0.0f) {
        Ogre::Matrix4 pulled_back = Ogre::Matrix4::IDENTITY;
        pulled_back.setTrans(Ogre::Vector3(0.0f, 0.0f, -pull));
        culled_view = pulled_back * view_matrix;
      }
    }
    const Ogre::Matrix4 combo = widened * culled_view;
    // Near, left, right, top, bottom in Ogre's FrustumPlane order; the far
    // plane stays the camera's.
    const int sides[5][3] = {{0, 2, 1}, {2, 0, 1}, {3, 0, -1}, {4, 1, -1}, {5, 1, 1}};
    for (const auto & side : sides) {
      Ogre::Vector3 normal(
        combo[3][0] + side[2] * combo[side[1]][0], combo[3][1] + side[2] * combo[side[1]][1],
        combo[3][2] + side[2] * combo[side[1]][2]);
      Ogre::Real d = combo[3][3] + side[2] * combo[side[1]][3];
      const Ogre::Real length = normal.normalise();
      d /= length;
      float * target = &parameters.frustum_planes[side[0] * 4];
      target[0] = static_cast<float>(normal.x);
      target[1] = static_cast<float>(normal.y);
      target[2] = static_cast<float>(normal.z);
      target[3] = static_cast<float>(d);
    }
  }
  parameters.local_camera[0] = local_camera.x;
  parameters.local_camera[1] = local_camera.y;
  parameters.local_camera[2] = local_camera.z;
  parameters.local_sort_direction[0] = local_sort_direction.x;
  parameters.local_sort_direction[1] = local_sort_direction.y;
  parameters.local_sort_direction[2] = local_sort_direction.z;
  parameters.world_scale = world_scale;
  parameters.focal_y = viewport_height > 0 && perspective ?
    static_cast<float>(viewport_height) * 0.5f /
    std::tan(static_cast<float>(camera->getFOVy().valueRadians()) * 0.5f) : 0.0f;
  parameters.near_clip = camera->getNearClipDistance();
  parameters.far_clip = camera->getFarClipDistance();
  parameters.ortho_scale = perspective ? 0.0f :
    std::abs(static_cast<float>(camera->getProjectionMatrix()[1][1])) *
    static_cast<float>(viewport_height) * 0.5f;
  parameters.sigma_radius = sigma_radius;
  parameters.min_screen_radius = min_screen_radius;
  parameters.eps2d = filter.variance;
  parameters.count = static_cast<std::uint32_t>(splat_count_);
  parameters.viewport_height = viewport_height;
  parameters.sh_coefficients = static_cast<std::uint32_t>(sh_coefficients_);
  parameters.flags =
    (culling_enabled ? kViewCulling : 0u) | (perspective ? kViewPerspective : 0u);

  // An incremental frame draws the last complete order, which was culled for
  // an earlier camera. However wide that frustum was made, a sudden move (a
  // notch of the wheel) or the first frame after standing still (whose order
  // was culled exactly) can leave it, and splats it culled would be missing
  // from the edges. Then this frame is prepared whole, for the widened
  // frustum, so that the frames after it can be incremental again.
  bool incremental = moving;
  if (moving && culling_enabled) {
    const ViewParameters * drawn = gpu_view_preparation_->drawnView();
    incremental = !drawn || (drawn->flags & kViewCulling) == 0u ||
      viewInsideCulledFrustum(*camera, *drawn);
  }

  if (gpu_view_preparation_) {
    const auto colour_parts =
      static_cast<std::uint32_t>(std::max(0, colour_refresh_property_->getOptionInt()));
    if (gpu_view_preparation_->encode(parameters, projection, incremental, colour_parts)) {
      // An order culled wider than the view is replaced once the camera stops.
      order_exact_ = !moving;
      if (!using_gpu_preparation_) {
        RCLCPP_INFO(
          rclcpp::get_logger("gaussian_splatting_rviz_plugins"),
          "%s GPU view preparation enabled: %zu splats, compacted stable 32-bit radix, "
          "indirect draw%s",
          gpu_view_preparation_->backendName(), splat_count_, gpu_view_preparation_->profiling() ?
          "; GSPLAT_PROFILE_GPU runs the stages synchronously" : "");
      }
      using_gpu_preparation_ = true;
      last_setup_ms_ = 0.0;
      last_cull_sh_ms_ = 0.0;
      last_merge_ms_ = 0.0;
      last_radix_ms_ = 0.0;
      last_gather_ms_ = 0.0;
      last_instance_upload_ms_ = 0.0;
      last_sort_ms_ = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - sort_start).count();
      return;
    }

    setStatus(
      rviz_common::properties::StatusProperty::Warn, "GPU preparation",
      QString::fromStdString(gpu_view_preparation_->error() + "; using CPU fallback"));
    RCLCPP_WARN(
      rclcpp::get_logger("gaussian_splatting_rviz_plugins"),
      "GPU view preparation failed: %s; using CPU fallback",
      gpu_view_preparation_->error().c_str());
    // The mesh holds projected instances, which only GPU preparation writes.
    fallBackToCpuPreparation();
    return;
  }

  using_gpu_preparation_ = false;

  const std::size_t workers = workerCount(splat_count_);
  cull_partitions_.resize(workers);
  const auto cull_start = std::chrono::steady_clock::now();
  last_setup_ms_ = std::chrono::duration<double, std::milli>(
    cull_start - sort_start).count();
  parallelFor(
    splat_count_, workers, [&](std::size_t begin, std::size_t end, std::size_t worker) {
      std::vector<std::uint64_t> & partition = cull_partitions_[worker];
      partition.clear();
      partition.reserve(end - begin);

      for (std::uint32_t i = begin; i < end; ++i) {
        // Only the survivors get a colour: at a typical camera this is a third of
        // the scene, and the evaluation is the most expensive thing in the loop.
        std::uint32_t key = 0;
        if (!prepareSplat(
          parameters, records_[i], &sh_dc_[i * 3],
          rest_stride > 0 ? &sh_rest_[i * rest_stride] : nullptr, &colours_[i * 3], key))
        {
          continue;
        }
        partition.push_back((static_cast<std::uint64_t>(key) << 32) | i);
      }
    });
  const auto cull_end = std::chrono::steady_clock::now();
  last_cull_sh_ms_ = std::chrono::duration<double, std::milli>(
    cull_end - cull_start).count();

  // Concatenated in worker order, so the input to the sort does not depend on
  // how the workers happened to interleave.
  const auto merge_start = std::chrono::steady_clock::now();
  for (const std::vector<std::uint64_t> & partition : cull_partitions_) {
    order_.insert(order_.end(), partition.begin(), partition.end());
  }
  const auto merge_end = std::chrono::steady_clock::now();
  last_merge_ms_ = std::chrono::duration<double, std::milli>(
    merge_end - merge_start).count();

  const auto radix_start = std::chrono::steady_clock::now();
  radixSortByHighWord(order_, order_scratch_);
  const auto radix_end = std::chrono::steady_clock::now();
  last_radix_ms_ = std::chrono::duration<double, std::milli>(
    radix_end - radix_start).count();

  writeSortedInstances(projection);
  last_sort_ms_ = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - sort_start).count();

  if (std::getenv("GSPLAT_PROFILE_CPU")) {
    RCLCPP_INFO(
      rclcpp::get_logger("gaussian_splatting_rviz_plugins"),
      "CPU view preparation: total=%.3f ms setup=%.3f cull_sh=%.3f merge=%.3f "
      "radix=%.3f gather=%.3f instance_upload=%.3f visible=%zu total_splats=%zu",
      last_sort_ms_, last_setup_ms_, last_cull_sh_ms_, last_merge_ms_,
      last_radix_ms_, last_gather_ms_, last_instance_upload_ms_,
      visible_splat_count_, splat_count_);
  }
}

Ogre::Viewport * SplatRenderer::mainViewport() const
{
  if (!context_ || !context_->getViewManager()) {
    return nullptr;
  }
  rviz_common::RenderPanel * panel = context_->getViewManager()->getRenderPanel();
  if (!panel || !panel->getRenderWindow()) {
    return nullptr;
  }
  return rviz_rendering::RenderWindowOgreAdapter::getOgreViewport(panel->getRenderWindow());
}

void SplatRenderer::setSplatsVisible(bool visible)
{
  if (renderable_) {
    renderable_->setVisible(visible);
  }
}

ProjectionParameters SplatRenderer::makeProjectionParameters(
  Ogre::Camera * camera, float sigma_radius)
{
  Ogre::Viewport * raster = rasterViewport();
  const unsigned int width = raster ? raster->getActualWidth() : 0;
  const unsigned int height = raster ? raster->getActualHeight() : 0;

  // RViz gives its camera an automatic aspect ratio, which Ogre sets from each
  // viewport as it renders it, so the projection the rasteriser gets is the one
  // for this viewport's shape, not for whichever viewport was rendered last.
  Ogre::Matrix4 projection_matrix = camera->getProjectionMatrixWithRSDepth();
  const Ogre::Real raster_aspect =
    height > 0 ? static_cast<Ogre::Real>(width) / static_cast<Ogre::Real>(height) : 0;
  if (camera->getAutoAspectRatio() && height > 0 && camera->getAspectRatio() != raster_aspect) {
    // Setting the aspect invalidates the frustum, so only when it differs.
    const Ogre::Real aspect = camera->getAspectRatio();
    camera->setAspectRatio(raster_aspect);
    projection_matrix = camera->getProjectionMatrixWithRSDepth();
    camera->setAspectRatio(aspect);
  }
  const Ogre::Matrix4 view = camera->getViewMatrix(true);
  const Ogre::Matrix4 world = splat_node_->_getFullTransform();
  const Ogre::Matrix4 worldview = view * world;
  const Ogre::Matrix4 worldviewproj = projection_matrix * worldview;

  ProjectionParameters projection{};
  for (int row = 0; row < 4; ++row) {
    for (int column = 0; column < 4; ++column) {
      projection.worldview_rows[row * 4 + column] = static_cast<float>(worldview[row][column]);
      projection.worldviewproj_rows[row * 4 + column] =
        static_cast<float>(worldviewproj[row][column]);
    }
  }
  projection.viewport_size[0] = static_cast<float>(width);
  projection.viewport_size[1] = static_cast<float>(height);
  projection.viewport_size[2] = width > 0 ? 1.0f / static_cast<float>(width) : 0.0f;
  projection.viewport_size[3] = height > 0 ? 1.0f / static_cast<float>(height) : 0.0f;
  projection.fovy = static_cast<float>(camera->getFOVy().valueRadians());
  const ScreenFilter filter = screenFilter();
  projection.eps2d = filter.variance;
  projection.fitted_variance = filter.fitted;
  projection.sigma_radius = sigma_radius;
  // Like Minimum Screen Radius, only while culling.
  projection.min_contribution =
    culling_property_->getBool() ? min_contribution_property_->getFloat() : 0.0f;
  projection.near_clip = static_cast<float>(camera->getNearClipDistance());
  return projection;
}

void SplatRenderer::applySurfelShaderParams(
  const ProjectionParameters & projection, bool perspective)
{
  if (!surfel_material_) {
    return;
  }
  Ogre::Pass * pass = surfel_material_->getTechnique(0)->getPass(0);
  // T_w gives the view depth of a disc point only under perspective, so an
  // orthographic camera skips the per-pixel near test.
  const float near_depth = perspective ? projection.near_clip : -1e30f;
  // The GLSL fragment program takes these; the Metal vertex program takes
  // them and hands them on.
  for (const bool vertex : {false, true}) {
    if (vertex ? !pass->hasVertexProgram() : !pass->hasFragmentProgram()) {
      continue;
    }
    const Ogre::GpuProgramParametersSharedPtr params = vertex ?
      pass->getVertexProgramParameters() : pass->getFragmentProgramParameters();
    if (params->_findNamedConstantDefinition("near_depth")) {
      params->setNamedConstant("eps2d", projection.eps2d);
      params->setNamedConstant("near_depth", near_depth);
    }
  }
}

bool SplatRenderer::frameStarted(const Ogre::FrameEvent &)
{
  // A disabled display is still a registered listener, and may keep its
  // content, but draws nothing: the offscreen target is left inactive and the
  // composite hidden (see preRenderTargetUpdate()), or without one the splats
  // are hidden.
  const bool shown = display_->isEnabled();
  if (shown != shown_) {
    shown_ = shown;
    offscreen_image_dirty_ = true;
    if (!splat_texture_) {
      setSplatsVisible(shown);
    }
  }
  applyColorConversion();
  if (!shown) {
    if (splat_texture_) {
      splat_texture_->getBuffer()->getRenderTarget()->setActive(false);
    } else {
      setSplatsVisible(false);
    }
    return true;
  }
  sortIndexBuffer();
  updateOffscreenReuse();
  if (content_undrawn_ && renderable_) {
    content_drawn_this_frame_ = !splat_texture_ ||
      splat_texture_->getBuffer()->getRenderTarget()->isActive();
  }
  return true;
}

bool SplatRenderer::frameRenderingQueued(const Ogre::FrameEvent &)
{
  if (content_drawn_this_frame_ && content_undrawn_) {
    content_undrawn_ = false;
    if (drawn_callback_) {
      drawn_callback_();
    }
  }
  content_drawn_this_frame_ = false;
  return true;
}

void SplatRenderer::updateOffscreenReuse()
{
  if (!splat_texture_ || !rtt_viewport_ || !splat_node_) {
    return;
  }
  const auto now = std::chrono::steady_clock::now();
  const float interval = static_refresh_property_->getFloat();

  // Compared exactly rather than through the depth sort's thresholds: a camera
  // move too small to change the draw order still moves every splat on screen.
  bool redraw = offscreen_image_dirty_ || interval <= 0.0f;
  if (Ogre::Camera * camera = rtt_viewport_->getCamera()) {
    const Ogre::Matrix4 view = camera->getViewMatrix(true);
    const Ogre::Matrix4 projection = camera->getProjectionMatrix();
    redraw = redraw || view != last_drawn_view_ || projection != last_drawn_projection_;
    last_drawn_view_ = view;
    last_drawn_projection_ = projection;
  } else {
    redraw = true;
  }
  const Ogre::Matrix4 node_transform = splat_node_->_getFullTransform();
  const float sigma_radius = sigma_radius_property_->getFloat();
  const ScreenFilter filter = screenFilter();
  redraw = redraw || node_transform != last_drawn_node_transform_ ||
    sigma_radius != last_drawn_sigma_radius_ || filter.variance != last_drawn_eps2d_ ||
    filter.fitted != last_drawn_fitted_variance_ ||
    now - last_offscreen_draw_ >= std::chrono::duration<float>(interval);
  last_drawn_node_transform_ = node_transform;
  last_drawn_sigma_radius_ = sigma_radius;
  last_drawn_eps2d_ = filter.variance;
  last_drawn_fitted_variance_ = filter.fitted;

  // An inactive target is skipped by RenderSystem::_updateAllRenderTargets()
  // and keeps its last contents, which the composite in the window goes on
  // sampling, so skipping a frame costs neither pass over this target.
  splat_texture_->getBuffer()->getRenderTarget()->setActive(redraw);
  if (redraw) {
    offscreen_image_dirty_ = false;
    last_offscreen_draw_ = now;
    recent_offscreen_draws_.push_back(now);
  }
  while (!recent_offscreen_draws_.empty() &&
    now - recent_offscreen_draws_.front() > std::chrono::seconds(1))
  {
    recent_offscreen_draws_.pop_front();
  }
}

void SplatRenderer::preRenderTargetUpdate(const Ogre::RenderTargetEvent & event)
{
  if (!splat_texture_) {
    return;
  }

  const bool is_offscreen = event.source == splat_texture_->getBuffer()->getRenderTarget();

  // The quad belongs only in the main window; the splats never do, since the
  // window gets them through the quad. Which of the offscreen target's two
  // passes draws the splats is decided in preViewportUpdate().
  if (composite_rect_) {
    composite_rect_->setVisible(shown_ && !is_offscreen && event.source == main_target_);
  }
  if (!is_offscreen && renderable_) {
    renderable_->setVisible(false);
  }
}

void SplatRenderer::preViewportUpdate(const Ogre::RenderTargetViewportEvent & event)
{
  if (!splat_texture_) {
    return;
  }

  const bool is_depth_pass = event.source == depth_viewport_;
  const bool is_splat_pass = event.source == rtt_viewport_;
  if (!is_depth_pass && !is_splat_pass) {
    return;
  }

  if (renderable_) {
    renderable_->setVisible(is_splat_pass);
  }

  if (is_splat_pass) {
    // The depth-only viewport deliberately leaves colour writes disabled. In
    // OpenGL, glClear honours that write mask, so the automatic transparent
    // clear at the start of this viewport otherwise does nothing and old splat
    // frames accumulate into long trails as the camera moves. Metal attachment
    // clears ignore the previous pipeline's mask, which is why the bug was
    // backend-specific. Restore an ordinary colour state before Ogre performs
    // the viewport clear; the splat material installs its blend state again
    // before drawing.
    if (Ogre::RenderSystem * render_system = Ogre::Root::getSingleton().getRenderSystem()) {
      render_system->setColourBlendState(Ogre::ColourBlendState());
    }
  }

  if (is_depth_pass && depth_scheme_resolver_) {
    depth_scheme_resolver_->beginFrame();
  }

  // The depth pass renders every queue except splats, which write no depth and
  // have no vertex positions for the depth material. The colour pass renders
  // only this display's splats, preserving the depth written above.
  scene_manager_->clearSpecialCaseRenderQueues();
  if (is_splat_pass) {
    scene_manager_->setSpecialCaseRenderQueueMode(Ogre::SceneManager::SCRQM_INCLUDE);
    scene_manager_->addSpecialCaseRenderQueue(kOffscreenSplatRenderQueue);
  } else {
    scene_manager_->setSpecialCaseRenderQueueMode(Ogre::SceneManager::SCRQM_EXCLUDE);
    scene_manager_->addSpecialCaseRenderQueue(kSplatRenderQueue);
  }
}

void SplatRenderer::postRenderTargetUpdate(const Ogre::RenderTargetEvent & event)
{
#ifdef GSPLAT_HAS_METAL_PREPARATION
  // The target is drawn; upscale it in the same command buffer, before the
  // window's pass composites the result.
  if (upscaler_ && splat_texture_ &&
    event.source == splat_texture_->getBuffer()->getRenderTarget())
  {
    upscaler_->encode();
  }
#else
  (void)event;
#endif
  // Neither belongs in the selection and pick textures, which RViz renders
  // without notifying this listener, so leave both hidden between targets.
  setSplatsVisible(false);
  if (composite_rect_) {
    composite_rect_->setVisible(false);
  }

  // Back to rendering every queue for whatever target comes next.
  scene_manager_->clearSpecialCaseRenderQueues();
  scene_manager_->setSpecialCaseRenderQueueMode(Ogre::SceneManager::SCRQM_EXCLUDE);
}

void SplatRenderer::destroyRenderTarget()
{
#ifdef GSPLAT_HAS_METAL_PREPARATION
  upscaler_.reset();
#endif
  if (upscaled_texture_) {
    Ogre::TextureManager::getSingleton().remove(upscaled_texture_);
    upscaled_texture_.reset();
  }
  if (splat_texture_) {
    Ogre::RenderTexture * target = splat_texture_->getBuffer()->getRenderTarget();
    target->removeListener(this);
    target->removeAllViewports();
    Ogre::TextureManager::getSingleton().remove(splat_texture_);
    splat_texture_.reset();
  }

  if (main_target_) {
    main_target_->removeListener(this);
    main_target_ = nullptr;
  }

  rtt_viewport_ = nullptr;
  depth_viewport_ = nullptr;
  rtt_width_ = 0;
  rtt_height_ = 0;
  rtt_requested_samples_ = 0;
  rtt_samples_ = 0;
  rtt_requested_half_ = false;
  rtt_half_ = false;
  rtt_requested_upscale_ = false;

  // Back to drawing straight into the scene.
  if (composite_rect_) {
    composite_rect_->setVisible(false);
  }
  if (renderable_) {
    renderable_->setVisible(true);
    renderable_->setRenderQueueGroup(kSplatRenderQueue);
  }
}

void SplatRenderer::updateRenderTarget()
{
  const float scale = render_scale_property_->getFloat();
  auto samples =
    static_cast<unsigned int>(std::max(1, antialiasing_property_->getOptionInt()));
#ifndef GSPLAT_OGRE_METAL_MSAA_SAMPLING
  // This Ogre's Metal render system binds a multisampled render texture's
  // samples, not its resolved image, when the composite samples it, and Metal
  // validation aborts the draw. See CMakeLists.txt.
  if (samples > 1 && usesMetalRenderSystem()) {
    setStatus(
      rviz_common::properties::StatusProperty::Warn, "Antialiasing",
      "this build of Ogre's Metal render system cannot sample a multisampled "
      "target; drawing without MSAA");
    samples = 1;
  } else {
    deleteStatus("Antialiasing");
  }
#endif
  // Colors are converted after blending, so splats that need it have to be
  // blended in a target of their own, and 8 bits are too few for PQ and HLG.
  const bool convert = needsColorConversion(color_encoding_, color_primaries_);
  const bool half = precision_property_->getOptionInt() != 1 || convert;
  // MetalFX only where there is something to enlarge. It is set up for encoded
  // colors in [0, 1], which linear ones are not.
  const bool upscale = upscaling_property_->getOptionInt() == 1 && scale < 1.0f &&
    usesMetalRenderSystem() && color_encoding_ != kColorEncodingLinear;
  Ogre::Viewport * main_viewport = mainViewport();

  // A window with extended range, whichever display asked for it, does not clamp
  // what is drawn into it as an 8-bit one does; the composite does.
  bool window_extended = false;
#ifdef GSPLAT_HAS_EXTENDED_DYNAMIC_RANGE
  window_extended = main_viewport &&
    rviz_rendering::getExtendedDynamicRange(main_viewport->getTarget()).active;
#endif
  if (!(offscreen_property_->getBool() || convert || window_extended) || !main_viewport) {
    if (splat_texture_) {
      destroyRenderTarget();
    }
    return;
  }

  const auto width = static_cast<unsigned int>(
    std::max(1.0f, static_cast<float>(main_viewport->getActualWidth()) * scale));
  const auto height = static_cast<unsigned int>(
    std::max(1.0f, static_cast<float>(main_viewport->getActualHeight()) * scale));
  Ogre::Camera * camera = main_viewport->getCamera();
  if (!camera) {
    return;
  }

  // Switching view controller swaps in a different camera, which the offscreen
  // viewport has to follow or it renders from a stale one.
  if (splat_texture_ && width == rtt_width_ && height == rtt_height_ &&
    samples == rtt_requested_samples_ && half == rtt_requested_half_ &&
    upscale == rtt_requested_upscale_ && rtt_viewport_ && rtt_viewport_->getCamera() == camera)
  {
    return;
  }

  destroyRenderTarget();

  if (!composite_material_) {
    Ogre::MaterialPtr base =
      Ogre::MaterialManager::getSingleton().getByName(kCompositeMaterialName, kResourceGroup);
    if (!base) {
      setStatus(
        rviz_common::properties::StatusProperty::Error, "Material",
        QString("Material '%1' was not found; cannot render at reduced scale.")
        .arg(kCompositeMaterialName));
      offscreen_property_->setBool(false);
      return;
    }
    composite_material_ = base->clone(material_name_ + "_Composite", true, kResourceGroup);
  }

  // With multisampling, both passes below draw into multisampled colour and
  // depth, which Ogre resolves into the texture the composite samples: Metal
  // at the end of each pass, OpenGL by a blit when the target finishes.
  splat_texture_ = Ogre::TextureManager::getSingleton().createManual(
    mesh_name_ + "_RTT", kResourceGroup, Ogre::TEX_TYPE_2D, width, height, 0,
    half ? Ogre::PF_FLOAT16_RGBA : Ogre::PF_A8R8G8B8, Ogre::TU_RENDERTARGET, nullptr, false,
    samples > 1 ? samples : 0);

  Ogre::RenderTexture * target = splat_texture_->getBuffer()->getRenderTarget();
  // What the device granted, which can be fewer samples than asked for.
  rtt_requested_samples_ = samples;
  rtt_samples_ = std::max(1u, target->getFSAA());
  // What the render system created, which may be a substitute format.
  rtt_requested_half_ = half;
  rtt_half_ = Ogre::PixelUtil::isFloatingPoint(splat_texture_->getFormat());

  // Two passes over the same target. The first draws the rest of the scene
  // purely to lay down depth; the second clears only the colour, so that depth
  // survives and the splats are occluded by the scene exactly as they are when
  // drawn straight into the window. The first pass's colour is thrown away by
  // that clear, which is the price of not having to override every material in
  // the scene with a depth-only technique.
  depth_viewport_ = target->addViewport(camera, 0);
  depth_viewport_->setClearEveryFrame(true, Ogre::FBT_COLOUR | Ogre::FBT_DEPTH);
  depth_viewport_->setBackgroundColour(Ogre::ColourValue(0.0f, 0.0f, 0.0f, 0.0f));
  depth_viewport_->setOverlaysEnabled(false);
  depth_viewport_->setShadowsEnabled(false);
  depth_viewport_->setMaterialScheme(kDepthMaterialScheme);

  rtt_viewport_ = target->addViewport(camera, 1);
  // Transparent, and the splats write premultiplied alpha, so compositing with
  // "one one_minus_src_alpha" reproduces drawing them straight into the scene.
  // Colour only: the depth left by the pass above is what occludes them.
  rtt_viewport_->setClearEveryFrame(true, Ogre::FBT_COLOUR);
  rtt_viewport_->setBackgroundColour(Ogre::ColourValue(0.0f, 0.0f, 0.0f, 0.0f));
  rtt_viewport_->setOverlaysEnabled(false);
  rtt_viewport_->setShadowsEnabled(false);
  target->addListener(this);
  if (renderable_) {
    renderable_->setRenderQueueGroup(kOffscreenSplatRenderQueue);
  }
  // MetalRenderTexture's constructor leaves mActive false and never clears it
  // (OgreMetalRenderTexture.mm), so RenderSystem::_updateAllRenderTargets()
  // skips the target and it is never drawn. The GL render textures leave the
  // base class default of true. RViz never hit this because its selection
  // buffers call RenderTarget::update() directly rather than relying on the
  // auto-update pass.
  target->setActive(true);
  offscreen_image_dirty_ = true;

  main_target_ = main_viewport->getTarget();
  if (main_target_) {
    main_target_->addListener(this);
  }

  rtt_width_ = width;
  rtt_height_ = height;

  if (!composite_rect_) {
    composite_rect_ = new Ogre::Rectangle2D(true);
    composite_rect_->setCorners(-1.0f, 1.0f, 1.0f, -1.0f);
    composite_rect_->setBoundingBox(Ogre::AxisAlignedBox::BOX_INFINITE);
    composite_rect_->setRenderQueueGroup(Ogre::RENDER_QUEUE_OVERLAY);
    composite_node_ = scene_manager_->getRootSceneNode()->createChildSceneNode();
    composite_node_->attachObject(composite_rect_);
  }

  rtt_requested_upscale_ = upscale;
#ifdef GSPLAT_HAS_METAL_PREPARATION
  if (upscale) {
    // A render texture the size of the window, which MetalFX writes and the
    // composite samples 1:1. Nothing renders into it, so Ogre skips it.
    upscaled_texture_ = Ogre::TextureManager::getSingleton().createManual(
      mesh_name_ + "_Upscaled", kResourceGroup, Ogre::TEX_TYPE_2D,
      main_viewport->getActualWidth(), main_viewport->getActualHeight(), 0,
      splat_texture_->getFormat(), Ogre::TU_RENDERTARGET);
    Ogre::RenderTarget * upscaled_target = upscaled_texture_->getBuffer()->getRenderTarget();
    upscaled_target->setAutoUpdated(false);
    upscaled_target->setActive(false);
    std::string reason;
    upscaler_ = makeMetalUpscaler(
      Ogre::Root::getSingleton().getRenderSystem(), splat_texture_.get(),
      upscaled_texture_.get(), reason);
    if (!composite_upscaled_material_ && upscaler_) {
      Ogre::MaterialPtr base = Ogre::MaterialManager::getSingleton().getByName(
        kCompositeUpscaledMaterialName, kResourceGroup);
      if (base) {
        composite_upscaled_material_ =
          base->clone(material_name_ + "_CompositeUpscaled", true, kResourceGroup);
      } else {
        reason = std::string("material ") + kCompositeUpscaledMaterialName + " was not found";
        upscaler_.reset();
      }
    }
    if (upscaler_) {
      deleteStatus("Upscaling");
    } else {
      setStatus(
        rviz_common::properties::StatusProperty::Warn, "Upscaling",
        QString::fromStdString(reason + "; enlarging bilinearly"));
      Ogre::TextureManager::getSingleton().remove(upscaled_texture_);
      upscaled_texture_.reset();
    }
  } else {
    deleteStatus("Upscaling");
  }
  if (upscaler_) {
    Ogre::Pass * pass = composite_upscaled_material_->getTechnique(0)->getPass(0);
    pass->getTextureUnitState(0)->setTextureName(upscaled_texture_->getName());
    pass->getTextureUnitState(1)->setTextureName(splat_texture_->getName());
    composite_upscaled_material_->load();
    composite_rect_->setMaterial(composite_upscaled_material_);
    setSplatsVisible(false);
    return;
  }
#else
  if (upscale) {
    setStatus(
      rviz_common::properties::StatusProperty::Warn, "Upscaling",
      "this build has no Metal support; enlarging bilinearly");
  } else {
    deleteStatus("Upscaling");
  }
#endif

  Ogre::Pass * pass = composite_material_->getTechnique(0)->getPass(0);
  pass->getTextureUnitState(0)->setTextureName(splat_texture_->getName());
  composite_material_->load();
  composite_rect_->setMaterial(composite_material_);

  setSplatsVisible(false);
}

}  // namespace gaussian_splatting_rviz_plugins
