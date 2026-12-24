cmake_minimum_required(VERSION 3.8)
project(gaussian_splatting_rviz_plugins)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rviz_common REQUIRED)
find_package(rviz_rendering REQUIRED)
find_package(rviz_ogre_vendor REQUIRED)
find_package(pluginlib QUIET)
find_package(ament_index_cpp REQUIRED)
find_package(gaussian_splatting_msgs REQUIRED)
# The display subscribes through the transport everywhere but iPadOS, whose
# build does not have the transport (or zstd) yet and subscribes directly.
if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
  set(GSPLAT_TRANSPORT OFF)
else()
  find_package(gaussian_splatting_transport REQUIRED)
  find_package(std_srvs REQUIRED)
  set(GSPLAT_TRANSPORT ON)
endif()

# iOS links everything into the signed application; elsewhere this stays a
# plug-in that RViz loads.
if(DEFINED BUILD_SHARED_LIBS AND NOT BUILD_SHARED_LIBS)
  set(gaussian_splatting_library_type STATIC)
else()
  set(gaussian_splatting_library_type SHARED)
endif()

add_library(${PROJECT_NAME} ${gaussian_splatting_library_type}
  src/chunk_layout.cpp
  src/gaussian_splatting_display.cpp
  src/gpu_view_preparation.cpp
  src/splat_renderer.cpp
)

# Linking the display into an application registers it through rviz_common's
# static plug-in registry, which only the rviz_common used for iOS provides. A
# plug-in that RViz loads does not need it, so stock RViz builds go without.
get_target_property(_rviz_common_includes rviz_common::rviz_common INTERFACE_INCLUDE_DIRECTORIES)
find_file(RVIZ_COMMON_STATIC_PLUGIN_REGISTRY rviz_common/factory/static_plugin_registry.hpp
  HINTS ${_rviz_common_includes} NO_DEFAULT_PATH)
if(RVIZ_COMMON_STATIC_PLUGIN_REGISTRY)
  target_sources(${PROJECT_NAME} PRIVATE src/static_plugins.cpp)
elseif(gaussian_splatting_library_type STREQUAL "STATIC")
  message(FATAL_ERROR
    "A static build registers the display through "
    "rviz_common/factory/static_plugin_registry.hpp, which this rviz_common "
    "does not provide")
endif()

get_filename_component(_rviz_prefix "${rviz_ogre_vendor_DIR}/../../.." REALPATH)
set(_ogre_prefix "${_rviz_prefix}/opt/rviz_ogre_vendor")

# GPU view preparation needs Ogre's Metal render system. Without it the display
# still builds, with CPU view preparation only.
set(GSPLAT_METAL_PREPARATION OFF)
if(APPLE)
  enable_language(OBJCXX)
  find_path(OGRE_METAL_INCLUDE_DIR OgreMetalRenderSystem.h
    HINTS "${_ogre_prefix}/include/OGRE/RenderSystems/Metal")
  # Ogre plug-ins intentionally omit the usual lib prefix, so find_library()
  # does not recognise this dylib even though it is linkable.
  unset(OGRE_METAL_LIBRARY CACHE)
  find_file(OGRE_METAL_LIBRARY RenderSystem_Metal.dylib
    HINTS "${_ogre_prefix}/lib/OGRE" NO_DEFAULT_PATH)
  find_library(METAL_FRAMEWORK Metal)
  find_library(FOUNDATION_FRAMEWORK Foundation)
  # A static build is linked into an application that links the Metal render
  # system itself, so only the shared plug-in needs the dylib.
  if(gaussian_splatting_library_type STREQUAL "STATIC" OR OGRE_METAL_LIBRARY)
    set(_ogre_metal_linkable TRUE)
  else()
    set(_ogre_metal_linkable FALSE)
  endif()
  if(OGRE_METAL_INCLUDE_DIR AND _ogre_metal_linkable AND METAL_FRAMEWORK AND FOUNDATION_FRAMEWORK)
    set(GSPLAT_METAL_PREPARATION ON)
  else()
    message(WARNING
      "Ogre's Metal render system or Apple's Metal framework was not found; "
      "building with CPU view preparation only")
  endif()
endif()

# The legacy Ogre OpenGL renderer is intentional here. On Linux it normally
# owns a modern compatibility context, allowing RViz's GLSL 1.20 materials and
# GLSL 4.30 compute programs to coexist. Runtime capability checks keep older
# drivers on the CPU fallback. Apple never exposes OpenGL 4.3. Windows needs a
# small native function-loader bridge because Ogre keeps its bundled GLEW
# symbols private, so it remains on the CPU path rather than shipping a backend
# that cannot link there.
set(GSPLAT_OPENGL_PREPARATION OFF)
if(UNIX AND NOT APPLE)
  find_path(OGRE_GL_INCLUDE_DIR OgreGLRenderSystem.h
    HINTS "${_ogre_prefix}/include/OGRE/RenderSystems/GL")
  unset(OGRE_GL_LIBRARY CACHE)
  find_file(OGRE_GL_LIBRARY RenderSystem_GL.so
    HINTS "${_ogre_prefix}/lib/OGRE" NO_DEFAULT_PATH)
  find_package(OpenGL QUIET)
  # Upstream Ogre 1.12 cannot take an instance count from the GPU; that comes
  # from the patched rviz_ogre_vendor. Without it the backend draws every
  # instance and leaves the ones past the visible count empty.
  set(_ogre_gl_indirect_draw "")
  if(OGRE_GL_INCLUDE_DIR)
    file(STRINGS "${OGRE_GL_INCLUDE_DIR}/OgreGLRenderSystem.h" _ogre_gl_indirect_draw
      REGEX "setIndirectDrawBuffer")
  endif()
  if(NOT (OGRE_GL_INCLUDE_DIR AND OGRE_GL_LIBRARY AND OpenGL_FOUND))
    message(STATUS
      "Ogre's OpenGL render system was not found; building without the optional "
      "OpenGL 4.3 GPU preparation backend")
  else()
    set(GSPLAT_OPENGL_PREPARATION ON)
    if(NOT _ogre_gl_indirect_draw)
      message(STATUS
        "Ogre's OpenGL render system has no GLRenderSystem::setIndirectDrawBuffer, "
        "which only the patched rviz_ogre_vendor adds; OpenGL GPU preparation will "
        "draw every instance and leave the ones past the visible count empty")
    endif()
  endif()
endif()

if(GSPLAT_METAL_PREPARATION)
  # metal_upscaler.mm finds MetalFX at run time, so it adds nothing to link.
  set(gaussian_splatting_metal_sources
    src/metal_upscaler.mm
    src/metal_view_preparation.mm
    src/metal_view_preparation_core.mm)
  target_sources(${PROJECT_NAME} PRIVATE ${gaussian_splatting_metal_sources})
  # These hold Objective-C objects in C++ members and rely on ARC to release
  # them; compiled without it, every buffer a scene allocates is leaked.
  set_source_files_properties(${gaussian_splatting_metal_sources}
    PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
  target_include_directories(${PROJECT_NAME} PRIVATE "${OGRE_METAL_INCLUDE_DIR}")
  # By name, not by the paths find_library() returned above: those point into
  # the SDK this was configured with, and they are exported with the target,
  # so an application built against any other SDK failed to compile.
  target_link_libraries(${PROJECT_NAME} "-framework Metal" "-framework Foundation")
  if(NOT gaussian_splatting_library_type STREQUAL "STATIC")
    # RViz can still select OpenGL on macOS. A normal dependency would make the
    # class loader require RenderSystem_Metal even in that process; weak linking
    # leaves the CPU/OpenGL fallback independently loadable.
    target_link_libraries(${PROJECT_NAME} "-Wl,-weak_library,${OGRE_METAL_LIBRARY}")
  endif()
  target_compile_definitions(${PROJECT_NAME} PRIVATE GSPLAT_HAS_METAL_PREPARATION=1)
endif()

# Offscreen antialiasing samples a multisampled render texture. Ogre 1.12's
# Metal render system binds the multisampled texture itself for that, which a
# texture2d cannot read; the patched rviz_ogre_vendor binds the resolved one
# and says so in OgreMetalTexture.h. Without it, Metal draws with no MSAA.
if(APPLE)
  find_file(OGRE_METAL_TEXTURE_HEADER OgreMetalTexture.h
    HINTS "${_ogre_prefix}/include/OGRE/RenderSystems/Metal" NO_DEFAULT_PATH)
  set(_ogre_metal_msaa_sampling "")
  if(OGRE_METAL_TEXTURE_HEADER)
    file(STRINGS "${OGRE_METAL_TEXTURE_HEADER}" _ogre_metal_msaa_sampling
      REGEX "OGRE_METAL_SAMPLES_RESOLVED_FSAA")
  endif()
  if(_ogre_metal_msaa_sampling)
    target_compile_definitions(${PROJECT_NAME} PRIVATE GSPLAT_OGRE_METAL_MSAA_SAMPLING=1)
  else()
    message(STATUS
      "Ogre's Metal render system cannot sample a multisampled render texture; "
      "offscreen antialiasing will be unavailable on Metal")
  endif()
endif()

if(GSPLAT_OPENGL_PREPARATION)
  target_sources(${PROJECT_NAME} PRIVATE
    src/opengl_view_preparation.cpp
    src/opengl_view_preparation_core.cpp)
  target_link_libraries(${PROJECT_NAME} OpenGL::GL)
  target_link_libraries(${PROJECT_NAME} ${CMAKE_DL_LIBS})
  target_link_libraries(${PROJECT_NAME} "${OGRE_GL_LIBRARY}")
  target_compile_definitions(${PROJECT_NAME} PRIVATE GSPLAT_HAS_OPENGL_PREPARATION=1)
  if(_ogre_gl_indirect_draw)
    target_compile_definitions(${PROJECT_NAME} PRIVATE GSPLAT_OGRE_GL_INDIRECT_DRAW=1)
  endif()
endif()

target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)

ament_target_dependencies(${PROJECT_NAME}
  rclcpp
  rviz_common
  rviz_rendering
  rviz_ogre_vendor
  ament_index_cpp
  gaussian_splatting_msgs
)

if(pluginlib_FOUND)
  ament_target_dependencies(${PROJECT_NAME} pluginlib)
endif()

if(GSPLAT_TRANSPORT)
  # The chunk display needs the transport for its compressed topic, and asks
  # for snapshots through std_srvs/Trigger.
  target_sources(${PROJECT_NAME} PRIVATE
    src/chunk_assembler.cpp
    src/gaussian_splatting_chunk_display.cpp)
  ament_target_dependencies(${PROJECT_NAME} std_srvs)
  target_link_libraries(${PROJECT_NAME}
    gaussian_splatting_transport::gaussian_splatting_transport)
  # Public: the display's header picks its base class by it.
  target_compile_definitions(${PROJECT_NAME} PUBLIC GSPLAT_HAS_TRANSPORT=1)
endif()

# A static build has no class loader to declare anything to, and pluginlib is
# not built for it either.
if(NOT gaussian_splatting_library_type STREQUAL "STATIC")
  pluginlib_export_plugin_description_file(rviz_common plugins_description.xml)
endif()

install(TARGETS ${PROJECT_NAME}
  EXPORT ${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY ogre_media
  DESTINATION share/${PROJECT_NAME}
)

# RViz looks the display's icon up by class name under icons/classes.
install(DIRECTORY icons
  DESTINATION share/${PROJECT_NAME}
)

# The notice travels with the shader it covers.
install(FILES plugins_description.xml THIRD_PARTY_NOTICES.md
  DESTINATION share/${PROJECT_NAME}
)

ament_export_include_directories(include)
ament_export_libraries(${PROJECT_NAME})
# So an application can link this rather than load it, which is what iOS does.
ament_export_targets(${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(
  rclcpp
  rviz_common
  rviz_rendering
  rviz_ogre_vendor
  pluginlib
  ament_index_cpp
  gaussian_splatting_msgs
)
if(GSPLAT_TRANSPORT)
  ament_export_dependencies(gaussian_splatting_transport std_srvs)
endif()

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()

  # The renderer's packing of chunks into shared buffers, against a model of
  # the data it moves; needs no GPU.
  add_executable(test_chunk_layout test/test_chunk_layout.cpp src/chunk_layout.cpp)
  target_include_directories(test_chunk_layout PRIVATE include)
  target_compile_features(test_chunk_layout PRIVATE cxx_std_17)
  add_test(NAME test_chunk_layout COMMAND test_chunk_layout)

  # The color conversion's CPU reference, against values from the standards.
  add_executable(test_color_conversion test/test_color_conversion.cpp)
  target_include_directories(test_color_conversion PRIVATE include)
  target_compile_features(test_color_conversion PRIVATE cxx_std_17)
  add_test(NAME test_color_conversion COMMAND test_color_conversion)

  # The screen-space filter at other resolutions than the training images'.
  add_executable(test_screen_filter test/test_screen_filter.cpp)
  target_include_directories(test_screen_filter PRIVATE include)
  target_compile_features(test_screen_filter PRIVATE cxx_std_17)
  add_test(NAME test_screen_filter COMMAND test_screen_filter)

  # The chunk display's assembly of revisions, against the cases
  # tools/test_splat_chunks.py checks the Python reference with.
  if(GSPLAT_TRANSPORT)
    add_executable(test_chunk_assembler test/test_chunk_assembler.cpp src/chunk_assembler.cpp)
    target_include_directories(test_chunk_assembler PRIVATE include)
    target_compile_features(test_chunk_assembler PRIVATE cxx_std_17)
    ament_target_dependencies(test_chunk_assembler gaussian_splatting_msgs)
    add_test(NAME test_chunk_assembler COMMAND test_chunk_assembler)

    # What both displays read from old and new .rviz files.
    add_executable(test_display_settings test/test_display_settings.cpp)
    target_link_libraries(test_display_settings ${PROJECT_NAME})
    if(GSPLAT_OPENGL_PREPARATION)
      # The plug-in needs Ogre's OpenGL render system, which RViz has loaded by
      # the time it loads the plug-in. RPATH rather than RUNPATH, which does not
      # apply to what a library needs in turn.
      target_link_options(test_display_settings PRIVATE
        "-Wl,--disable-new-dtags" "-Wl,-rpath,${_ogre_prefix}/lib/OGRE:${_ogre_prefix}/lib")
    endif()
    add_test(NAME test_display_settings COMMAND test_display_settings)
  endif()

  if(GSPLAT_METAL_PREPARATION AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
    # Runs the GPU kernels and the CPU path on identical synthetic views and
    # requires exact agreement; see test/verify_gpu_preparation.mm.
    add_executable(verify_gpu_preparation
      test/verify_gpu_preparation.mm
      src/metal_view_preparation_core.mm)
    set_source_files_properties(test/verify_gpu_preparation.mm
      PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_include_directories(verify_gpu_preparation PRIVATE include src)
    target_compile_features(verify_gpu_preparation PRIVATE cxx_std_17)
    target_link_libraries(verify_gpu_preparation "-framework Metal" "-framework Foundation")
    add_test(NAME verify_gpu_preparation
      COMMAND verify_gpu_preparation --quick
        "${CMAKE_CURRENT_SOURCE_DIR}/ogre_media/materials/programs/Metal/gsplat_prepare.metal")
    # The composite shader's color conversion, against the CPU reference.
    add_executable(verify_metal_composite test/verify_metal_composite.mm)
    set_source_files_properties(test/verify_metal_composite.mm
      PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_include_directories(verify_metal_composite PRIVATE include)
    target_compile_features(verify_metal_composite PRIVATE cxx_std_17)
    target_link_libraries(verify_metal_composite "-framework Metal" "-framework Foundation")
    add_test(NAME verify_metal_composite
      COMMAND verify_metal_composite
        "${CMAKE_CURRENT_SOURCE_DIR}/ogre_media/materials/programs/Metal/gsplat_composite.metal")
    # A machine with no Metal device skips rather than fails.
    set_tests_properties(verify_gpu_preparation verify_metal_composite
      PROPERTIES SKIP_RETURN_CODE 77)
  endif()

  if(GSPLAT_OPENGL_PREPARATION)
    # The same check for the OpenGL compute stages, run headless through EGL;
    # see test/verify_gl_preparation.cpp. GLEW loads the entry points the core
    # takes from Ogre's copy of it in the display.
    find_package(OpenGL QUIET COMPONENTS OpenGL EGL)
    find_package(GLEW QUIET)
    if(TARGET OpenGL::EGL AND TARGET OpenGL::OpenGL AND TARGET GLEW::GLEW)
      add_executable(verify_gl_preparation
        test/verify_gl_preparation.cpp
        src/opengl_view_preparation_core.cpp)
      target_include_directories(verify_gl_preparation PRIVATE include src)
      target_compile_features(verify_gl_preparation PRIVATE cxx_std_17)
      target_link_libraries(verify_gl_preparation
        GLEW::GLEW OpenGL::EGL OpenGL::OpenGL ${CMAKE_DL_LIBS})
      add_test(NAME verify_gl_preparation
        COMMAND verify_gl_preparation --quick
          "${CMAKE_CURRENT_SOURCE_DIR}/ogre_media/materials/programs/GLSL430/gsplat_prepare.comp")
      # The composite shader's color conversion, against the CPU reference.
      add_executable(verify_gl_composite test/verify_gl_composite.cpp)
      target_include_directories(verify_gl_composite PRIVATE include)
      target_compile_features(verify_gl_composite PRIVATE cxx_std_17)
      target_link_libraries(verify_gl_composite
        GLEW::GLEW OpenGL::EGL OpenGL::OpenGL ${CMAKE_DL_LIBS})
      add_test(NAME verify_gl_composite
        COMMAND verify_gl_composite
          "${CMAKE_CURRENT_SOURCE_DIR}/ogre_media/materials/programs/GLSL")
      # A machine with no OpenGL 4.3 context through EGL skips rather than fails.
      set_tests_properties(verify_gl_preparation verify_gl_composite
        PROPERTIES SKIP_RETURN_CODE 77)
    else()
      message(STATUS "EGL or GLEW not found; not building verify_gl_preparation")
    endif()
  endif()
endif()

ament_package()
