cmake_minimum_required(VERSION 3.8)
project(gaussian_splatting_codec)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Shared unless asked otherwise; a static build (iPadOS) links it into the
# application.
option(BUILD_SHARED_LIBS "Build shared libraries" ON)

find_package(ament_cmake REQUIRED)
find_package(zstd_vendor REQUIRED)
find_package(zstd REQUIRED)

# The payload formats of CompressedGaussianSplats, without ROS.
add_library(${PROJECT_NAME} src/codec.cpp)
target_include_directories(${PROJECT_NAME} PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:include/${PROJECT_NAME}>")
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)
# No fused multiply-adds: the arithmetic has to match the Python reference's
# operation for operation, and the cross-check compares the streams exactly.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(${PROJECT_NAME} PRIVATE -ffp-contract=off)
endif()
target_link_libraries(${PROJECT_NAME} PRIVATE zstd::zstd)

install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(TARGETS ${PROJECT_NAME} EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(FILES THIRD_PARTY_NOTICES.md DESTINATION share/${PROJECT_NAME})
ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
if(NOT BUILD_SHARED_LIBS)
  # An archive leaves zstd to whatever links it, so its users need zstd::zstd.
  # The vendor package comes first: it carries the module that defines it.
  ament_export_dependencies(zstd_vendor zstd)
endif()

# A command-line tool is no use on iPadOS.
if(NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  add_executable(benchmark_codec test/benchmark_codec.cpp)
  target_link_libraries(benchmark_codec ${PROJECT_NAME})
  install(TARGETS benchmark_codec DESTINATION lib/${PROJECT_NAME})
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

  # Malformed payloads and the encoders' rejections.
  add_executable(test_codec test/test_codec.cpp)
  target_link_libraries(test_codec ${PROJECT_NAME})
  add_test(NAME test_codec COMMAND test_codec)

  # The C++ codec against the Python reference, through a command-line tool.
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_executable(splat_codec_tool test/splat_codec_tool.cpp)
  target_link_libraries(splat_codec_tool ${PROJECT_NAME})
  add_test(NAME test_reference
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test/test_reference.py"
      "$<TARGET_FILE:splat_codec_tool>")
endif()

ament_package()
