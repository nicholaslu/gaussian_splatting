cmake_minimum_required(VERSION 3.8)
project(gaussian_splatting_transport)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Shared unless asked otherwise, as ament_cmake_ros has it; a static build
# (iPadOS) takes its subscribers from the static registry.
option(BUILD_SHARED_LIBS "Build shared libraries" ON)

find_package(ament_cmake REQUIRED)
find_package(gaussian_splatting_codec REQUIRED)
find_package(gaussian_splatting_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)

# iPadOS loads no library that is not in the application and runs no other
# program, so there it is the library alone: the static registry already has
# both subscribers.
if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
  set(library_only ON)
else()
  set(library_only OFF)
endif()

# The framework, templated on the plain message type and instantiated for
# GaussianSplats and GaussianSplatsChunks, with the raw and compressed
# transports compiled in: the static registry hands out their subscribers
# without pluginlib.
add_library(${PROJECT_NAME}
  src/compressed_transport.cpp
  src/compression.cpp
  src/publisher.cpp
  src/static_plugin_registry.cpp
  src/subscriber.cpp
  src/transport.cpp
)
add_library(${PROJECT_NAME}::${PROJECT_NAME} ALIAS ${PROJECT_NAME})
target_include_directories(${PROJECT_NAME} PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:include/${PROJECT_NAME}>")
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)
target_link_libraries(${PROJECT_NAME} PUBLIC
  gaussian_splatting_codec::gaussian_splatting_codec
  ${gaussian_splatting_msgs_TARGETS}
  message_filters::message_filters
  pluginlib::pluginlib
  rclcpp::rclcpp
)

install(TARGETS ${PROJECT_NAME} EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(FILES THIRD_PARTY_NOTICES.md DESTINATION share/${PROJECT_NAME})

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(
  gaussian_splatting_codec gaussian_splatting_msgs message_filters pluginlib rclcpp)

if(NOT library_only)
  # What pluginlib loads: the declarations of the plug-ins above.
  add_library(${PROJECT_NAME}_plugins src/manifest.cpp)
  target_link_libraries(${PROJECT_NAME}_plugins PRIVATE ${PROJECT_NAME})
  pluginlib_export_plugin_description_file(${PROJECT_NAME} plugins.xml)

  find_package(rclcpp_components REQUIRED)
  add_library(republish_node SHARED src/republish.cpp)
  target_link_libraries(republish_node PRIVATE ${PROJECT_NAME} rclcpp_components::component)
  rclcpp_components_register_node(republish_node
    PLUGIN "gaussian_splatting_transport::Republisher"
    EXECUTABLE republish)

  add_executable(list_transports src/list_transports.cpp)
  target_link_libraries(list_transports PRIVATE ${PROJECT_NAME})

  install(TARGETS ${PROJECT_NAME}_plugins republish_node
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin)
  install(TARGETS list_transports DESTINATION lib/${PROJECT_NAME})

  # Python: the transport on rclpy, and the codec bound for it.
  find_package(ament_cmake_python REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
  find_package(pybind11_vendor REQUIRED)
  find_package(pybind11 REQUIRED)
  ament_python_install_package(${PROJECT_NAME})
  pybind11_add_module(_codec SHARED src/python/codec_module.cpp)
  target_link_libraries(_codec PRIVATE gaussian_splatting_codec::gaussian_splatting_codec)
  install(TARGETS _codec DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}")
endif()

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # No copyright headers yet in this repository's own files, and cpplint's
  # header guards and include order differ from its style.
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()

  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_compression test/test_compression.cpp)
  target_link_libraries(test_compression ${PROJECT_NAME})
  ament_add_gtest(test_transport test/test_transport.cpp TIMEOUT 120)
  target_link_libraries(test_transport ${PROJECT_NAME})

  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_python test/test_python.py TIMEOUT 120)
endif()

ament_package()
