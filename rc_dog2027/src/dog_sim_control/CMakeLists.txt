cmake_minimum_required(VERSION 3.16)
project(dog_sim_control)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(description REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(controller_manager REQUIRED)
find_package(lifecycle_msgs REQUIRED)
find_package(rosgraph_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_package(X11 REQUIRED)
endif()
include(cmake/MujocoDependencies.cmake)

add_library(dog_sim_control_core SHARED
  src/sim_sdk.cpp
  src/keyboard_teleop.cpp
  src/mujoco_runtime.cpp
  src/mujoco_system.cpp)
target_include_directories(dog_sim_control_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(dog_sim_control_core dog_sim_mujoco dog_sim_native_ui)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_libraries(dog_sim_control_core X11::X11)
endif()
ament_target_dependencies(dog_sim_control_core
  description hardware_interface pluginlib rclcpp rclcpp_lifecycle)
target_compile_options(dog_sim_control_core PRIVATE -Wall -Wextra -Wpedantic)
pluginlib_export_plugin_description_file(hardware_interface dog_sim_control_plugins.xml)

add_executable(mujoco_node src/mujoco_node.cpp)
target_link_libraries(mujoco_node dog_sim_control_core)
ament_target_dependencies(mujoco_node
  controller_manager description geometry_msgs hardware_interface lifecycle_msgs rclcpp rosgraph_msgs)
target_compile_options(mujoco_node PRIVATE -Wall -Wextra -Wpedantic)

set_target_properties(dog_sim_control_core mujoco_node
  PROPERTIES INSTALL_RPATH "${MUJOCO_PYTHON_ROOT};$ORIGIN/../../lib;$ORIGIN")

install(TARGETS dog_sim_control_core mujoco_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

ament_package()
