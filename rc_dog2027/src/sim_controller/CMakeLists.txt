cmake_minimum_required(VERSION 3.16)
project(sim_controller)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(controller_manager REQUIRED)
find_package(lifecycle_msgs REQUIRED)
find_package(rosgraph_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nlohmann_json REQUIRED)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_package(X11 REQUIRED)
endif()
include(cmake/MujocoDependencies.cmake)

# SDK 是普通 C++ 库，不依赖 ROS；原生界面与核心库固定为同一版本。
add_library(sim_sdk SHARED src/sim_sdk.cpp)
target_include_directories(sim_sdk PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(sim_sdk PUBLIC sim_controller_mujoco)
add_library(sim_runtime SHARED src/mujoco_runtime.cpp src/keyboard_teleop.cpp src/mujoco_sensors.cpp)
target_link_libraries(sim_runtime PUBLIC sim_sdk PRIVATE sim_controller_native_ui nlohmann_json::nlohmann_json)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_libraries(sim_runtime PRIVATE X11::X11)
endif()
add_library(sim_hardware SHARED src/mujoco_system.cpp)
target_link_libraries(sim_hardware sim_runtime)
ament_target_dependencies(sim_hardware hardware_interface pluginlib rclcpp rclcpp_lifecycle)
pluginlib_export_plugin_description_file(hardware_interface sim_controller_plugins.xml)

add_executable(mujoco_node src/mujoco_node.cpp)
target_link_libraries(mujoco_node sim_hardware)
ament_target_dependencies(mujoco_node controller_manager lifecycle_msgs rosgraph_msgs geometry_msgs sensor_msgs)

# pip 中的核心库不在系统默认路径，安装后也需要保留其运行时搜索路径。
set(CMAKE_INSTALL_RPATH "${MUJOCO_PYTHON_ROOT};$ORIGIN")
set_target_properties(sim_sdk sim_runtime sim_hardware mujoco_node
  PROPERTIES INSTALL_RPATH "${MUJOCO_PYTHON_ROOT};$ORIGIN/../../lib;$ORIGIN")
install(TARGETS sim_sdk sim_runtime sim_hardware mujoco_node
  EXPORT sim_controllerTargets
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})

ament_export_targets(sim_controllerTargets HAS_LIBRARY_TARGET)
ament_export_dependencies(hardware_interface pluginlib rclcpp rclcpp_lifecycle)
ament_package(CONFIG_EXTRAS cmake/sim_controller-extras.cmake)
