cmake_minimum_required(VERSION 3.16)
project(dog_real_control)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(description REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)

add_library(dog_real_control_plugins SHARED
  src/j60_protocol.cpp
  src/j60_can_bus.cpp
  src/j60_system.cpp
  src/wit_imu_sensor.cpp)
target_include_directories(dog_real_control_plugins PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
ament_target_dependencies(dog_real_control_plugins
  description hardware_interface pluginlib rclcpp rclcpp_lifecycle)
target_compile_options(dog_real_control_plugins PRIVATE -Wall -Wextra -Wpedantic)

pluginlib_export_plugin_description_file(hardware_interface dog_real_control_plugins.xml)

install(TARGETS dog_real_control_plugins
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

ament_package()
