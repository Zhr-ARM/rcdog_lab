cmake_minimum_required(VERSION 3.16)
project(dog_motion)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(controller_interface REQUIRED)
find_package(description REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(std_msgs REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(OpenSSL REQUIRED)
include(cmake/OnnxRuntimeDependencies.cmake)

add_library(dog_motion_plugin SHARED
  src/stand_controller.cpp
  src/leg_kinematics.cpp
  src/kinematic_controller.cpp
  src/policy_runtime.cpp
  src/observation_builder.cpp
  src/rl_controller.cpp
  src/motion_controller.cpp)
target_include_directories(dog_motion_plugin PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(dog_motion_plugin
  dog_motion_onnxruntime yaml-cpp OpenSSL::Crypto)
ament_target_dependencies(dog_motion_plugin
  controller_interface description geometry_msgs hardware_interface
  pluginlib rclcpp rclcpp_lifecycle std_msgs)
target_compile_options(dog_motion_plugin PRIVATE -Wall -Wextra -Wpedantic)

set_target_properties(dog_motion_plugin PROPERTIES
  BUILD_RPATH "${DOG_MOTION_ORT_LIB_DIR}"
  INSTALL_RPATH "${DOG_MOTION_ORT_LIB_DIR};$ORIGIN/${PROJECT_NAME}/runtime;$ORIGIN")

pluginlib_export_plugin_description_file(controller_interface dog_motion_plugins.xml)

install(TARGETS dog_motion_plugin
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(FILES "${DOG_MOTION_ORT_LIBRARY}" DESTINATION lib/${PROJECT_NAME}/runtime)
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config launch models DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  enable_testing()
  add_executable(test_rl_command_limiter test/test_rl_command_limiter.cpp)
  target_include_directories(test_rl_command_limiter PRIVATE include)
  ament_target_dependencies(test_rl_command_limiter description)
  add_test(NAME rl_command_limiter COMMAND test_rl_command_limiter)
endif()

ament_package()
