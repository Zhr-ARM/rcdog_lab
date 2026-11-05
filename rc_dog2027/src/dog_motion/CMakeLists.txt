cmake_minimum_required(VERSION 3.16)
project(dog_motion)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(ament_cmake REQUIRED)
find_package(dog_control REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(OpenSSL REQUIRED)
include(cmake/OnnxRuntimeDependencies.cmake)

add_library(dog_motion_core STATIC
  src/stand_controller.cpp src/observation_builder.cpp src/depth_preprocessor.cpp
  src/policy_runtime.cpp src/rl_controller.cpp)
target_include_directories(dog_motion_core PUBLIC include)
target_link_libraries(dog_motion_core PUBLIC dog_motion_onnxruntime yaml-cpp OpenSSL::Crypto)
target_compile_options(dog_motion_core PRIVATE -Wall -Wextra -Wpedantic)
add_executable(motion_node src/motion_node.cpp)
ament_target_dependencies(motion_node dog_control rclcpp sensor_msgs geometry_msgs)
target_link_libraries(motion_node dog_motion_core)
target_compile_options(motion_node PRIVATE -Wall -Wextra -Wpedantic)
# 安装后从本包的私有 runtime 目录加载，脱离开发机上的 Python wheel 路径。
set_target_properties(motion_node PROPERTIES
  BUILD_RPATH "${DOG_MOTION_ORT_LIB_DIR}"
  INSTALL_RPATH "$ORIGIN/runtime")
install(TARGETS motion_node DESTINATION lib/${PROJECT_NAME})
install(FILES "${DOG_MOTION_ORT_LIBRARY}" DESTINATION lib/${PROJECT_NAME}/runtime)
install(DIRECTORY config launch models DESTINATION share/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})
ament_package()
