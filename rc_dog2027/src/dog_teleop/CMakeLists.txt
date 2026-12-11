cmake_minimum_required(VERSION 3.16)
project(dog_teleop)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

add_executable(dog_teleop_node src/dog_teleop_node.cpp)
ament_target_dependencies(dog_teleop_node geometry_msgs rclcpp sensor_msgs std_msgs)
target_compile_options(dog_teleop_node PRIVATE -Wall -Wextra -Wpedantic)

install(TARGETS dog_teleop_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

ament_package()
