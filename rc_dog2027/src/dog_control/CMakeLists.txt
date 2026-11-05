cmake_minimum_required(VERSION 3.16)
project(dog_control)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(controller_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(realtime_tools REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME} "msg/JointCommandArray.msg")
add_library(joint_command_controller SHARED src/joint_command_controller.cpp)
target_include_directories(joint_command_controller PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
ament_target_dependencies(joint_command_controller
  controller_interface pluginlib rclcpp realtime_tools sensor_msgs)
rosidl_get_typesupport_target(command_typesupport ${PROJECT_NAME} rosidl_typesupport_cpp)
target_link_libraries(joint_command_controller "${command_typesupport}")
pluginlib_export_plugin_description_file(controller_interface dog_control_plugins.xml)

install(TARGETS joint_command_controller EXPORT dog_controlTargets
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})

ament_export_targets(dog_controlTargets HAS_LIBRARY_TARGET)
ament_export_dependencies(controller_interface pluginlib rclcpp realtime_tools sensor_msgs
  rosidl_default_runtime)
ament_package()
