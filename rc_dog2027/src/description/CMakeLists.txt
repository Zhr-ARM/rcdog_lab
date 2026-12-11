cmake_minimum_required(VERSION 3.16)
project(description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch mjcf urdf meshes DESTINATION share/${PROJECT_NAME})

ament_export_include_directories(include)
ament_package()
