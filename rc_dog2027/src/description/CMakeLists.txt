cmake_minimum_required(VERSION 3.8)
project(description)

find_package(ament_cmake REQUIRED)
# 部署直接安装已验证的 MJCF，不再引用已经删除的转换脚本或旧构建缓存。
# URDF 与 MJCF 都是包内资源；修改机器人参数时应同步模型并重新验证。
install(
  DIRECTORY launch mjcf urdf meshes config
  DESTINATION share/${PROJECT_NAME}
)

install(
  FILES README.md requirements.txt
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
