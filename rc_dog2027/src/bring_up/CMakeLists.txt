cmake_minimum_required(VERSION 3.8)
project(bring_up LANGUAGES NONE)

find_package(ament_cmake REQUIRED)

# 这里只安装总入口；功能包自行安装各自的 launch 和配置。
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})

ament_package()
