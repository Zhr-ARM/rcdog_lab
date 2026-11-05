cmake_minimum_required(VERSION 3.16)
project(rcdog_sim2sim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)

# build_native.py obtains these from the selected Python environment and the
# verified source cache. No machine-specific /opt or global installation paths.
foreach(required MUJOCO_INCLUDE_DIR MUJOCO_LIBRARY ONNXRUNTIME_LIBRARY GLFW_LIBRARY VENDORED_SOURCE_DIR)
  if(NOT DEFINED ${required})
    message(FATAL_ERROR "${required} is required; configure with build_native.py")
  endif()
endforeach()

add_library(mujoco SHARED IMPORTED)
set_target_properties(mujoco PROPERTIES IMPORTED_LOCATION "${MUJOCO_LIBRARY}")
add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}")
add_library(glfw SHARED IMPORTED)
set_target_properties(glfw PROPERTIES IMPORTED_LOCATION "${GLFW_LIBRARY}")

# Official MuJoCo Simulate, including both native sidebars and their callbacks.
# We deliberately build only this small frontend, rather than the physics engine.
add_library(mujoco_simulate STATIC
  "${VENDORED_SOURCE_DIR}/simulate/simulate.cc"
  "${VENDORED_SOURCE_DIR}/simulate/glfw_adapter.cc"
  "${VENDORED_SOURCE_DIR}/simulate/glfw_dispatch.cc"
  "${VENDORED_SOURCE_DIR}/simulate/platform_ui_adapter.cc"
  "${VENDORED_SOURCE_DIR}/lodepng/lodepng.cpp"
)
target_compile_definitions(mujoco_simulate PUBLIC GLFW_INCLUDE_NONE)
target_include_directories(mujoco_simulate SYSTEM PUBLIC
  "${MUJOCO_INCLUDE_DIR}"
  "${VENDORED_SOURCE_DIR}/include"
  "${VENDORED_SOURCE_DIR}/simulate"
  "${VENDORED_SOURCE_DIR}/lodepng"
)
target_link_libraries(mujoco_simulate PUBLIC mujoco glfw Threads::Threads ${CMAKE_DL_LIBS})

add_executable(rcdog_sim2sim src/main.cpp)
target_link_libraries(rcdog_sim2sim PRIVATE mujoco_simulate onnxruntime)
target_compile_options(rcdog_sim2sim PRIVATE -Wall -Wextra -Wpedantic)
get_filename_component(RUNTIME_LIBRARY_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
set_target_properties(rcdog_sim2sim PROPERTIES BUILD_RPATH "${RUNTIME_LIBRARY_DIR}")
