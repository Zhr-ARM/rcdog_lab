# 核心库和原生界面必须使用同一个 MuJoCo 版本，不能链接 ROS 自带的 3.4 vendor。
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)
find_package(glfw3 3.3 REQUIRED)
include(FetchContent)

execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c
    "import mujoco,pathlib; assert mujoco.__version__ == '3.13.0', 'MuJoCo 3.13.0 is required'; print(pathlib.Path(mujoco.__file__).parent)"
  RESULT_VARIABLE _mujoco_python_status
  OUTPUT_VARIABLE MUJOCO_PYTHON_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_VARIABLE _mujoco_python_error)
if(NOT _mujoco_python_status EQUAL 0)
  message(FATAL_ERROR "MuJoCo 3.13.0 Python package is required: ${_mujoco_python_error}")
endif()

set(_mujoco_library "${MUJOCO_PYTHON_ROOT}/libmujoco.so.3.13.0")
if(NOT EXISTS "${_mujoco_library}")
  message(FATAL_ERROR "Missing MuJoCo core: ${_mujoco_library}")
endif()
add_library(sim_controller_mujoco SHARED IMPORTED GLOBAL)
set_target_properties(sim_controller_mujoco PROPERTIES
  IMPORTED_LOCATION "${_mujoco_library}"
  INTERFACE_INCLUDE_DIRECTORIES "${MUJOCO_PYTHON_ROOT}/include")

set(MUJOCO_SIMULATE_SOURCE_DIR "" CACHE PATH "Optional local MuJoCo 3.13.0 source tree")
if(NOT MUJOCO_SIMULATE_SOURCE_DIR)
  FetchContent_Declare(rcdog_mujoco_source
    URL https://github.com/google-deepmind/mujoco/archive/refs/tags/3.13.0.tar.gz
    URL_HASH SHA256=28c75bd9445caa35762f29476de4c2578c4440d0259b3882306044aeebbc5c11)
  FetchContent_GetProperties(rcdog_mujoco_source)
  if(NOT rcdog_mujoco_source_POPULATED)
    FetchContent_Populate(rcdog_mujoco_source)
  endif()
  set(MUJOCO_SIMULATE_SOURCE_DIR "${rcdog_mujoco_source_SOURCE_DIR}")
endif()
file(READ "${MUJOCO_SIMULATE_SOURCE_DIR}/include/mujoco/mujoco.h" _mujoco_source_header)
if(NOT _mujoco_source_header MATCHES "#define mjVERSION_HEADER 3013000")
  message(FATAL_ERROR "Native Simulate sources must be MuJoCo 3.13.0")
endif()

# 只构建官方 simulate 界面所需源码；不重复构建或安装 MuJoCo 核心库。
FetchContent_Declare(rcdog_lodepng
  URL https://github.com/lvandeve/lodepng/archive/17d08dd26cac4d63f43af217ebd70318bfb8189c.tar.gz
  URL_HASH SHA256=83d828c5478ffe7bad0e8ed80678ef826206becbd8cf70097b6cc4d29549389b)
FetchContent_GetProperties(rcdog_lodepng)
if(NOT rcdog_lodepng_POPULATED)
  FetchContent_Populate(rcdog_lodepng)
endif()
set(_simulate_dir "${MUJOCO_SIMULATE_SOURCE_DIR}/simulate")
add_library(sim_controller_native_ui STATIC
  "${_simulate_dir}/simulate.cc"
  "${_simulate_dir}/glfw_adapter.cc"
  "${_simulate_dir}/glfw_dispatch.cc"
  "${_simulate_dir}/platform_ui_adapter.cc"
  "${rcdog_lodepng_SOURCE_DIR}/lodepng.cpp")
set_target_properties(sim_controller_native_ui PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(sim_controller_native_ui PUBLIC cxx_std_17)
target_include_directories(sim_controller_native_ui PUBLIC "${_simulate_dir}"
  PRIVATE "${rcdog_lodepng_SOURCE_DIR}")
target_link_libraries(sim_controller_native_ui PUBLIC sim_controller_mujoco glfw Threads::Threads
  ${CMAKE_DL_LIBS})
