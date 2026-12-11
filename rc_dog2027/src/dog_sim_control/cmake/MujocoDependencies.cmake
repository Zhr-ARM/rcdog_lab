find_package(Threads REQUIRED)
find_package(glfw3 3.3 REQUIRED)

set(MUJOCO_VENDOR_ROOT "/opt/ros/humble/opt/mujoco_vendor" CACHE PATH
  "Optional pre-installed MuJoCo vendor prefix")

if(MUJOCO_VENDOR_ROOT AND EXISTS "${MUJOCO_VENDOR_ROOT}/include/mujoco/mujoco.h")
  find_library(_mujoco_library NAMES mujoco PATHS "${MUJOCO_VENDOR_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  set(MUJOCO_PYTHON_ROOT "${MUJOCO_VENDOR_ROOT}/lib")
  add_library(dog_sim_mujoco SHARED IMPORTED GLOBAL)
  set_target_properties(dog_sim_mujoco PROPERTIES
    IMPORTED_LOCATION "${_mujoco_library}"
    INTERFACE_INCLUDE_DIRECTORIES "${MUJOCO_VENDOR_ROOT}/include")
  find_library(_lodepng_library NAMES lodepng PATHS "${MUJOCO_VENDOR_ROOT}/lib" NO_DEFAULT_PATH)
  set(_simulate_dir "${MUJOCO_VENDOR_ROOT}/simulate")
  add_library(dog_sim_native_ui STATIC
    "${_simulate_dir}/simulate.cc"
    "${_simulate_dir}/glfw_adapter.cc"
    "${_simulate_dir}/glfw_dispatch.cc"
    "${_simulate_dir}/platform_ui_adapter.cc")
  set_target_properties(dog_sim_native_ui PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_features(dog_sim_native_ui PUBLIC cxx_std_17)
  target_include_directories(dog_sim_native_ui PUBLIC
    "${MUJOCO_VENDOR_ROOT}/include/simulate" "${_simulate_dir}"
    PRIVATE "${MUJOCO_VENDOR_ROOT}/include")
  target_link_libraries(dog_sim_native_ui PUBLIC dog_sim_mujoco glfw Threads::Threads ${CMAKE_DL_LIBS})
  if(_lodepng_library)
    target_link_libraries(dog_sim_native_ui PRIVATE "${_lodepng_library}")
  endif()
else()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  include(FetchContent)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
      "import mujoco,pathlib; assert mujoco.__version__ == '3.13.0', 'MuJoCo 3.13.0 required'; print(pathlib.Path(mujoco.__file__).parent)"
    RESULT_VARIABLE _mj_status
    OUTPUT_VARIABLE MUJOCO_PYTHON_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE _mj_err)
  if(NOT _mj_status EQUAL 0)
    message(FATAL_ERROR "MuJoCo 3.13.0 Python package is required: ${_mj_err}")
  endif()
  add_library(dog_sim_mujoco SHARED IMPORTED GLOBAL)
  set_target_properties(dog_sim_mujoco PROPERTIES
    IMPORTED_LOCATION "${MUJOCO_PYTHON_ROOT}/libmujoco.so.3.13.0"
    INTERFACE_INCLUDE_DIRECTORIES "${MUJOCO_PYTHON_ROOT}/include")

  set(MUJOCO_SIMULATE_SOURCE_DIR "" CACHE PATH "Optional local MuJoCo 3.13.0 source tree")
  if(NOT MUJOCO_SIMULATE_SOURCE_DIR AND EXISTS "$ENV{HOME}/deps/mujoco-3.13.0/simulate")
    set(MUJOCO_SIMULATE_SOURCE_DIR "$ENV{HOME}/deps/mujoco-3.13.0")
  endif()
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

  if(NOT FETCHCONTENT_SOURCE_DIR_RCDOG_LODEPNG AND EXISTS "$ENV{HOME}/deps/lodepng/lodepng.cpp")
    set(rcdog_lodepng_SOURCE_DIR "$ENV{HOME}/deps/lodepng")
  else()
    FetchContent_Declare(rcdog_lodepng
      URL https://github.com/lvandeve/lodepng/archive/17d08dd26cac4d63f43af217ebd70318bfb8189c.tar.gz
      URL_HASH SHA256=83d828c5478ffe7bad0e8ed80678ef826206becbd8cf70097b6cc4d29549389b)
    FetchContent_GetProperties(rcdog_lodepng)
    if(NOT rcdog_lodepng_POPULATED)
      FetchContent_Populate(rcdog_lodepng)
    endif()
  endif()

  set(_simulate_dir "${MUJOCO_SIMULATE_SOURCE_DIR}/simulate")
  add_library(dog_sim_native_ui STATIC
    "${_simulate_dir}/simulate.cc"
    "${_simulate_dir}/glfw_adapter.cc"
    "${_simulate_dir}/glfw_dispatch.cc"
    "${_simulate_dir}/platform_ui_adapter.cc"
    "${rcdog_lodepng_SOURCE_DIR}/lodepng.cpp")
  set_target_properties(dog_sim_native_ui PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_features(dog_sim_native_ui PUBLIC cxx_std_17)
  target_include_directories(dog_sim_native_ui SYSTEM PUBLIC "${_simulate_dir}"
    PRIVATE "${rcdog_lodepng_SOURCE_DIR}")
  target_link_libraries(dog_sim_native_ui PUBLIC dog_sim_mujoco glfw Threads::Threads ${CMAKE_DL_LIBS})
endif()
