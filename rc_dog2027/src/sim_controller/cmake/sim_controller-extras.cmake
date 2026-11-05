# 为 find_package(sim_controller) 的使用方定位同版本 MuJoCo 核心库。
if(NOT TARGET sim_controller_mujoco)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import mujoco,pathlib; assert mujoco.__version__ == '3.13.0'; print(pathlib.Path(mujoco.__file__).parent)"
    OUTPUT_VARIABLE _sim_mujoco_root OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
  add_library(sim_controller_mujoco SHARED IMPORTED)
  set_target_properties(sim_controller_mujoco PROPERTIES
    IMPORTED_LOCATION "${_sim_mujoco_root}/libmujoco.so.3.13.0"
    INTERFACE_INCLUDE_DIRECTORIES "${_sim_mujoco_root}/include")
endif()
