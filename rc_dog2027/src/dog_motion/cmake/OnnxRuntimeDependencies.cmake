set(ONNXRUNTIME_ROOT "" CACHE PATH "Optional ONNX Runtime C++ SDK root")
set(DOG_MOTION_ORT_VERSION "1.23.2")

if(ONNXRUNTIME_ROOT)
  find_path(DOG_MOTION_ORT_INCLUDE onnxruntime_cxx_api.h
    PATHS "${ONNXRUNTIME_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
  find_library(DOG_MOTION_ORT_LIBRARY NAMES onnxruntime
    PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
else()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import importlib.metadata as m; from pathlib import Path; d=m.distribution('onnxruntime'); print(d.version); print(next((Path(d.locate_file('onnxruntime'))/'capi').glob('libonnxruntime.so.*')))"
    OUTPUT_VARIABLE _ort_probe OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _ort_res
    ERROR_VARIABLE _ort_err)
  if(NOT _ort_res EQUAL 0)
    message(FATAL_ERROR "Requires onnxruntime==${DOG_MOTION_ORT_VERSION} or -DONNXRUNTIME_ROOT=...: ${_ort_err}")
  endif()
  string(REPLACE "\n" ";" _ort_parts "${_ort_probe}")
  list(GET _ort_parts 0 _ort_ver)
  list(GET _ort_parts 1 DOG_MOTION_ORT_LIBRARY)
  if(NOT _ort_ver STREQUAL DOG_MOTION_ORT_VERSION)
    message(FATAL_ERROR "onnxruntime wheel must be ${DOG_MOTION_ORT_VERSION}, got ${_ort_ver}")
  endif()

  if(EXISTS "$ENV{HOME}/deps/onnxruntime-${DOG_MOTION_ORT_VERSION}/include/onnxruntime_cxx_api.h")
    set(DOG_MOTION_ORT_INCLUDE "$ENV{HOME}/deps/onnxruntime-${DOG_MOTION_ORT_VERSION}/include")
  else()
    set(DOG_MOTION_ORT_INCLUDE "${CMAKE_CURRENT_BINARY_DIR}/onnxruntime/include")
    file(MAKE_DIRECTORY "${DOG_MOTION_ORT_INCLUDE}")
    set(_ort_headers
      onnxruntime_c_api.h onnxruntime_ep_c_api.h onnxruntime_cxx_api.h
      onnxruntime_cxx_inline.h onnxruntime_float16.h)
    set(_ort_hashes
      71125e66180a991d65c9bdbad4aa20daaa1f7a48c7a5c0fa5f18f250ac839a02
      b92778f50c36ecdf53d0344e0129a78b306afed653f81bba8a9597e3e6e9546f
      08ae3698d11d90590a0a777ad97e58172b8735fcbe27edcc8a7b94aa018e5de9
      226f883503ade7299f9474018a070dc94091c1541bcc6d419599eea0c2ee578e
      6c4db3d1954b266c4febe413351af86cac922e3448538e7e452e51d646e56a4a)
    foreach(_i RANGE 0 4)
      list(GET _ort_headers ${_i} _hdr)
      list(GET _ort_hashes ${_i} _hash)
      set(_dst "${DOG_MOTION_ORT_INCLUDE}/${_hdr}")
      set(_cur "")
      if(EXISTS "${_dst}")
        file(SHA256 "${_dst}" _cur)
      endif()
      if(NOT _cur STREQUAL _hash)
        file(DOWNLOAD
          "https://raw.githubusercontent.com/microsoft/onnxruntime/v${DOG_MOTION_ORT_VERSION}/include/onnxruntime/core/session/${_hdr}"
          "${_dst}" EXPECTED_HASH "SHA256=${_hash}" TLS_VERIFY ON TIMEOUT 60)
      endif()
    endforeach()
  endif()
endif()

file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/runtime")
configure_file("${DOG_MOTION_ORT_LIBRARY}" "${CMAKE_CURRENT_BINARY_DIR}/runtime/libonnxruntime.so.1" COPYONLY)
set(DOG_MOTION_ORT_LIBRARY "${CMAKE_CURRENT_BINARY_DIR}/runtime/libonnxruntime.so.1")
add_library(dog_motion_onnxruntime SHARED IMPORTED)
set_target_properties(dog_motion_onnxruntime PROPERTIES
  IMPORTED_LOCATION "${DOG_MOTION_ORT_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${DOG_MOTION_ORT_INCLUDE}")
get_filename_component(DOG_MOTION_ORT_LIB_DIR "${DOG_MOTION_ORT_LIBRARY}" DIRECTORY)
