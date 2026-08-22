# Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.19 FATAL_ERROR)

project(CuTeTopsExamples LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(CUTEX_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)

set(CUTE_TOPS_ROOT "" CACHE PATH "TOPS toolkit root, e.g. /opt/tops.")
set(CUTE_TOPS_ARCH "gcu300" CACHE STRING "TOPS target architecture, e.g. gcu200, gcu210, or gcu300.")
set(CUTE_TOPS_EXTRA_COMPILE_OPTIONS "" CACHE STRING "Additional options for the TOPS compiler.")
set(CUTE_TOPS_EXTRA_LINK_OPTIONS "" CACHE STRING "Additional link options for the TOPS compiler.")

add_library(cute_tops_headers INTERFACE)
target_include_directories(cute_tops_headers INTERFACE "${CUTEX_ROOT}/include")

set(CUTE_TOPS_DEVICE_OPTIONS "-arch=${CUTE_TOPS_ARCH}")
set(CUTE_TOPS_LINK_DRIVER_OPTIONS "-arch=${CUTE_TOPS_ARCH}")

if(CUTE_TOPS_ROOT)
  target_include_directories(cute_tops_headers INTERFACE "${CUTE_TOPS_ROOT}/include")
  target_link_directories(cute_tops_headers INTERFACE "${CUTE_TOPS_ROOT}/lib")
endif()

if(CUTE_TOPS_EXTRA_COMPILE_OPTIONS)
  separate_arguments(CUTE_TOPS_EXTRA_COMPILE_OPTIONS_LIST NATIVE_COMMAND "${CUTE_TOPS_EXTRA_COMPILE_OPTIONS}")
  list(APPEND CUTE_TOPS_DEVICE_OPTIONS ${CUTE_TOPS_EXTRA_COMPILE_OPTIONS_LIST})
endif()

set(CUTE_TOPS_LINK_OPTIONS)
if(CUTE_TOPS_EXTRA_LINK_OPTIONS)
  separate_arguments(CUTE_TOPS_EXTRA_LINK_OPTIONS_LIST NATIVE_COMMAND "${CUTE_TOPS_EXTRA_LINK_OPTIONS}")
  list(APPEND CUTE_TOPS_LINK_OPTIONS ${CUTE_TOPS_EXTRA_LINK_OPTIONS_LIST})
endif()

add_executable(cute_tops_sgemm_1 sgemm_1.cpp)
target_link_libraries(cute_tops_sgemm_1 PRIVATE cute_tops_headers tops)
target_compile_options(cute_tops_sgemm_1 PRIVATE ${CUTE_TOPS_DEVICE_OPTIONS})
target_link_options(cute_tops_sgemm_1 PRIVATE ${CUTE_TOPS_LINK_DRIVER_OPTIONS} ${CUTE_TOPS_LINK_OPTIONS})
