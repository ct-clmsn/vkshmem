#
# Copyright (c) 2026 Hidden Layer, LLC (Christopher Taylor)
#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
#
cmake_minimum_required(VERSION 3.20)
project(vkshmem VERSION 0.1.0 LANGUAGES C)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# 1. Locate OpenSHMEM Compiler (oshcc or mpicc with OpenSHMEM support)
find_program(OSHCC NAMES oshcc mpicc)
if(NOT OSHCC)
    message(FATAL_ERROR "Could not find 'oshcc' or OpenSHMEM-enabled compiler. Please ensure OpenSHMEM / Open MPI is loaded in your environment.")
else()
    message(STATUS "Found OpenSHMEM compiler: ${OSHCC}")
endif()

# Override standard C compiler with oshcc for OpenSHMEM integration
set(CMAKE_C_COMPILER ${OSHCC})

# 2. Find Vulkan SDK & glslc
find_package(Vulkan REQUIRED)
find_program(GLSLC NAMES glslc HINTS ${Vulkan_GLSLC_EXECUTABLE})
if(NOT GLSLC)
    message(FATAL_ERROR "Could not find 'glslc' shader compiler. Ensure the Vulkan SDK is installed and in your PATH.")
else()
    message(STATUS "Found glslc: ${GLSLC}")
endif()

find_package(Threads REQUIRED)

# 3. Define Static Library Target (vkshmem)
add_library(vkshmem STATIC
    vkshmem.c
)

set_target_properties(vkshmem PROPERTIES EXPORT_NAME VkShmem)

target_include_directories(vkshmem PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(vkshmem PUBLIC
    Vulkan::Vulkan
    Threads::Threads
)

# Compile GLSL Shaders to SPIR-V
set(SHADER_SRC ${CMAKE_CURRENT_SOURCE_DIR}/vkstream_triad.glsl)
set(SHADER_SPV ${CMAKE_CURRENT_BINARY_DIR}/vkstream_triad.spv) # Or compute shader spv as appropriate

add_custom_command(
    OUTPUT ${SHADER_SPV}
    DEPENDS ${SHADER_SRC}
    COMMAND ${GLSLC} --target-env=vulkan1.3 -fshader-stage=compute -I${CMAKE_CURRENT_SOURCE_DIR} ${SHADER_SRC} -o ${SHADER_SPV}
    COMMENT "Compiling Vulkan compute/GLSL shaders..."
)

add_custom_target(compile_vktriad_shaders ALL DEPENDS ${SHADER_SPV})

add_executable(vktriad_demo
    vkstream_main.c
)

target_link_libraries(vktriad_demo PRIVATE
    vkshmem
)

add_dependencies(vktriad_demo compile_vktriad_shaders)

# 9. Installation rules: library, headers, manpages, pkg-config and CMake files
set(VKSHMEM_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/vkshmem")

install(TARGETS vkshmem
    EXPORT VkShmemTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)
install(EXPORT VkShmemTargets
    FILE VkShmemTargets.cmake
    NAMESPACE VkShmem::
    DESTINATION "${VKSHMEM_INSTALL_CMAKEDIR}"
)

install(FILES
    vkshmem.h
    vkshmem.glsl
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)

install(FILES
    manpages/vkshmem.3
    manpages/vkshmem.glsl.3
    DESTINATION "${CMAKE_INSTALL_MANDIR}/man3"
)

# Prefer vulkan.pc when available; otherwise expose -lvulkan directly.
find_package(PkgConfig QUIET)
if(PKG_CONFIG_FOUND)
    pkg_check_modules(VKSHMEM_PC_VULKAN QUIET vulkan)
endif()
if(VKSHMEM_PC_VULKAN_FOUND)
    set(VKSHMEM_PKGCONFIG_REQUIRES_PRIVATE vulkan)
    set(VKSHMEM_PKGCONFIG_LIBS_PRIVATE "-pthread")
else()
    set(VKSHMEM_PKGCONFIG_REQUIRES_PRIVATE "")
    set(VKSHMEM_PKGCONFIG_LIBS_PRIVATE "-lvulkan -pthread")
endif()
set(VKSHMEM_OSHCC "${OSHCC}")

file(MAKE_DIRECTORY
    "${CMAKE_CURRENT_BINARY_DIR}/pkgconfig"
    "${CMAKE_CURRENT_BINARY_DIR}/cmake"
)
configure_file(
    pkgconfig/vkshmem.pc.in
    "${CMAKE_CURRENT_BINARY_DIR}/pkgconfig/vkshmem.pc"
    @ONLY
)
configure_file(
    pkgconfig/vkshmem-uninstalled.pc.in
    "${CMAKE_CURRENT_BINARY_DIR}/pkgconfig/vkshmem-uninstalled.pc"
    @ONLY
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/pkgconfig/vkshmem.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)

configure_package_config_file(
    cmake/VkShmemConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/cmake/VkShmemConfig.cmake"
    INSTALL_DESTINATION "${VKSHMEM_INSTALL_CMAKEDIR}"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/cmake/VkShmemConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)
install(FILES
    cmake/FindVkShmem.cmake
    cmake/VkShmemShaderTools.cmake
    "${CMAKE_CURRENT_BINARY_DIR}/cmake/VkShmemConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/cmake/VkShmemConfigVersion.cmake"
    DESTINATION "${VKSHMEM_INSTALL_CMAKEDIR}"
)
