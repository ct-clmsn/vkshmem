#
# Copyright (c) 2026 Hidden Layer, LLC (Christopher Taylor)
#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
#

# FindVkShmem.cmake
#
# Locate an installed vkshmem package (or a build tree pointed to by
# VKSHMEM_ROOT / VkShmem_ROOT).
#
# Result variables:
#   VkShmem_FOUND             - true when the header and library were found
#   VkShmem_VERSION           - version reported by pkg-config, if available
#   VkShmem_INCLUDE_DIRS      - directory containing vkshmem.h and vkshmem.glsl
#   VkShmem_LIBRARIES         - library to link against
#   VkShmem_GLSL_INCLUDE_DIR  - directory containing vkshmem.glsl
#   VkShmem_OSHCC             - OpenSHMEM-aware compiler used by the install
#
# Imported target:
#   VkShmem::VkShmem
#
# Note: vkshmem is a static library.  Consumers still need an OpenSHMEM-aware
# compiler (or explicit OpenSHMEM link flags) in addition to the imported
# target.  Use VkShmem_OSHCC as a hint.

find_package(PkgConfig QUIET)
if(PKG_CONFIG_FOUND)
    pkg_check_modules(PC_VKSHMEM QUIET vkshmem)
endif()

set(_vkshmem_hints)
if(VKSHMEM_ROOT)
    list(APPEND _vkshmem_hints "${VKSHMEM_ROOT}")
endif()
if(VkShmem_ROOT)
    list(APPEND _vkshmem_hints "${VkShmem_ROOT}")
endif()
list(APPEND _vkshmem_hints
    ${PC_VKSHMEM_INCLUDEDIR}
    ${PC_VKSHMEM_INCLUDE_DIRS}
    ${PC_VKSHMEM_LIBDIR}
    ${PC_VKSHMEM_LIBRARY_DIRS}
)

find_path(VkShmem_INCLUDE_DIR
    NAMES vkshmem.h
    HINTS ${_vkshmem_hints}
    PATH_SUFFIXES include
)

find_path(VkShmem_GLSL_INCLUDE_DIR
    NAMES vkshmem.glsl
    HINTS ${_vkshmem_hints} ${VkShmem_INCLUDE_DIR}
    PATH_SUFFIXES include
)

find_library(VkShmem_LIBRARY
    NAMES vkshmem
    HINTS ${_vkshmem_hints}
    PATH_SUFFIXES lib lib64
)

find_program(VkShmem_OSHCC
    NAMES oshcc mpicc
    HINTS ${_vkshmem_hints}
    PATH_SUFFIXES bin
)

if(PC_VKSHMEM_VERSION AND NOT VkShmem_VERSION)
    set(VkShmem_VERSION "${PC_VKSHMEM_VERSION}")
endif()

if(NOT VkShmem_VERSION AND VkShmem_INCLUDE_DIR)
    file(STRINGS "${VkShmem_INCLUDE_DIR}/vkshmem.h" _vkshmem_version_line
        REGEX "^#[ \t]*define[ \t]+VKSHMEM_VERSION[ \t]+\"[^\"]+\"")
    if(_vkshmem_version_line)
        string(REGEX REPLACE ".*\"([^\"]+)\".*" "\\1"
            VkShmem_VERSION "${_vkshmem_version_line}")
    endif()
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(VkShmem
    REQUIRED_VARS VkShmem_LIBRARY VkShmem_INCLUDE_DIR
    VERSION_VAR VkShmem_VERSION
)

if(VkShmem_FOUND)
    set(VkShmem_LIBRARIES "${VkShmem_LIBRARY}")
    set(VkShmem_INCLUDE_DIRS "${VkShmem_INCLUDE_DIR}")

    if(NOT VkShmem_GLSL_INCLUDE_DIR)
        message(WARNING
            "vkshmem.glsl was not found; shader-side API helpers will not be "
            "available. Set VkShmem_GLSL_INCLUDE_DIR to the directory containing it.")
    endif()

    # Make the shader compilation helpers available to consumers of the module.
    include("${CMAKE_CURRENT_LIST_DIR}/VkShmemShaderTools.cmake")

    if(NOT TARGET VkShmem::VkShmem)
        add_library(VkShmem::VkShmem UNKNOWN IMPORTED)
        set_target_properties(VkShmem::VkShmem PROPERTIES
            IMPORTED_LOCATION "${VkShmem_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${VkShmem_INCLUDE_DIR}"
        )

        find_package(Vulkan QUIET)
        if(Vulkan_FOUND AND TARGET Vulkan::Vulkan)
            set_property(TARGET VkShmem::VkShmem APPEND PROPERTY
                INTERFACE_LINK_LIBRARIES Vulkan::Vulkan)
        endif()

        find_package(Threads QUIET)
        if(Threads_FOUND AND TARGET Threads::Threads)
            set_property(TARGET VkShmem::VkShmem APPEND PROPERTY
                INTERFACE_LINK_LIBRARIES Threads::Threads)
        endif()
    endif()
endif()

mark_as_advanced(
    VkShmem_INCLUDE_DIR
    VkShmem_LIBRARY
    VkShmem_GLSL_INCLUDE_DIR
    VkShmem_OSHCC
)
