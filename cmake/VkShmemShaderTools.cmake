#
# Copyright (c) 2026 Hidden Layer, LLC (Christopher Taylor)
#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
#

# VkShmemShaderTools.cmake
#
# Helper functions for compiling vkshmem GLSL compute shaders to SPIR-V:
#
#   vkshmem_find_glslc(<out-var>)
#   vkshmem_find_shader_include(<out-var>)
#   vkshmem_add_spirv(<target>
#                     SHADER <file>
#                     [OUTPUT <file>]
#                     [STAGE <compute|vertex|fragment|...>]
#                     [TARGET_ENV <vulkan1.2|vulkan1.3|...>]
#                     [INCLUDE_DIRS <dir>...]
#                     [DEPENDS <file>...]
#                     [EXTRA_ARGS <flag>...]
#                     [ALL])
#
# When included from an installed VkShmem package, the directory containing
# vkshmem.glsl is added automatically.

include_guard(GLOBAL)

function(vkshmem_find_glslc out_var)
    if(NOT VKSHMEM_GLSLC_EXECUTABLE)
        find_program(VKSHMEM_GLSLC_EXECUTABLE
            NAMES glslc
            HINTS "${Vulkan_GLSLC_EXECUTABLE}"
        )
        if(VKSHMEM_GLSLC_EXECUTABLE)
            set(VKSHMEM_GLSLC_EXECUTABLE "${VKSHMEM_GLSLC_EXECUTABLE}"
                CACHE FILEPATH "glslc shader compiler for vkshmem shaders" FORCE)
        endif()
    endif()
    set(${out_var} "${VKSHMEM_GLSLC_EXECUTABLE}" PARENT_SCOPE)
endfunction()

function(vkshmem_find_shader_include out_var)
    if(NOT VkShmem_GLSL_INCLUDE_DIR)
        find_path(VkShmem_GLSL_INCLUDE_DIR
            NAMES vkshmem.glsl
            HINTS "${VkShmem_INCLUDE_DIR}" "${VKSHMEM_INCLUDE_DIR}"
            PATH_SUFFIXES include
        )
    endif()
    set(${out_var} "${VkShmem_GLSL_INCLUDE_DIR}" PARENT_SCOPE)
endfunction()

function(_vkshmem_stage_from_extension shader out_var)
    get_filename_component(_ext "${shader}" EXT)
    string(TOLOWER "${_ext}" _ext)
    if(_ext STREQUAL ".vert")
        set(_stage vertex)
    elseif(_ext STREQUAL ".frag")
        set(_stage fragment)
    elseif(_ext STREQUAL ".geom")
        set(_stage geometry)
    elseif(_ext STREQUAL ".tesc")
        set(_stage tesscontrol)
    elseif(_ext STREQUAL ".tese")
        set(_stage tesseval)
    elseif(_ext STREQUAL ".rgen")
        set(_stage raygen)
    elseif(_ext STREQUAL ".rchit")
        set(_stage closesthit)
    elseif(_ext STREQUAL ".rmiss")
        set(_stage miss)
    else()
        set(_stage compute)
    endif()
    set(${out_var} "${_stage}" PARENT_SCOPE)
endfunction()

function(vkshmem_add_spirv target)
    cmake_parse_arguments(PARSE_ARGV 1 SPV
        "ALL"
        "SHADER;OUTPUT;STAGE;TARGET_ENV"
        "INCLUDE_DIRS;DEPENDS;EXTRA_ARGS"
    )

    if(NOT SPV_SHADER)
        message(FATAL_ERROR "vkshmem_add_spirv: SHADER is required")
    endif()
    if(SPV_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR
            "vkshmem_add_spirv: unrecognized arguments: ${SPV_UNPARSED_ARGUMENTS}")
    endif()

    get_filename_component(_shader "${SPV_SHADER}" ABSOLUTE
        BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    if(NOT EXISTS "${_shader}")
        message(FATAL_ERROR "vkshmem_add_spirv: shader not found: ${_shader}")
    endif()

    if(SPV_OUTPUT)
        get_filename_component(_output "${SPV_OUTPUT}" ABSOLUTE
            BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
    else()
        set(_output "${CMAKE_CURRENT_BINARY_DIR}/${target}.spv")
    endif()
    get_filename_component(_output_dir "${_output}" DIRECTORY)
    file(MAKE_DIRECTORY "${_output_dir}")

    if(SPV_STAGE)
        set(_stage "${SPV_STAGE}")
    else()
        _vkshmem_stage_from_extension("${_shader}" _stage)
    endif()

    if(SPV_TARGET_ENV)
        set(_target_env "${SPV_TARGET_ENV}")
    else()
        set(_target_env vulkan1.3)
    endif()

    vkshmem_find_glslc(_glslc)
    if(NOT _glslc)
        message(FATAL_ERROR
            "vkshmem_add_spirv: glslc not found. Install the Vulkan SDK or set "
            "VKSHMEM_GLSLC_EXECUTABLE.")
    endif()

    get_filename_component(_shader_dir "${_shader}" DIRECTORY)
    set(_include_dirs "${_shader_dir}")
    vkshmem_find_shader_include(_vkshmem_include)
    if(_vkshmem_include)
        list(APPEND _include_dirs "${_vkshmem_include}")
    endif()
    foreach(_dir IN LISTS SPV_INCLUDE_DIRS)
        if(_dir)
            list(APPEND _include_dirs "${_dir}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _include_dirs)

    set(_include_args)
    foreach(_dir IN LISTS _include_dirs)
        list(APPEND _include_args "-I${_dir}")
    endforeach()

    set(_all_keyword)
    if(SPV_ALL)
        set(_all_keyword ALL)
    endif()

    add_custom_command(
        OUTPUT "${_output}"
        COMMAND "${_glslc}"
                "--target-env=${_target_env}"
                "-fshader-stage=${_stage}"
                ${_include_args}
                ${SPV_EXTRA_ARGS}
                "${_shader}"
                "-o" "${_output}"
        DEPENDS "${_shader}" ${SPV_DEPENDS}
        COMMENT "Compiling ${_shader} to ${_output}"
        VERBATIM
    )

    add_custom_target(${target} ${_all_keyword} DEPENDS "${_output}")
endfunction()
