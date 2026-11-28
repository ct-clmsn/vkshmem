<!-- Copyright (c) 2026 Hidden Layer, LLC (Christopher Taylor)                      -->
<!--                                                                                -->
<!--   Distributed under the Boost Software License, Version 1.0. (See accompanying -->
<!--   file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)        -->

# [vkshmem](https://github.com/ct-clmsn/vkshmem)

`vkshmem` is an open source, vendor neutral, distributed shared memory runtime for GPUs.
vkshmem treats GPU accelerators, and their respective host CPUs, as unified computing
resources. vkshmem creates a parallel, heterogeneous, GPU and CPU machine from a set, or
cluster, of computers.

vkshmem is designed to let GPUs communicate with local and remote CPUs and GPUs over
shared memory or a network with zero copy and CPU bypass. The current tree implements
the OpenSHMEM/Vulkan host-memory path described below; the dma-buf/RDMA zero-copy path
is a design direction, not shipped code. The network becomes an extension of the memory
system, with the weak memory consistency that implies.

### Developer Notes

OpenSHMEM provides a distributed shared memory communications mechanism built using a
Partitioned Global Address Space (PGAS). OpenSHMEM imposes a symmetric property on the
heap as part of its PGAS specification.

Vulkan is an open standard for 3d graphics processing *and computing*. Vulkan allows users the ability
to implement computing kernels (shaders) using either GLSL (OpenGL shading language) or HLSL (High-Level
shader language). User provided computing kernels are compiled into SPIR-V. At runtime the SPIR-V byte
code is passed to the GPU driver which performs the necessary translation steps into GPU machine
code (Just In Time Compilation). vkshmem currently provides GLSL helpers only; no HLSL
bindings are included.

Vulkan provides low CPU overhead which is great for performance. In addition to lower CPU overhead,
Vulkan grants lower level access to GPU hardware. Vulkan's lower level access to GPU resources
includes mechanisms to directly engage with the GPU memory system.

#### Current implementation

`vkshmem_init()` calls `shmem_init()` and allocates one symmetric heap with `shmalloc()`.
The first bytes of that heap are a control header; the remainder is user-visible shared
memory. The heap is imported into Vulkan with `VK_EXT_external_memory_host`
(`VkImportMemoryHostPointerInfoEXT` using
`VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT`) and bound to a `VkBuffer`
created with `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT`.

Shaders that include `vkshmem.glsl` access the heap at set 0, binding 0. Operations
targeting another PE are written as packets into per-warp ring queues in the header.
A host mailbox worker thread polls those queues and issues the corresponding OpenSHMEM
calls (`shmem_putmem_nbi`, `shmem_getmem_nbi`, `shmem_quiet`, atomics, signals, and
barriers), coalescing non-blocking operations where possible. Host-side wrappers use
the same queue mechanism; `vkshmem_fetch_add()` and `vkshmem_compare_swap()` call
OpenSHMEM directly.

Only one Vulkan device is currently initialized: `num_vulkan_devices` is set to 1,
`current_vulkan_device_id` is set to 0, and the `physicalDevice` argument of
`vkshmem_init()` is unused. There is no automatic CPU/GPU device selection and no
user-space virtual memory manager. All GPU-initiated remote operations are serviced by
the host worker thread.

### Repository layout

* `vkshmem.h`, `vkshmem.c`, `vkshmem.glsl` — host runtime and shader API.
* `manpages/` — `vkshmem.3` (host API) and `vkshmem.glsl.3` (GLSL API).
* `pkgconfig/` — `vkshmem.pc.in` (installed) and `vkshmem-uninstalled.pc.in`
  (build tree).
* `cmake/` — `FindVkShmem.cmake`, `VkShmemConfig.cmake.in`, and
  `VkShmemShaderTools.cmake`.
* Demo programs: `vkstream_main.c` / `vkstream_triad.glsl`,
  CMake builds `vktriad_demo`.

### Building and installing

Build requirements: an OpenSHMEM compiler (`oshcc`, or an Open MPI `mpicc`
with OpenSHMEM support), the Vulkan SDK including `glslc`, and CMake 3.20+.

```sh
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=/your/prefix
cmake --build build
cmake --install build
```

CMake detects `oshcc`/`mpicc` and records the result in the installed pkg-config and
CMake metadata, but the current `CMakeLists.txt` sets `CMAKE_C_COMPILER` after
`project()`. To actually compile the library with the OpenSHMEM wrapper, pass it
explicitly on the first configure:

```sh
cmake -S . -B build \
    -DCMAKE_C_COMPILER=$(command -v oshcc) \
    -DCMAKE_INSTALL_PREFIX=/your/prefix
```

The install tree contains:

* `lib/libvkshmem.a`
* `include/vkshmem.h` and `include/vkshmem.glsl`
* `share/man/man3/vkshmem.3` and `share/man/man3/vkshmem.glsl.3`
* `lib/pkgconfig/vkshmem.pc`
* `lib/cmake/vkshmem/` (`VkShmemConfig.cmake`, `VkShmemConfigVersion.cmake`,
  `VkShmemTargets.cmake`, `FindVkShmem.cmake`, `VkShmemShaderTools.cmake`)

### Integration

With an installed package and pkg-config:

```sh
pkg-config --cflags --libs --static vkshmem
oshcc app.c $(pkg-config --cflags --libs --static vkshmem) -o app
man 3 vkshmem          # host API
man 3 vkshmem.glsl     # GLSL API
```

To use the build tree without installing, point `PKG_CONFIG_PATH` at its
`pkgconfig` directory and use the uninstalled name:

```sh
PKG_CONFIG_PATH=build/pkgconfig \
    pkg-config --cflags --libs --static vkshmem-uninstalled
```

With CMake, config mode (add the install prefix to `CMAKE_PREFIX_PATH`):

```cmake
list(APPEND CMAKE_PREFIX_PATH "/your/prefix")
find_package(VkShmem CONFIG REQUIRED)
target_link_libraries(app PRIVATE VkShmem::VkShmem)

# vkshmem_add_spirv() is loaded by find_package via VkShmemShaderTools.cmake.
vkshmem_add_spirv(my_shader ALL SHADER my_shader.comp STAGE compute)
```

Or module mode (for a non-standard prefix):

```cmake
list(APPEND CMAKE_MODULE_PATH "/your/prefix/lib/cmake/vkshmem")
set(VkShmem_ROOT "/your/prefix")
find_package(VkShmem MODULE REQUIRED)
target_link_libraries(app PRIVATE VkShmem::VkShmem)
```

Because `libvkshmem.a` is static, applications must still be linked with an
OpenSHMEM-aware compiler such as `oshcc`. pkg-config exposes the compiler detected at
build time as `pkg-config --variable=oshcc vkshmem`. In CMake, `VkShmem_OSHCC` is
available in both config and module mode; `VKSHMEM_OSHCC` is an additional alias
provided by config mode. Both modes expose `VkShmem_GLSL_INCLUDE_DIR`, the directory
containing `vkshmem.glsl`.

Shaders that include `vkshmem.glsl` need a GLSL version supporting 64-bit integers,
for example:

```glsl
#version 460
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#include "vkshmem.glsl"
```

### License

* [Boost](https://www.boost.org/users/license.html) Version 1.0 (2022-)

### Author

Christopher Taylor, Hidden Layer, LLC (copyright 2026)

### Special Thanks

* The OpenSHMEM developers and committee
* The Khronos Group for Vulkan

### Dependencies

* [OpenSHMEM](https://github.com/open-mpi/ompi)
* [Vulkan](https://www.vulkan.org) and `glslc` (Vulkan SDK)
* [GLSL](https://wikis.khronos.org/opengl/OpenGL_Shading_Language) (shader API; no HLSL bindings)
* CMake 3.20+ (build and install integration)
* pkg-config (optional, for `vkshmem.pc`)
