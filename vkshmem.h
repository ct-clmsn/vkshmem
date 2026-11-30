/*
 * Copyright (c) 2026 Hidden Layer, LLC (Christopher Taylor)
 *
 * Distributed under the Boost Software License, Version 1.0. (See accompanying
 * file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
 */
#ifndef VKSHMEM_H
#define VKSHMEM_H

#include <shmem.h>
#include <vulkan/vulkan.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

/* Keep in sync with the project() version in CMakeLists.txt. */
#define VKSHMEM_VERSION "0.1.0"

#define MAX_WARPS_PER_DEVICE 32
#define PER_WARP_QUEUE_CAPACITY 64
#define MAX_ALLOCATIONS 64

/* Host worker opcodes.  Keep in sync with vkshmem.glsl. */
#define VKSHMEM_OP_PUT          1u
#define VKSHMEM_OP_GET          2u
#define VKSHMEM_OP_QUIET        3u
#define VKSHMEM_OP_FENCE        4u
#define VKSHMEM_OP_BARRIER      5u
#define VKSHMEM_OP_ATOMIC_ADD   6u
#define VKSHMEM_OP_FETCH_ADD    7u
#define VKSHMEM_OP_COMPARE_SWAP 8u
#define VKSHMEM_OP_PUT_SIGNAL   9u
#define VKSHMEM_OP_PUTMEM       10u
#define VKSHMEM_OP_GETMEM       11u
#define VKSHMEM_OP_COMPLETE     12u  /* unconditional quiet + publish completion token */

typedef struct {
    uint32_t op_type;
    uint32_t heap_offset;
    uint32_t target_pe;
    uint32_t arg_value;
    uint32_t cmp_value;
    uint32_t sig_offset;
    uint64_t sig_value;
    uint32_t token;             /* per-warp sequence number for completion waits */
} ShmemCommandPacket;

typedef struct {
    _Atomic uint32_t head;
    _Atomic uint32_t tail;
    ShmemCommandPacket packets[PER_WARP_QUEUE_CAPACITY];
} WarpQueue;

typedef struct {
    uint32_t offset;
    uint32_t size;
} AllocationEntry;

/* This layout must match the VkShmemExtendedHeap block in vkshmem.glsl. */
typedef struct {
    uint32_t num_vulkan_devices;
    uint32_t current_vulkan_device_id;  /* GPU device index within this PE */
    uint32_t num_host_pes;
    uint32_t my_pe;                     /* OpenSHMEM PE rank of this process */
    uint32_t total_active_warps;
    uint32_t allocation_count;
    uint32_t active_epoch;
    uint32_t completed_epoch;
    uint32_t watermark_pending_ops;
    AllocationEntry allocations[MAX_ALLOCATIONS];
    WarpQueue warp_queues[MAX_WARPS_PER_DEVICE];
    _Atomic uint32_t completed_token[MAX_WARPS_PER_DEVICE]; /* last fully completed packet token per warp */
    // User symmetric heap data begins immediately after this header struct
} VkShmemExtendedHeapHeader;

// Lifecycle Functions
void vkshmem_init(VkPhysicalDevice physicalDevice, VkDevice device, VkInstance instance, size_t userHeapSize, uint32_t activeWarps, int workerCoreId);
void vkshmem_wait(void);
void vkshmem_wait_for_drain(void);
void vkshmem_finalize(void);
VkBuffer vkshmem_get_storage_buffer(void);

// Host-Side Allocation & Reset API
size_t vkshmem_host_malloc(size_t size_bytes);
void vkshmem_host_free(void);

// Host-Side Wrappers
void vkshmem_put(size_t offset, int val, int target_pe);
void vkshmem_get(size_t offset, int target_pe);
void vkshmem_quiet(void);
void vkshmem_fence(void);
void vkshmem_barrier(void);
void vkshmem_atomic_add(size_t offset, int val, int target_pe);
int vkshmem_fetch_add(size_t offset, int val, int target_pe);
int vkshmem_compare_swap(size_t offset, int cond, int val, int target_pe);
void vkshmem_put_signal(size_t dest_offset, int val, size_t sig_offset, uint64_t sig_val, int target_pe);
void vkshmem_putmem(size_t dest_offset, size_t src_offset, size_t size_bytes, int target_pe);
void vkshmem_getmem(size_t dest_offset, size_t src_offset, size_t size_bytes, int target_pe);

#endif // VKSHMEM_H
