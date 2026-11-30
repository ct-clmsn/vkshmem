/*
 * Copyright (c) 2026 Hidden Layer, LLC (Christopher Taylor)
 *
 * Distributed under the Boost Software License, Version 1.0. (See accompanying
 * file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
 */
#define _GNU_SOURCE
#include "vkshmem.h"
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#ifndef WATERMARK_BATCH_SIZE
//#define WATERMARK_BATCH_SIZE 16u
#define WATERMARK_BATCH_SIZE 32u
#endif

static void* host_vk_heap_ptr = NULL;
static VkBuffer storageBuffer = VK_NULL_HANDLE;
static VkDeviceMemory importedMemory = VK_NULL_HANDLE;
static pthread_t mailbox_thread;
static volatile bool keep_mailbox_running = false;
static VkDevice g_device = VK_NULL_HANDLE;
static VkInstance g_instance = VK_NULL_HANDLE;
static uint32_t g_last_processed_token[MAX_WARPS_PER_DEVICE];
static inline uint32_t host_enqueue(ShmemCommandPacket pkt);

typedef struct {
    VkShmemExtendedHeapHeader* heap;
    int worker_core_id;
} MailboxThreadArgs;

static inline void* vkshmem_data_ptr(uint32_t byte_offset) {
    return (char*)host_vk_heap_ptr + sizeof(VkShmemExtendedHeapHeader) + byte_offset;
}

/* Publish the last fully processed token of every warp so shaders waiting in
 * vkshmem_wait() can observe that the host flushed their queued operations. */
static void publish_all_completions(VkShmemExtendedHeapHeader* heap) {
    for (uint32_t w = 0; w < heap->total_active_warps; w++) {
        atomic_store_explicit(&heap->completed_token[w], g_last_processed_token[w],
                              memory_order_release);
    }
}

static void* extended_mailbox_worker(void* arg) {
    MailboxThreadArgs* args = (MailboxThreadArgs*)arg;
    VkShmemExtendedHeapHeader* heap = args->heap;
    int core_id = args->worker_core_id;

    if (core_id >= 0) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(core_id, &cpuset);
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    }

    free(args);

    bool pending_nbi = false;
    uint32_t coalesced_nbi_ops = 0;

    while (keep_mailbox_running) {
        bool processed_any = false;

        for (uint32_t w = 0; w < heap->total_active_warps; w++) {
            WarpQueue* wq = &heap->warp_queues[w];
            uint32_t head = atomic_load_explicit(&wq->head, memory_order_relaxed);
            uint32_t tail = atomic_load_explicit(&wq->tail, memory_order_acquire);

            while (head != tail) {
                processed_any = true;
                ShmemCommandPacket pkt = wq->packets[head % PER_WARP_QUEUE_CAPACITY];
                void* local_dest = vkshmem_data_ptr(pkt.heap_offset);

                switch (pkt.op_type) {
                    case VKSHMEM_OP_PUT: // PUT (non-blocking scalar via putmem_nbi)
                        shmem_putmem_nbi(local_dest, (const void*)&(pkt.arg_value), sizeof(uint32_t), (int)pkt.target_pe);
                        pending_nbi = true;
                        coalesced_nbi_ops++;
                        break;
                    case VKSHMEM_OP_GET: // GET (non-blocking scalar via getmem_nbi)
                        shmem_getmem_nbi(local_dest, local_dest, sizeof(uint32_t), (int)pkt.target_pe);
                        pending_nbi = true;
                        coalesced_nbi_ops++;
                        break;
                    case VKSHMEM_OP_QUIET: // QUIET (coalesced completion flush for pending NBI ops)
                        if (pending_nbi) {
                            shmem_quiet();
                            pending_nbi = false;
                            coalesced_nbi_ops = 0;
                        }
                        atomic_store_explicit(&heap->completed_token[w], pkt.token,
                                              memory_order_release);
                        break;
                    case VKSHMEM_OP_FENCE: // FENCE (ordering between puts to the same target PE)
                        shmem_fence();
                        break;
                    case VKSHMEM_OP_BARRIER: // BARRIER
                        if (pending_nbi) {
                            shmem_quiet();
                            pending_nbi = false;
                            coalesced_nbi_ops = 0;
                        }
                        shmem_barrier_all();
                        atomic_store_explicit(&heap->completed_token[w], pkt.token,
                                              memory_order_release);
                        break;
                    case VKSHMEM_OP_ATOMIC_ADD:
                        shmem_int_add((int*)local_dest, (int)pkt.arg_value, (int)pkt.target_pe);
                        break;
                    case VKSHMEM_OP_FETCH_ADD:
                        shmem_int_atomic_fetch_add((int*)local_dest, (int)pkt.arg_value, (int)pkt.target_pe);
                        break;
                    case VKSHMEM_OP_COMPARE_SWAP: // CAS
                        shmem_int_atomic_compare_swap((int*)local_dest, (int)pkt.cmp_value, (int)pkt.arg_value, (int)pkt.target_pe);
                        break;
                    case VKSHMEM_OP_PUT_SIGNAL:
                    {
                        uint64_t* sig_dest = (uint64_t*)vkshmem_data_ptr(pkt.sig_offset);
                        shmem_put_signal((uint8_t*)local_dest, (const uint8_t*)&(pkt.arg_value),
                                         (size_t)pkt.sig_offset, sig_dest, pkt.sig_value,
                                         SHMEM_SIGNAL_SET, (int)pkt.target_pe);
                        break;
                    }
                    case VKSHMEM_OP_PUTMEM: // PUTMEM_NBI (Coalesced Bulk Non-Blocking Put)
                    {
                        const void* local_src = vkshmem_data_ptr(pkt.cmp_value);
                        shmem_putmem_nbi(local_dest, local_src, (size_t)pkt.sig_offset, (int)pkt.target_pe);
                        pending_nbi = true;
                        coalesced_nbi_ops++;

                        // Watermark safety net: flush with a single shmem_quiet() every WATERMARK_BATCH_SIZE ops
                        if (coalesced_nbi_ops >= WATERMARK_BATCH_SIZE) {
                            shmem_quiet();
                            pending_nbi = false;
                            coalesced_nbi_ops = 0;
                        }
                        break;
                    }
                    case VKSHMEM_OP_GETMEM: // GETMEM_NBI (Coalesced Bulk Non-Blocking Get)
                    {
                        void* remote_src = vkshmem_data_ptr(pkt.cmp_value);
                        shmem_getmem_nbi(local_dest, remote_src, (size_t)pkt.sig_offset, (int)pkt.target_pe);
                        pending_nbi = true;
                        coalesced_nbi_ops++;

                        if (coalesced_nbi_ops >= WATERMARK_BATCH_SIZE) {
                            shmem_quiet();
                            pending_nbi = false;
                            coalesced_nbi_ops = 0;
                        }
                        break;
                    }
                    case VKSHMEM_OP_COMPLETE: // device-visible completion point
                        // Unlike the coalesced QUIET above, this always flushes:
                        // a shader calling vkshmem_wait() must see real completion.
                        shmem_quiet();
                        pending_nbi = false;
                        coalesced_nbi_ops = 0;
                        atomic_store_explicit(&heap->completed_token[w], pkt.token,
                                              memory_order_release);
                        break;
                }

                g_last_processed_token[w] = pkt.token;
                head++;
                atomic_store_explicit(&wq->head, head, memory_order_release);
                tail = atomic_load_explicit(&wq->tail, memory_order_acquire);
            }
        }

        // When a drain pass finishes with pending NBI ops, coalesce them with one shmem_quiet()
        if (!processed_any) {
            if (pending_nbi) {
                shmem_quiet();
                pending_nbi = false;
                coalesced_nbi_ops = 0;
            }
            publish_all_completions(heap);
            sched_yield();
        }
    }

    if (pending_nbi) {
        shmem_quiet();
    }
    publish_all_completions(heap);
    return NULL;
}

void vkshmem_init(VkPhysicalDevice physicalDevice, VkDevice device, VkInstance instance, size_t userHeapSize, uint32_t activeWarps, int workerCoreId) {
    (void)physicalDevice;
    g_device = device;
    g_instance = instance;
    shmem_init();

    if (activeWarps > MAX_WARPS_PER_DEVICE) {
        activeWarps = MAX_WARPS_PER_DEVICE;
    }

    size_t totalHeapSize = sizeof(VkShmemExtendedHeapHeader) + userHeapSize;
    host_vk_heap_ptr = shmem_malloc(totalHeapSize);

    VkShmemExtendedHeapHeader* heap = (VkShmemExtendedHeapHeader*)host_vk_heap_ptr;
    heap->num_host_pes = shmem_n_pes();
    heap->my_pe = (uint32_t)shmem_my_pe();
    heap->num_vulkan_devices = 1;
    heap->current_vulkan_device_id = 0;
    heap->total_active_warps = activeWarps;
    heap->allocation_count = 0;
    heap->active_epoch = 0;
    heap->completed_epoch = 0;
    heap->watermark_pending_ops = 0;
    memset(heap->allocations, 0, sizeof(heap->allocations));

    for (uint32_t i = 0; i < MAX_WARPS_PER_DEVICE; i++) {
        atomic_init(&heap->warp_queues[i].head, 0);
        atomic_init(&heap->warp_queues[i].tail, 0);
        atomic_init(&heap->completed_token[i], 0);
        g_last_processed_token[i] = 0;
    }

    VkBufferCreateInfo bufferInfo = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = totalHeapSize,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    vkCreateBuffer(device, &bufferInfo, NULL, &storageBuffer);

    VkImportMemoryHostPointerInfoEXT importInfo = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        .pHostPointer = host_vk_heap_ptr
    };

    VkMemoryAllocateInfo allocInfo = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &importInfo,
        .allocationSize = totalHeapSize,
        .memoryTypeIndex = 0
    };

    vkAllocateMemory(device, &allocInfo, NULL, &importedMemory);
    vkBindBufferMemory(device, storageBuffer, importedMemory, 0);

    MailboxThreadArgs* threadArgs = malloc(sizeof(MailboxThreadArgs));
    threadArgs->heap = heap;
    threadArgs->worker_core_id = workerCoreId;

    keep_mailbox_running = true;
    pthread_create(&mailbox_thread, NULL, extended_mailbox_worker, threadArgs);
}

void vkshmem_wait(void) {
    if (!host_vk_heap_ptr) return;

    VkShmemExtendedHeapHeader* heap = (VkShmemExtendedHeapHeader*)host_vk_heap_ptr;
    uint32_t token = host_enqueue((ShmemCommandPacket){VKSHMEM_OP_COMPLETE, 0, 0, 0, 0, 0, 0, 0});

    while ((int32_t)(atomic_load_explicit(&heap->completed_token[0], memory_order_acquire) - token) < 0) {
        sched_yield();
    }
}

void vkshmem_wait_for_drain(void) {
    if (!host_vk_heap_ptr) return;

    VkShmemExtendedHeapHeader* heap = (VkShmemExtendedHeapHeader*)host_vk_heap_ptr;
    bool all_drained = false;

    while (!all_drained) {
        all_drained = true;
        for (uint32_t w = 0; w < heap->total_active_warps; w++) {
            WarpQueue* wq = &heap->warp_queues[w];
            uint32_t head = atomic_load_explicit(&wq->head, memory_order_acquire);
            uint32_t tail = atomic_load_explicit(&wq->tail, memory_order_acquire);

            if (head != tail) {
                all_drained = false;
                break;
            }
        }
        if (!all_drained) {
            sched_yield();
        }
    }
    shmem_quiet();
    publish_all_completions(heap);
}

void vkshmem_finalize(void) {
    vkshmem_wait_for_drain();

    keep_mailbox_running = false;
    pthread_join(mailbox_thread, NULL);

    if (g_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(g_device);
        if (storageBuffer != VK_NULL_HANDLE) vkDestroyBuffer(g_device, storageBuffer, NULL);
        if (importedMemory != VK_NULL_HANDLE) vkFreeMemory(g_device, importedMemory, NULL);
        vkDestroyDevice(g_device, NULL);
    }
    if (g_instance != VK_NULL_HANDLE) {
        vkDestroyInstance(g_instance, NULL);
    }

    if (host_vk_heap_ptr) shmem_free(host_vk_heap_ptr);
    shmem_finalize();
}

VkBuffer vkshmem_get_storage_buffer(void) {
    return storageBuffer;
}

size_t vkshmem_host_malloc(size_t size_bytes) {
    if (!host_vk_heap_ptr) return (size_t)-1;
    VkShmemExtendedHeapHeader* heap = (VkShmemExtendedHeapHeader*)host_vk_heap_ptr;

    if (heap->allocation_count >= MAX_ALLOCATIONS) {
        fprintf(stderr, "Error: vkshmem max allocation limit (%d) reached!\n", MAX_ALLOCATIONS);
        return (size_t)-1;
    }

    size_t aligned_size = (size_bytes + 7) & ~7;
    uint32_t offset = 0;

    if (heap->allocation_count > 0) {
        AllocationEntry* prev = &heap->allocations[heap->allocation_count - 1];
        offset = prev->offset + prev->size;
    }

    size_t entry_idx = heap->allocation_count;
    heap->allocations[entry_idx].offset = offset;
    heap->allocations[entry_idx].size = (uint32_t)aligned_size;
    heap->allocation_count++;

    return entry_idx;
}

void vkshmem_host_free(void) {
    if (!host_vk_heap_ptr) return;
    VkShmemExtendedHeapHeader* heap = (VkShmemExtendedHeapHeader*)host_vk_heap_ptr;
    heap->allocation_count = 0;
    memset(heap->allocations, 0, sizeof(heap->allocations));
}

static inline uint32_t host_enqueue(ShmemCommandPacket pkt) {
    VkShmemExtendedHeapHeader* heap = (VkShmemExtendedHeapHeader*)host_vk_heap_ptr;
    WarpQueue* wq = &heap->warp_queues[0];
    uint32_t tail = atomic_fetch_add(&wq->tail, 1);
    pkt.token = tail;
    wq->packets[tail % PER_WARP_QUEUE_CAPACITY] = pkt;
    return tail;
}

void vkshmem_put(size_t offset, int val, int target_pe) {
    host_enqueue((ShmemCommandPacket){VKSHMEM_OP_PUT, (uint32_t)offset, (uint32_t)target_pe,
                                      (uint32_t)val, 0, 0, 0, 0});
}

void vkshmem_get(size_t offset, int target_pe) {
    host_enqueue((ShmemCommandPacket){VKSHMEM_OP_GET, (uint32_t)offset, (uint32_t)target_pe,
                                      0, 0, 0, 0, 0});
}

void vkshmem_quiet(void) {
    host_enqueue((ShmemCommandPacket){VKSHMEM_OP_QUIET, 0, 0, 0, 0, 0, 0, 0});
}

void vkshmem_fence(void) {
    host_enqueue((ShmemCommandPacket){VKSHMEM_OP_FENCE, 0, 0, 0, 0, 0, 0, 0});
}

void vkshmem_barrier(void) {
    host_enqueue((ShmemCommandPacket){VKSHMEM_OP_BARRIER, 0, 0, 0, 0, 0, 0, 0});
}

void vkshmem_atomic_add(size_t offset, int val, int target_pe) {
    host_enqueue((ShmemCommandPacket){VKSHMEM_OP_ATOMIC_ADD, (uint32_t)offset, (uint32_t)target_pe,
                                      (uint32_t)val, 0, 0, 0, 0});
}

int vkshmem_fetch_add(size_t offset, int val, int target_pe) {
    void* local_dest = vkshmem_data_ptr((uint32_t)offset);
    return shmem_int_atomic_fetch_add((int*)local_dest, val, target_pe);
}

int vkshmem_compare_swap(size_t offset, int cond, int val, int target_pe) {
    void* local_dest = vkshmem_data_ptr((uint32_t)offset);
    return shmem_int_atomic_compare_swap((int*)local_dest, cond, val, target_pe);
}

void vkshmem_put_signal(size_t dest_offset, int val, size_t sig_offset, uint64_t sig_val, int target_pe) {
    host_enqueue((ShmemCommandPacket){VKSHMEM_OP_PUT_SIGNAL, (uint32_t)dest_offset, (uint32_t)target_pe,
                                      (uint32_t)val, 0, (uint32_t)sig_offset, sig_val, 0});
}

void vkshmem_putmem(size_t dest_offset, size_t src_offset, size_t size_bytes, int target_pe) {
    host_enqueue((ShmemCommandPacket){
        .op_type = VKSHMEM_OP_PUTMEM,
        .heap_offset = (uint32_t)dest_offset,
        .target_pe = (uint32_t)target_pe,
        .arg_value = 0,
        .cmp_value = (uint32_t)src_offset,
        .sig_offset = (uint32_t)size_bytes,
        .sig_value = 0UL
    });
}

void vkshmem_getmem(size_t dest_offset, size_t src_offset, size_t size_bytes, int target_pe) {
    host_enqueue((ShmemCommandPacket){
        .op_type = VKSHMEM_OP_GETMEM,
        .heap_offset = (uint32_t)dest_offset,
        .target_pe = (uint32_t)target_pe,
        .arg_value = 0,
        .cmp_value = (uint32_t)src_offset,
        .sig_offset = (uint32_t)size_bytes,
        .sig_value = 0UL
    });
}
