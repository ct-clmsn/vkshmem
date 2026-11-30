/*
 * Copyright (c) 2026 Hidden Layer, LLC (Christopher Taylor)
 *
 * Distributed under the Boost Software License, Version 1.0. (See accompanying
 * file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdbool.h>
#include <errno.h>
#include <limits.h>
#include <unistd.h>
#include <time.h>
#include <shmem.h>
#include <vulkan/vulkan.h>

#include "vkshmem.h"

// 1M elements per vector (A, B, C) => 3 * 4 MB = 12 MB per PE
#define ELEMENTS_PER_VEC (1024 * 1024)
#define TRIAD_SCALAR 3u
#define DEFAULT_STREAM_ITERS 16u
#define TOTAL_HEAP_SIZE (64 * 1024 * 1024)
#define NUM_WORKGROUPS 64

typedef enum {
    BARRIER_MODE_PER_ITER = 0,
    BARRIER_MODE_END_OF_SWEEP,
    BARRIER_MODE_COMPARE
} BarrierMode;

typedef struct {
    uint32_t elements_per_vec;
    uint32_t scalar;
    uint32_t target_pe;
    uint32_t my_pe;
} TriadPushConstants;

typedef struct {
    bool verify_enabled;
    bool show_help;
    int worker_core;
    uint32_t iters;
    BarrierMode barrier_mode;
} BenchmarkOptions;

typedef struct {
    double fence_us;
    double drain_us;
    double bar_us;
    double total_us;
    double bw_gbps;
} StreamTimingResult;

static double elapsed_sec(const struct timespec* a, const struct timespec* b) {
    return (double)(b->tv_sec - a->tv_sec) + (double)(b->tv_nsec - a->tv_nsec) * 1e-9;
}

#define FIBONACCI_CONSTANT 0x9E3779B9u

static uint32_t init_b_val(uint32_t pe, uint32_t idx) {
    return (pe * 131u) + (idx * FIBONACCI_CONSTANT) + 1u;
}

#define MURMUR_CONSTANT 0x85EBCA6Bu

static uint32_t init_c_val(uint32_t pe, uint32_t idx) {
    return (pe * 257u) + (idx * MURMUR_CONSTANT) + 7u;
}

static uint32_t expected_triad_val(uint32_t pe, uint32_t scalar, uint32_t idx) {
    return init_b_val(pe, idx) + (scalar * init_c_val(pe, idx));
}

static const char* barrier_mode_name(BarrierMode mode) {
    switch (mode) {
        case BARRIER_MODE_PER_ITER:     return "per-iter";
        case BARRIER_MODE_END_OF_SWEEP: return "end-of-sweep";
        case BARRIER_MODE_COMPARE:       return "compare";
        default:                        return "per-iter";
    }
}

static void print_usage(const char* prog) {
    printf("Usage: %s [--verify | --no-verify] [--worker-core <id|-1>] [--iters <n>] [--barrier-mode <per-iter|end-of-sweep|compare>]\n", prog);
}

static bool parse_int_arg(const char* s, int* out) {
    if (!s || *s == '\0') return false;
    errno = 0;
    char* end = NULL;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < INT_MIN || v > INT_MAX) return false;
    *out = (int)v;
    return true;
}

static bool parse_uint_arg(const char* s, uint32_t* out) {
    if (!s || *s == '\0') return false;
    errno = 0;
    char* end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v == 0ULL || v > UINT32_MAX) return false;
    *out = (uint32_t)v;
    return true;
}

static bool parse_barrier_mode(const char* s, BarrierMode* out) {
    if (!s) return false;
    if (strcmp(s, "per-iter") == 0) {
        *out = BARRIER_MODE_PER_ITER;
        return true;
    }
    if (strcmp(s, "end-of-sweep") == 0) {
        *out = BARRIER_MODE_END_OF_SWEEP;
        return true;
    }
    if (strcmp(s, "compare") == 0) {
        *out = BARRIER_MODE_COMPARE;
        return true;
    }
    return false;
}

static bool parse_args(int argc, char** argv, BenchmarkOptions* opts) {
    opts->verify_enabled = false;
    opts->show_help = false;
    opts->worker_core = -1;
    opts->iters = DEFAULT_STREAM_ITERS;
    opts->barrier_mode = BARRIER_MODE_PER_ITER;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--verify") == 0) {
            opts->verify_enabled = true;
        } else if (strcmp(argv[i], "--no-verify") == 0) {
            opts->verify_enabled = false;
        } else if (strcmp(argv[i], "--worker-core") == 0) {
            if (i + 1 >= argc || !parse_int_arg(argv[++i], &opts->worker_core)) {
                fprintf(stderr, "Error: Invalid --worker-core value.\n");
                return false;
            }
        } else if (strncmp(argv[i], "--worker-core=", 14) == 0) {
            if (!parse_int_arg(argv[i] + 14, &opts->worker_core)) {
                fprintf(stderr, "Error: Invalid --worker-core value.\n");
                return false;
            }
        } else if (strcmp(argv[i], "--iters") == 0) {
            if (i + 1 >= argc || !parse_uint_arg(argv[++i], &opts->iters)) {
                fprintf(stderr, "Error: Invalid --iters value.\n");
                return false;
            }
        } else if (strncmp(argv[i], "--iters=", 8) == 0) {
            if (!parse_uint_arg(argv[i] + 8, &opts->iters)) {
                fprintf(stderr, "Error: Invalid --iters value.\n");
                return false;
            }
        } else if (strcmp(argv[i], "--barrier-mode") == 0) {
            if (i + 1 >= argc || !parse_barrier_mode(argv[++i], &opts->barrier_mode)) {
                fprintf(stderr, "Error: Invalid --barrier-mode value (expected per-iter, end-of-sweep, or compare).\n");
                return false;
            }
        } else if (strncmp(argv[i], "--barrier-mode=", 15) == 0) {
            if (!parse_barrier_mode(argv[i] + 15, &opts->barrier_mode)) {
                fprintf(stderr, "Error: Invalid --barrier-mode value (expected per-iter, end-of-sweep, or compare).\n");
                return false;
            }
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            opts->show_help = true;
            return true;
        } else {
            fprintf(stderr, "Error: Unknown argument '%s'\n", argv[i]);
            return false;
        }
    }

    long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    if (opts->worker_core < -1 || (nprocs > 0 && opts->worker_core >= nprocs)) {
        fprintf(stderr, "Error: --worker-core %d out of range [-1, %ld).\n",
                opts->worker_core, nprocs > 0 ? nprocs : 0L);
        return false;
    }
    return true;
}

static VkShaderModule load_shader_module(VkDevice device, const char* filepath) {
    FILE* f = fopen(filepath, "rb");
    if (!f) {
        fprintf(stderr, "Error: Failed to open shader %s\n", filepath);
        return VK_NULL_HANDLE;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return VK_NULL_HANDLE;
    }
    long sz = ftell(f);
    if (sz <= 0 || (sz % 4) != 0) {
        fprintf(stderr, "Error: Invalid SPIR-V size (%ld) for %s\n", sz, filepath);
        fclose(f);
        return VK_NULL_HANDLE;
    }
    rewind(f);

    uint32_t* code = (uint32_t*)malloc((size_t)sz);
    if (!code) {
        fclose(f);
        return VK_NULL_HANDLE;
    }
    if (fread(code, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Error: Short read on %s\n", filepath);
        free(code);
        fclose(f);
        return VK_NULL_HANDLE;
    }
    fclose(f);

    VkShaderModuleCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = (size_t)sz,
        .pCode = code
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult res = vkCreateShaderModule(device, &ci, NULL, &mod);
    free(code);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "Error: vkCreateShaderModule failed (%d)\n", res);
        return VK_NULL_HANDLE;
    }
    return mod;
}

static StreamTimingResult run_stream_pass(VkDevice device, VkQueue computeQueue,
                                         VkCommandBuffer* cmdBufs, VkFence fence,
                                         uint32_t iters, int np,
                                         bool barrier_per_iter) {
    double acc_fence_sec = 0.0;
    double acc_drain_sec = 0.0;
    double acc_bar_sec   = 0.0;

    shmem_barrier_all();

    for (uint32_t it = 0; it < iters; it++) {
        vkResetFences(device, 1, &fence);

        struct timespec t0, t1, t2, t3;
        clock_gettime(CLOCK_MONOTONIC, &t0);

        VkSubmitInfo submitInfo = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmdBufs[it]
        };
        vkQueueSubmit(computeQueue, 1, &submitInfo, fence);
        vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        clock_gettime(CLOCK_MONOTONIC, &t1);

        /* The shader only enqueues putmem commands; it does not call
         * vkshmem_wait().  Waiting for the Vulkan fence plus this drain is
         * the synchronization point: the drain flushes pending NBI transfers
         * and publishes completion tokens for every warp, so the next
         * dispatch (or the verifier below) can read the results. */
        vkshmem_wait_for_drain();
        clock_gettime(CLOCK_MONOTONIC, &t2);

        if (barrier_per_iter) {
            shmem_barrier_all();
            clock_gettime(CLOCK_MONOTONIC, &t3);
            acc_bar_sec += elapsed_sec(&t2, &t3);
        }

        acc_fence_sec += elapsed_sec(&t0, &t1);
        acc_drain_sec += elapsed_sec(&t1, &t2);
    }

    if (!barrier_per_iter) {
        struct timespec b0, b1;
        clock_gettime(CLOCK_MONOTONIC, &b0);
        shmem_barrier_all();
        clock_gettime(CLOCK_MONOTONIC, &b1);
        acc_bar_sec = elapsed_sec(&b0, &b1);
    }

    double total_sec = acc_fence_sec + acc_drain_sec + acc_bar_sec;
    // STREAM Triad moves 3 arrays per element: read B, read C, write A (12 bytes/elem)
    double total_bytes = (double)ELEMENTS_PER_VEC * sizeof(uint32_t) * 3.0 * (double)iters * (double)np;

    StreamTimingResult res = {
        .fence_us = (iters > 0) ? ((acc_fence_sec / (double)iters) * 1e6) : 0.0,
        .drain_us = (iters > 0) ? ((acc_drain_sec / (double)iters) * 1e6) : 0.0,
        .bar_us   = (iters > 0) ? ((acc_bar_sec   / (double)iters) * 1e6) : 0.0,
        .total_us = (iters > 0) ? ((total_sec     / (double)iters) * 1e6) : 0.0,
        .bw_gbps  = (total_sec > 0.0) ? ((total_bytes / total_sec) / 1e9) : 0.0
    };
    return res;
}

int main(int argc, char** argv) {
    BenchmarkOptions opts;
    if (!parse_args(argc, argv, &opts)) {
        print_usage(argv[0]);
        return 1;
    }

    VkApplicationInfo appInfo = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vkshmem STREAM Triad Benchmark",
        .apiVersion = VK_API_VERSION_1_2
    };
    VkInstanceCreateInfo instInfo = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &appInfo
    };
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&instInfo, NULL, &instance) != VK_SUCCESS || !instance) {
        fprintf(stderr, "vkCreateInstance failed\n");
        return 1;
    }

    uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(instance, &devCount, NULL);
    if (devCount == 0) {
        fprintf(stderr, "No Vulkan physical device found\n");
        vkDestroyInstance(instance, NULL);
        return 1;
    }
    VkPhysicalDevice* devs = (VkPhysicalDevice*)malloc(sizeof(VkPhysicalDevice) * devCount);
    devCount = 1;
    vkEnumeratePhysicalDevices(instance, &devCount, devs);
    VkPhysicalDevice physicalDevice = devs[0];
    free(devs);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qInfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio
    };
    VkDeviceCreateInfo dInfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qInfo
    };
    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(physicalDevice, &dInfo, NULL, &device) != VK_SUCCESS || !device) {
        fprintf(stderr, "vkCreateDevice failed\n");
        vkDestroyInstance(instance, NULL);
        return 1;
    }

    VkQueue computeQueue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, 0, 0, &computeQueue);

    // Three vectors (A, B, C) of ELEMENTS_PER_VEC uint32_t elements each
    size_t vec_bytes = (size_t)ELEMENTS_PER_VEC * sizeof(uint32_t);
    size_t total_vec_bytes = vec_bytes * 3u;
    size_t user_heap_bytes = (total_vec_bytes * 2u < TOTAL_HEAP_SIZE) ? (total_vec_bytes * 2u) : TOTAL_HEAP_SIZE;

    /* vkshmem_init() calls shmem_init() and starts the mailbox worker. */
    vkshmem_init(physicalDevice, device, instance, user_heap_bytes, 32, opts.worker_core);

    int me = shmem_my_pe();
    int np = shmem_n_pes();

    if (opts.show_help) {
        if (me == 0) print_usage(argv[0]);
        vkshmem_finalize();
        return 0;
    }

    if (np < 2) {
        if (me == 0) fprintf(stderr, "Error: vkstream benchmark requires at least 2 PEs.\n");
        vkshmem_finalize();
        return 1;
    }

    size_t alloc_idx = vkshmem_host_malloc(total_vec_bytes);
    if (alloc_idx == (size_t)-1) {
        if (me == 0) fprintf(stderr, "Error: vkshmem_host_malloc failed\n");
        vkshmem_finalize();
        return 1;
    }

    VkDescriptorSetLayoutBinding binding = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
    };
    VkDescriptorSetLayoutCreateInfo setLayoutInfo = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &binding
    };
    VkDescriptorSetLayout dsLayout = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &setLayoutInfo, NULL, &dsLayout);

    VkPushConstantRange pcRange = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = sizeof(TriadPushConstants)
    };
    VkPipelineLayoutCreateInfo plInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsLayout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcRange
    };
    VkPipelineLayout plLayout = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &plInfo, NULL, &plLayout);

    VkDescriptorPoolSize poolSize = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1
    };
    VkDescriptorPoolCreateInfo poolInfo = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &poolSize
    };
    VkDescriptorPool dsPool = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &poolInfo, NULL, &dsPool);

    VkDescriptorSetAllocateInfo dsAlloc = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dsPool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsLayout
    };
    VkDescriptorSet ds = VK_NULL_HANDLE;
    vkAllocateDescriptorSets(device, &dsAlloc, &ds);

    VkBuffer storage_buf = vkshmem_get_storage_buffer();
    VkDescriptorBufferInfo bufInfo = {
        .buffer = storage_buf,
        .offset = 0,
        .range = VK_WHOLE_SIZE
    };
    VkWriteDescriptorSet writeDS = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = ds,
        .dstBinding = 0,
        .dstArrayElement = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .pBufferInfo = &bufInfo
    };
    vkUpdateDescriptorSets(device, 1, &writeDS, 0, NULL);

    VkShaderModule shader = load_shader_module(device, "vkstream_triad.spv");
    if (!shader) {
        vkshmem_host_free();
        vkshmem_finalize();
        return 1;
    }

    VkComputePipelineCreateInfo pipeInfo = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = shader,
            .pName = "main"
        },
        .layout = plLayout
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeInfo, NULL, &pipeline) != VK_SUCCESS || !pipeline) {
        fprintf(stderr, "PE %d: vkCreateComputePipelines failed\n", me);
        vkDestroyShaderModule(device, shader, NULL);
        vkshmem_host_free();
        vkshmem_finalize();
        return 1;
    }

    VkCommandPoolCreateInfo poolCI = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0
    };
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &poolCI, NULL, &cmdPool);

    // Pre-record one command buffer per iteration outside the timed loop
    VkCommandBuffer* cmdBufs = (VkCommandBuffer*)calloc(opts.iters, sizeof(VkCommandBuffer));
    VkCommandBufferAllocateInfo cmdAlloc = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmdPool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = opts.iters
    };
    if (vkAllocateCommandBuffers(device, &cmdAlloc, cmdBufs) != VK_SUCCESS) {
        fprintf(stderr, "PE %d: vkAllocateCommandBuffers failed\n", me);
        return 1;
    }

    for (uint32_t it = 0; it < opts.iters; it++) {
        TriadPushConstants pc = {
            .elements_per_vec = ELEMENTS_PER_VEC,
            .scalar = TRIAD_SCALAR,
            .target_pe = (uint32_t)((me + 1) % np),
            .my_pe = (uint32_t)me
        };
        VkCommandBufferBeginInfo beginInfo = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer(cmdBufs[it], &beginInfo);
        vkCmdBindPipeline(cmdBufs[it], VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmdBufs[it], VK_PIPELINE_BIND_POINT_COMPUTE, plLayout, 0, 1, &ds, 0, NULL);
        vkCmdPushConstants(cmdBufs[it], plLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(TriadPushConstants), &pc);
        vkCmdDispatch(cmdBufs[it], NUM_WORKGROUPS, 1, 1);
        vkEndCommandBuffer(cmdBufs[it]);
    }

    VkFenceCreateInfo fenceCI = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(device, &fenceCI, NULL, &fence);

    double total_mb = ((double)ELEMENTS_PER_VEC * sizeof(uint32_t) * 3.0 * (double)opts.iters * (double)np) /
                      (1024.0 * 1024.0);

    if (me == 0) {
        printf("==========================================================================================\n");
        printf(" Starting vkshmem STREAM Triad Benchmark (Pre-Recorded CmdBufs | Barrier Mode: %s)\n",
               barrier_mode_name(opts.barrier_mode));
        printf(" Active PEs: %d | Elem/Vec: %d | Iters: %u | Data: %.2f MB | Verify: %s | Core: %d\n",
               np, ELEMENTS_PER_VEC, opts.iters, total_mb,
               opts.verify_enabled ? "ON" : "OFF", opts.worker_core);
        printf("==========================================================================================\n");
    }

    if (opts.barrier_mode == BARRIER_MODE_COMPARE) {
        StreamTimingResult per_res = run_stream_pass(device, computeQueue, cmdBufs, fence,
                                                    opts.iters, np, true);
        StreamTimingResult end_res = run_stream_pass(device, computeQueue, cmdBufs, fence,
                                                    opts.iters, np, false);
        if (me == 0) {
            printf(" %10s %10s %10s %10s %10s %10s %10s\n",
                   "Mode", "Fence(us)", "Drain(us)", "Bar(us)", "Total(us)", "Data(MB)", "BW(GB/s)");
            printf(" ------------------------------------------------------------------------------------------\n");
            printf(" %10s %10.2f %10.2f %10.2f %10.2f %10.2f %10.4f\n",
                   "per-iter", per_res.fence_us, per_res.drain_us, per_res.bar_us,
                   per_res.total_us, total_mb, per_res.bw_gbps);
            printf(" %10s %10.2f %10.2f %10.2f %10.2f %10.2f %10.4f\n",
                   "end-sweep", end_res.fence_us, end_res.drain_us, end_res.bar_us,
                   end_res.total_us, total_mb, end_res.bw_gbps);
            printf("==========================================================================================\n");
        }
    } else {
        bool per_iter = (opts.barrier_mode == BARRIER_MODE_PER_ITER);
        StreamTimingResult res = run_stream_pass(device, computeQueue, cmdBufs, fence,
                                                 opts.iters, np, per_iter);
        if (me == 0) {
            printf(" Total Data Moved: %.2f MB\n", total_mb);
            printf(" Avg Fence/Iter:   %.2f us\n", res.fence_us);
            printf(" Avg Drain/Iter:   %.2f us\n", res.drain_us);
            printf(" Avg Bar/Iter:     %.2f us\n", res.bar_us);
            printf(" Avg Total/Iter:   %.2f us\n", res.total_us);
            printf(" Triad Bandwidth:  %.4f GB/s\n", res.bw_gbps);
            printf("==========================================================================================\n");
        }
    }

    if (opts.verify_enabled) {
        uint32_t sender_pe = (uint32_t)(((uint32_t)me + (uint32_t)np - 1u) % (uint32_t)np);
        uint32_t* sym_a = (uint32_t*)shmem_malloc(vec_bytes);
        uint32_t* local_a = (uint32_t*)malloc(vec_bytes);
        long* sym_fail_count = (long*)shmem_malloc(sizeof(long));
        uint64_t mismatches = 0;

        if (sym_fail_count) *sym_fail_count = 0L;
        shmem_barrier_all();

        if (sym_a && local_a) {
            for (uint32_t i = 0; i < ELEMENTS_PER_VEC; i++) {
                sym_a[i] = expected_triad_val((uint32_t)me, TRIAD_SCALAR, i);
            }
            shmem_barrier_all();
            shmem_getmem(local_a, sym_a, vec_bytes, (int)sender_pe);
            shmem_quiet();

            for (uint32_t i = 0; i < ELEMENTS_PER_VEC; i++) {
                if (local_a[i] != expected_triad_val(sender_pe, TRIAD_SCALAR, i)) {
                    mismatches++;
                }
            }
        } else {
            mismatches = 1;
        }

        if (mismatches > 0 && sym_fail_count) {
            shmem_long_atomic_fetch_add(sym_fail_count, 1L, 0);
        }
        shmem_quiet();
        shmem_barrier_all();

        if (me == 0) {
            long failing = sym_fail_count ? *sym_fail_count : -1L;
            printf(" Verification:     %s (total failing PEs: %ld)\n",
                   (failing == 0L) ? "PASS" : "FAIL", failing);
        }

        free(local_a);
        if (sym_a) shmem_free(sym_a);
        if (sym_fail_count) shmem_free(sym_fail_count);
    }

    vkshmem_host_free();
    vkDeviceWaitIdle(device);
    if (fence) vkDestroyFence(device, fence, NULL);
    if (cmdBufs) {
        vkFreeCommandBuffers(device, cmdPool, opts.iters, cmdBufs);
        free(cmdBufs);
    }
    if (cmdPool) vkDestroyCommandPool(device, cmdPool, NULL);
    if (pipeline) vkDestroyPipeline(device, pipeline, NULL);
    if (plLayout) vkDestroyPipelineLayout(device, plLayout, NULL);
    if (dsPool) vkDestroyDescriptorPool(device, dsPool, NULL);
    if (dsLayout) vkDestroyDescriptorSetLayout(device, dsLayout, NULL);
    if (shader) vkDestroyShaderModule(device, shader, NULL);
    vkshmem_finalize();
    return 0;
}
