
/*
 * Copyright (c) 2026 Hidden Layer, LLC (Christopher Taylor)
 *
 * Distributed under the Boost Software License, Version 1.0. (See accompanying
 * file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
 */
#ifndef VKSHMEM_GLSL
#define VKSHMEM_GLSL

#define VKSHMEM_WARP_SIZE 16u
#define VKSHMEM_QUEUE_CAP 64u
#define VKSHMEM_WATERMARK_BATCH 16u

/* Host worker opcodes.  Keep in sync with vkshmem.h. */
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

struct ShmemCommandPacket {
    uint op_type;
    uint heap_offset;
    uint target_pe;
    uint arg_value;
    uint cmp_value;
    uint sig_offset;
    uint64_t sig_value;
    uint token;                 // per-warp sequence number for completion waits
};

struct WarpQueue {
    uint head;
    uint tail;
    ShmemCommandPacket packets[64];
};

struct AllocationEntry {
    uint offset;
    uint size;
};

// Ensure your C header VkShmemExtendedHeapHeader matches these leading fields
layout(set = 0, binding = 0) buffer VkShmemExtendedHeap {
    uint num_vulkan_devices;
    uint current_vulkan_device_id;  // GPU device index within this PE
    uint num_host_pes;
    uint my_pe;                     // OpenSHMEM PE rank of this process
    uint total_active_warps;
    uint allocation_count;
    uint active_epoch;          // 0 or 1 (double-buffer bank currently being filled by GPU)
    uint completed_epoch;       // Incremented when GPU finishes an epoch
    uint watermark_pending_ops; // Accumulates enqueued bulk ops until watermark is hit
    AllocationEntry allocations[64];
    WarpQueue warp_queues[32];
    uint completed_token[32];   // host-published completion token per warp
    uint user_heap_data[];
} vkshmem_heap;

// Local symmetric-heap access (this PE only).  These are plain reads and
// writes: they add no memory barrier and do not wait for remote operations.
// _word helpers take 4-byte element indices; _u32 helpers take byte offsets,
// matching the remote API (put/get/putmem/getmem).
uint vkshmem_load_word(uint word_index) {
    return vkshmem_heap.user_heap_data[word_index];
}

uint vkshmem_load_word(uint base_word, uint word_offset) {
    return vkshmem_load_word(base_word + word_offset);
}

void vkshmem_store_word(uint word_index, uint value) {
    vkshmem_heap.user_heap_data[word_index] = value;
}

void vkshmem_store_word(uint base_word, uint word_offset, uint value) {
    vkshmem_store_word(base_word + word_offset, value);
}

uint vkshmem_load_u32(uint byte_offset) {
    return vkshmem_load_word(byte_offset >> 2u);
}

void vkshmem_store_u32(uint byte_offset, uint value) {
    vkshmem_store_word(byte_offset >> 2u, value);
}

uint vkshmem_allocation_count() {
    return vkshmem_heap.allocation_count;
}

uint vkshmem_allocation_index(uint entry) {
    if (entry >= vkshmem_heap.allocation_count) {
        return 0u;
    }
    return vkshmem_heap.allocations[entry].offset;
}

// Epoch double-buffer helpers: splits an allocation into two halves (epoch 0 and epoch 1)
uint vkshmem_epoch_base_offset(uint alloc_entry, uint epoch_idx) {
    uint base = vkshmem_allocation_index(alloc_entry);
    uint half_bytes = (vkshmem_heap.allocations[alloc_entry].size / 2u) & ~15u;
    return base + ((epoch_idx & 1u) * half_bytes);
}

uint vkshmem_current_epoch() {
    return vkshmem_heap.active_epoch & 1u;
}

// Logical warp that owns the queue used by this invocation.
uint vkshmem_warp_id() {
    uint warps = max(vkshmem_heap.total_active_warps, 1u);
    return (gl_GlobalInvocationID.x / VKSHMEM_WARP_SIZE) % warps;
}

// Non-blocking enqueue: never spin-waits inside a barrier-guarded kernel.
// Returns the per-warp queue sequence number (token) assigned to the packet.
uint vkshmem_enqueue(uint op, uint offset, uint target, uint arg, uint cmp, uint sig_off, uint64_t sig_val) {
    uint warp_id = vkshmem_warp_id();

    uint tail = atomicAdd(vkshmem_heap.warp_queues[warp_id].tail, 1u);
    uint head = atomicAdd(vkshmem_heap.warp_queues[warp_id].head, 0u);

    if ((tail - head) < VKSHMEM_QUEUE_CAP) {
        uint slot = tail % VKSHMEM_QUEUE_CAP;
        vkshmem_heap.warp_queues[warp_id].packets[slot].op_type     = op;
        vkshmem_heap.warp_queues[warp_id].packets[slot].heap_offset = offset;
        vkshmem_heap.warp_queues[warp_id].packets[slot].target_pe   = target;
        vkshmem_heap.warp_queues[warp_id].packets[slot].arg_value   = arg;
        vkshmem_heap.warp_queues[warp_id].packets[slot].cmp_value   = cmp;
        vkshmem_heap.warp_queues[warp_id].packets[slot].sig_offset  = sig_off;
        vkshmem_heap.warp_queues[warp_id].packets[slot].sig_value   = sig_val;
        vkshmem_heap.warp_queues[warp_id].packets[slot].token       = tail;
    }

    memoryBarrierBuffer();
    return tail;
}

// Blocking completion wait for commands previously enqueued by this warp.
// Enqueues an explicit COMPLETE command: the host issues shmem_quiet() and
// publishes completed_token[warp_id] once that command has been processed.
// The returned token can be ignored.  Do not call from only a subset of a
// workgroup that is waiting on a barrier() for the other invocations.
uint vkshmem_wait() {
    uint token = vkshmem_enqueue(VKSHMEM_OP_COMPLETE, 0u, 0u, 0u, 0u, 0u, 0UL);
    uint warp_id = vkshmem_warp_id();

    memoryBarrierBuffer();
    // Signed wrap-safe comparison: a negative difference means the host has
    // not yet published this token.
    while (int(vkshmem_heap.completed_token[warp_id] - token) < 0) {
        memoryBarrierBuffer();
    }
    memoryBarrierBuffer();
    return token;
}

// Watermark-coalesced bulk putmem: defers host shmem_quiet() until VKSHMEM_WATERMARK_BATCH ops accumulate
void vkshmem_putmem_watermarked(uint dest_offset, uint src_offset, uint size_bytes, uint target_pe) {
    vkshmem_enqueue(VKSHMEM_OP_PUTMEM, dest_offset, target_pe, 0u, src_offset, size_bytes, 0UL);

    uint prev_pending = atomicAdd(vkshmem_heap.watermark_pending_ops, 1u);
    if (((prev_pending + 1u) % VKSHMEM_WATERMARK_BATCH) == 0u) {
        // Trigger a single coalesced quiet on the host after a watermark batch of non-blocking puts
        vkshmem_enqueue(VKSHMEM_OP_QUIET, 0u, 0u, 0u, 0u, 0u, 0UL);
    }
}

// Epoch swap: flushes any remaining non-blocking puts via QUIET and toggles active_epoch (0 <-> 1)
void vkshmem_commit_epoch() {
    vkshmem_enqueue(VKSHMEM_OP_QUIET, 0u, 0u, 0u, 0u, 0u, 0UL);
    memoryBarrierBuffer();
    uint next_epoch = (vkshmem_heap.active_epoch ^ 1u) & 1u;
    vkshmem_heap.active_epoch = next_epoch;
    atomicAdd(vkshmem_heap.completed_epoch, 1u);
    memoryBarrierBuffer();
}

// Device-side API Wrappers

void vkshmem_put(uint offset, int val, uint target_pe) {
    if (target_pe == vkshmem_heap.my_pe) {
        vkshmem_store_u32(offset, uint(val));
    } else {
        vkshmem_enqueue(VKSHMEM_OP_PUT, offset, target_pe, uint(val), 0u, 0u, 0UL);
    }
}

void vkshmem_get(uint offset, uint target_pe) {
    vkshmem_enqueue(VKSHMEM_OP_GET, offset, target_pe, 0u, 0u, 0u, 0UL);
}

void vkshmem_quiet() {
    vkshmem_enqueue(VKSHMEM_OP_QUIET, 0u, 0u, 0u, 0u, 0u, 0UL);
}

void vkshmem_fence() {
    vkshmem_enqueue(VKSHMEM_OP_FENCE, 0u, 0u, 0u, 0u, 0u, 0UL);
}

void vkshmem_barrier() {
    vkshmem_enqueue(VKSHMEM_OP_BARRIER, 0u, 0u, 0u, 0u, 0u, 0UL);
}

void vkshmem_atomic_add(uint offset, int val, uint target_pe) {
    uint index = offset / 4u;
    if (target_pe == vkshmem_heap.my_pe) {
        atomicAdd(vkshmem_heap.user_heap_data[index], uint(val));
    } else {
        vkshmem_enqueue(VKSHMEM_OP_ATOMIC_ADD, offset, target_pe, uint(val), 0u, 0u, 0UL);
    }
}

int vkshmem_fetch_add(uint offset, int val, uint target_pe) {
    uint index = offset / 4u;
    if (target_pe == vkshmem_heap.my_pe) {
        return int(atomicAdd(vkshmem_heap.user_heap_data[index], uint(val)));
    } else {
        vkshmem_enqueue(VKSHMEM_OP_FETCH_ADD, offset, target_pe, uint(val), 0u, 0u, 0UL);
        return 0;
    }
}

int vkshmem_compare_swap(uint offset, int cond, int val, uint target_pe) {
    uint index = offset / 4u;
    if (target_pe == vkshmem_heap.my_pe) {
        return int(atomicCompSwap(vkshmem_heap.user_heap_data[index], uint(cond), uint(val)));
    } else {
        vkshmem_enqueue(VKSHMEM_OP_COMPARE_SWAP, offset, target_pe, uint(val), uint(cond), 0u, 0UL);
        return 0;
    }
}

void vkshmem_put_signal(uint dest_offset, int val, uint sig_offset, uint64_t sig_val, uint target_pe) {
    vkshmem_enqueue(VKSHMEM_OP_PUT_SIGNAL, dest_offset, target_pe, uint(val), 0u, sig_offset, sig_val);
}

void vkshmem_putmem(uint dest_offset, uint src_offset, uint size_bytes, uint target_pe) {
    vkshmem_putmem_watermarked(dest_offset, src_offset, size_bytes, target_pe);
}

void vkshmem_getmem(uint dest_offset, uint src_offset, uint size_bytes, uint target_pe) {
    vkshmem_enqueue(VKSHMEM_OP_GETMEM, dest_offset, target_pe, 0u, src_offset, size_bytes, 0UL);
}

#endif // VKSHMEM_GLSL
