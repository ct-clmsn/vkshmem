/*
 * Copyright (c) 2026 Hidden Layer, LLC (Christopher Taylor)
 *
 * Distributed under the Boost Software License, Version 1.0. (See accompanying
 * file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
 */
#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#include "vkshmem.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform PushConstants {
    uint elements_per_vec; // Number of uint32_t elements in each of A, B, C
    uint scalar;           // Triad multiplier
    uint target_pe;        // Target Processing Element for remote A slice updates
    uint my_pe;            // Kept for push-constant ABI parity; use vkshmem_heap.my_pe
} pc;

#define BATCH_SIZE 256u

void main() {
    uint local_id   = gl_LocalInvocationID.x;
    uint wg_id      = gl_WorkGroupID.x;
    uint num_wgs    = max(gl_NumWorkGroups.x, 1u);

    uint base_offset   = vkshmem_allocation_index(0u);
    uint base_word_idx = base_offset / 4u;

    uint a_base = base_word_idx;
    uint b_base = base_word_idx + pc.elements_per_vec;
    uint c_base = base_word_idx + (2u * pc.elements_per_vec);

    uint elements_per_wg = (pc.elements_per_vec + num_wgs - 1u) / num_wgs;
    uint wg_start = wg_id * elements_per_wg;
    uint wg_end   = min(wg_start + elements_per_wg, pc.elements_per_vec);

    for (uint batch_base = wg_start; batch_base < wg_end; batch_base += BATCH_SIZE) {
        uint count = min(BATCH_SIZE, wg_end - batch_base);

        for (uint s = local_id; s < count; s += gl_WorkGroupSize.x) {
            uint idx = batch_base + s;
            uint b_val = vkshmem_heap.user_heap_data[b_base + idx];
            uint c_val = vkshmem_heap.user_heap_data[c_base + idx];
            vkshmem_heap.user_heap_data[a_base + idx] = b_val + (pc.scalar * c_val);
        }

        memoryBarrierBuffer();
        barrier();

        if (local_id == 0u && count > 0u) {
            uint chunk_byte_offset = (a_base + batch_base) * 4u;
            uint size_bytes = count * 4u;

            if (pc.target_pe != vkshmem_heap.my_pe) {
                vkshmem_putmem(chunk_byte_offset, chunk_byte_offset, size_bytes, pc.target_pe);
                /* No vkshmem_wait() here: this dispatch only produces data.
                 * The host drains after the Vulkan fence and publishes all
                 * completion tokens before the next dispatch reads the heap. */
            }
        }

        barrier();
    }
}
