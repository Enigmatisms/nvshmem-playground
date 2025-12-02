

#pragma once
#include <cuda_runtime.h>
#include "mpi.h"
#include "nvshmem.h"
#include "nvshmemx.h"

/**
 * This is almost worthless, the main reason to the kernel delay of ours is 
*/

__device__ __forceinline__ void warp_memcpy_twice(
    void* const __restrict__ dst1, 
    void* const __restrict__ dst2, 
    const void* const __restrict__ src1, 
    const void* const __restrict__ src2, 
    int len
) {
    // we know that len is within the int32 range, so don't use 64bit integer ops
    int myIdx;
    asm volatile("mov.u32  %0,  %%laneid;" : "=r"(myIdx));
    const int nelems = len / 16;

    int4* const __restrict__ dst_p1 = reinterpret_cast<int4*>(dst1);
    int4* const __restrict__ dst_p2 = reinterpret_cast<int4*>(dst2);
    const int4* const __restrict__ src_p1 = reinterpret_cast<const int4*>(src1);
    const int4* const __restrict__ src_p2 = reinterpret_cast<const int4*>(src2);
    for (int i = myIdx; i < nelems; i += 32) {
        dst_p1[i] = src_p1[i];
        dst_p2[i] = src_p2[i];
    } 
}

__device__ __forceinline__ void get_twice_nbi_uint16(
    uint16_t* const __restrict__ dst1, 
    uint16_t* const __restrict__ dst2, 
    const uint16_t* const __restrict__ src1,
    const uint16_t* const __restrict__ src2,
    int nelems, int pe
) {
    // we only need to sync twice instead of four times and __ldg once
    __syncwarp();
    const char* peer_base_addr = (const char *)__ldg((const long long unsigned *)nvshmemi_device_state_d.peer_heap_base_p2p + pe);
    const int bytes_to_transfer = nelems * sizeof(uint16_t);
    if (peer_base_addr) {
        const char* src_actual1 = peer_base_addr +
                              ((const char *)src1 - (const char *)(nvshmemi_device_state_d.heap_base));
        const char* src_actual2 = peer_base_addr +
                              ((const char *)src2 - (const char *)(nvshmemi_device_state_d.heap_base));
        warp_memcpy_twice((void *)dst1, (void *)dst2,
            (const void *)src_actual1, (const void *)src_actual2, bytes_to_transfer);
    } else {
        nvshmemi_transfer_rma_nbi<NVSHMEMI_THREADGROUP_WARP, NVSHMEMI_OP_GET>((void *)src1, (void *)dst1,
                                                          bytes_to_transfer, pe);
        nvshmemi_transfer_rma_nbi<NVSHMEMI_THREADGROUP_WARP, NVSHMEMI_OP_GET>((void *)src2, (void *)dst2,
                                                          bytes_to_transfer, pe);
    }
    __syncwarp();
}