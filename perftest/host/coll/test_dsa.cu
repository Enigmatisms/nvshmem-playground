#include <stdio.h>
#include <cuda_runtime.h>
#include "tensor_gen.cuh"
#include "mpi.h"
#include "nvshmem.h"
#include "nvshmemx.h"
// #include "simpler_get.cuh"

#define CUDA_CHECK(stmt)                                  \
do {                                                      \
    cudaError_t result = (stmt);                          \
    if (cudaSuccess != result) {                          \
        fprintf(stderr, "[%s:%d] CUDA failed with %s \n", \
         __FILE__, __LINE__, cudaGetErrorString(result)); \
        exit(-1);                                         \
    }                                                     \
} while (0)

const int TOTAL_ROWS = 32768;
const int COLS = 128;
const int ROWS_PER_GPU = TOTAL_ROWS / 4;  // 8192
const int BATCH = 1;
constexpr int NUM_HEAD = 16;

template <int num_blocks=16, int num_warps=16>
__global__ void FineGrainedRemoteGetKernel(
    uint16_t* const __restrict__ local_buffer,
    const uint16_t* const __restrict__ remote_buffer,
    const int* const __restrict__ column_mask,
    const int S_stride,                 // H * D
    const int remote_pe,
    const int rows_per_warp,            // total_work (B * S) / num_blocks / num_warps
    const int num_elem = 0              // (B*S*H*D)
) {
    // assume num_head is even, so that we can transfer two rows per warp
    // and only need to read mask once (since heads reuse the same mask, 
    // even head num won't result in two rows in a warp mapped to different seq)
    constexpr int seqlen_stride = num_warps * num_blocks;
    const int warp_id = threadIdx.x >> 5;

    for (int i = 0, seqlen_offset = blockIdx.x + warp_id * gridDim.x;
        i < rows_per_warp; 
        i++, seqlen_offset += seqlen_stride
    ) {
        const int2 lts_ute = *(reinterpret_cast<const int2*>(&column_mask[seqlen_offset * 2]));
        if (lts_ute.x > lts_ute.y) {         // mask does not cover the whole row of KV
            const int offset = seqlen_offset * S_stride;
            // non-blocking API returns immediately, so that we can start to fetch the next masks
            nvshmemx_getmem_nbi_warp(
                        &local_buffer[offset],
                        &remote_buffer[offset],
                        S_stride * sizeof(uint16_t), remote_pe
            );
            nvshmemx_getmem_nbi_warp(
                    &local_buffer[offset + num_elem],
                    &remote_buffer[offset + num_elem],
                    S_stride * sizeof(uint16_t), remote_pe
            );

            // get_twice_nbi_uint16(
            //     &local_buffer[offset],
            //     &local_buffer[offset + num_elem],
            //     &remote_buffer[offset],
            //     &remote_buffer[offset + num_elem],
            //     S_stride, remote_pe
            // );
        }
    }
    // ensures all transfer is completed. If we use `nvshmemx_getmem_warp` (blocking ver), the following line should be commented
    nvshmem_quiet();
}

int main(int argc, char *argv[]) {
    cudaStream_t stream1, stream2;
    cudaEvent_t start1, end1, start2, end2;
    
    int my_pe, n_pes, rank, nranks;
    MPI_Comm mpi_comm = MPI_COMM_WORLD;
    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    attr.mpi_comm = &mpi_comm;
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);
    my_pe = nvshmem_team_my_pe(NVSHMEMX_TEAM_NODE);

    CUDA_CHECK(cudaSetDevice(my_pe));

    my_pe = nvshmem_my_pe();
    n_pes = nvshmem_n_pes();
    
    if (n_pes != 4) {
        if (my_pe == 0) {
            printf("This test requires exactly 4 PEs. Current: %d\n", n_pes);
        }
        nvshmem_finalize();
        MPI_Finalize();
        return -1;
    }
    
    CUDA_CHECK(cudaStreamCreate(&stream1));
    CUDA_CHECK(cudaStreamCreate(&stream2));
    CUDA_CHECK(cudaEventCreate(&start1));
    CUDA_CHECK(cudaEventCreate(&end1));
    CUDA_CHECK(cudaEventCreate(&start2));
    CUDA_CHECK(cudaEventCreate(&end2));
    
    printf("PE %d / %d: Starting communication test\n", my_pe, n_pes);
    
    int num_elem = ROWS_PER_GPU * NUM_HEAD * COLS;           // no batch for now
    size_t data_size = num_elem * sizeof(uint16_t);
    
    uint16_t* local_data;
    CUDA_CHECK(cudaMalloc(&local_data, data_size * 2));
    
    uint16_t* init_data = new uint16_t[ROWS_PER_GPU * COLS * NUM_HEAD * 2];
    CUDA_CHECK(cudaMemcpy(local_data, init_data, data_size * 2, cudaMemcpyHostToDevice));
    delete[] init_data;
    printf("(%d / %d) Host data copied\n", my_pe, n_pes);

    uint16_t* send_buf = (uint16_t*)nvshmem_malloc(data_size * 2);
    uint16_t* recv_buf = (uint16_t*)nvshmem_malloc(data_size * 2);

    ColumnMaskGenerator cmg(1, ROWS_PER_GPU);
    float start_prob = 40.f, end_prob = 80.f;
    unsigned long long host_sum_diff = cmg.generate(start_prob, end_prob);
    const int* const mask_ptr = cmg.data();
    
    nvshmem_barrier_all();
    printf("(%d / %d) NVSHMEM memory allocated\n", my_pe, n_pes);

    dim3 blockDim(16, 16);
    dim3 gridDim((ROWS_PER_GPU + blockDim.x - 1) / blockDim.x, 
                 (COLS + blockDim.y - 1) / blockDim.y);

    constexpr int num_trial = 2000;
    constexpr int warm_up = 20;
    float sum_of_time1 = 0;
    float sum_of_time2 = 0;
    for (int trial_cnt = 0; trial_cnt < num_trial + warm_up; trial_cnt ++) {
        CUDA_CHECK(cudaEventRecord(start1, stream1));
        CUDA_CHECK(cudaMemcpyAsync(send_buf, local_data, data_size * 2, 
                        cudaMemcpyDeviceToDevice, stream1));
        CUDA_CHECK(cudaEventRecord(end1, stream1));
        CUDA_CHECK(cudaStreamSynchronize(stream1));
        
        nvshmem_barrier_all();
        constexpr int num_recv_blocks = 16;        // patial waves
        constexpr int num_threads = 512;
        constexpr int num_warps = num_threads / 32;
        int rows_per_warp = (BATCH * ROWS_PER_GPU) / num_recv_blocks / num_warps;      // div by 2 means process 2 rows per warp
        for (int target_pe = 0; target_pe < 4; target_pe++) {
            if (target_pe == my_pe) continue;
            CUDA_CHECK(cudaEventRecord(start2, stream2));
            FineGrainedRemoteGetKernel<num_recv_blocks, num_warps>
                <<<num_recv_blocks, num_threads, 0, stream2>>>(
                    recv_buf, send_buf,
                    mask_ptr, NUM_HEAD * COLS, target_pe, rows_per_warp, num_elem
            );
            CUDA_CHECK(cudaEventRecord(end2, stream2));
            CUDA_CHECK(cudaStreamSynchronize(stream2));
            if (trial_cnt < warm_up) continue;
            float time2;
            CUDA_CHECK(cudaEventElapsedTime(&time2, start2, end2));
            sum_of_time2 += time2;
        }
        
        nvshmem_barrier_all();
        
        if (trial_cnt < warm_up) {
            if (my_pe == 0) {
                printf("Warm up: %02d / %02d\n", trial_cnt, warm_up);
            }
            continue;
        }
        float time1;
        CUDA_CHECK(cudaEventElapsedTime(&time1, start1, end1));
        sum_of_time1 += time1;
        if (my_pe == 0) {
            printf("Trial: %03d / %03d\n", trial_cnt - warm_up, num_trial);
        }
    }
    printf("PE %d / %d finished benchmarking.\n", my_pe, n_pes);
    nvshmem_barrier_all();
    printf("PE %d: Kernel1 (copy) time: %.3f ms, Kernel2 (comm avg) time: %.3f ms. Number of trial: %d\n", 
        my_pe, sum_of_time1 / float(num_trial), sum_of_time2 / (3.f * float(num_trial)), num_trial);
    printf("Generated mask sparsity: %.2lf %%, host_sum_diff: %ld\n", 
        (1.0 - double(host_sum_diff) / double(ROWS_PER_GPU * ROWS_PER_GPU)) * 100.0, host_sum_diff);
    
    // cleanup
    nvshmem_free(send_buf);
    nvshmem_free(recv_buf);
    CUDA_CHECK(cudaFree(local_data));
    CUDA_CHECK(cudaStreamDestroy(stream1));
    CUDA_CHECK(cudaStreamDestroy(stream2));
    CUDA_CHECK(cudaEventDestroy(start1));
    CUDA_CHECK(cudaEventDestroy(end1));
    CUDA_CHECK(cudaEventDestroy(start2));
    CUDA_CHECK(cudaEventDestroy(end2));
    
    nvshmem_finalize();
    MPI_Finalize();

    return 0;
}
