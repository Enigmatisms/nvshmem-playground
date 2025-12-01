#include <stdio.h>
#include <cuda_runtime.h>
#include "mpi.h"
#include "nvshmem.h"
#include "nvshmemx.h"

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

// not used, since cudaMemcpyAsync is faster
__global__ void copy_to_send_buffer_vectorized(float* send_buf, const float* local_data, 
                                           int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (row < rows && col < cols / 4) {
        int src_idx = row * (cols / 4) + col;
        int dst_idx = row * (cols / 4) + col;
        reinterpret_cast<float4*>(send_buf)[dst_idx] = 
            reinterpret_cast<const float4*>(local_data)[src_idx];
    }
}

__global__ void receive_data(
    float* recv_buf, 
    const float* send_buf, 
    int my_pe, int n_pes, int transfer_size, int target_pe
) {
    const int num_warp = blockDim.x >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int size_per_warp = transfer_size / num_warp;
    const int offset = blockIdx.x * transfer_size + size_per_warp * warp_id;
    
    // with nbi, we will be able to use non-blocking version
    // according to the doc, _block API leverages multi-threading
    nvshmemx_getmem_warp(recv_buf + offset, 
                    send_buf + offset,
                    size_per_warp * sizeof(float), 
                    target_pe);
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
    
    size_t data_size = ROWS_PER_GPU * COLS * sizeof(float);
    
    float* local_data;
    CUDA_CHECK(cudaMalloc(&local_data, data_size));
    
    float* init_data = new float[ROWS_PER_GPU * COLS];
    for (int i = 0; i < ROWS_PER_GPU * COLS; i++) {
        init_data[i] = my_pe * 1000.0f + i * 1.0f;
    }
    CUDA_CHECK(cudaMemcpy(local_data, init_data, data_size, cudaMemcpyHostToDevice));
    delete[] init_data;
    printf("(%d / %d) Host data copied\n", my_pe, n_pes);

    float* send_buf = (float*)nvshmem_malloc(data_size);
    float* recv_buf = (float*)nvshmem_malloc(data_size);
    
    nvshmem_barrier_all();
    printf("(%d / %d) NVSHMEM memory allocated\n", my_pe, n_pes);

    dim3 blockDim(16, 16);
    dim3 gridDim((ROWS_PER_GPU + blockDim.x - 1) / blockDim.x, 
                 (COLS + blockDim.y - 1) / blockDim.y);

    constexpr bool benchmark = true;
    constexpr bool fetch_single_block = false;

    if (benchmark) {
        constexpr int num_trial = 2000;
        constexpr int warm_up = 20;
        float sum_of_time1 = 0;
        float sum_of_time2 = 0;
        for (int trial_cnt = 0; trial_cnt < num_trial + warm_up; trial_cnt ++) {
            CUDA_CHECK(cudaEventRecord(start1, stream1));
            CUDA_CHECK(cudaMemcpyAsync(send_buf, local_data, data_size, 
                            cudaMemcpyDeviceToDevice, stream1));
            CUDA_CHECK(cudaEventRecord(end1, stream1));
            CUDA_CHECK(cudaStreamSynchronize(stream1));
            
            nvshmem_barrier_all();

            constexpr int num_head = 16;
            constexpr int num_recv_blocks = 16;        // patial waves
            int num_elem_per_block = ROWS_PER_GPU * COLS * num_head / num_recv_blocks;       // 4096 elements to transfer per block
            if (fetch_single_block) {
                num_elem_per_block = 128 * 128 / num_recv_blocks;                 // 128 * 128 fp32 can represent most of the FA usage (D = 128, block size = 128, KV)
            }
            constexpr int num_threads = 512;
            for (int target_pe = 0; target_pe < 4; target_pe++) {
                if (target_pe == my_pe) continue;
                CUDA_CHECK(cudaEventRecord(start2, stream2));
                receive_data<<<num_recv_blocks, num_threads, 0, stream2>>>(recv_buf, send_buf, my_pe, n_pes, num_elem_per_block, target_pe);
                if (trial_cnt < warm_up) continue;
                CUDA_CHECK(cudaEventRecord(end2, stream2));
                CUDA_CHECK(cudaStreamSynchronize(stream2));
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
    } else {
        CUDA_CHECK(cudaEventRecord(start1, stream1));
        CUDA_CHECK(cudaMemcpyAsync(send_buf, local_data, data_size, 
                        cudaMemcpyDeviceToDevice, stream1));
        CUDA_CHECK(cudaEventRecord(end1, stream1));
        
        CUDA_CHECK(cudaStreamSynchronize(stream1));
        
        nvshmem_barrier_all();
        printf("(%d / %d) Data copied to sender buffer\n", my_pe, n_pes);
        
        CUDA_CHECK(cudaEventRecord(start2, stream2));

        constexpr int num_recv_blocks = 256;        // patial waves
        constexpr int num_elem_per_block = ROWS_PER_GPU * COLS / num_recv_blocks;       // 4096 elements to transfer per block
        constexpr int num_threads = 256;
        for (int target_pe = 0; target_pe < 4; target_pe++) {
            if (target_pe == my_pe) continue;
            receive_data<<<n_pes, num_threads, 0, stream2>>>(recv_buf, send_buf, my_pe, n_pes, num_elem_per_block, target_pe);
        }
        CUDA_CHECK(cudaEventRecord(end2, stream2));
        
        CUDA_CHECK(cudaStreamSynchronize(stream2));
        
        nvshmem_barrier_all();
        
        float time1, time2;
        CUDA_CHECK(cudaEventElapsedTime(&time1, start1, end1));
        CUDA_CHECK(cudaEventElapsedTime(&time2, start2, end2));
        printf("PE %d: Kernel1 (copy) time: %.3f ms, Kernel2 (comm avg) time: %.3f ms\n", 
            my_pe, time1, time2 / 3.f);
        
        if (my_pe == 0) {
            // verification
            float* host_recv_buf = new float[ROWS_PER_GPU * COLS];
            CUDA_CHECK(cudaMemcpy(host_recv_buf, recv_buf, data_size, cudaMemcpyDeviceToHost));
            
            printf("PE 0 verification: first element from PE3: %.1f, last element from PE3: %.1f\n",
                host_recv_buf[0], host_recv_buf[ROWS_PER_GPU * COLS - 1]);
            
            delete[] host_recv_buf;
        }
    }
    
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