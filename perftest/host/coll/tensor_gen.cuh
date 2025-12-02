#pragma once

#include <iostream>
#include <vector>
#include <random>
#include <cuda_runtime.h>

inline __global__ void generateTensorKernel(int* data, unsigned long long* sum_diff, 
                                   int B, int S, float x_percent, float y_percent) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * S;
    
    if (idx < total_elements) {
        int b = idx / S;
        int s = idx % S;

        int value1, value2;
        int diff = 0;
        
        if (s < 6400) {
            float current_prob = x_percent + (y_percent - x_percent) * (float(s) / 6399.0f);
            
            unsigned int seed = (b * 10007 + s * 1009 + threadIdx.x) * 12345;
            float rand_val = (float)(seed % 10000) / 10000.0f;
            
            if (rand_val < current_prob / 100.0f) {
                value1 = 4096;
                value2 = 4096;
                diff = 0;
            } else {
                value2 = (seed % 3072);
                value1 = 8192 - (seed % 3072);
                diff = value1 - value2;
            }
        } else {
            value1 = 4096;
            value2 = 4096;
            diff = 0;
        }
        
        int pos = idx * 2;
        data[pos] = value1;
        data[pos + 1] = value2;
        atomicAdd(sum_diff, diff);
    }
}

class ColumnMaskGenerator {
private:
    int* d_data;
    unsigned long long* d_sum_diff;
    int B, S;
    
public:
    ColumnMaskGenerator(int batch_size, int seq_length) : B(batch_size), S(seq_length) {
        cudaMalloc(&d_data, B * 1 * S * 2 * sizeof(int));
        cudaMalloc(&d_sum_diff, sizeof(unsigned long long));
    }
    
    ~ColumnMaskGenerator() {
        cudaFree(d_data);
        cudaFree(d_sum_diff);
    }
    
    unsigned long long generate(float x_percent, float y_percent) {
        
        unsigned long long host_sum_diff = 0;
        cudaMemcpy(d_sum_diff, &host_sum_diff, sizeof(unsigned long long), cudaMemcpyHostToDevice);
        
        int total_elements = B * S;
        int blockSize = 256;
        int gridSize = (total_elements + blockSize - 1) / blockSize;
        
        generateTensorKernel<<<gridSize, blockSize>>>(d_data, d_sum_diff, B, S, x_percent, y_percent);
        
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
            return 0;
        }
        
        cudaDeviceSynchronize();

        cudaMemcpy(&host_sum_diff, d_sum_diff, sizeof(unsigned long long), cudaMemcpyDeviceToHost); 
        return host_sum_diff;
    }

    int* data() {
        return d_data;
    }
};