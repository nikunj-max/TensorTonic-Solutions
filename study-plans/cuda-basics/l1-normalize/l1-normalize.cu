#include <cuda_runtime.h>
#include <math.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
__device__ inline double atomicAddDouble(double* address, double val) {
    unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
                        __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
}
#else
__device__ inline double atomicAddDouble(double* address, double val) {
    return atomicAdd(address, val);
}
#endif

__device__ inline double warp_reduce_sum(double val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void reduce_abs_sum(const float* __restrict__ input, double* __restrict__ sumv, int N) {
    double local_sum = 0.0;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    // Grid-stride loop: accumulate magnitudes in double to avoid cancellation and rounding loss
    for (int i = idx; i < N; i += stride) {
        local_sum += static_cast<double>(fabsf(input[i]));
    }

    // Intra-warp reduction
    local_sum = warp_reduce_sum(local_sum);

    // Inter-warp reduction via shared memory (up to 32 warps / 1024 threads per block)
    __shared__ double warp_sums[32];
    int lane = threadIdx.x & (warpSize - 1);
    int warp_id = threadIdx.x >> 5;

    if (lane == 0) {
        warp_sums[warp_id] = local_sum;
    }
    __syncthreads();

    // First warp reduces per-warp sums and performs a single atomicAdd per block
    if (warp_id == 0) {
        int num_warps = (blockDim.x + warpSize - 1) / warpSize;
        double block_sum = (lane < num_warps) ? warp_sums[lane] : 0.0;
        block_sum = warp_reduce_sum(block_sum);

        if (lane == 0) {
            atomicAddDouble(sumv, block_sum);
        }
    }
}

__global__ void divide_by_scalar(const float* __restrict__ input,
                                 float* __restrict__ output,
                                 const double* __restrict__ sumv,
                                 int N) {
    double inv_sum = 1.0 / (*sumv);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < N; i += stride) {
        output[i] = static_cast<float>(static_cast<double>(input[i]) * inv_sum);
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) return;

    double* d_sum;
    cudaMalloc(&d_sum, sizeof(double));
    cudaMemset(d_sum, 0, sizeof(double));

    int threads = 256;
    int total_blocks = (N + threads - 1) / threads;
    int reduce_blocks = (total_blocks < 1024) ? total_blocks : 1024;
    int divide_blocks = (total_blocks < 4096) ? total_blocks : 4096;

    reduce_abs_sum<<<reduce_blocks, threads>>>(input, d_sum, N);
    divide_by_scalar<<<divide_blocks, threads>>>(input, output, d_sum, N);

    cudaDeviceSynchronize();
    cudaFree(d_sum);
}