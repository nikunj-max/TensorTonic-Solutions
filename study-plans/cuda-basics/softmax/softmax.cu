#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>

struct OnlineSoftmax {
    float max_val;
    double sum;
};

__device__ __forceinline__ OnlineSoftmax combine(OnlineSoftmax a, OnlineSoftmax b) {
    if (a.sum == 0.0) return b;
    if (b.sum == 0.0) return a;
    if (a.max_val >= b.max_val) {
        return {a.max_val, a.sum + b.sum * static_cast<double>(expf(b.max_val - a.max_val))};
    } else {
        return {b.max_val, b.sum + a.sum * static_cast<double>(expf(a.max_val - b.max_val))};
    }
}

__device__ __forceinline__ OnlineSoftmax warp_reduce(OnlineSoftmax val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        OnlineSoftmax other;
        other.max_val = __shfl_down_sync(0xffffffff, val.max_val, offset);
        other.sum     = __shfl_down_sync(0xffffffff, val.sum, offset);
        val = combine(val, other);
    }
    return val;
}

__device__ __forceinline__ OnlineSoftmax block_reduce(OnlineSoftmax val) {
    __shared__ float shared_max[32];
    __shared__ double shared_sum[32];

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    val = warp_reduce(val);

    if (lane == 0) {
        shared_max[warp_id] = val.max_val;
        shared_sum[warp_id] = val.sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        val = (lane < num_warps)
            ? OnlineSoftmax{shared_max[lane], shared_sum[lane]}
            : OnlineSoftmax{-FLT_MAX, 0.0};
        val = warp_reduce(val);
    }
    return val;
}

__global__ void reduce_blocks_kernel(
    const float* __restrict__ input,
    OnlineSoftmax* __restrict__ partial,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    OnlineSoftmax state = {-FLT_MAX, 0.0};
    for (int i = idx; i < N; i += stride) {
        float x = input[i];
        if (state.sum == 0.0) {
            state.max_val = x;
            state.sum = 1.0;
        } else if (x > state.max_val) {
            state.sum = state.sum * static_cast<double>(expf(state.max_val - x)) + 1.0;
            state.max_val = x;
        } else {
            state.sum += static_cast<double>(expf(x - state.max_val));
        }
    }

    state = block_reduce(state);
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = state;
    }
}

__global__ void reduce_final_kernel(
    const OnlineSoftmax* __restrict__ partial,
    OnlineSoftmax* __restrict__ global_stats,
    int num_blocks
) {
    OnlineSoftmax state = {-FLT_MAX, 0.0};
    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        state = combine(state, partial[i]);
    }

    state = block_reduce(state);
    if (threadIdx.x == 0) {
        global_stats[0] = state;
    }
}

__global__ void softmax_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const OnlineSoftmax* __restrict__ global_stats,
    int N
) {
    float max_val = global_stats[0].max_val;
    float sum = static_cast<float>(global_stats[0].sum);

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    for (int i = idx; i < N; i += stride) {
        output[i] = expf(input[i] - max_val) / sum;
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) return;

    const int threads = 256;
    const int max_blocks = 1024;
    int blocks = (N + threads - 1) / threads;
    if (blocks > max_blocks) blocks = max_blocks;

    OnlineSoftmax* d_buf = nullptr;
    cudaMalloc(&d_buf, static_cast<size_t>(blocks + 1) * sizeof(OnlineSoftmax));
    OnlineSoftmax* d_partial = d_buf;
    OnlineSoftmax* d_global = d_buf + blocks;

    reduce_blocks_kernel<<<blocks, threads>>>(input, d_partial, N);
    reduce_final_kernel<<<1, threads>>>(d_partial, d_global, blocks);
    softmax_kernel<<<blocks, threads>>>(input, output, d_global, N);

    cudaDeviceSynchronize();
    cudaFree(d_buf);
}