---
title: "Matrix Multiplication in CUDA"
date: 2026-12-23 00:34:00 -0600
categories: [Computing, CUDA]
tags: [Computing, CUDA]
math: true
mermaid: true
---

**Source code:** [GitHub Repository](https://github.com/shyandsy/learn_ai_infra/tree/main/cuda/matrix_multiplication)

## Definition of Matrix Multiplication

To calculate $A^{(M,N)}B^{(N,K)} = C^{(M,K)}$, for each position in $C[row][col]$:

$$
C[row][col] = \sum_{p=0}^{N-1}(A[row*N + p] * B[p*K + col])
$$

### Table of Contents

- [x] 1. Naive Approach
- [x] 2. Performance Analysis
- [x] 3. Performance for The Naive Method
- [ ] 4. Optmization on Memory Access
  - [x] 1. Shared Memory Tiling

#### Naive Approach

We just write a simple kernel to calculate each $C[row][col]$ based on the formula shown above.

```c
__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t row = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    float val = 0.0;
    if (row >= M || col >= K){
        return;
    }

    for (int p=0; p < N; p++){
        val += A[row * N + p] * B[p * K + col];
    }
    C[row * K + col] = val;
}
```

The performance is shown below which basically means it's just a "Hello World" (or a piece of shit). 

remember it: 985 ms!
![model structure](/images/cuda_2d_matrix_multiplication_naive_performance.png)

### Performance Analysis

In this matrix multiplication kernel, we access matrix A linearly in memory, resulting in good cache locality; but, for matrix B, we access it column-wise, which leads to frequent cache misses.

Let's make some assumptions:

1. Considering that both matrices A and B are 16384 by 16384, $A^{(16384,16384)}$, $B^{(16384,16384)}$, then we have:

    ```text
    M = 16384
    N = 16384
    K = 16384
    ```

2. We test the performance on Nvidia RTX 4090, and we calculate the `Theoretical Peak Compute` and `Theoretical Peak Memory Bandwidth` on below

#### Theoretical Peak Compute (FP32)

$$\text{Peak Compute(FLOPS)} = \text{SM Count} \times \text{FP32 Core Per SM} * \text{Boost Clock Frequency} \times 2\text{FLOPs/cycle}$$

Parameters of NVIDIA RTX 4090:

```text
SM Count: 128
Cores per SM: 128
Boost Clock Frequency: 2.52 GHz
```

$$
\begin{aligned}
\text{Peak FLOPS} = 128 \times 128 \times 2.52\text{GHz} \times 2 \text{FLOPs/cycle} & \\
= 128 \times 128 \times (2.52 \times 10^9) \text{cycle/s} \times 2\text{Flops/cycle} & \\
= 82575.36 * 10^9 \text{FLOPS}
\approx 82.58\text{TFLOPS}
\end{aligned}
$$

It's worth noting the unit conversion shown below:

$$
\begin{aligned}
1 \text{TFLOPs} = 1 \times 10^{12} \text{FLOPs} & \\
1 \text{GHz} = 1 \times 10^9 \text{Hz} & \\
\end{aligned}
$$

#### Theoretical Peak Memory Bandwidth (DRAM Bandwidth)

$$\text{Peak Bandwidth(Bytes/s)} = \text{Effective Memory Data Rate(bps)} \times \frac{\text{Memory Bus Width(bits)}}{8}$$

The parameters for NVIDIA RTX 4090 are shown below:

```text
Effective Memory Data Rate(bps): 21 Gbps
Memory Bus Width: 384 bits
```

So, the Theoretical Peak Memory Bandwidth of NVIDIA RTX 4090 is:

$$
\begin{aligned}
\text{Peak Bandwidth(Bytes/s)} & \\
= 21 \text{ Gbps} \times \frac{384\text{b}}{8} & \\
= 1008 \text{GB/s}
\end{aligned}
$$

#### Operation-Level FLOPs Counting

For each element in matrix C, we need N steps to compute the anwser, and at each step we perform 1 multiplication and 1 addition operation.

$$C[row][col] = \sum_{p=0}^{N-1} A[row][p] * B[p][col]$$

The total operations for each element of C would be:
$$2 * N$$

We have `M` rows and `K` columns in matrix C, so the total FLOPs would be:
$$2 * N * M * K / 10^9$$

, we have:
$$M=16384, N=16384, K=16384$$

And the total FLOPs would be:
$$2 * N * M * K / 10^9 = 2*16384^3/10^9 \approx 8.79609\text{ TFLOPs}$$

### Performance for The Naive Method

#### Kernel-Level Compute Complexity Analysis

build and test by using Makefile command

```shell
make KERNEL=naive nsys
Capture range started in the application.
Capture range ended in the application.
Generating '/tmp/nsys-report-0431.qdstrm'
[1/1] [0%                          ] naive.nsys-repProcessing events...
[1/1] [========================100%] naive.nsys-rep
Generated:
        /workspace/cuda_learn/cuda/matrix_multiplication/build/naive.nsys-rep
Generating SQLite file build/naive.sqlite from build/naive.nsys-rep

 ** CUDA GPU Kernel Summary (cuda_gpu_kern_sum):

 Time (%)  Total Time (ns)  Instances    Avg (ns)      Med (ns)     Min (ns)    Max (ns)   StdDev (ns)                               Name                             
 --------  ---------------  ---------  ------------  ------------  ----------  ----------  -----------  --------------------------------------------------------------
    100.0      10125810753          4  2531452688.3  2531194968.5  2502503784  2560917032   33205380.3  mm_naive(const float *, const float *, float *, int, int, int)


 ** CUDA GPU MemOps Summary (by Time) (cuda_gpu_mem_time_sum):

 Time (%)  Total Time (ns)  Count   Avg (ns)     Med (ns)    Min (ns)   Max (ns)   StdDev (ns)           Operation          
 --------  ---------------  -----  -----------  -----------  ---------  ---------  -----------  ----------------------------
    100.0        144301369      1  144301369.0  144301369.0  144301369  144301369          0.0  [CUDA memcpy Device-to-Host]


 ** CUDA GPU MemOps Summary (by Size) (cuda_gpu_mem_size_sum):

 Total (MB)  Count  Avg (MB)  Med (MB)  Min (MB)  Max (MB)  StdDev (MB)           Operation          
 ----------  -----  --------  --------  --------  --------  -----------  ----------------------------
   1073.742      1  1073.742  1073.742  1073.742  1073.742        0.000  [CUDA memcpy Device-to-Host]


 ** CUDA API Summary (cuda_api_sum):

 Time (%)  Total Time (ns)  Num Calls    Avg (ns)      Med (ns)    Min (ns)    Max (ns)   StdDev (ns)           Name         
 --------  ---------------  ---------  ------------  ------------  ---------  ----------  ------------  ---------------------
     98.6      10125929464          5  2025185892.8  2502909792.0      38051  2560930492  1132457004.0  cudaDeviceSynchronize
      1.4        144527727          1   144527727.0   144527727.0  144527727   144527727           0.0  cudaMemcpy           
      0.0           763963          4      190990.8      136509.5      82522      408422      147698.2  cudaLaunchKernel     
      0.0           225187          6       37531.2       33741.0       3170       82643       33300.4  cudaEventRecord      
      0.0           196936          1      196936.0      196936.0     196936      196936           0.0  cuLibraryLoadData    
      0.0            45892          2       22946.0       22946.0        881       45011       31204.6  cudaEventCreate      
      0.0            41751          1       41751.0       41751.0      41751       41751           0.0  cuProfilerStart      
      0.0            20640          3        6880.0        6360.0       3690       10590        3479.3  cudaEventSynchronize 
      0.0             9700          2        4850.0        4850.0        950        8750        5515.4  cudaEventDestroy     
      0.0             8500          4        2125.0        2075.0       1570        2780         501.1  cuKernelGetName      
      0.0             1060          1        1060.0        1060.0       1060        1060           0.0  cuLibraryGetKernel 
```

![nsys stats](/images/nsys_stats_cuda_2d_matrix_multiplication_naive_performance.png)

There is a lot of information shown in the figure; we only focus on the metrics we will use later:

| Items                    |      Value      |     Description |
| :----------------------- | :-------------: | --------------: |
| Average Kernel Time (ns) | 2531452688.3 ns | GPU Kernel Time |

##### Achieved Performance (Measured Compute)

$$\text{Achieved Performance(FLOPS)} = \frac{\text{Total FLOPs}}{\text{Kernel Execution Time(s)}}$$

Here is how we obtain the `Total TFLOPs` and `Kernel Execution Time (s)`:

- We know the `Total FLOPs` was `8.79609 TFLOPs`, as calculated in [Operation-Level FLOPs Counting](#operation-level-flops-counting)
- And we know the `Kernel Execution Time(s)` was `2531452688.3 ns`, see [Kernel-Level Compute Complexity Analysis](#kernel-level-compute-complexity-analysis)

So, the Achieved Performance is:

$$
\begin{aligned}
\text{Achieved Performance} = \frac{8.79609\text{ TFLOPs}}{2531452688.3\text{ns}} & \\
= \frac{8.79609 \text{ TFLOPs}}{2.5314526883 \text{s}} & \\
\approx 3.47472028 \text{TFLOPS}
\end{aligned}
$$

##### Compute Utilization

How much of the compute resources are we actually utilizing?

$$
\begin{aligned}
\text{Compute Utilization} = \frac{\text{Achieved Performance}}{\text{Theoretical Peak Performance}} & \\
= \frac{3.47472028 \text{ TFLOPS}}{82.58\text{ TFLOPS}} & \\
= 0.04207702 & \\
\approx 4.21\%
\end{aligned}
$$

So, the conclusion is: this algorithm is Memory-Bound, and we need to optimize its memory access.

### Optmization on Memory Access

#### Shared Memory Tiling

```c
#define TILE 16

__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N,
                                             int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t row = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    float value = 0;
    size_t a_row, a_col, b_row, b_col;

    for (int block = 0; block < (N + TILE - 1)/TILE; block++){
        a_row = blockIdx.y * TILE + threadIdx.y;
        a_col = block * TILE + threadIdx.x;
        
        b_row = block * TILE + threadIdx.y;
        b_col = blockIdx.x * TILE + threadIdx.x;
        
        
        if (a_row < M && a_col < N){
            As[threadIdx.y][threadIdx.x] = A[a_row * N + a_col];
        }else{
            As[threadIdx.y][threadIdx.x] = 0;
        }

        if (b_row < N && b_col < K){
            Bs[threadIdx.y][threadIdx.x] = B[b_row * K + b_col];
        }else{
            Bs[threadIdx.y][threadIdx.x] = 0;
        }

        __syncthreads();

        if (row < M && col < K){
            for (int p=0; p<TILE; p++){
                value += As[threadIdx.y][p] * Bs[p][threadIdx.x];
            }
        }

        __syncthreads();
    }

    if (row < M && col < K){
        C[row * K + col] = value;
    }
}
```

The first version costs `985 ms`, and this version costs `682 ms`, the performance imporved by:

$$(\frac{982}{682}-1) \times 100 \% = 44.4\%$$

![model structure](/images/cuda_2d_matrix_multiplication_shared_performance.png)

```shell
make KERNEL=shared_memory_till nsys
Capture range started in the application.
Capture range ended in the application.
Generating '/tmp/nsys-report-1733.qdstrm'
[1/1] [0%                          ] shared_memory_till.nsys-repProcessing events...
[1/1] [========================100%] shared_memory_till.nsys-rep
Generated:
        /workspace/cuda_learn/cuda/matrix_multiplication/build/shared_memory_till.nsys-rep
Generating SQLite file build/shared_memory_till.sqlite from build/shared_memory_till.nsys-rep

 ** CUDA GPU Kernel Summary (cuda_gpu_kern_sum):

 Time (%)  Total Time (ns)  Instances    Avg (ns)      Med (ns)     Min (ns)    Max (ns)   StdDev (ns)                                   Name                                 
 --------  ---------------  ---------  ------------  ------------  ----------  ----------  -----------  ----------------------------------------------------------------------
    100.0       8736743568          4  2184185892.0  2182396343.5  2172401768  2199549113   12306792.1  mm_shared_memory(const float *, const float *, float *, int, int, int)


 ** CUDA GPU MemOps Summary (by Time) (cuda_gpu_mem_time_sum):

 Time (%)  Total Time (ns)  Count   Avg (ns)     Med (ns)    Min (ns)   Max (ns)   StdDev (ns)           Operation          
 --------  ---------------  -----  -----------  -----------  ---------  ---------  -----------  ----------------------------
    100.0        413859101      1  413859101.0  413859101.0  413859101  413859101          0.0  [CUDA memcpy Device-to-Host]


 ** CUDA GPU MemOps Summary (by Size) (cuda_gpu_mem_size_sum):

 Total (MB)  Count  Avg (MB)  Med (MB)  Min (MB)  Max (MB)  StdDev (MB)           Operation          
 ----------  -----  --------  --------  --------  --------  -----------  ----------------------------
   1073.742      1  1073.742  1073.742  1073.742  1073.742        0.000  [CUDA memcpy Device-to-Host]


 ** CUDA API Summary (cuda_api_sum):

 Time (%)  Total Time (ns)  Num Calls    Avg (ns)      Med (ns)    Min (ns)    Max (ns)   StdDev (ns)          Name         
 --------  ---------------  ---------  ------------  ------------  ---------  ----------  -----------  ---------------------
     95.4       8736885006          5  1747377001.2  2176395166.0      31251  2199575542  976854130.2  cudaDeviceSynchronize
      4.5        414947267          1   414947267.0   414947267.0  414947267   414947267          0.0  cudaMemcpy           
      0.0           879378          4      219844.5      130569.5     104433      513806     196580.8  cudaLaunchKernel     
      0.0           300700          6       50116.7       61967.5       4720       97313      37540.1  cudaEventRecord      
      0.0           251398          1      251398.0      251398.0     251398      251398          0.0  cuLibraryLoadData    
      0.0            45462          1       45462.0       45462.0      45462       45462          0.0  cuProfilerStart      
      0.0            39630          3       13210.0       12060.0      11680       15890       2328.7  cudaEventSynchronize 
      0.0            35952          2       17976.0       17976.0        690       35262      24446.1  cudaEventDestroy     
      0.0            32671          2       16335.5       16335.5      11070       21601       7446.5  cudaEventCreate      
      0.0            15681          4        3920.3        3775.5       3240        4890        765.5  cuKernelGetName      
      0.0             1920          1        1920.0        1920.0       1920        1920          0.0  cuLibraryGetKernel 
```

![nsys stats for shared memory till](/images/nsys_stats_cuda_2d_matrix_multiplication_sharememorytill_performance.png)

we only focus on the metrics we use in the evaludation of the naive method:

$$\text{Latency Reduction} = \frac{T_{before} - T_{after}}{T_{before}}$$

| Items             |     Value     |     decreased on naive method %      |     Description |
| :---------------- | :-----------: | :----------------------------------: | --------------: |
| Average Time (ns) | 2184185892 ns | 13.7% (2531452688.3 ns)     26524944 | GPU Kernel Time |

$$
\begin{aligned}
\text{Achieved Performance} = \frac{8.79609\text{TFLOPs}}{2184185892\text{ns}} & \\
= \frac{8.79609 \text{TFLOPs}}{2.184185892 \text{s}} & \\
\approx 4.02717096 \text{TFLOPS}
\end{aligned}
$$

4.02717096÷82.58

$$
\begin{aligned}
\text{Compute Utilization} = \frac{\text{Achieved Performance}}{\text{Theoretical Peak Performance}} & \\
= \frac{4.02717096 \text{ TFLOPS}}{82.58\text{ TFLOPS}} & \\
= 0.0487669 & \\
\approx 4.88\%
\end{aligned}
$$