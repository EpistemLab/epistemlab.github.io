---
title: "Matrix Multiplication in CUDA"
date: 2026-12-23 00:34:00 -0600
categories: [Computing, CUDA]
tags: [Computing, CUDA]
math: true
mermaid: true
---

## Definition of Matrix Multiplication

To calculate $A^{(M,N)}B^{(N,K)} = C^{(M,K)}$, for each position in $C[row][col]$:

$$
C[row][col] = \sum_{p=0}^{N-1}(A[row*N + p] * B[p*K + col])
$$

### Table of Contents

- [x] 1. Naive Approach
- [ ] 2. Performance Analysis: Memory-Bound vs. Compute-Bound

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
![model structure](/images/cuda_2d_matrix_multiplication_naive_performance.png)

### Performance Analysis

In this matrix multiplication kernel, we access matrix A linearly in memory, resulting in good cache locality; but, for matrix B, we access it column-wise, which leads to frequent cache misses.

(I don't know the solution in CUDA yet. Let me do a little research, and come back to finish this part)

#### Operation-Level FLOPs Counting

For each element in matrix C, we need N step to get the anwser, and at each step we perform 1 multiplication and 1 addition operation.

$$C[row][col] = \sum_{p=0}^{N-1} A[row][p] * B[p][col]$$

The total operaitons for each element of C would be:
$$2 * N$$

We have `M` rows and `K` columns in matrix C, so the total FLOPs would be:
$$2 * N * M * K / 10^9$$

Considering that both matrices A and B are 2048 by 2048, wen have:
$$M=2048, N=2048, K=2048$$

And the total flops would be:
$$2 * N * M * K / 10^9 = 2*2048^3/10^9 \approx 17.18\text{GFLOPs}$$

#### Kernel-Level Compute Complexity Analysis

```shell
$ nsys profile --force-overwrite true -o matmul_nsys ./matmul
Collecting data...
M=2048, N=2048, K=2048 | GPU time: 3.683 ms | max_err: 9.536743e-06
Generating '/tmp/nsys-root/nsys-report-51b7.qdstrm'
Failed to create '/workspace/cuda_learn/cuda/matmul_nsys.nsys-rep': File exists.
Use `--force-overwrite true` to overwrite existing files.
[1/1] [========================100%] nsys-report-4199.nsys-rep
Generated:
        /tmp/nsys-root/nsys-report-4199.nsys-rep
```

```shell
$ nsys stats --force-export=true --report cuda_api_sum,cuda_gpu_kern_sum matmul_nsys.nsys-rep
Processing [matmul_nsys.sqlite] with [/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64/reports/cuda_api_sum.py]... 

 ** CUDA API Summary (cuda_api_sum):

 Time (%)  Total Time (ns)  Num Calls   Avg (ns)   Med (ns)   Min (ns)  Max (ns)   StdDev (ns)           Name         
 --------  ---------------  ---------  ----------  ---------  --------  ---------  -----------  ----------------------
     90.2        121064546          3  40354848.7    87742.0     74782  120902022   69755898.6  cudaMalloc            
      6.1          8242542          3   2747514.0  2783085.0   2673812    2785645      63840.6  cudaMemcpy            
      2.5          3348499          1   3348499.0  3348499.0   3348499    3348499          0.0  cudaDeviceSynchronize 
      0.9          1182648          3    394216.0   466782.0    243915     471951     130190.1  cudaFree              
      0.2           230616          1    230616.0   230616.0    230616     230616          0.0  cuLibraryLoadData     
      0.1            81812          1     81812.0    81812.0     81812      81812          0.0  cudaLaunchKernel      
      0.0            22521          2     11260.5    11260.5      3391      19130      11129.2  cudaEventRecord       
      0.0            19720          2      9860.0     9860.0       530      19190      13194.6  cudaEventCreate       
      0.0            15301          2      7650.5     7650.5       960      14341       9461.8  cudaEventDestroy      
      0.0             2331          1      2331.0     2331.0      2331       2331          0.0  cudaEventSynchronize  
      0.0             1970          1      1970.0     1970.0      1970       1970          0.0  cuModuleGetLoadingMode
      0.0              590          1       590.0      590.0       590        590          0.0  cuKernelGetName       
      0.0              550          1       550.0      550.0       550        550          0.0  cuLibraryGetKernel    

Processing [matmul_nsys.sqlite] with [/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64/reports/cuda_gpu_kern_sum.py]... 

 ** CUDA GPU Kernel Summary (cuda_gpu_kern_sum):

 Time (%)  Total Time (ns)  Instances  Avg (ns)   Med (ns)   Min (ns)  Max (ns)  StdDev (ns)                                         Name                                       
 --------  ---------------  ---------  ---------  ---------  --------  --------  -----------  ----------------------------------------------------------------------------------
    100.0          3350836          1  3350836.0  3350836.0   3350836   3350836          0.0  matrix_multiplication_kernel(const float *, const float *, float *, int, int, int)
```


