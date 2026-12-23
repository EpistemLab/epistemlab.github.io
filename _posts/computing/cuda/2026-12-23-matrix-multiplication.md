---
title: "Matrix Multiplication in CUDA"
date: 2026-12-23 00:34:00 -0600
categories: [Computing, CUDA]
tags: [Computing, CUDA]
math: true
mermaid: true
---

## Definition of Matrix Multiplication

to calculate $A^{(M,N)}B^{(N,K)} = C^{(N,K)}$, for each position in $C[row][col]$:

$$
C[i*K + p] = \sum_{p=0}^{N-1}(A[i*N + p] * B[p*K + j])
$$

### Table of Contents

[ ] 1. Naive apporach
[ ] 2. Performance Analysis: Memory-Bound v.s Computing-Bound

#### Naive Approach

We just write a simple kernel to calcuate each $C[row][col]$ base the formula shows above

```c
__globel__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t row = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    float val = 0.0;
    if (row >= M || col >= K || row * K + col >= M*K){
        return;
    }

    for (int p=0; p < N; p++){
        val += A[row * N + p] * B[p * K + col];
    }
    C[row * K + col] = val;
}
```

The performance shows below, and it means it's just a HelloWold, or a piece of shit.
![model structure](/images/cuda_2d_matrix_multiplication_naive_performance.png)

### Performance Analysis

In this multiplication kernel, we access metrix A linearly in memeory, it will hit the cache; but, for the matrix B, we access by column , it will always get a cache miss.

(but I dont know the solution in CUDA, right now... let me do a little research, and back to finish this part....)