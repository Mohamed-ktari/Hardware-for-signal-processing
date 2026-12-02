//linear_cuda.cu
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>

#define TILE 16

// 1. Standard tiled matrix multiplication: C = A * B
//    A: (M, K), B: (K, N), C: (M, N)
__global__ void matMulShared(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int M, int N, int K) {
    __shared__ float As[TILE][TILE + 1];
    __shared__ float Bs[TILE][TILE + 1];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;
    int numTiles = (K + TILE - 1) / TILE;

    for (int t = 0; t < numTiles; t++) {
        int aCol = t * TILE + threadIdx.x;
        int bRow = t * TILE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] = (row < M && aCol < K) ? A[row * K + aCol] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bRow < K && col < N) ? B[bRow * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// 2. Forward kernel: Y = X * W^T + b
//    X: (M, K), W: (N, K) [PyTorch Linear layout], b: (N), Y: (M, N)
__global__ void linearForwardShared(const float* __restrict__ X,
                                    const float* __restrict__ W,
                                    const float* __restrict__ b,
                                    float* __restrict__ Y,
                                    int M, int N, int K) {
    __shared__ float Xs[TILE][TILE + 1];
    __shared__ float Ws[TILE][TILE + 1];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;
    int numTiles = (K + TILE - 1) / TILE;

    for (int t = 0; t < numTiles; t++) {
        int xCol = t * TILE + threadIdx.x;
        int wCol = t * TILE + threadIdx.y;

        Xs[threadIdx.y][threadIdx.x] = (row < M && xCol < K) ? X[row * K + xCol] : 0.0f;
        // W is (N, K), so W^T[wCol, col] == W[col, wCol]
        Ws[threadIdx.y][threadIdx.x] = (col < N && wCol < K) ? W[col * K + wCol] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; k++) {
            sum += Xs[threadIdx.y][k] * Ws[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        Y[row * N + col] = sum + b[col];
    }
}
__global__ void matMulTransAShared(const float* __restrict__ G,
                                   const float* __restrict__ X,
                                   float* __restrict__ dW,
                                   int N, int K, int M) {
    __shared__ float Gs[TILE][TILE + 1];
    __shared__ float Xs[TILE][TILE + 1];

    int row = blockIdx.y * TILE + threadIdx.y; // [0, N)
    int col = blockIdx.x * TILE + threadIdx.x; // [0, K)

    float sum = 0.0f;
    int numTiles = (M + TILE - 1) / TILE;

    for (int t = 0; t < numTiles; t++) {
        int mIdxA = t * TILE + threadIdx.x;
        int mIdxB = t * TILE + threadIdx.y;

        // G^T[row, mIdxA] == G[mIdxA, row]
        Gs[threadIdx.y][threadIdx.x] = (mIdxA < M && row < N) ? G[mIdxA * N + row] : 0.0f;
        Xs[threadIdx.y][threadIdx.x] = (mIdxB < M && col < K) ? X[mIdxB * K + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int m = 0; m < TILE; m++) {
            sum += Gs[threadIdx.y][m] * Xs[m][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < N && col < K) {
        dW[row * K + col] = sum;
    }
}

// 4. Backward bias gradient kernel: db[j] = sum_{i=0}^{M-1} G[i, j]
__global__ void biasBackwardKernel(const float* __restrict__ G,
                                   float* __restrict__ db,
                                   int M, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < N) {
        float sum = 0.0f;
        for (int row = 0; row < M; row++) {
            sum += G[row * N + col];
        }
        db[col] = sum;
    }
}



// Matrix-vector multiplication: y = A * x
// A: (M, K), x: (K), y: (M)
// One block per row; threads stride over K, then reduce in shared memory.
#define MV_THREADS 256

__global__ void matVecKernel(const float* __restrict__ A,
                             const float* __restrict__ x,
                             float* __restrict__ y,
                             int M, int K) {
    __shared__ float partial[MV_THREADS];

    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        sum += A[row * K + k] * x[k];
    }
    partial[tid] = sum;
    __syncthreads();

    // Tree reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) partial[tid] += partial[tid + s];
        __syncthreads();
    }

    if (tid == 0) y[row] = partial[0];
}

torch::Tensor matvec_cuda(torch::Tensor A, torch::Tensor x) {
    TORCH_CHECK(A.is_cuda() && x.is_cuda(), "Tensors must be on CUDA");
    TORCH_CHECK(A.dtype() == torch::kFloat32 && x.dtype() == torch::kFloat32,
                "Only float32 supported");
    TORCH_CHECK(A.dim() == 2 && x.dim() == 1, "A must be 2D and x must be 1D");
    TORCH_CHECK(A.size(1) == x.size(0), "Inner dimensions must match");

    A = A.contiguous();
    x = x.contiguous();

    int M = A.size(0);
    int K = A.size(1);

    auto y = torch::empty({M}, A.options());

    matVecKernel<<<M, MV_THREADS>>>(
        A.data_ptr<float>(),
        x.data_ptr<float>(),
        y.data_ptr<float>(),
        M, K
    );
    return y;
}


// ============================================================================
// Softmax + Cross-Entropy
// ============================================================================
#define CE_THREADS 128   // must be a power of two

// Forward: one block per sample (row).
// logits: (M, C), labels: (M) int64  ->  probs: (M, C), losses: (M)
__global__ void softmaxCEForwardKernel(const float* __restrict__ logits,
                                       const int64_t* __restrict__ labels,
                                       float* __restrict__ probs,
                                       float* __restrict__ losses,
                                       int M, int C) {
    __shared__ float sdata[CE_THREADS];

    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= M) return;

    const float* x = logits + (size_t)row * C;
    float* p = probs + (size_t)row * C;

    // 1. Row max (for numerical stability)
    float m = -INFINITY;
    for (int c = tid; c < C; c += blockDim.x) m = fmaxf(m, x[c]);
    sdata[tid] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    float rowMax = sdata[0];
    __syncthreads();   // everyone has read sdata[0] before it is reused

    // 2. Sum of exp(x - max)
    float sum = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        float e = expf(x[c] - rowMax);
        p[c] = e;                 // store unnormalized, normalize below
        sum += e;
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float total = sdata[0];

    // 3. Normalize (each thread touches only the entries it wrote itself)
    for (int c = tid; c < C; c += blockDim.x) p[c] /= total;

    // 4. Loss = -log softmax[label] = -(x[y] - max) + log(total)
    if (tid == 0) {
        int y = (int)labels[row];
        losses[row] = -(x[y] - rowMax) + logf(total);
    }
}

// Backward: G[i, c] = (p[i, c] - 1{c == y_i}) / M
__global__ void softmaxCEBackwardKernel(const float* __restrict__ probs,
                                        const int64_t* __restrict__ labels,
                                        float* __restrict__ G,
                                        int M, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * C) {
        int row = idx / C;
        int col = idx % C;
        float g = probs[idx] - ((int)labels[row] == col ? 1.0f : 0.0f);
        G[idx] = g / (float)M;
    }
}

// Host: returns {mean loss (scalar), probs (M, C)}
std::vector<torch::Tensor> cross_entropy_forward_cuda(torch::Tensor logits,
                                                      torch::Tensor labels) {
    TORCH_CHECK(logits.is_cuda() && labels.is_cuda(), "Tensors must be on CUDA");
    TORCH_CHECK(logits.dtype() == torch::kFloat32, "logits must be float32");
    TORCH_CHECK(labels.dtype() == torch::kInt64, "labels must be int64");
    TORCH_CHECK(logits.dim() == 2 && labels.dim() == 1, "logits (M,C), labels (M)");
    TORCH_CHECK(logits.size(0) == labels.size(0), "Batch size mismatch");

    logits = logits.contiguous();
    labels = labels.contiguous();

    int M = logits.size(0);
    int C = logits.size(1);

    auto probs = torch::empty({M, C}, logits.options());
    auto losses = torch::empty({M}, logits.options());

    softmaxCEForwardKernel<<<M, CE_THREADS>>>(
        logits.data_ptr<float>(),
        labels.data_ptr<int64_t>(),
        probs.data_ptr<float>(),
        losses.data_ptr<float>(),
        M, C
    );

    return {losses.mean(), probs};
}

// Host: returns G = dLoss/dlogits, shape (M, C)
torch::Tensor cross_entropy_backward_cuda(torch::Tensor probs,
                                          torch::Tensor labels) {
    TORCH_CHECK(probs.is_cuda() && labels.is_cuda(), "Tensors must be on CUDA");
    TORCH_CHECK(probs.dtype() == torch::kFloat32, "probs must be float32");
    TORCH_CHECK(labels.dtype() == torch::kInt64, "labels must be int64");

    probs = probs.contiguous();
    labels = labels.contiguous();

    int M = probs.size(0);
    int C = probs.size(1);

    auto G = torch::empty({M, C}, probs.options());

    int threads = 256;
    int blocks = (M * C + threads - 1) / threads;
    softmaxCEBackwardKernel<<<blocks, threads>>>(
        probs.data_ptr<float>(),
        labels.data_ptr<int64_t>(),
        G.data_ptr<float>(),
        M, C
    );
    return G;
}


// ============================================================================
// C++ Host Entry Points (Called from linear.cpp)
// ============================================================================

torch::Tensor linear_forward_cuda(torch::Tensor X,
                                  torch::Tensor W,
                                  torch::Tensor b) {
    TORCH_CHECK(X.is_cuda() && W.is_cuda() && b.is_cuda(), "All tensors must be on CUDA");
    TORCH_CHECK(X.dtype() == torch::kFloat32, "Only float32 is supported");

    X = X.contiguous();
    W = W.contiguous();
    b = b.contiguous();

    int M = X.size(0); // batch_size
    int K = X.size(1); // in_features
    int N = W.size(0); // out_features

    auto Y = torch::empty({M, N}, X.options());

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

    linearForwardShared<<<grid, block>>>(
        X.data_ptr<float>(),
        W.data_ptr<float>(),
        b.data_ptr<float>(),
        Y.data_ptr<float>(),
        M, N, K
    );

    return Y;
}

std::vector<torch::Tensor> linear_backward_cuda(torch::Tensor G,
                                                torch::Tensor X,
                                                torch::Tensor W) {
    TORCH_CHECK(G.is_cuda() && X.is_cuda() && W.is_cuda(), "All tensors must be on CUDA");
    TORCH_CHECK(G.dtype() == torch::kFloat32, "Only float32 is supported");

    G = G.contiguous();
    X = X.contiguous();
    W = W.contiguous();

    int M = X.size(0); // batch_size
    int K = X.size(1); // in_features
    int N = W.size(0); // out_features

    auto dX = torch::empty({M, K}, X.options());
    auto dW = torch::empty({N, K}, W.options());
    auto db = torch::empty({N}, G.options());

    dim3 block(TILE, TILE);

    // 1. dX = G * W  -> (M, N) * (N, K) = (M, K), directly uses matMulShared!
    dim3 grid_dX((K + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matMulShared<<<grid_dX, block>>>(
        G.data_ptr<float>(),
        W.data_ptr<float>(),
        dX.data_ptr<float>(),
        M, K, N
    );

    // 2. dW = G^T * X -> (N, M) * (M, K) = (N, K)
    dim3 grid_dW((K + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    matMulTransAShared<<<grid_dW, block>>>(
        G.data_ptr<float>(),
        X.data_ptr<float>(),
        dW.data_ptr<float>(),
        N, K, M
    );

    // 3. db = sum(G, dim=0) -> (N,)
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    biasBackwardKernel<<<blocks, threads>>>(
        G.data_ptr<float>(),
        db.data_ptr<float>(),
        M, N
    );

    return {dX, dW, db};
}
// C++ Wrapper for matmul
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "Tensors must be on CUDA");
    TORCH_CHECK(A.dtype() == torch::kFloat32 && B.dtype() == torch::kFloat32, "Only float32 supported");
    TORCH_CHECK(A.size(1) == B.size(0), "Inner dimensions must match");

    A = A.contiguous();
    B = B.contiguous();

    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

    matMulShared<<<grid, block>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, N, K
    );
    return C;
}
