// layers_cuda.cu
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>

#define THREADS 256
#define BN_THREADS 128

// ============================================================================
// 1. MaxPool1d  (kernel size k, stride k, no padding)
//    x: (M, D)  ->  out: (M, Dout) with Dout = D / k, idx: (M, Dout)
//    idx stores the position (within the row) of the max, for the backward pass.
// ============================================================================
__global__ void maxPoolForwardKernel(const float* __restrict__ x,
                                     float* __restrict__ out,
                                     int* __restrict__ idx,
                                     int M, int D, int Dout, int k) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < M * Dout) {
        int row = t / Dout;
        int j = t % Dout;
        const float* xr = x + (size_t)row * D + j * k;
        float best = xr[0];
        int bi = 0;
        for (int u = 1; u < k; u++) {
            if (xr[u] > best) { best = xr[u]; bi = u; }
        }
        out[t] = best;
        idx[t] = j * k + bi;
    }
}

// Windows do not overlap (stride == k), so no atomics are needed.
// dx must be zero-initialized.
__global__ void maxPoolBackwardKernel(const float* __restrict__ g,
                                      const int* __restrict__ idx,
                                      float* __restrict__ dx,
                                      int M, int D, int Dout) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < M * Dout) {
        int row = t / Dout;
        dx[(size_t)row * D + idx[t]] = g[t];
    }
}

// ============================================================================
// 2. ReLU
// ============================================================================
__global__ void reluForwardKernel(const float* __restrict__ x,
                                  float* __restrict__ y, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) y[t] = fmaxf(x[t], 0.0f);
}

// uses the forward OUTPUT: y > 0  <=>  x > 0
__global__ void reluBackwardKernel(const float* __restrict__ g,
                                   const float* __restrict__ y,
                                   float* __restrict__ dx, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) dx[t] = (y[t] > 0.0f) ? g[t] : 0.0f;
}

// ============================================================================
// 3. BatchNorm1d over a (M, H) input: one thread per feature, loop over batch.
//    Adjacent threads read adjacent features, so the global loads are coalesced.
// ============================================================================

// Training forward: batch statistics + running statistics update.
__global__ void bnForwardTrainKernel(const float* __restrict__ x,
                                     const float* __restrict__ gamma,
                                     const float* __restrict__ beta,
                                     float* __restrict__ y,
                                     float* __restrict__ xhat,
                                     float* __restrict__ invstd,
                                     float* __restrict__ running_mean,
                                     float* __restrict__ running_var,
                                     int M, int H, float eps, float momentum) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;

    float mean = 0.0f;
    for (int i = 0; i < M; i++) mean += x[(size_t)i * H + j];
    mean /= (float)M;

    float var = 0.0f;   // biased variance (used for normalization)
    for (int i = 0; i < M; i++) {
        float d = x[(size_t)i * H + j] - mean;
        var += d * d;
    }
    var /= (float)M;

    float inv = rsqrtf(var + eps);
    invstd[j] = inv;

    float g = gamma[j], b = beta[j];
    for (int i = 0; i < M; i++) {
        size_t p = (size_t)i * H + j;
        float xh = (x[p] - mean) * inv;
        xhat[p] = xh;
        y[p] = g * xh + b;
    }

    // PyTorch updates running_var with the UNBIASED variance
    float unbiased = (M > 1) ? var * (float)M / (float)(M - 1) : var;
    running_mean[j] = (1.0f - momentum) * running_mean[j] + momentum * mean;
    running_var[j]  = (1.0f - momentum) * running_var[j]  + momentum * unbiased;
}

// Evaluation forward: uses the running statistics.
__global__ void bnForwardEvalKernel(const float* __restrict__ x,
                                    const float* __restrict__ gamma,
                                    const float* __restrict__ beta,
                                    const float* __restrict__ running_mean,
                                    const float* __restrict__ running_var,
                                    float* __restrict__ y,
                                    int M, int H, float eps) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < M * H) {
        int j = t % H;
        float xh = (x[t] - running_mean[j]) * rsqrtf(running_var[j] + eps);
        y[t] = gamma[j] * xh + beta[j];
    }
}

// Backward:
//   dbeta  = sum_i dy
//   dgamma = sum_i dy * xhat
//   dx     = gamma * invstd / M * (M*dy - dbeta - xhat * dgamma)
__global__ void bnBackwardKernel(const float* __restrict__ dy,
                                 const float* __restrict__ xhat,
                                 const float* __restrict__ invstd,
                                 const float* __restrict__ gamma,
                                 float* __restrict__ dx,
                                 float* __restrict__ dgamma,
                                 float* __restrict__ dbeta,
                                 int M, int H) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;

    float sum_dy = 0.0f, sum_dyx = 0.0f;
    for (int i = 0; i < M; i++) {
        size_t p = (size_t)i * H + j;
        sum_dy  += dy[p];
        sum_dyx += dy[p] * xhat[p];
    }
    dbeta[j] = sum_dy;
    dgamma[j] = sum_dyx;

    float scale = gamma[j] * invstd[j] / (float)M;
    for (int i = 0; i < M; i++) {
        size_t p = (size_t)i * H + j;
        dx[p] = scale * ((float)M * dy[p] - sum_dy - xhat[p] * sum_dyx);
    }
}

// ============================================================================
// Host entry points
// ============================================================================
#define CHECK_CUDA_F32(t) \
    TORCH_CHECK((t).is_cuda() && (t).dtype() == torch::kFloat32, #t " must be a CUDA float32 tensor")

// ---- MaxPool ----
std::vector<torch::Tensor> maxpool_forward_cuda(torch::Tensor x, int64_t k) {
    CHECK_CUDA_F32(x);
    TORCH_CHECK(x.dim() == 2, "x must be (M, D)");
    TORCH_CHECK(k >= 1 && x.size(1) >= k, "invalid pooling size");
    x = x.contiguous();

    int M = x.size(0), D = x.size(1), Dout = D / (int)k;
    auto out = torch::empty({M, Dout}, x.options());
    auto idx = torch::empty({M, Dout}, x.options().dtype(torch::kInt32));

    int blocks = (M * Dout + THREADS - 1) / THREADS;
    maxPoolForwardKernel<<<blocks, THREADS>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), idx.data_ptr<int>(),
        M, D, Dout, (int)k);
    return {out, idx};
}

torch::Tensor maxpool_backward_cuda(torch::Tensor g, torch::Tensor idx, int64_t D) {
    CHECK_CUDA_F32(g);
    TORCH_CHECK(idx.is_cuda() && idx.dtype() == torch::kInt32, "idx must be CUDA int32");
    g = g.contiguous();
    idx = idx.contiguous();

    int M = g.size(0), Dout = g.size(1);
    auto dx = torch::zeros({M, (int)D}, g.options());

    int blocks = (M * Dout + THREADS - 1) / THREADS;
    maxPoolBackwardKernel<<<blocks, THREADS>>>(
        g.data_ptr<float>(), idx.data_ptr<int>(), dx.data_ptr<float>(),
        M, (int)D, Dout);
    return dx;
}

// ---- ReLU ----
torch::Tensor relu_forward_cuda(torch::Tensor x) {
    CHECK_CUDA_F32(x);
    x = x.contiguous();
    auto y = torch::empty_like(x);
    int n = x.numel();
    reluForwardKernel<<<(n + THREADS - 1) / THREADS, THREADS>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), n);
    return y;
}

torch::Tensor relu_backward_cuda(torch::Tensor g, torch::Tensor y) {
    CHECK_CUDA_F32(g);
    CHECK_CUDA_F32(y);
    g = g.contiguous();
    y = y.contiguous();
    auto dx = torch::empty_like(g);
    int n = g.numel();
    reluBackwardKernel<<<(n + THREADS - 1) / THREADS, THREADS>>>(
        g.data_ptr<float>(), y.data_ptr<float>(), dx.data_ptr<float>(), n);
    return dx;
}

// ---- BatchNorm ----
// Returns {y, xhat, invstd}. running_mean / running_var are updated IN PLACE.
std::vector<torch::Tensor> bn_forward_train_cuda(torch::Tensor x,
                                                 torch::Tensor gamma,
                                                 torch::Tensor beta,
                                                 torch::Tensor running_mean,
                                                 torch::Tensor running_var,
                                                 double momentum, double eps) {
    CHECK_CUDA_F32(x); CHECK_CUDA_F32(gamma); CHECK_CUDA_F32(beta);
    CHECK_CUDA_F32(running_mean); CHECK_CUDA_F32(running_var);
    TORCH_CHECK(running_mean.is_contiguous() && running_var.is_contiguous(),
                "running stats must be contiguous (they are updated in place)");
    x = x.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();

    int M = x.size(0), H = x.size(1);
    TORCH_CHECK(gamma.numel() == H && beta.numel() == H, "gamma/beta size mismatch");

    auto y = torch::empty_like(x);
    auto xhat = torch::empty_like(x);
    auto invstd = torch::empty({H}, x.options());

    int blocks = (H + BN_THREADS - 1) / BN_THREADS;
    bnForwardTrainKernel<<<blocks, BN_THREADS>>>(
        x.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(),
        y.data_ptr<float>(), xhat.data_ptr<float>(), invstd.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        M, H, (float)eps, (float)momentum);
    return {y, xhat, invstd};
}

torch::Tensor bn_forward_eval_cuda(torch::Tensor x,
                                   torch::Tensor gamma,
                                   torch::Tensor beta,
                                   torch::Tensor running_mean,
                                   torch::Tensor running_var,
                                   double eps) {
    CHECK_CUDA_F32(x); CHECK_CUDA_F32(gamma); CHECK_CUDA_F32(beta);
    CHECK_CUDA_F32(running_mean); CHECK_CUDA_F32(running_var);
    x = x.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();
    running_mean = running_mean.contiguous();
    running_var = running_var.contiguous();

    int M = x.size(0), H = x.size(1);
    auto y = torch::empty_like(x);
    int n = M * H;
    bnForwardEvalKernel<<<(n + THREADS - 1) / THREADS, THREADS>>>(
        x.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        y.data_ptr<float>(), M, H, (float)eps);
    return y;
}

// Returns {dx, dgamma, dbeta}
std::vector<torch::Tensor> bn_backward_cuda(torch::Tensor dy,
                                            torch::Tensor xhat,
                                            torch::Tensor invstd,
                                            torch::Tensor gamma) {
    CHECK_CUDA_F32(dy); CHECK_CUDA_F32(xhat); CHECK_CUDA_F32(invstd); CHECK_CUDA_F32(gamma);
    dy = dy.contiguous();
    xhat = xhat.contiguous();
    invstd = invstd.contiguous();
    gamma = gamma.contiguous();

    int M = dy.size(0), H = dy.size(1);
    auto dx = torch::empty_like(dy);
    auto dgamma = torch::empty({H}, dy.options());
    auto dbeta = torch::empty({H}, dy.options());

    int blocks = (H + BN_THREADS - 1) / BN_THREADS;
    bnBackwardKernel<<<blocks, BN_THREADS>>>(
        dy.data_ptr<float>(), xhat.data_ptr<float>(), invstd.data_ptr<float>(),
        gamma.data_ptr<float>(), dx.data_ptr<float>(),
        dgamma.data_ptr<float>(), dbeta.data_ptr<float>(), M, H);
    return {dx, dgamma, dbeta};
}