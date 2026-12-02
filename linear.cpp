//linear.cpp
#include <torch/extension.h>
#include <vector>

// Forward declarations of functions implemented in linear_cuda.cu
torch::Tensor linear_forward_cuda(
    torch::Tensor X,
    torch::Tensor W,
    torch::Tensor b
);

std::vector<torch::Tensor> linear_backward_cuda(
    torch::Tensor G,
    torch::Tensor X,
    torch::Tensor W
);





torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
torch::Tensor matvec_cuda(torch::Tensor A, torch::Tensor x);
std::vector<torch::Tensor> cross_entropy_forward_cuda(torch::Tensor logits, torch::Tensor labels);
torch::Tensor cross_entropy_backward_cuda(torch::Tensor probs, torch::Tensor labels);


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &linear_forward_cuda, "Linear forward (CUDA)");
    m.def("backward", &linear_backward_cuda, "Linear backward (CUDA)");
    m.def("matmul", &matmul_cuda);
    m.def("matvec", &matvec_cuda, "Matrix-vector multiply (CUDA)");
    m.def("ce_forward", &cross_entropy_forward_cuda, "Softmax cross-entropy forward (CUDA)");
    m.def("ce_backward", &cross_entropy_backward_cuda, "Softmax cross-entropy backward (CUDA)");
}