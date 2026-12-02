// layers.cpp
#include <torch/extension.h>
#include <vector>

// Implemented in layers_cuda.cu
std::vector<torch::Tensor> maxpool_forward_cuda(torch::Tensor x, int64_t k);
torch::Tensor maxpool_backward_cuda(torch::Tensor g, torch::Tensor idx, int64_t D);

torch::Tensor relu_forward_cuda(torch::Tensor x);
torch::Tensor relu_backward_cuda(torch::Tensor g, torch::Tensor y);

std::vector<torch::Tensor> bn_forward_train_cuda(torch::Tensor x,
                                                 torch::Tensor gamma,
                                                 torch::Tensor beta,
                                                 torch::Tensor running_mean,
                                                 torch::Tensor running_var,
                                                 double momentum, double eps);
torch::Tensor bn_forward_eval_cuda(torch::Tensor x,
                                   torch::Tensor gamma,
                                   torch::Tensor beta,
                                   torch::Tensor running_mean,
                                   torch::Tensor running_var,
                                   double eps);
std::vector<torch::Tensor> bn_backward_cuda(torch::Tensor dy,
                                            torch::Tensor xhat,
                                            torch::Tensor invstd,
                                            torch::Tensor gamma);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("maxpool_forward", &maxpool_forward_cuda, "MaxPool1d forward (CUDA)");
    m.def("maxpool_backward", &maxpool_backward_cuda, "MaxPool1d backward (CUDA)");
    m.def("relu_forward", &relu_forward_cuda, "ReLU forward (CUDA)");
    m.def("relu_backward", &relu_backward_cuda, "ReLU backward (CUDA)");
    m.def("bn_forward_train", &bn_forward_train_cuda, "BatchNorm forward, training (CUDA)");
    m.def("bn_forward_eval", &bn_forward_eval_cuda, "BatchNorm forward, eval (CUDA)");
    m.def("bn_backward", &bn_backward_cuda, "BatchNorm backward (CUDA)");
}