# test_cuda.py
import torch
import torch.nn as nn
import custom_cuda
from linear import LinearFunction


def test_linear_accuracy():
    print("--- 1. Testing LinearFunction (Forward & Backward) ---")
    torch.manual_seed(42)

    # Non-multiples of 16 to test boundary checks
    batch_size, in_features, out_features = 67, 131, 259

    X_ref = torch.randn(batch_size, in_features, device="cuda", requires_grad=True)
    ref_layer = nn.Linear(in_features, out_features, device="cuda")

    # Reference PyTorch forward & backward
    y_ref = ref_layer(X_ref)
    grad_out = torch.randn_like(y_ref)
    (y_ref * grad_out).sum().backward()

    # Custom CUDA forward & backward
    X_custom = X_ref.detach().clone().requires_grad_(True)
    W_custom = ref_layer.weight.detach().clone().requires_grad_(True)
    b_custom = ref_layer.bias.detach().clone().requires_grad_(True)

    y_custom = LinearFunction.apply(X_custom, W_custom, b_custom)
    (y_custom * grad_out).sum().backward()

    fwd_diff = (y_ref - y_custom).abs().max().item()
    dx_diff = (X_ref.grad - X_custom.grad).abs().max().item()
    dw_diff = (ref_layer.weight.grad - W_custom.grad).abs().max().item()
    db_diff = (ref_layer.bias.grad - b_custom.grad).abs().max().item()

    print(f"Forward max diff : {fwd_diff:.2e}")
    print(f"dX max diff      : {dx_diff:.2e}")
    print(f"dW max diff      : {dw_diff:.2e}")
    print(f"db max diff      : {db_diff:.2e}")

    assert fwd_diff < 1e-4, "Forward mismatch!"
    assert dx_diff < 1e-4, "dX mismatch!"
    assert dw_diff < 1e-4, "dW mismatch!"
    assert db_diff < 1e-4, "db mismatch!"
    print("PASSED: LinearFunction matches PyTorch!\n")


def test_matmul_accuracy():
    # Only runs if you added custom_cuda.matmul in linear_cuda.cu & linear.cpp
    if not hasattr(custom_cuda, "matmul"):
        return

    print("--- 2. Testing Standalone matMulShared ---")
    torch.manual_seed(42)

    M, K, N = 515, 259, 520
    A = torch.randn(M, K, device="cuda")
    B = torch.randn(K, N, device="cuda")

    C_ref = A @ B
    C_custom = custom_cuda.matmul(A, B)

    diff = (C_ref - C_custom).abs().max().item()
    print(f"MatMul ({M}x{K}) * ({K}x{N}) max diff: {diff:.2e}")
    assert diff < 1e-4, "MatMul mismatch!"
    print("PASSED: matMulShared matches PyTorch!\n")


def test_matvec_accuracy():
    print("--- Testing matVecKernel ---")
    torch.manual_seed(42)
    M, K = 515, 1031   # non-multiples of 16/256 on purpose
    A = torch.randn(M, K, device="cuda")
    x = torch.randn(K, device="cuda")

    y_ref = A @ x
    y_custom = custom_cuda.matvec(A, x)

    diff = (y_ref - y_custom).abs().max().item()
    print(f"MatVec ({M}x{K}) * ({K}) max diff: {diff:.2e}")
    assert diff < 1e-3, "MatVec mismatch!"
    print("PASSED: matVecKernel matches PyTorch!\n")


import torch.nn.functional as F
from linear import CrossEntropyFunction

def test_cross_entropy():
    print("--- Testing Cross-Entropy (Forward & Backward) ---")
    torch.manual_seed(0)
    M, C = 67, 13   # also try C = 300 to exercise the strided loops
    logits_ref = torch.randn(M, C, device="cuda", requires_grad=True)
    labels = torch.randint(0, C, (M,), device="cuda")

    loss_ref = F.cross_entropy(logits_ref, labels)
    loss_ref.backward()

    logits_c = logits_ref.detach().clone().requires_grad_(True)
    loss_c = CrossEntropyFunction.apply(logits_c, labels)
    loss_c.backward()

    print(f"Loss diff : {(loss_ref - loss_c).abs().item():.2e}")
    g_diff = (logits_ref.grad - logits_c.grad).abs().max().item()
    print(f"Grad diff : {g_diff:.2e}")
    assert (loss_ref - loss_c).abs().item() < 1e-5, "Loss mismatch!"
    assert g_diff < 1e-6, "Gradient mismatch!"
    print("PASSED: Cross-entropy matches PyTorch!\n")



def benchmark_linear(M=1024, K=1024, N=1024, warmup=20, iters=100):
    print(f"--- 3. Benchmarking Forward Pass ({M}x{K} -> {N}) ---")
    X = torch.randn(M, K, device="cuda")
    ref_layer = nn.Linear(K, N, device="cuda")
    W = ref_layer.weight.detach()
    b = ref_layer.bias.detach()

    # Warmup
    for _ in range(warmup):
        _ = ref_layer(X)
        _ = LinearFunction.apply(X, W, b)
    torch.cuda.synchronize()

    # Time PyTorch nn.Linear
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        _ = ref_layer(X)
    end.record()
    torch.cuda.synchronize()
    pytorch_ms = start.elapsed_time(end) / iters

    # Time Custom CUDA Linear
    start.record()
    for _ in range(iters):
        _ = LinearFunction.apply(X, W, b)
    end.record()
    torch.cuda.synchronize()
    custom_ms = start.elapsed_time(end) / iters

    print(f"PyTorch nn.Linear : {pytorch_ms:.4f} ms")
    print(f"Custom CUDA Linear: {custom_ms:.4f} ms\n")


if __name__ == "__main__":
    test_linear_accuracy()
    test_matmul_accuracy()
    test_matvec_accuracy()
    test_cross_entropy()
    benchmark_linear()
