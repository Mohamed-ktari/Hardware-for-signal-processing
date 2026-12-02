# test_layers.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import custom_layers


def report(name, diff, tol):
    print(f"{name:<22s}: {diff:.2e}")
    assert diff < tol, f"{name} mismatch!"


def test_maxpool():
    print("--- MaxPool1d (k=2) ---")
    torch.manual_seed(0)
    M, D, k = 67, 100, 2
    x_ref = torch.randn(M, D, device="cuda", requires_grad=True)
    out_ref = F.max_pool1d(x_ref.unsqueeze(1), k).squeeze(1)
    g = torch.randn_like(out_ref)
    (out_ref * g).sum().backward()

    out, idx = custom_layers.maxpool_forward(x_ref.detach(), k)
    dx = custom_layers.maxpool_backward(g, idx, D)

    report("forward max diff", (out - out_ref).abs().max().item(), 1e-6)
    report("dX max diff", (dx - x_ref.grad).abs().max().item(), 1e-6)
    print("PASSED\n")


def test_relu():
    print("--- ReLU ---")
    torch.manual_seed(0)
    x_ref = torch.randn(67, 130, device="cuda", requires_grad=True)
    y_ref = F.relu(x_ref)
    g = torch.randn_like(y_ref)
    (y_ref * g).sum().backward()

    y = custom_layers.relu_forward(x_ref.detach())
    dx = custom_layers.relu_backward(g, y)

    report("forward max diff", (y - y_ref).abs().max().item(), 1e-6)
    report("dX max diff", (dx - x_ref.grad).abs().max().item(), 1e-6)
    print("PASSED\n")


def test_batchnorm():
    print("--- BatchNorm1d ---")
    torch.manual_seed(0)
    M, H = 67, 131    # non-multiples of the block size on purpose
    eps, momentum = 1e-5, 0.1

    bn = nn.BatchNorm1d(H, eps=eps, momentum=momentum).cuda()
    with torch.no_grad():
        bn.weight.uniform_(0.5, 1.5)
        bn.bias.normal_()

    x_ref = (3 * torch.randn(M, H, device="cuda") + 2).requires_grad_(True)
    g = torch.randn(M, H, device="cuda")

    # custom side starts from the same parameters / running stats
    gamma = bn.weight.detach().clone()
    beta = bn.bias.detach().clone()
    rm = bn.running_mean.detach().clone()
    rv = bn.running_var.detach().clone()

    # reference: training-mode forward + backward
    bn.train()
    y_ref = bn(x_ref)
    (y_ref * g).sum().backward()

    # custom
    y, xhat, invstd = custom_layers.bn_forward_train(
        x_ref.detach(), gamma, beta, rm, rv, momentum, eps)
    dx, dgamma, dbeta = custom_layers.bn_backward(g, xhat, invstd, gamma)

    report("forward max diff", (y - y_ref).abs().max().item(), 1e-4)
    report("dX max diff", (dx - x_ref.grad).abs().max().item(), 1e-4)
    report("dgamma max diff", (dgamma - bn.weight.grad).abs().max().item(), 1e-4)
    report("dbeta max diff", (dbeta - bn.bias.grad).abs().max().item(), 1e-4)
    report("running_mean diff", (rm - bn.running_mean).abs().max().item(), 1e-5)
    report("running_var diff", (rv - bn.running_var).abs().max().item(), 1e-4)

    # evaluation mode (uses running stats)
    bn.eval()
    x_new = torch.randn(M, H, device="cuda")
    with torch.no_grad():
        y_ref_eval = bn(x_new)
    y_eval = custom_layers.bn_forward_eval(x_new, gamma, beta, rm, rv, eps)
    report("eval forward diff", (y_eval - y_ref_eval).abs().max().item(), 1e-4)
    print("PASSED\n")


if __name__ == "__main__":
    test_maxpool()
    test_relu()
    test_batchnorm()