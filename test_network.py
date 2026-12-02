# test_network.py
# Trains the CUDA deep network and its PyTorch twin side by side (same init,
# same batches, plain SGD) and checks that they stay equivalent.
import torch
import torch.nn as nn
from layers import CudaNet, make_torch_deep, make_torch_shallow

torch.backends.cuda.matmul.allow_tf32 = False


def check(name, model_t, make_fn, d=100, C=10, batch=128, steps=20, lr=0.05):
    print(f"--- {name} ---")
    torch.manual_seed(0)
    model_t = make_fn()
    net_c = CudaNet.from_torch(model_t)          # same architecture and init

    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model_t.parameters(), lr=lr)

    max_loss_gap = 0.0
    for step in range(steps):
        x = torch.randn(batch, d, device="cuda")
        y = torch.randint(0, C, (batch,), device="cuda")

        model_t.train()
        opt.zero_grad()
        loss_t = loss_fn(model_t(x), y)
        loss_t.backward()
        opt.step()

        loss_c = net_c.train_step(x, y, lr)
        max_loss_gap = max(max_loss_gap, (loss_t - loss_c).abs().item())

    # eval-mode predictions / logits on fresh data
    x = torch.randn(256, d, device="cuda")
    model_t.eval()
    with torch.no_grad():
        logits_t = model_t(x)
    logits_c = net_c.forward(x, train=False)
    logit_gap = (logits_t - logits_c).abs().max().item()
    agree = (logits_t.argmax(1) == net_c.predict(x)).float().mean().item()

    print(f"Max loss gap over {steps} steps : {max_loss_gap:.2e}")
    print(f"Eval logits max diff           : {logit_gap:.2e}")
    print(f"Prediction agreement           : {agree:.4f}")
    assert max_loss_gap < 1e-4, "Training trajectories diverge!"
    assert logit_gap < 1e-3, "Eval outputs differ!"
    print("PASSED\n")


if __name__ == "__main__":
    D, C = 100, 10
    check("Shallow network (Q3): Linear", None, lambda: make_torch_shallow(D, C), d=D, C=C)
    check("Deep network: Pool -> Linear -> BN -> ReLU -> Linear", None,
          lambda: make_torch_deep(D, 64, C), d=D, C=C)