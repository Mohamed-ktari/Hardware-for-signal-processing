import math
import torch
import torch.nn as nn
import custom_cuda

# Disable TF32 so PyTorch uses true float32 (fair comparison with our kernels)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

device = "cuda"

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
N_TRAIN, N_TEST = 20000, 4000
D, C = 128, 10            # series length (features) and number of classes
BATCH = 256
EPOCHS = 30
LR = 0.1
SEED = 0


# ----------------------------------------------------------------------------
# Simulated time series: class c -> sine of frequency (c+1) + Gaussian noise
# ----------------------------------------------------------------------------
def make_dataset(n, d, num_classes):
    t = torch.linspace(0, 1, d)
    y = torch.randint(0, num_classes, (n,))
    freqs = (y.float() + 1).unsqueeze(1)
    X = torch.sin(2 * math.pi * freqs * t) + 0.5 * torch.randn(n, d)
    return X, y


torch.manual_seed(SEED)
X_all, y_all = make_dataset(N_TRAIN + N_TEST, D, C)
X_train, y_train = X_all[:N_TRAIN].to(device), y_all[:N_TRAIN].to(device)
X_test, y_test = X_all[N_TRAIN:].to(device), y_all[N_TRAIN:].to(device)

# Same initial weights for both networks (PyTorch's default Linear init)
init_layer = nn.Linear(D, C)
W0 = init_layer.weight.detach().clone().to(device)   # (C, D)
b0 = init_layer.bias.detach().clone().to(device)     # (C,)

# Same batch order for both networks
g = torch.Generator(device="cpu").manual_seed(SEED)
PERMS = [torch.randperm(N_TRAIN, generator=g).to(device) for _ in range(EPOCHS)]


def accuracy(logits, y):
    return (logits.argmax(dim=1) == y).float().mean().item()


# ----------------------------------------------------------------------------
# Custom CUDA network: Linear -> softmax cross-entropy, manual SGD
# ----------------------------------------------------------------------------
def train_custom(epochs, perms):
    W, b = W0.clone(), b0.clone()
    losses = []
    for ep in range(epochs):
        perm = perms[ep]
        Xs, ys = X_train[perm], y_train[perm]
        for i in range(0, N_TRAIN, BATCH):
            xb, yb = Xs[i:i + BATCH], ys[i:i + BATCH]

            # forward
            logits = custom_cuda.forward(xb, W, b)
            loss, probs = custom_cuda.ce_forward(logits, yb)

            # backward
            G = custom_cuda.ce_backward(probs, yb)
            _dX, dW, db = custom_cuda.backward(G, xb, W)

            # SGD update
            W.sub_(LR * dW)
            b.sub_(LR * db)

            losses.append(loss)   # no .item() here: avoids syncing inside the timed loop
    return W, b, torch.stack(losses)


# ----------------------------------------------------------------------------
# PyTorch network: same architecture, autograd + torch.optim.SGD
# ----------------------------------------------------------------------------
def train_torch(epochs, perms):
    model = nn.Linear(D, C).to(device)
    with torch.no_grad():
        model.weight.copy_(W0)
        model.bias.copy_(b0)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    losses = []
    for ep in range(epochs):
        perm = perms[ep]
        Xs, ys = X_train[perm], y_train[perm]
        for i in range(0, N_TRAIN, BATCH):
            xb, yb = Xs[i:i + BATCH], ys[i:i + BATCH]

            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

            losses.append(loss.detach())
    return model.weight.detach(), model.bias.detach(), torch.stack(losses)


# ----------------------------------------------------------------------------
# Timing helper (CUDA events, after a warmup run)
# ----------------------------------------------------------------------------
def timed(fn, *args):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    out = fn(*args)
    end.record()
    torch.cuda.synchronize()
    return out, start.elapsed_time(end)   # milliseconds


if __name__ == "__main__":
    print(f"Data: {N_TRAIN} train / {N_TEST} test, d={D}, C={C}, "
          f"batch={BATCH}, epochs={EPOCHS}, lr={LR}\n")

    # Warmup (1 epoch each, results discarded)
    train_custom(1, PERMS)
    train_torch(1, PERMS)

    (Wc, bc, loss_c), t_custom = timed(train_custom, EPOCHS, PERMS)
    (Wt, bt, loss_t), t_torch = timed(train_torch, EPOCHS, PERMS)

    # Evaluation on the held-out test set
    acc_c = accuracy(custom_cuda.forward(X_test, Wc, bc), y_test)
    acc_t = accuracy(X_test @ Wt.T + bt, y_test)

    print("--- Results ---")
    print(f"{'':22s}{'Custom CUDA':>14s}{'PyTorch':>12s}")
    print(f"{'Total time (ms)':22s}{t_custom:14.1f}{t_torch:12.1f}")
    print(f"{'Time / epoch (ms)':22s}{t_custom / EPOCHS:14.2f}{t_torch / EPOCHS:12.2f}")
    print(f"{'Final train loss':22s}{loss_c[-1].item():14.4f}{loss_t[-1].item():12.4f}")
    print(f"{'Test accuracy':22s}{acc_c:14.4f}{acc_t:12.4f}")
    print(f"\nSpeed ratio (custom / torch): {t_custom / t_torch:.2f}x")

    # Sanity check: both networks should follow (almost) the same trajectory
    print(f"Max |W_custom - W_torch| : {(Wc - Wt).abs().max().item():.2e}")
    print(f"Max loss gap over training: {(loss_c - loss_t).abs().max().item():.2e}")