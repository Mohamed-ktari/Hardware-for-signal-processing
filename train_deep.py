# train_deep.py
# Q4 experiments:
#   (1) mean +- std test accuracy over 10 runs, per epoch, for
#         - the Q3 network (Linear)            [CUDA]
#         - the new network (pool/BN/ReLU)     [CUDA]
#         - the new network                    [PyTorch]
#   (2) training time per epoch vs. series length d = 100, 200, ..., 1000
#
# Usage:
#   python train_deep.py            # full experiment
#   python train_deep.py --quick    # tiny smoke test (a minute or less)
import argparse
import json
import math

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")                      # no display needed
import matplotlib.pyplot as plt

from layers import CudaNet, make_torch_deep, make_torch_shallow

# Use true float32 in PyTorch, like our kernels
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
C = 10                  # number of classes
H = 64                  # hidden size of the deep network (fixed for all d)
LR = 0.05

# Accuracy experiment
RUNS = 10
EPOCHS = 30
D_ACC = 200
N_TRAIN, N_TEST = 5000, 2000
BATCH = 128

# Timing experiment
D_LIST = list(range(100, 1001, 100))
N_TIME = 10000
BATCH_TIME = 256
EPOCHS_TIME = 5
REPEATS = 3

# Dataset difficulty (tune these so accuracies land well below 1.0)
FREQ0, FREQ_STEP = 4.0, 0.3     # class c -> frequency FREQ0 + FREQ_STEP * c
NOISE = 2.0                     # std of additive Gaussian noise
PHASE_JITTER = 1.0              # random phase in [-0.5, 0.5] * PHASE_JITTER (radians)
AMP_JITTER = 0.2                # std of the random amplitude around 1


# ----------------------------------------------------------------------------
# Data: noisy sinusoids, class = frequency, with random phase and amplitude
# ----------------------------------------------------------------------------
def make_dataset(n, d, num_classes):
    t = torch.linspace(0, 1, d)
    y = torch.randint(0, num_classes, (n,))
    freq = (FREQ0 + FREQ_STEP * y.float()).unsqueeze(1)
    phase = (torch.rand(n, 1) - 0.5) * PHASE_JITTER
    amp = 1.0 + AMP_JITTER * torch.randn(n, 1)
    X = amp * torch.sin(2 * math.pi * freq * t + phase) + NOISE * torch.randn(n, d)
    return X.cuda(), y.cuda()


# ----------------------------------------------------------------------------
# Models: each entry is (train-step function, predict function)
# ----------------------------------------------------------------------------
def torch_stepper(model):
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    def step(x, y):
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    return step


def torch_predictor(model):
    def predict(x):
        model.eval()
        with torch.no_grad():
            p = model(x).argmax(dim=1)
        model.train()
        return p
    return predict


def build_models(d):
    # Deep network: PyTorch twin and CUDA net share the same initial parameters
    t_deep = make_torch_deep(d, H, C)
    c_deep = CudaNet.from_torch(t_deep)
    # Q3 network (Linear only)
    c_shallow = CudaNet.from_torch(make_torch_shallow(d, C))
    return {
        "Linear (CUDA, Q3)": (lambda x, y: c_shallow.train_step(x, y, LR), c_shallow.predict),
        "Deep (CUDA)": (lambda x, y: c_deep.train_step(x, y, LR), c_deep.predict),
        "Deep (PyTorch)": (torch_stepper(t_deep), torch_predictor(t_deep)),
    }


def run_epoch(step, X, y, perm, batch):
    """One epoch of minibatch SGD (the incomplete last batch is dropped,
    which keeps batch-norm statistics stable)."""
    Xs, ys = X[perm], y[perm]
    for i in range(0, len(perm) - batch + 1, batch):
        step(Xs[i:i + batch], ys[i:i + batch])


# ----------------------------------------------------------------------------
# Experiment 1: accuracy curves over several runs
# ----------------------------------------------------------------------------
def accuracy_experiment(runs, epochs):
    acc = {}
    for r in range(runs):
        torch.manual_seed(r)
        X, y = make_dataset(N_TRAIN + N_TEST, D_ACC, C)
        Xtr, ytr = X[:N_TRAIN], y[:N_TRAIN]
        Xte, yte = X[N_TRAIN:], y[N_TRAIN:]

        g = torch.Generator().manual_seed(r)
        perms = [torch.randperm(N_TRAIN, generator=g).cuda() for _ in range(epochs)]

        models = build_models(D_ACC)
        finals = []
        for name, (step, predict) in models.items():
            curve = []
            for e in range(epochs):
                run_epoch(step, Xtr, ytr, perms[e], BATCH)
                curve.append((predict(Xte) == yte).float().mean().item())
            acc.setdefault(name, []).append(curve)
            finals.append(f"{name}: {curve[-1]:.3f}")
        print(f"run {r + 1}/{runs}  final test acc  " + " | ".join(finals))
    return {k: np.array(v) for k, v in acc.items()}      # each (runs, epochs)


def plot_accuracy(acc, path="acc_curves.png"):
    plt.figure(figsize=(8, 5))
    for name, a in acc.items():
        mean, std = a.mean(axis=0), a.std(axis=0)
        ep = np.arange(1, len(mean) + 1)
        plt.plot(ep, mean, label=name)
        plt.fill_between(ep, mean - std, mean + std, alpha=0.2)
    plt.xlabel("Epoch")
    plt.ylabel("Test accuracy")
    plt.title(f"Mean test accuracy over {next(iter(acc.values())).shape[0]} runs "
              f"(±1 std), d={D_ACC}, C={C}")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"saved {path}")


# ----------------------------------------------------------------------------
# Experiment 2: computation time vs. d
# ----------------------------------------------------------------------------
def time_training(step, X, y, perms):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for perm in perms:
        run_epoch(step, X, y, perm, BATCH_TIME)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / len(perms)          # ms per epoch


def timing_experiment(d_list, epochs, repeats):
    times = {}
    for d in d_list:
        torch.manual_seed(0)
        X, y = make_dataset(N_TIME, d, C)
        perms = [torch.randperm(N_TIME).cuda() for _ in range(epochs)]

        per_model = {}
        for rep in range(repeats):
            models = build_models(d)
            for name, (step, _) in models.items():
                run_epoch(step, X, y, perms[0], BATCH_TIME)          # warmup
                per_model.setdefault(name, []).append(time_training(step, X, y, perms))
        row = []
        for name, v in per_model.items():
            times.setdefault(name, []).append(v)
            row.append(f"{name}: {np.mean(v):7.2f} ms")
        print(f"d={d:4d}  " + " | ".join(row))
    return {k: np.array(v) for k, v in times.items()}    # each (len(d_list), repeats)


def plot_timing(d_list, times, path="time_vs_d.png"):
    plt.figure(figsize=(8, 5))
    for name, t in times.items():
        plt.errorbar(d_list, t.mean(axis=1), yerr=t.std(axis=1),
                     marker="o", capsize=3, label=name)
    plt.xlabel("Time series dimension d")
    plt.ylabel("Training time per epoch (ms)")
    plt.title(f"Computation time vs. d (N={N_TIME}, batch={BATCH_TIME}, H={H})")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"saved {path}")


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="tiny smoke test")
    args = parser.parse_args()

    if args.quick:
        RUNS, EPOCHS = 2, 3
        D_LIST = [100, 200]
        N_TIME, EPOCHS_TIME, REPEATS = 2000, 2, 2

    print(f"=== Experiment 1: accuracy ({RUNS} runs x {EPOCHS} epochs, d={D_ACC}) ===")
    acc = accuracy_experiment(RUNS, EPOCHS)
    plot_accuracy(acc)
    print("\nFinal-epoch test accuracy (mean ± std):")
    for name, a in acc.items():
        print(f"  {name:20s} {a[:, -1].mean():.4f} ± {a[:, -1].std():.4f}")

    print(f"\n=== Experiment 2: time vs. d ({REPEATS} repeats, {EPOCHS_TIME} epochs each) ===")
    times = timing_experiment(D_LIST, EPOCHS_TIME, REPEATS)
    plot_timing(D_LIST, times)

    with open("results.json", "w") as f:
        json.dump({
            "accuracy": {k: v.tolist() for k, v in acc.items()},
            "d_list": D_LIST,
            "time_ms_per_epoch": {k: v.tolist() for k, v in times.items()},
        }, f)
    print("\nsaved results.json")