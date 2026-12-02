# layers.py
# Layer classes built on the hand-written CUDA kernels. There is no autograd:
# each layer stores what it needs in forward() and implements backward() itself.
import torch
import torch.nn as nn
import torch.nn.functional as F
import custom_cuda      # linear, cross-entropy (Q1-Q3)
import custom_layers    # max pooling, ReLU, batch norm (Q4)


# ----------------------------------------------------------------------------
# Layers (all take/return (M, features) float32 CUDA tensors)
# ----------------------------------------------------------------------------
class MaxPool1D:
    has_params = False

    def __init__(self, k=2):
        self.k = k

    def forward(self, x, train=True):
        self.D = x.shape[1]
        out, self.idx = custom_layers.maxpool_forward(x, self.k)
        return out

    def backward(self, g):
        return custom_layers.maxpool_backward(g, self.idx, self.D)

    def update(self, lr):
        pass


class Linear:
    has_params = True

    def __init__(self, in_features, out_features, W=None, b=None):
        if W is None:
            ref = nn.Linear(in_features, out_features)   # PyTorch default init
            W, b = ref.weight.detach(), ref.bias.detach()
        self.W = W.clone().cuda()    # (out, in)
        self.b = b.clone().cuda()    # (out,)

    def forward(self, x, train=True):
        self.x = x
        return custom_cuda.forward(x, self.W, self.b)

    def backward(self, g):
        dX, self.dW, self.db = custom_cuda.backward(g, self.x, self.W)
        return dX

    def update(self, lr):
        self.W.sub_(lr * self.dW)
        self.b.sub_(lr * self.db)


class ReLU:
    has_params = False

    def forward(self, x, train=True):
        self.y = custom_layers.relu_forward(x)
        return self.y

    def backward(self, g):
        return custom_layers.relu_backward(g, self.y)

    def update(self, lr):
        pass


class BatchNorm1D:
    has_params = True

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        self.eps, self.momentum = eps, momentum
        self.gamma = torch.ones(num_features, device="cuda")
        self.beta = torch.zeros(num_features, device="cuda")
        self.running_mean = torch.zeros(num_features, device="cuda")
        self.running_var = torch.ones(num_features, device="cuda")

    def forward(self, x, train=True):
        if train:
            y, self.xhat, self.invstd = custom_layers.bn_forward_train(
                x, self.gamma, self.beta, self.running_mean, self.running_var,
                self.momentum, self.eps)
            return y
        return custom_layers.bn_forward_eval(
            x, self.gamma, self.beta, self.running_mean, self.running_var, self.eps)

    def backward(self, g):
        dx, self.dgamma, self.dbeta = custom_layers.bn_backward(
            g, self.xhat, self.invstd, self.gamma)
        return dx

    def update(self, lr):
        self.gamma.sub_(lr * self.dgamma)
        self.beta.sub_(lr * self.dbeta)


class CrossEntropy:
    def forward(self, logits, labels):
        self.labels = labels
        loss, self.probs = custom_cuda.ce_forward(logits, labels)
        return loss

    def backward(self):
        return custom_cuda.ce_backward(self.probs, self.labels)


# ----------------------------------------------------------------------------
# Network container: list of layers + cross-entropy head
# ----------------------------------------------------------------------------
class CudaNet:
    def __init__(self, layers):
        self.layers = layers
        self.ce = CrossEntropy()

    def forward(self, x, train=True):
        for layer in self.layers:
            x = layer.forward(x, train)
        return x

    def backward(self):
        g = self.ce.backward()
        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]
            # The input data needs no gradient: a parameter-free first layer
            # (e.g. pooling) has nothing to learn, so we stop here.
            if i == 0 and not layer.has_params:
                break
            g = layer.backward(g)

    def update(self, lr):
        for layer in self.layers:
            layer.update(lr)

    def train_step(self, x, y, lr):
        """One SGD step. Returns the loss as a (0-d) CUDA tensor, with no sync."""
        logits = self.forward(x, train=True)
        loss = self.ce.forward(logits, y)
        self.backward()
        self.update(lr)
        return loss

    def predict(self, x):
        return self.forward(x, train=False).argmax(dim=1)

    @staticmethod
    def from_torch(seq):
        """Build the CUDA network with the same architecture AND the same
        initial parameters as a torch nn.Sequential built from this file's modules."""
        layers = []
        for m in seq:
            if isinstance(m, TorchPool):
                layers.append(MaxPool1D(m.k))
            elif isinstance(m, nn.Linear):
                layers.append(Linear(m.in_features, m.out_features,
                                     m.weight.detach(), m.bias.detach()))
            elif isinstance(m, nn.BatchNorm1d):
                bn = BatchNorm1D(m.num_features, m.eps, m.momentum)
                bn.gamma = m.weight.detach().clone()
                bn.beta = m.bias.detach().clone()
                layers.append(bn)
            elif isinstance(m, nn.ReLU):
                layers.append(ReLU())
            else:
                raise ValueError(f"Unsupported module: {m}")
        return CudaNet(layers)


# ----------------------------------------------------------------------------
# PyTorch twins
# ----------------------------------------------------------------------------
class TorchPool(nn.Module):
    """MaxPool1d on (M, D) tensors (nn.MaxPool1d wants a channel dimension)."""
    def __init__(self, k=2):
        super().__init__()
        self.k = k

    def forward(self, x):
        return F.max_pool1d(x.unsqueeze(1), self.k).squeeze(1)


def make_torch_deep(d, H, C, k=2):
    """pool -> Linear -> BatchNorm -> ReLU -> Linear (cross-entropy is the loss)."""
    return nn.Sequential(
        TorchPool(k),
        nn.Linear(d // k, H),
        nn.BatchNorm1d(H),
        nn.ReLU(),
        nn.Linear(H, C),
    ).cuda()


def make_torch_shallow(d, C):
    """The Q3 network: a single Linear layer (cross-entropy is the loss)."""
    return nn.Sequential(nn.Linear(d, C)).cuda()