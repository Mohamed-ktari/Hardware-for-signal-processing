#linear.py
import torch
import torch.nn as nn
import custom_cuda
class LinearFunction(torch.autograd.Function):
  @staticmethod
  def forward(ctx, X, W, b):
    # Save tensors needed for backward
    ctx.save_for_backward(X, W)
    # Call custom CUDA forward
    Y = custom_cuda.forward(X, W, b)
    return Y
  @staticmethod
  def backward(ctx, grad_output):
    X, W = ctx.saved_tensors
    # Call custom CUDA backward
    dX, dW, db = custom_cuda.backward(grad_output.contiguous(),X,W)
    return dX, dW, db



class CrossEntropyFunction(torch.autograd.Function):
  @staticmethod
  def forward(ctx, logits, labels):
    loss, probs = custom_cuda.ce_forward(logits, labels)
    ctx.save_for_backward(probs, labels)
    return loss
  @staticmethod
  def backward(ctx, grad_output):
    probs, labels = ctx.saved_tensors
    G = custom_cuda.ce_backward(probs, labels)
    return G * grad_output, None   # no gradient for labels