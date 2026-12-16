import numpy as np

class Linear:
    def __init__(self, n_in, n_out, rng):
        bound = np.sqrt(6 / (n_in + n_out))
        self.weight = rng.uniform(-bound, bound, (n_in, n_out))
        self.bias = np.zeros(n_out)
    def forward(self, x):
        self.x = x
        return x @ self.weight + self.bias
    def backward(self, grad):
        self.grad_weight = self.x.T @ grad
        self.grad_bias = grad.sum(axis=0)
        return grad @ self.weight.T

class Tanh:
    def forward(self, x):
        self.out = np.tanh(x)
        return self.out
    def backward(self, grad):
        return grad * (1 - self.out ** 2)

class Sigmoid:
    def forward(self, x):
        self.out = np.empty_like(x, dtype=float)
        positive = x >= 0
        self.out[positive] = 1 / (1 + np.exp(-x[positive]))
        exp_x = np.exp(x[~positive])
        self.out[~positive] = exp_x / (1 + exp_x)
        return self.out
    def backward(self, grad):
        return grad * self.out * (1 - self.out)

class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return np.maximum(x, 0)
    def backward(self, grad):
        return grad * self.mask

class Sequential:
    def __init__(self, *layers):
        self.layers = layers
    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x
    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad
