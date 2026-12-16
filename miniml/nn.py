"""Слои работают с матрицами, где каждая строка представляет один объект."""
from abc import ABC, abstractmethod

import numpy as np


class Layer(ABC):
    @abstractmethod
    def forward(self, x):
        """Вычислить выход и сохранить данные для обратного прохода."""

    @abstractmethod
    def backward(self, grad):
        """Вернуть градиент по входу и записать градиенты параметров."""

    def parameters(self):
        """Пары (параметр, буфер градиента) в порядке обхода сети."""
        return ()


class Linear(Layer):
    def __init__(self, n_in, n_out, rng=None):
        if min(n_in, n_out) < 1:
            raise ValueError("Размеры слоя должны быть положительными")
        rng = np.random.default_rng(rng)
        bound = np.sqrt(6 / (n_in + n_out))
        self.weight = rng.uniform(-bound, bound, (n_in, n_out))
        self.bias = np.zeros(n_out)
        self.grad_weight = np.zeros_like(self.weight)
        self.grad_bias = np.zeros_like(self.bias)
        self.x = None

    def parameters(self):
        return ((self.weight, self.grad_weight), (self.bias, self.grad_bias))

    def forward(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.weight.shape[0]:
            raise ValueError(f"Ожидается матрица с {len(self.weight)} признаками")
        self.x = x
        return x @ self.weight + self.bias

    def backward(self, grad):
        if self.x is None:
            raise RuntimeError("Сначала вызовите forward")
        grad = np.asarray(grad, dtype=float)
        if grad.shape != (len(self.x), self.bias.size):
            raise ValueError("Размер градиента не совпадает с выходом слоя")
        # Оптимизатор сохраняет ссылки на буферы до начала обучения.
        self.grad_weight[:] = self.x.T @ grad
        self.grad_bias[:] = grad.sum(axis=0)
        return grad @ self.weight.T


class Activation(Layer):
    """Поэлементная функция и её производная по входу."""

    def __init__(self, function, derivative):
        self.function = function
        self.derivative = derivative
        self.x = None

    def forward(self, x):
        self.x = np.asarray(x, dtype=float)
        output = np.asarray(self.function(self.x))
        if output.shape != self.x.shape:
            raise ValueError("Активация должна сохранять форму входа")
        return output

    def backward(self, grad):
        if self.x is None:
            raise RuntimeError("Сначала вызовите forward")
        if np.shape(grad) != self.x.shape:
            raise ValueError("Размер градиента не совпадает с выходом активации")
        slope = np.asarray(self.derivative(self.x))
        if slope.ndim and slope.shape != self.x.shape:
            raise ValueError("Неверная форма производной")
        return np.asarray(grad) * slope


class Tanh(Activation):
    def __init__(self):
        super().__init__(np.tanh, lambda x: 1 - np.tanh(x) ** 2)


class Sigmoid(Activation):
    @staticmethod
    def _value(x):
        return np.exp(-np.logaddexp(0, -x))

    def __init__(self):
        super().__init__(self._value, lambda x: self._value(x) * self._value(-x))


class ReLU(Activation):
    def __init__(self):
        super().__init__(lambda x: np.maximum(x, 0), lambda x: x > 0)


class Sequential(Layer):
    def __init__(self, *layers):
        if not layers or len(set(map(id, layers))) != len(layers):
            raise ValueError("Нужен хотя бы один слой, каждый экземпляр используется один раз")
        self.layers = layers

    def parameters(self):
        for layer in self.layers:
            yield from layer.parameters()

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad
