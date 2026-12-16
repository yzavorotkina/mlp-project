"""Оптимизаторы для ручного цикла обучения."""
import numpy as np


class SGD:
    """Один шаг градиентного спуска по текущему пакету данных."""

    def __init__(self, parameters, lr=0.01):
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("Скорость обучения должна быть конечной и положительной")
        self.lr = lr
        self.parameters = tuple(parameters)
        if not self.parameters:
            raise ValueError("У модели нет обучаемых параметров")

    def step(self):
        for value, gradient in self.parameters:
            value -= self.lr * gradient
