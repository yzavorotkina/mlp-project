from abc import ABC, abstractmethod

import numpy as np


class Loss(ABC):
    """Средняя потеря по всем элементам выходной матрицы."""

    def forward(self, prediction, target):
        prediction = np.asarray(prediction, dtype=float)
        target = np.asarray(target, dtype=float)
        if prediction.shape != target.shape or not prediction.size:
            raise ValueError("Нужны непустые массивы одинаковой формы")
        self.diff = prediction - target
        return self._value()

    @abstractmethod
    def _value(self):
        """Значение потери по текущим ошибкам."""

    @abstractmethod
    def backward(self):
        """Градиент потери по предсказаниям."""


class MSELoss(Loss):
    def _value(self):
        return np.mean(self.diff ** 2)

    def backward(self):
        return 2 * self.diff / self.diff.size


class MAELoss(Loss):
    def _value(self):
        return np.mean(np.abs(self.diff))

    def backward(self):
        return np.sign(self.diff) / self.diff.size
