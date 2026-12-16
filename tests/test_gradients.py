import unittest

import numpy as np

from miniml import (
    Activation, Linear, MAELoss, MSELoss, ReLU, SGD, Sequential, Sigmoid, Tanh,
)


def numerical_gradient(array, evaluate, eps=1e-6):
    """Центральная разность для каждого элемента входа или параметра."""
    result = np.empty_like(array)
    for index in np.ndindex(array.shape):
        original = array[index]
        try:
            array[index] = original + eps
            plus = evaluate()
            array[index] = original - eps
            minus = evaluate()
            result[index] = (plus - minus) / (2 * eps)
        finally:
            array[index] = original
    return result


class GradientTests(unittest.TestCase):
    def test_inputs_weights_and_biases(self):
        for activation in (Tanh, Sigmoid, ReLU, lambda: Activation(np.sin, np.cos)):
            for criterion in (MSELoss, MAELoss):
                with self.subTest(activation=activation.__name__, loss=criterion.__name__):
                    rng = np.random.default_rng(12)
                    model = Sequential(
                        Linear(2, 3, rng), activation(), Linear(3, 2, rng)
                    )
                    x = rng.normal(size=(5, 2))
                    y = rng.normal(size=(5, 2))
                    loss = criterion()

                    def evaluate():
                        return loss.forward(model.forward(x), y)

                    evaluate()
                    dx = model.backward(loss.backward())
                    for value, grad in [(x, dx), *model.parameters()]:
                        np.testing.assert_allclose(
                            grad, numerical_gradient(value, evaluate), atol=1e-7
                        )

    def test_sgd_uses_latest_batch(self):
        layer = Linear(1, 1, rng=3)
        layer.weight[:] = 0
        optimizer = SGD(layer.parameters(), lr=0.1)
        loss = MSELoss()
        for target in (1, -1):
            loss.forward(layer.forward([[2]]), [[target]])
            layer.backward(loss.backward())
            optimizer.step()
        # После первого шага прогноз равен 1, после второго равен -1.
        np.testing.assert_allclose(layer.forward([[2]]), [[-1]])

    def test_step_size(self):
        for lr in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                SGD(Linear(1, 1).parameters(), lr=lr)
