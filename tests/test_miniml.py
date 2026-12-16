import unittest
import numpy as np
from miniml import Linear, Tanh, Sequential, MSELoss, MLPRegressor, mse

class Tests(unittest.TestCase):
    def test_gradient(self):
        net = Sequential(Linear(1, 2, np.random.default_rng(1)), Tanh(), Linear(2, 1, np.random.default_rng(2)))
        x, y = np.array([[.2], [.7]]), np.array([[.4], [-.3]])
        loss = MSELoss(); loss.forward(net.forward(x), y); net.backward(loss.backward())
        layer = net.layers[0]; analytic = layer.grad_weight[0, 0]; original = layer.weight[0, 0]; eps = 1e-6
        layer.weight[0, 0] = original + eps; plus = loss.forward(net.forward(x), y)
        layer.weight[0, 0] = original - eps; minus = loss.forward(net.forward(x), y)
        layer.weight[0, 0] = original
        self.assertAlmostEqual(analytic, (plus-minus)/(2*eps), places=6)
    def test_fit(self):
        x = np.linspace(0, 1, 50); y = 2*x+1
        model = MLPRegressor((3,), restarts=1, max_iter=300).fit(x, y)
        self.assertLess(mse(y, model.predict(x)), .01)

class ConfigurationTests(unittest.TestCase):
    def test_sigmoid_gradient_and_extreme_values(self):
        from miniml import Sigmoid
        layer = Sigmoid()
        x = np.array([[-1000., -0.5, 0.5, 1000.]])
        out = layer.forward(x)
        grad = layer.backward(np.ones_like(x))
        self.assertTrue(np.all(np.isfinite(out)))
        eps = 1e-6
        numeric = (layer.forward(x + eps) - layer.forward(x - eps)) / (2 * eps)
        np.testing.assert_allclose(grad, numeric, atol=1e-7)

    def test_training_options(self):
        x = np.linspace(0, 1, 35); y = 2*x + 1
        for activation in ('tanh', 'sigmoid', 'relu'):
            for loss in ('mse', 'mae'):
                with self.subTest(activation=activation, loss=loss):
                    model = MLPRegressor((3,), activation=activation, loss=loss, restarts=3, max_iter=300).fit(x, y)
                    self.assertLess(mse(y, model.predict(x)), .08)
        with self.assertRaises(ValueError):
            MLPRegressor(activation='invalid')
