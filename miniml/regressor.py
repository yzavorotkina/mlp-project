import numpy as np
from .nn import Linear, Tanh, Sigmoid, ReLU, Sequential
from .losses import MSELoss, MAELoss

class MLPRegressor:
    """Одномерная регрессия, оптимизация L-BFGS-B с ручным backpropagation."""
    def __init__(self, hidden_layers=(3,), seed=0, max_iter=1000, restarts=3, penalty=1e-5, activation="tanh", loss="mse"):
        if not hidden_layers or any(n < 1 for n in hidden_layers) or restarts < 1:
            raise ValueError('Размеры слоёв и число запусков должны быть положительными')
        activations = {"tanh": Tanh, "sigmoid": Sigmoid, "relu": ReLU}
        losses = {"mse": MSELoss, "mae": MAELoss}
        if activation not in activations or loss not in losses:
            raise ValueError("activation: tanh, sigmoid или relu; loss: mse или mae")
        self.activation_class, self.loss_class = activations[activation], losses[loss]
        self.hidden_layers, self.seed = tuple(hidden_layers), seed
        self.max_iter, self.restarts, self.penalty = max_iter, restarts, penalty

    def fit(self, x, y):
        from scipy.optimize import minimize

        x = np.asarray(x, dtype=float).reshape(-1, 1)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        if len(x) != len(y) or not len(x):
            raise ValueError('x и y должны иметь одинаковую ненулевую длину')
        self.mean_, self.scale_ = y.mean(), y.std() or 1.0
        target, x = (y-self.mean_)/self.scale_, 2*x-1
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.restarts):
            sizes = (1, *self.hidden_layers, 1)
            layers = []
            for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
                layers.append(Linear(a, b, rng))
                if i < len(sizes)-2:
                    layers.append(self.activation_class())
            net = Sequential(*layers)
            parameters = tuple(net.parameters())
            arrays = [value for value, _ in parameters]
            loss = self.loss_class()

            def assign(vector):
                offset = 0
                for a in arrays:
                    a[:] = vector[offset:offset+a.size].reshape(a.shape)
                    offset += a.size

            def objective(vector):
                assign(vector)
                value = loss.forward(net.forward(x), target)
                net.backward(loss.backward())
                grad = np.concatenate([g.ravel() for _, g in parameters])
                return (
                    value + self.penalty * np.dot(vector, vector),
                    grad + 2 * self.penalty * vector,
                )

            result = minimize(
                objective, np.concatenate([a.ravel() for a in arrays]),
                jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter},
            )
            if best is None or result.fun < best[0].fun:
                assign(result.x)
                best = (result, net)
        self.result_, self.network_ = best
        return self

    def predict(self, x):
        if not hasattr(self, 'network_'):
            raise RuntimeError('Сначала вызовите fit')
        x = np.asarray(x, dtype=float).reshape(-1, 1)
        return (self.network_.forward(2*x-1)*self.scale_+self.mean_).ravel()
