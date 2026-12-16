import numpy as np

class MSELoss:
    def forward(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError('Несовпадающие формы')
        self.diff = prediction - target
        return np.mean(self.diff ** 2)
    def backward(self):
        return 2 * self.diff / self.diff.size

class MAELoss:
    def forward(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError('Несовпадающие формы')
        self.diff = prediction - target
        return np.mean(np.abs(self.diff))
    def backward(self):
        return np.sign(self.diff) / self.diff.size
