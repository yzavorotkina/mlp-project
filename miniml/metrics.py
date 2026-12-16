import numpy as np

def _check(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    if y.shape != pred.shape or not y.size:
        raise ValueError('Массивы должны иметь одинаковую непустую форму')
    return y, pred

def mse(y, pred):
    y, pred = _check(y, pred)
    return float(np.mean((y-pred)**2))

def mae(y, pred):
    y, pred = _check(y, pred)
    return float(np.mean(np.abs(y-pred)))

def r2(y, pred):
    y, pred = _check(y, pred)
    total = np.sum((y-y.mean())**2)
    return float(1-np.sum((y-pred)**2)/total) if total else float('nan')

def accuracy(y, pred):
    y, pred = _check(y, pred)
    return float(np.mean(y == pred))
