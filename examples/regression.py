from itertools import product
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from miniml import MLPRegressor, mse

def main():
    functions = {'cos': lambda x: np.cos(2*np.pi*x), 'polynomial': lambda x: 5*x**3+x**2+5, 'x_sin': lambda x: x*np.sin(2*np.pi*x)}
    x = np.linspace(0, 1, 150)
    rng = np.random.default_rng(11)
    folds = np.array_split(np.random.default_rng(11).permutation(len(x)), 5)
    architectures = [(n,) for n in range(1, 4)] + list(product(range(1, 4), repeat=2))
    output = Path('results'); output.mkdir(exist_ok=True)
    rows = []
    for name, function in functions.items():
        clean = function(x)
        y = clean + rng.normal(0, .05*np.ptp(clean), len(x))
        scores = {}
        for arch in architectures:
            values, failures = [], 0
            for i, valid in enumerate(folds):
                train = np.concatenate([fold for j, fold in enumerate(folds) if j != i])
                model = MLPRegressor(arch, seed=100+i).fit(x[train], y[train])
                values.append(mse(y[valid], model.predict(x[valid])))
                failures += not model.result_.success
            scores[arch] = np.mean(values)
            rows.append([name, str(arch), *values, scores[arch], failures])
            print(name, arch, f'MSE={scores[arch]:.6f}', f'без сходимости: {failures}', flush=True)
        best = min(scores, key=scores.get)
        grid = np.linspace(0, 1, 400)
        model = MLPRegressor(best, seed=105).fit(x, y)
        plt.figure(figsize=(8, 5)); plt.scatter(x, y, s=12, alpha=.5, label='Измерения')
        plt.plot(grid, function(grid), '--', label='Точная функция')
        plt.plot(grid, model.predict(grid), label='Перцептрон')
        plt.title(f'{name}: {best}, CV MSE={scores[best]:.5f}')
        plt.xlabel('x'); plt.ylabel('y'); plt.grid(alpha=.2); plt.legend(); plt.tight_layout()
        plt.savefig(output / f'{name}.png', dpi=150); plt.close()
        print(f'Лучшая архитектура {name}: {best}; сходимость: {model.result_.success}', flush=True)
    with (output / 'scores.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f); writer.writerow(['function', 'hidden_layers', 'fold1', 'fold2', 'fold3', 'fold4', 'fold5', 'mean_mse', 'nonconverged']); writer.writerows(rows)

if __name__ == '__main__':
    main()
