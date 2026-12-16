"""Сравнение на одинаковой обучающей и проверочной выборках."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from miniml import MLPRegressor, mse


def main():
    rng = np.random.default_rng(42)
    x = np.linspace(0, 1, 150)
    y = np.cos(2 * np.pi * x) + rng.normal(0, 0.1, x.size)
    indices = rng.permutation(x.size)
    train, test = indices[:120], indices[120:]
    grid = np.linspace(0, 1, 400)
    plt.figure(figsize=(8, 5))
    plt.scatter(x[train], y[train], s=12, alpha=.4, label='Обучающие данные')
    plt.scatter(x[test], y[test], s=18, marker='x', label='Проверочные данные')
    plt.plot(grid, np.cos(2*np.pi*grid), '--', color='black', label='Точная функция')
    for activation in ('tanh', 'sigmoid', 'relu'):
        model = MLPRegressor((3, 3), activation=activation, loss='mse', seed=42).fit(x[train], y[train])
        error = mse(y[test], model.predict(x[test]))
        print(f'{activation}: MSE на проверке = {error:.6f}; сходимость: {model.result_.success}')
        plt.plot(grid, model.predict(grid), label=f'{activation}: MSE={error:.4f}')
    plt.title('Восстановление косинуса: сравнение активаций')
    plt.xlabel('x'); plt.ylabel('y'); plt.grid(alpha=.2); plt.legend(); plt.tight_layout()
    output = Path('results'); output.mkdir(exist_ok=True)
    plt.savefig(output / 'activations.png', dpi=150)
    plt.close()


if __name__ == '__main__':
    main()
