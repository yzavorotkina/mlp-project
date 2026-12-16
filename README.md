# MiniML: многослойный перцептрон

MiniML позволяет собрать сеть из слоёв и обучить её с помощью SGD на NumPy. Для одномерной регрессии есть готовый класс `MLPRegressor` с методами `fit` и `predict`. Он использует L-BFGS-B из SciPy. В обоих случаях слои вычисляют градиенты вручную.

## Установка

В корне проекта выполните `python -m pip install .` для базовой библиотеки с NumPy. Для `MLPRegressor.fit` установите `python -m pip install ".[regression]"`. Вариант `python -m pip install -e ".[examples]"` включает SciPy и Matplotlib для всех примеров и тестов.

## Ручное обучение на косинусе

Сеть получает один признак и возвращает одно число. Между двумя линейными слоями стоит Tanh. В каждой эпохе перемешиваем 100 точек и делим их на пять пакетов.

```python
import numpy as np
from miniml import Linear, Tanh, Sequential, MSELoss, SGD, mse

rng = np.random.default_rng(42)
x = np.linspace(-1, 1, 100).reshape(-1, 1)
y = np.cos(np.pi * x)
model = Sequential(Linear(1, 8, rng), Tanh(), Linear(8, 1, rng))
loss = MSELoss()
optimizer = SGD(model.parameters(), lr=0.05)

for epoch in range(500):
    for batch in rng.permutation(len(x)).reshape(-1, 20):
        prediction = model.forward(x[batch])
        loss.forward(prediction, y[batch])
        model.backward(loss.backward())
        optimizer.step()

print(f"MSE на обучающих точках = {mse(y, model.forward(x)):.6f}")
```

В контрольном запуске MSE на обучающих точках составила 0,002247. Для оценки на отложенных точках см. сравнение активаций ниже.

Вызов `backward` перезаписывает градиенты текущего пакета. Только `optimizer.step()` меняет параметры по формуле $w \leftarrow w - \eta \nabla_w L$. Чтобы попробовать собственную активацию, импортируйте `Activation` из `miniml` и замените `Tanh()` на `Activation(np.sin, np.cos)`. Второй аргумент задаёт производную по входу.

## Запуск в PyCharm

1. Откройте папку `mlp_project` через **File → Open**.
2. Создайте виртуальное окружение Python 3.10+ и в терминале проекта выполните `python -m pip install -e ".[examples]"`.
3. Выполните `python -m examples.regression`. Эксперимент может занять несколько минут. В `results/` появятся таблица результатов и три графика лучших моделей.
4. Для проверки загрузчика MNIST выполните `python -m examples.mnist_loader`. При первом запуске нужны интернет и доступ к Google Cloud Storage; файлы сохраняются в `data/mnist/`.
5. Проверки: `python -m unittest discover -s tests`.

## Состав

- `miniml/optim.py` содержит оптимизатор SGD.
- `miniml/nn.py`: линейный слой, Tanh, Sigmoid, ReLU и последовательная композиция; каждый слой реализует forward/backward.
- `miniml/losses.py`: MSE и MAE с производными. `metrics.py`: MSE, MAE, R² и accuracy.
- `miniml/regressor.py`: интерфейс fit/predict, нормализация целевой переменной только по обучающей части, несколько случайных запусков и L2-регуляризация.
- `miniml/data.py`: загрузчик оригинальных gzip/IDX файлов MNIST; изображения нормализованы к [0, 1], метки — целые числа. `load('test', flatten=False)` возвращает изображения 28×28.
- `examples/regression.py`: три функции из лабораторной, 150 точек с нормальным шумом (σ = 5% размаха функции), 12 архитектур, общие пять перемешанных фолдов и выбор по средней MSE. CSV содержит ошибки каждого фолда и число запусков без подтверждённой сходимости.

Регрессор предназначен для одномерного входа x на [0, 1] и одного непрерывного выхода. MNIST — отдельный компонент для данных классификации; обучение классификатора здесь не реализовано. R² для постоянных истинных значений возвращает NaN.

## Выбор активации и функции потерь

При создании регрессора доступны `activation="tanh"`, `"sigmoid"` или `"relu"`, а также `loss="mse"` или `"mae"`. По умолчанию используются Tanh и MSE. Параметры применяются ко всем скрытым слоям; выходной слой линейный.

```python
import numpy as np
from miniml import MLPRegressor

x = np.linspace(0, 1, 150)
y = np.cos(2 * np.pi * x)
model = MLPRegressor(hidden_layers=(3, 3), activation="sigmoid", loss="mse", seed=42)
model.fit(x, y)
prediction = model.predict(x)
```

MAE недифференцируема в нуле: используется субградиент 0. L-BFGS-B рассчитан на гладкие функции, поэтому при MAE и ReLU сходимость может быть менее устойчивой; статус доступен через `model.result_.success`. Обучение и регуляризация выполняются на нормализованных значениях y.

## Сравнение активаций на косинусе

Для воспроизводимого примера запустите `python -m examples.compare_activations`. Скрипт создаёт 150 точек косинуса с нормальным шумом σ = 0,1, случайно выделяет 120 для обучения и 30 для проверки и обучает сети (3, 3) с одинаковыми настройками, MSE и `seed=42`. Он печатает ошибки и сохраняет график в `results/activations.png`.

Результат одного запуска в текущем окружении (MSE на зашумлённой проверочной выборке):

| Активация | MSE | Сходимость оптимизатора |
| --- | ---: | --- |
| Tanh | 0,012126 | Да |
| Sigmoid | 0,011954 | Да |
| ReLU | 0,010060 | Да |

![Сравнение активаций](docs/activations.png)

Это сравнение для одного разбиения и одной архитектуры; оно не доказывает, что одна активация всегда лучше другой. Результаты могут немного отличаться в зависимости от версий библиотек.
