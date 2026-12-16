from miniml import MNIST

if __name__ == '__main__':
    x, y = MNIST(download=True).load('train')
    print('Изображения:', x.shape, 'метки:', y.shape, 'первая метка:', y[0])
