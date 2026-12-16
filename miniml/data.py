from pathlib import Path
import gzip
import struct
import urllib.request
import numpy as np

class MNIST:
    BASE_URL = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
    FILES = {'train': ('train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz'), 'test': ('t10k-images-idx3-ubyte.gz', 't10k-labels-idx1-ubyte.gz')}
    def __init__(self, root='data/mnist', download=False):
        self.root, self.download = Path(root), download
    def _read(self, name):
        path = self.root / name
        if not path.exists():
            if not self.download:
                raise FileNotFoundError(f'{path}: включите download=True')
            self.root.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(self.BASE_URL + name, timeout=60) as response:
                data = response.read()
            path.write_bytes(data)
        with gzip.open(path, 'rb') as f:
            return f.read()
    def load(self, split='train', flatten=True):
        if split not in self.FILES:
            raise ValueError("split должен быть 'train' или 'test'")
        a, b = self.FILES[split]
        images, labels = self._read(a), self._read(b)
        magic, count, rows, cols = struct.unpack_from('>IIII', images)
        lm, lc = struct.unpack_from('>II', labels)
        if magic != 2051 or lm != 2049 or count != lc or len(images) != 16+count*rows*cols or len(labels) != 8+count:
            raise ValueError('Некорректные файлы MNIST')
        x = np.frombuffer(images, dtype=np.uint8, offset=16).reshape(count, rows, cols).astype(np.float32)/255
        y = np.frombuffer(labels, dtype=np.uint8, offset=8).copy()
        return (x.reshape(count, -1) if flatten else x), y
