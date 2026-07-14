import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class GestureModel:
    def __init__(self, size):
        self.size = int(size / 2) * 2
        self.layer1 = size
        self.layer2 = int(size / 2)
        self.W1 = np.random.randn(self.layer1, self.layer2) * 0.1
        self.b1 = np.zeros(self.layer2)
        self.W2 = np.random.randn(self.layer2, 1) * 0.1
        self.b2 = np.zeros(1)

    def predict(self, input):
        z1 = input @ self.W1 + self.b1
        a1 = sigmoid(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = sigmoid(z2)

        return a2


if __name__ == "__main__":
    m = GestureModel(64)
    dummy = np.random.randn(64)
    print(m.predict(dummy))

    pass
