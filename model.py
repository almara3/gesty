import glob
import numpy as np
import matplotlib.pyplot as plt


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class GestureModel:
    DEFAULT_EPOCHS = 10

    def __init__(self, name, size=64, learning_rate=0.1):
        self.name = name
        self.training_inputs = []
        self.training_labels = []
        self.last_removed = False
        self.learning_rate = learning_rate
        self.size = int(size / 2) * 2
        self.layer1 = size
        self.layer2 = int(size / 2)
        self.W1 = np.random.randn(self.layer1, self.layer2) * 0.1
        self.b1 = np.zeros(self.layer2)
        self.W2 = np.random.randn(self.layer2, 1) * 0.1
        self.b2 = np.zeros(1)

    def calculate_layers(self, input_vector):
        z1 = input_vector @ self.W1 + self.b1
        a1 = sigmoid(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = sigmoid(z2)

        return z1, a1, z2, a2

    def predict(self, input_vector):
        input_vector = self._preprocess(input_vector)
        _, a1, _, a2 = self.calculate_layers(input_vector)
        return a1, a2

    def _preprocess(self, input_vector):
        if input_vector.ndim < 2 or len(input_vector) < 2:
            return np.zeros(self.size)

        input_size = int(self.size / 2)
        deltas = np.diff(input_vector, axis=0)
        distances = np.linalg.norm(deltas, axis=1)
        cumulative_distances = np.concatenate([[0], np.cumsum(distances)])

        total_length = cumulative_distances[-1]
        target_distances = np.linspace(0, total_length, input_size)

        x = input_vector[:, 0]
        x = np.interp(target_distances, cumulative_distances, x)
        y = input_vector[:, 1]
        y = np.interp(target_distances, cumulative_distances, y)

        x_min, x_max = x.min(), x.max()
        if x_min == x_max:
            x = np.zeros(input_size)
        else:
            x = (x - x_min) / (x_max - x_min)
        y_min, y_max = y.min(), y.max()
        if y_min == y_max:
            y = np.zeros(input_size)
        else:
            y = (y - y_min) / (y_max - y_min)

        return np.concatenate([x, y])

    def append_training_data(self, tup):
        input_vector, label = tup
        input_vector = self._preprocess(input_vector)
        self.training_inputs.append(input_vector)
        self.training_labels.append(label)
        self.last_removed = False

    def remove_last_sample(self):
        if not self.last_removed and len(self.training_inputs) > 0:
            del self.training_inputs[-1]
            del self.training_labels[-1]
        self.last_removed = True

    def train(self, batch_size=None, num_epochs=None):
        num_epochs = num_epochs or self.DEFAULT_EPOCHS
        self.losses = []
        inputs = np.array(self.training_inputs)   # shape (N, 64)
        labels = np.array(self.training_labels).reshape(-1, 1)   # shape (N, 1)

        if batch_size is None:
            batch_size = inputs.shape[0]

        for epoch in range(num_epochs):
            indices = np.random.permutation(inputs.shape[0])
            inputs = inputs[indices]
            labels = labels[indices]
            for i in range(0, inputs.shape[0], batch_size):
                inputs_batch = inputs[i:i + batch_size]
                labels_batch = labels[i:i + batch_size]
                z1, a1, z2, a2 = self.calculate_layers(inputs_batch)

                a2_clipped = np.clip(a2, 1e-7, 1 - 1e-7)
                loss = (
                    -(labels_batch * np.log(a2_clipped)
                      + (1 - labels_batch) * np.log(1 - a2_clipped)))
                self.losses.append(np.mean(loss))

                dz2 = a2 - labels_batch                 # (N, 1)
                dW2 = a1.T @ dz2 / batch_size           # (32, N) @ (N, 1) = (32, 1)
                db2 = np.mean(dz2, axis=0)              # (1,)

                da1 = dz2 @ self.W2.T                   # (N, 1) @ (1, 32) = (N, 32)
                dz1 = da1 * a1 * (1 - a1)               # (N, 32)
                dW1 = inputs_batch.T @ dz1 / batch_size  # (64, N) @ (N, 32) = (64, 32)
                db1 = np.mean(dz1, axis=0)              # (32,)

                self.W1 -= self.learning_rate * dW1
                self.b1 -= self.learning_rate * db1
                self.W2 -= self.learning_rate * dW2
                self.b2 -= self.learning_rate * db2
        self.plot_loss()

    def plot_loss(self, filepath=None):
        filepath = filepath or f'loss_{self.name}.svg'
        plt.figure()
        plt.plot(self.losses)
        plt.xlabel('Step')
        plt.ylabel('Loss')
        plt.title(f'Training loss — {self.name}')
        plt.savefig(filepath)
        plt.close()

    def batch_train(self, batch_size=None, num_epochs=None):
        len_tdata = len(self.training_inputs)
        if len_tdata < 30:
            num_epochs = num_epochs or 30
            self.train(batch_size, num_epochs)
        elif len_tdata % 10 == 0:
            self.train(batch_size, num_epochs)

    def get_name(self):
        return self.name

    def get_size(self):
        return self.size

    def save(self, filepath=None):
        filepath = filepath or f'model_{self.name}.npz'
        np.savez(
            filepath,
            name=self.name,
            size=self.size,
            W1=self.W1, b1=self.b1,
            W2=self.W2, b2=self.b2,
            training_inputs=self.training_inputs,
            training_labels=self.training_labels
        )

    @classmethod
    def load(cls, filepath):
        data = np.load(filepath, allow_pickle=True)
        model = cls(str(data['name']), size=int(data['size']))
        model.W1 = data['W1']
        model.b1 = data['b1']
        model.W2 = data['W2']
        model.b2 = data['b2']
        if data['training_inputs'].size > 0:
            model.training_inputs = data['training_inputs'].tolist()
            model.training_labels = data['training_labels'].tolist()
        return model


class GestureModelList:
    def __init__(self, *args):
        self._list = []
        self.size = None

        for a in args:
            if isinstance(a, list):
                for m in a:
                    self.append_model(m)
            else:
                self.append_model(a)

    def __len__(self):
        return len(self._list)

    def __iter__(self):
        return iter(self._list)

    def append_model(self, m):
        if isinstance(m, GestureModel):
            if self.size is None:
                self.size = m.get_size()

            if (
                    m.get_size() == self.size and
                    self.get_model(m.get_name()) is None):
                self._list.append(m)

    def get_model(self, name):
        for m in self._list:
            if m.get_name() == name:
                return m
        return None

    def predict(self, input_vector):
        return [(m.get_name(), m.predict(input_vector)) for m in self._list]

    def train(self, batch_size=None, num_epochs=None):
        for m in self._list:
            m.train(batch_size, num_epochs)

    def batch_train(self, batch_size=None, num_epochs=None):
        for m in self._list:
            m.batch_train(batch_size, num_epochs)

    def remove_last_sample(self):
        for m in self._list:
            m.remove_last_sample()

    def as_list(self):
        return self._list

    def save(self):
        for m in self._list:
            m.save()

    def load(self):
        for f in glob.glob('*npz'):
            m = GestureModel.load(f)
            self.append_model(m)


if __name__ == "__main__":
    m = GestureModel('test')
    dummy = np.random.randn(102, 2)
    print(m.predict(dummy))

    pass
