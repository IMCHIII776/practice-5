"""练习 3：用二元交叉熵和批量梯度下降实现逻辑回归。"""
import numpy as np


class MyOwnLogisticRegression:
    """输入 X 为二维数组，标签 y 为仅含 0、1 的一维数组。"""

    def __init__(self, learning_rate=0.001, n_iters=10000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self._sigmoid(linear_model)
            # sigmoid 与二元交叉熵组合后，梯度中的误差为 p - y。
            error = y_predicted - y
            dw = (1 / n_samples) * np.dot(X.T, error)
            db = (1 / n_samples) * np.sum(error)
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        probabilities = self._sigmoid(linear_model)
        # 与原题一致：概率严格大于 0.5 时为 1，否则为 0。
        return (probabilities > 0.5).astype(int)

    def _sigmoid(self, z):
        # 等价于 1 / (1 + exp(-z))，避免极端负输入导致 exp 溢出。
        return np.exp(-np.logaddexp(0.0, -np.asarray(z, dtype=float)))
