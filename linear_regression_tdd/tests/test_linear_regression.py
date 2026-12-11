import pytest
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from linear_regression import MyOwnLinearRegression

def test_linear_regression_on_random_data():
    np.random.seed(42)
    X = np.random.rand(100, 1) * 10
    true_weight = 3.0
    true_bias = 2.0
    y = true_weight * X.flatten() + true_bias + np.random.randn(100) * 0.5

    model = MyOwnLinearRegression(learning_rate=0.01, n_iters=2000)
    model.fit(X, y)

    assert abs(model.weights[0] - 3.0) < 0.3
    assert abs(model.bias - 2.0) < 0.3

def test_predict_returns_correct_shape():
    model = MyOwnLinearRegression()
    X = np.array([[1], [2], [3]])
    y = np.array([2, 4, 6])
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == y.shape



def test_multifeature_linear_regression_on_unseen_data():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(150, 3))
    weights = np.array([2.0, -3.0, 0.5])
    y = X @ weights + 1.25
    model = MyOwnLinearRegression(learning_rate=0.05, n_iters=500)
    model.fit(X, y)
    np.testing.assert_allclose(model.weights, weights, atol=1e-6)
    assert model.bias == pytest.approx(1.25, abs=1e-6)
    X_new = rng.normal(size=(20, 3))
    np.testing.assert_allclose(model.predict(X_new), X_new @ weights + 1.25, atol=1e-6)


def test_linear_bias_on_constant_target():
    X = np.zeros((20, 2))
    y = np.full(20, 4.0)
    model = MyOwnLinearRegression(learning_rate=0.05, n_iters=300)
    model.fit(X, y)
    np.testing.assert_allclose(model.predict(X), y, atol=1e-6)


def test_linear_single_gradient_step():
    model = MyOwnLinearRegression(learning_rate=0.1, n_iters=1)
    model.fit(np.array([[1.0], [2.0]]), np.array([3.0, 5.0]))
    np.testing.assert_allclose(model.weights, [1.3])
    assert model.bias == pytest.approx(0.8)
