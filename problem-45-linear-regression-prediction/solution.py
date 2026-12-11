import numpy as np


def solve(X, w, b):
    """Implement Linear Regression Prediction from the mathematical contract in README.md."""
    y_hat = np.dot(X,w) + b
    return y_hat
