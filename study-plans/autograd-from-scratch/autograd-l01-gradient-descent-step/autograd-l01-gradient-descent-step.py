import numpy as np


def gradient_descent_step(
    values: list, gradients: list, learning_rate: float
) -> tuple[list, float]:
    """
    Returns a fresh list of updated values and the predicted objective change.
    """
    if not values:
        return [], 0.0

    vals = np.asarray(values, dtype=np.float64)
    grads = np.asarray(gradients, dtype=np.float64)
    lr = np.float64(learning_rate)

    updated = vals - lr * grads
    step = updated - vals
    predicted_change = float(np.dot(grads, step)) + 0.0

    return updated.tolist(), predicted_change