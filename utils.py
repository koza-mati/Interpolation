import numpy as np

def interpolate_kernel(x, y, t, kernel):
    """Interpolacja jądrowa."""
    dx = np.median(np.diff(x))
    K = kernel((t[:, None] - x[None, :]) / dx)
    W = K.sum(axis=1)
    W[W == 0] = 1
    return (K @ y) / W.ravel()
    
def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)
