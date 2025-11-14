import numpy as np

def h_rect_right(t):
    """Prostokątny kernel [0,1)."""
    return np.where((t >= 0) & (t < 1), 1.0, 0.0)

def h_rect_sym(t):
    """Prostokątny symetryczny [-0.5,0.5)."""
    return np.where((t >= -0.5) & (t < 0.5), 1.0, 0.0)

def h_tri(t):
    """Trójkątny kernel [-1,1]."""
    return np.where(np.abs(t) <= 1.0, 1 - np.abs(t), 0.0)

def h_sinc(t, a=4.0):
    """Okienkowany sinc."""
    t = np.array(t)
    out = np.ones_like(t)
    small = np.isclose(t, 0.0)
    out[small] = 1.0
    nz = ~small
    out[nz] = np.sin(np.pi * t[nz]) / (np.pi * t[nz])
    out[np.abs(t) > a] = 0.0
    return out

kernels = {
    'h2': h_rect_sym,
    'h3': h_tri,
    'h4': lambda t: h_sinc(t, a=3.0)
}
