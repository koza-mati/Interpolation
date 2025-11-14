import numpy as np
import matplotlib.pyplot as plt
from math import pi

from functions import functions
from kernels import kernels
from utils import interpolate_kernel

# Zakres i liczba próbek
interval = (-pi, pi)
N = 100
t_dense = np.linspace(interval[0], interval[1], 1000)

# Rysowanie każdej funkcji w osobnym oknie
for name, f in functions.items():
    x = np.linspace(interval[0], interval[1], N)
    y = f(x)

    plt.figure(figsize=(8, 5))
    plt.plot(t_dense, f(t_dense), 'k', label='oryginał')
    
    plt.scatter(x, y, color='r', s=15, label='próbki')

    for kname, kernel in kernels.items():
        y_interp = interpolate_kernel(x, y, t_dense, kernel)
        plt.plot(t_dense, y_interp, label=f'interp {kname}')

    plt.title(f'Interpolacja: {name}')
    plt.xlabel('t')
    plt.ylabel('f(t)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
