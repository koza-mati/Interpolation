import os
import numpy as np
import matplotlib.pyplot as plt

# Tworzenie Folderu na wykresy

DISPLAY_PLOTS = 0
SAVE_PLOTS = 1
PLOTS_DIR = "./plots/"

# Tworzenie Folderu w przypadku kiedy nie istnieje
os.makedirs(PLOTS_DIR, exist_ok=1)

x_minmum, x_maximum, n = -4, 4, 64
x = np.linspace(x_minmum, x_maximum, n)
d = (x_maximum - x_minmum) / (n - 1)

# Funckje 

def f1(x):
    return np.sin(x)
        
def f2(x):
    return np.sin(1/x)
        
def f3(x):
    return np.sign(np.sin(8 * x))

functions = {
    "sin(x)": f1,
    "sin(1/x)": f2,
    "sign(sin(8x))": f3,
}

# Jądra z zadania

def h1(t):
    return (t >= 0) & (t < 1)
def h2(t):
    return (t >= -0.5) & (t < 0.5)
def h3(t):
    return np.clip(1 - np.abs(t), 0, None)
    

kernels = {
    "h1(t)": h1,
    "h2(t)": h2,
    "h3(t)": h3,
}

# Interpolacja

def interpolation(Y, x, h, d):
    def interp(t):
        diff = (t[None, :] - x[:, None]) / d
        vals = h(diff).astype(float)
        weights = np.sum(vals, axis=0)
        # Unikaj dzielenia przez zero
        weights[weights == 0] = 1
        return np.sum(Y[:, None] * vals, axis=0) / weights # Zwraca oczekiwana wartosc
    return interp

# MSE
def mse_criterion(f, interp, x):
    interp_values = interp(x)
    f_values = f(x)
    return np.mean((f_values - interp_values) ** 2)

# Tworzenie wykresow

def plot_interpolation(f, Y, h, d, x_fine, x_gen, f_name, h_name):
    interp = interpolation(Y, x, h, d)
    plt.figure(figsize=(10, 6))
    plt.plot(x_fine, f(x_fine), '--', color='red', label='Original')
    plt.plot(x_fine, interp(x_fine), color='orange', label='Interpolated')
    plt.scatter(x, Y, color='purple', s=10, label='Samples')
    plt.scatter(x_gen, interp(x_gen), color='black', s=10, label='Generated')
    plt.title(f'Interpolation {f_name} using {h_name} kernel\n{len(Y)}→{len(x_gen)} points MSE: {mse_criterion(f, interp, x_gen):.6f}')
    
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.grid()
    if SAVE_PLOTS:
        filename = f"{PLOTS_DIR}{f_name.replace('/', '_')}_{h_name.replace('(', '').replace(')', '').replace('/', '_')}_{len(x_gen)}.png"
        plt.savefig(filename)
        print(f"Zapisano: {filename}")
    if DISPLAY_PLOTS:
        plt.show()
    plt.close()

# Main

def main():
    print("Rozpoczynam interpolację...")
    x_fine = np.linspace(x_minmum, x_maximum, n * 10)  # Mniej punktów dla szybszego działania
    
    for f_name, f in functions.items():
        print(f"\nPrzetwarzanie funkcji: {f_name}")
        Y = f(x)
        
        for h_name, h in kernels.items():
            print(f"  Jądro: {h_name}")
            
            for scale in [2, 4, 10]:
                x_gen = np.linspace(x_minmum, x_maximum, (n-1) * scale + 1)  # +1 aby zachować końce
                print(f"    Skala: {scale}x -> {len(x_gen)} punktów")
                plot_interpolation(f, Y, h, d, x_fine, x_gen, f_name, h_name)
    
    print("\nZakończono!")

if __name__ == "__main__":
    main()