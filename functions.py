import numpy as np

def f1(x):
    return np.sin(x)

def f2(x):
    return np.sin(1/x)

def f3(x):
    return np.sign(np.sin(8*x))

functions = {
    'f1(x)=sin(x)': f1,
    'f2(x)=sin(1/x)': f2,
    'f3(x)=sgn(sin(8x))': f3
}