import numpy as np
import matplotlib.image as plt

X = np.random.rand(5,3)

U, S, VT = np.linalg.svd(X, full_matrices=True)

Uhat, Shat, VThat = np.linalg.svd(X, full_matrices=False)

print(f"U: {U}\nS: {S}\nVT: {VT}")
print("\n")
print(f"Uhat: {Uhat}\nShat: {Shat}\nVThat: {VThat}")