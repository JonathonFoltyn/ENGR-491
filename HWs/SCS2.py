# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib import cm
# from matplotlib.colors import ListedColormap, LinearSegmentedColormap
# import os
# import scipy.io
# from scipy.fftpack import dct, idct
# from scipy.optimize import minimize


# plt.rcParams['figure.figsize'] = [12, 12]
# plt.rcParams.update({'font.size': 18})

# mat = scipy.io.loadmat(os.path.join('CC2.mat'))
# CC = mat['CC']
# CC_map = ListedColormap(CC)

# p = 14
# n = 32

# ## Plot Psi
# # def padflip(X):
# #     nx,ny = X.shape
# #     X = np.flipud(X)
# #     Y = np.zeros((nx+1,ny+1))
# #     Y[:-1,:-1] = X
# #     return Y

# Psi = dct(np.identity(n))
# plt.pcolor(np.flipud(Psi),cmap=CC_map)
# plt.axis('off')

# ## Plot C
# plt.rcParams['figure.figsize'] = [12, 6]
# fig,ax = plt.subplots(1,1)
# C = np.identity(n)
# perm = np.random.permutation(n)[:p]
# C = C[perm,:] # compressed measurement
# plt.pcolor(np.flipud(C),cmap=CC_map)
# plt.grid(True)
# plt.xticks(np.arange(n))
# plt.yticks(np.arange(len(perm)))
# ax.set_xticklabels([])
# ax.set_yticklabels([])

# ## Plot Theta

# Theta = C @ Psi
# plt.pcolor(np.flipud(Theta),cmap=CC_map)
# plt.axis('off')

# ## Plot s, y
# s = np.zeros((n,1))
# s[2] = 1.4
# s[13] = 0.7
# s[27] = 2.2
# y = C @ Psi @ s

# fig,axs = plt.subplots(1,4)
# axs[0].pcolor(np.flipud(s),cmap=CC_map)
# axs[0].set_xlabel('s')

# sL2 = np.linalg.pinv(Theta) @ y
# axs[1].pcolor(np.flipud(sL2),cmap=CC_map)
# axs[1].set_xlabel('sL2')

# sbackslash = np.linalg.lstsq(Theta,y)[0]
# axs[2].pcolor(np.flipud(sbackslash),cmap=CC_map)
# axs[2].set_xlabel('sbackslash')

# axs[3].pcolor(np.flipud(y),cmap=CC_map)
# axs[3].set_xlabel('y')

# for ax in axs:
#     ax.set_xticklabels([])
#     ax.set_yticklabels([])




# ## L1-Minimization using SciPy
# def L1_norm(x):
#     return np.linalg.norm(x,ord=1)

# y = y.reshape(-1)
# constr = ({'type': 'eq', 'fun': lambda x:  Theta @ x - y})
# x0 = np.linalg.pinv(Theta) @ y
# res = minimize(L1_norm, x0, method='SLSQP',constraints=constr)
# s2 = res.x

# ## Plot C and Theta (2) - Gaussian Random
# plt.rcParams['figure.figsize'] = [8, 4]

# C = np.random.randn(p,n)

# plt.figure()
# plt.pcolor(np.flipud(C),cmap=CC_map)
# plt.axis('off')

# Theta = C @ Psi
# plt.figure()
# plt.pcolor(np.flipud(Theta),cmap=CC_map)
# plt.axis('off')




# # Plot C and Theta (3) - Bernoulli Random
# C = np.random.randn(p,n)
# C = C > 0

# plt.figure()
# plt.pcolor(np.flipud(C),cmap=CC_map)
# plt.axis('off')

# plt.figure()
# Theta = C @ Psi
# plt.pcolor(np.flipud(Theta),cmap=CC_map)
# plt.axis('off')



# # Plot C and Theta (4) - Sparse Bernoulli
# C = np.random.randn(p,n)
# C = C > 1

# plt.figure()
# plt.pcolor(np.flipud(C),cmap=CC_map)
# plt.axis('off')

# plt.figure()
# Theta = C @ Psi
# plt.pcolor(np.flipud(Theta),cmap=CC_map)
# plt.axis('off')



# # Bad C and Theta (5) - DCT Meas
# C = idct(np.identity(n))
# perm = np.arange(n-p,n)
# C = C[perm,:] # compressed measurement

# plt.figure()
# plt.pcolor(np.flipud(C),cmap=CC_map)
# plt.axis('off')


# plt.figure()
# Theta = C @ Psi
# plt.pcolor(np.flipud(Theta),cmap=CC_map)
# plt.axis('off')


# plt.figure()
# y = Theta @ s
# plt.pcolor(np.flipud(y),cmap=CC_map)
# plt.axis('off')
# plt.show()

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import os
import scipy.io
from scipy.fftpack import dct, idct
from scipy.optimize import minimize

plt.rcParams['figure.figsize'] = [16, 12]
plt.rcParams.update({'font.size': 14})

mat = scipy.io.loadmat(os.path.join('CC2.mat'))
CC = mat['CC']
CC_map = ListedColormap(CC)

p = 14
n = 32

# Psi
Psi = dct(np.identity(n))

# C (random subset)
C = np.identity(n)
perm = np.random.permutation(n)[:p]
C = C[perm, :]  # compressed measurement

# Theta
Theta = C @ Psi

# Sparse signal s and measurements y
s = np.zeros((n, 1))
s[2] = 1.4
s[13] = 0.7
s[27] = 2.2
y = C @ Psi @ s

# Reconstructions
sL2 = np.linalg.pinv(Theta) @ y
sbackslash = np.linalg.lstsq(Theta, y, rcond=None)[0]

# === Subplots ===
fig, axs = plt.subplots(3, 4, figsize=(18, 12))

# Psi
axs[0, 0].pcolor(np.flipud(Psi), cmap=CC_map)
axs[0, 0].set_title("Psi")
axs[0, 0].axis("off")

# C
axs[0, 1].pcolor(np.flipud(C), cmap=CC_map)
axs[0, 1].set_title("C (Random Subset)")
axs[0, 1].axis("off")

# Theta
axs[0, 2].pcolor(np.flipud(Theta), cmap=CC_map)
axs[0, 2].set_title("Theta = C @ Psi")
axs[0, 2].axis("off")

# s
axs[0, 3].pcolor(np.flipud(s), cmap=CC_map)
axs[0, 3].set_title("Sparse signal s")
axs[0, 3].axis("off")

# sL2
axs[1, 0].pcolor(np.flipud(sL2), cmap=CC_map)
axs[1, 0].set_title("sL2 (pinv)")
axs[1, 0].axis("off")

# sbackslash
axs[1, 1].pcolor(np.flipud(sbackslash), cmap=CC_map)
axs[1, 1].set_title("s backslash (lstsq)")
axs[1, 1].axis("off")

# y
axs[1, 2].pcolor(np.flipud(y), cmap=CC_map)
axs[1, 2].set_title("Measurements y")
axs[1, 2].axis("off")

# === Alternative C / Theta experiments ===
# Gaussian random
C_gauss = np.random.randn(p, n)
Theta_gauss = C_gauss @ Psi

axs[1, 3].pcolor(np.flipud(C_gauss), cmap=CC_map)
axs[1, 3].set_title("C (Gaussian)")
axs[1, 3].axis("off")

axs[2, 0].pcolor(np.flipud(Theta_gauss), cmap=CC_map)
axs[2, 0].set_title("Theta (Gaussian)")
axs[2, 0].axis("off")

# Bernoulli random
C_bern = (np.random.randn(p, n) > 0).astype(float)
Theta_bern = C_bern @ Psi

axs[2, 1].pcolor(np.flipud(C_bern), cmap=CC_map)
axs[2, 1].set_title("C (Bernoulli)")
axs[2, 1].axis("off")

axs[2, 2].pcolor(np.flipud(Theta_bern), cmap=CC_map)
axs[2, 2].set_title("Theta (Bernoulli)")
axs[2, 2].axis("off")

# Sparse Bernoulli
C_sparse = (np.random.randn(p, n) > 1).astype(float)
Theta_sparse = C_sparse @ Psi

axs[2, 3].pcolor(np.flipud(C_sparse), cmap=CC_map)
axs[2, 3].set_title("C (Sparse Bernoulli)")
axs[2, 3].axis("off")

plt.tight_layout()
plt.show()
