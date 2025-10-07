import matplotlib.pyplot as plt
import numpy as np
import skimage
plt.rcParams['figure.figsize'] = [8,8]
plt.rcParams.update({'font.size': 18})

fig, axes = plt.subplots(nrows = 4, figsize=(7,7))
plt.subplots_adjust(wspace=0.5, hspace=0.7)

# generating a white square via 1 and 0 data
n = 1000
q = int(n/4)
X = np.zeros((n,n))
X[(q-1):(3*q),(q-1):(3*q)] = 1

img = axes[0].imshow(X)
img.set_cmap('gray')

# rotating the image by 10 degrees
X_rot_10 = skimage.transform.rotate(X,10)
X_rot_10[np.nonzero(X_rot_10)] = 1

# rotating the image by 30 degrees
X_rot_30 = skimage.transform.rotate(X,30)
X_rot_30[np.nonzero(X_rot_30)] = 1

img = axes[1].imshow(X_rot_10)
img.set_cmap('gray')

img = axes[2].imshow(X_rot_30)
img.set_cmap('gray')

# calculating the SVDs of the different rotations
U, S, VT = np.linalg.svd(X, full_matrices=False)
U_rot_10, S_rot_10, V_rot_10 = np.linalg.svd(X_rot_10, full_matrices=False)
U_rot_30, S_rot_30, V_rot_30 = np.linalg.svd(X_rot_30, full_matrices=False)

# displaying the 
axes[3].semilogy(S_rot_10,'-o',color='r')
axes[3].semilogy(S,'-o',color='k')
axes[3].semilogy(S_rot_30,'-o',color='g')
plt.ylim((10**(-16),10**(4)+1))
plt.yticks(np.power(10,np.arange(-16,4,4, dtype=float)))
plt.xticks(np.arange(0,1000,250))
plt.grid()
plt.title('Sigma-matrix influence')
plt.show()

