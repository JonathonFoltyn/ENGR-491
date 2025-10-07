import numpy as np
import os
from matplotlib.image import imread
import matplotlib.pyplot as plt
from PIL import Image


# converting the image to a matrix and setting the colors to grayscale
A = imread(os.path.join('TurtleRobotics.jpeg'))
X = np.mean(A, -1)

fig, axes = plt.subplots(nrows = 11, figsize=(5,5))
fig.set_figheight(15)
fig.set_figwidth(15)

img = axes[0].imshow(X)
img.set_cmap('gray')
plt.axis('off')

# calculating the singular value decomposition
U, S, VT = np.linalg.svd(X, full_matrices=True)

S = np.diag(S)
for r in range(1,10): # Construct approximate image
    Xapprox = U[:,:10*r] @ S[0:10*r,:10*r] @ VT[:10*r,:]
    img = axes[r].imshow(Xapprox)

plt.show()

plt.semilogy(np.diag(S))
plt.plot(np.cumsum(np.diag(S))/np.sum(np.diag(S)))

plt.show()