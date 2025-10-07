from matplotlib.image import imread
import numpy as np
import matplotlib.pyplot as plt
import os
plt.rcParams['figure.figsize'] = [12, 8]
plt.rcParams.update({'font.size': 18})

A = imread(os.path.join('TurtleRobotics.jpeg'))
B = np.mean(A, -1)

fig,axs = plt.subplots(1,3)

img = axs[0].imshow(B)
img.set_cmap('gray')
axs[0].axis('off')

Cshift = np.zeros_like(B,dtype=np.complex128)
C = np.zeros_like(B,dtype=np.complex128)

for j in range(B.shape[0]):
    Cshift[j,:] = np.fft.fftshift(np.fft.fft(B[j,:]))
    C[j,:] = np.fft.fft(B[j,:])
    
img = axs[1].imshow(np.log(np.abs(Cshift)))
img.set_cmap('gray')
axs[1].axis('off')

D = np.zeros_like(C)
for j in range(C.shape[1]):
    D[:,j] = np.fft.fft(C[:,j])

img = axs[2].imshow(np.fft.fftshift(np.log(np.abs(D))))
img.set_cmap('gray')
axs[2].axis('off')

plt.show()

D = np.fft.fft2(B)