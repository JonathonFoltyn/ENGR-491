from matplotlib.image import imread
import numpy as np
import matplotlib.pyplot as plt
import os

plt.rcParams['figure.figsize'] = [18, 12]
plt.rcParams.update({'font.size': 14})

# Load image
A = imread(os.path.join('TurtleRobotics.jpeg'))
Abw = np.mean(A, -1)  # Convert RGB to grayscale

# Compute FFT of image using fft2
At = np.fft.fft2(Abw)
F = np.log(np.abs(np.fft.fftshift(At)) + 1)  # Put FFT on log scale


def get_Atlow_and_recon(At, keep):
    """Return thresholded FFT (log scale) and reconstruction."""
    Bt = np.sort(np.abs(np.reshape(At, -1)))
    thresh = Bt[int(np.floor((1 - keep) * len(Bt)))]
    ind = np.abs(At) > thresh
    Atlow = At * ind

    Flow = np.log(np.abs(np.fft.fftshift(Atlow)) + 1)
    Alow = np.fft.ifft2(Atlow).astype('uint8')

    return Flow, Alow


# Create figure with subplots
fig, axs = plt.subplots(3, 4)

# Original grayscale
axs[0, 0].imshow(Abw, cmap='gray')
axs[0, 0].set_title("Grayscale")
axs[0, 0].axis('off')

# Full FFT
axs[0, 1].imshow(F, cmap='gray')
axs[0, 1].set_title("FFT (log scale)")
axs[0, 1].axis('off')

# Define compression levels
keeps = [0.01, 0.02, 0.03, 0.05]

for i, keep in enumerate(keeps):
    Flow, Alow = get_Atlow_and_recon(At, keep)

    # FFT after thresholding
    axs[(i // 2), (i % 2) + 2].imshow(Flow, cmap='gray')
    axs[(i // 2), (i % 2) + 2].set_title(f"FFT Keep {int(keep*100)}%")
    axs[(i // 2), (i % 2) + 2].axis('off')

    # Reconstructed image
    axs[2, i].imshow(Alow, cmap='gray')
    axs[2, i].set_title(f"Recon Keep {int(keep*100)}%")
    axs[2, i].axis('off')

plt.tight_layout()
plt.show()
