import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import os
from glob import glob
import time

# --- Parameters ---
IMAGE_SIZE = (434, 434)  # Resize target if needed (optional)
NUM_PCA_COMPONENTS = 20
NUM_SYNTHETIC_IMAGES = 20000

# --- Load .npy images from a folder ---
def load_npy_images(folder):
    files = glob(os.path.join(folder, "*.npy"))
    images = []
    for f in files:
        img = np.load(f)
        if img.ndim != 2:
            raise ValueError(f"Expected 2D image in {f}, got shape {img.shape}")
        images.append(img)
    return np.array(images)

# Replace with your dataset folder
npy_folder = "data/1000"
images = load_npy_images(npy_folder)
print(f"Loaded {len(images)} numpy image arrays with shape {images[0].shape}")

# --- Step 1: Compute Fourier Magnitude Spectra ---
def compute_magnitude_spectra(images, lp_width=25):
    mags = []
    for img in images:
        f = np.fft.fftshift(np.fft.fft2(img))
        mag = np.abs(f)

        filtered_mag = np.zeros_like(mag)
        filtered_mag[img.shape[0]//2 - lp_width:img.shape[0]//2 + lp_width, img.shape[1]//2 - lp_width:img.shape[1]//2 + lp_width] = mag[img.shape[0]//2 - lp_width:img.shape[0]//2 + lp_width, img.shape[1]//2 - lp_width:img.shape[1]//2 + lp_width]

        mags.append(filtered_mag)

    return np.array(mags)

magnitude_spectra = compute_magnitude_spectra(images)
original_shape = magnitude_spectra.shape[1:]

print("Calculated magnitude spectra")

# --- Step 2: Flatten and apply PCA ---
flat_mags = magnitude_spectra.reshape(len(magnitude_spectra), -1)
pca = PCA(n_components=NUM_PCA_COMPONENTS)
flat_mags_pca = pca.fit_transform(flat_mags)

print("Fit PCA Transform")

# --- Step 3: Generate new magnitude samples in PCA space ---
synthetic_images = []
for _ in range(NUM_SYNTHETIC_IMAGES):
    z = np.random.normal(0, np.sqrt(pca.explained_variance_), size=NUM_PCA_COMPONENTS)
    new_flat_mag = pca.inverse_transform(z)
    new_mag = new_flat_mag.reshape(original_shape)

    # --- Step 4: Add random phase ---
    random_phase = np.random.uniform(-np.pi, np.pi, size=new_mag.shape)
    new_fft = new_mag * np.exp(1j * random_phase)

    # --- Step 5: Inverse FFT to generate real image ---
    new_img = np.fft.ifft2(np.fft.ifftshift(new_fft)).real
    new_img = (new_img - new_img.min()) / (new_img.max() - new_img.min()) * (2*np.pi)  # Normalize to [0,2pi]
    synthetic_images.append(new_img)

    if (_+1) % 10 == 0:
        print("Finished generating image " + str(_+1))

# --- Plot the results ---
import matplotlib.pyplot as plt

max_images = 5
fig, axes = plt.subplots(1, min(NUM_SYNTHETIC_IMAGES, max_images), figsize=(3*max_images, 3))
for i, img in enumerate(synthetic_images):
    axes[i].imshow(img)
    axes[i].axis('off')
    if i == max_images-1:
        break
plt.suptitle("Synthetic Images with Similar Frequency Content", fontsize=14)
plt.tight_layout()
plt.show()

np.save("results/synthetic_images_{}_{}.npy".format(NUM_SYNTHETIC_IMAGES, time.strftime("%Y%m%d-%H%M%S")), synthetic_images)