from glob import glob
import os
import numpy as np
import random
import time


def load_npy_images(folder):
    files = glob(os.path.join(folder, "*.npy"))
    images = []
    for f in files:
        img = np.load(f)
        if img.ndim != 2:
            raise ValueError(f"Expected 2D image in {f}, got shape {img.shape}")
        images.append(img)
    return np.array(images)

npy_folder = "data/1000"
images = load_npy_images(npy_folder)
print(f"Loaded {len(images)} numpy image arrays with shape {images[0].shape}")


def generate_unique_random_permutations(arr, m, N):
    arr = list(arr)  # Ensure it's a list of np arrays
    seen = set()
    results = []

    def array_perm_to_hashable(perm):
        return tuple(x.tobytes() for x in perm)

    while len(results) < N:
        perm = [random.choice(arr) for _ in range(m)]  # With replacement
        hashable_perm = array_perm_to_hashable(perm)

        if hashable_perm not in seen:
            seen.add(hashable_perm)
            results.extend(perm)  # Flatten directly here

    return np.array(results)  # Shape: (N * m, ...)


NUM_APERTURES = 4
NUM_CALCULATED_IMAGES = 10000
calculated_images = generate_unique_random_permutations(images, NUM_APERTURES, NUM_CALCULATED_IMAGES)

np.save("results/calculated_images_{}_{}.npy".format(NUM_CALCULATED_IMAGES, time.strftime("%Y%m%d-%H%M%S")), calculated_images)