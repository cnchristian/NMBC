import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt

def generate_random_frequency_image(height, width, min_freq=0, max_freq=8, smoothing=40):
    # Create 2D normalized coordinate grid
    y = np.linspace(0, 1, height)
    x = np.linspace(0, 1, width)
    X, Y = np.meshgrid(x, y)

    # Generate smooth random frequency map
    random_noise = np.random.rand(height, width)
    smooth_noise = gaussian_filter(random_noise, sigma=smoothing)

    # Normalize noise to [0, 1]
    normalized_noise = (smooth_noise - smooth_noise.min()) / (smooth_noise.max() - smooth_noise.min())

    # Map noise to frequency range [min_freq, max_freq]
    freq_map = min_freq + normalized_noise * (max_freq - min_freq)

    # Create phase field using X and freq_map (you could also use Y or both)
    phase = 2 * np.pi * freq_map

    # Wrap phase to [0, 2π]
    image = np.mod(phase, 2 * np.pi)

    return image

# Example usage
image_array = generate_random_frequency_image(434, 434)
plt.imshow(image_array)
plt.colorbar()
plt.show()