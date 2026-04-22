import numpy as np
from scipy.ndimage import gaussian_filter

class target_generator():
    def __init__(self, opt):
        self.aperture = opt['output']['aperture_size_pix']
    
    def craft(self, spots, sigma_ratio=0.15):
        n = spots.shape[0]
        m = 2*self.aperture
        
        # Initialize the image
        image = np.zeros((m, m), dtype=np.float32)

        # Determine the spacing between Gaussian centers
        spacing = m / n  # Pixels between centers
        sigma = spacing * sigma_ratio  # Standard deviation of Gaussian

        # For each true value, place a Gaussian at the corresponding location
        for i in range(n):
            for j in range(n):
                if spots[i, j]:
                    # Convert array indices to image coordinates
                    x = int((j + 0.5) * spacing)
                    y = int((i + 0.5) * spacing)

                    if 0 <= x < m and 0 <= y < m:
                        image[y, x] += 1  # Add impulse at center

        # Convolve the image with a Gaussian filter to create smooth spots
        image = gaussian_filter(image, sigma=sigma)

        image = (image-np.min(image))/(np.max(image)-np.min(image))  # Normalize to max of 1

        return image

