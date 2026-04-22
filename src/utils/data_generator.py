import torch
import torchvision.transforms.functional as functional
from scipy.ndimage import gaussian_filter
import numpy as np

class data_generator():
    def __init__(self, opt):
        self.device = opt['device']
        self.system_aperture_count = opt['system']['aperture_count']
        self.slm_aperture_size = opt['slm']['aperture_size_pix']

        self.sigma_min = 5
        self.sigma_max = 25

        self.seed = 0

        self.reset()


    def enable_determinism(self):
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True


    def disable_determinism(self):
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
    

    def reset(self):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)


    def set_seed(self, seed):
        self.seed = seed


    def get_seed(self):
        return self.seed
    

    def generate_random_frequency_images(self, n, height, width, min_freq=0, max_freq=8, smoothing=40):
        """
        Generate a stack of n 2D images with random spatial frequency variation.

        Parameters:
            n (int): Number of images to generate.
            height (int): Height of each image.
            width (int): Width of each image.
            min_freq (float): Minimum spatial frequency (cycles per image width).
            max_freq (float): Maximum spatial frequency.
            smoothing (float): Gaussian smoothing sigma for random frequency map.

        Returns:
            np.ndarray: Array of shape (n, height, width) with values in [0, 2π].
        """
        images = np.zeros((n, height, width), dtype=np.float32)

        y = np.linspace(0, 1, height)
        x = np.linspace(0, 1, width)
        X, Y = np.meshgrid(x, y)

        for i in range(n):
            random_noise = np.random.rand(height, width)
            smooth_noise = gaussian_filter(random_noise, sigma=smoothing)

            normalized_noise = (smooth_noise - smooth_noise.min()) / (smooth_noise.max() - smooth_noise.min())
            freq_map = min_freq + normalized_noise * (max_freq - min_freq)

            phase = 2 * np.pi * freq_map
            images[i] = np.mod(phase, 2 * np.pi)

        return images
    
    def generate_blazed_grating_lens_images(
        self, 
        n, h, w,
        pixel_size_um=9.2,
        freq_range=(0.0, 0.005),  # in cycles/µm
        focal_length_range=(100000, 500000),  # in µm
        focal_power_range=(1e-12, 1/100000), # in 1/um
        wavelength_um=0.633  # in µm
    ):
        """
        Generate n phase images (h x w) each with a blazed grating and lens phase profile.

        Parameters:
        - n: Number of images.
        - h, w: Image height and width (in pixels).
        - pixel_size_um: Size of one pixel (in micrometers).
        - freq_range: Tuple (min, max) grating spatial frequency in cycles/µm.
        - focal_length_range: Tuple (min, max) lens focal length in micrometers.
        - wavelength_um: Wavelength of light in micrometers.

        Returns:
        - A numpy array of shape (n, h, w), values in [0, 2π].
        """
        images = np.zeros((n, h, w), dtype=np.float32)

        # Create physical coordinate grid in µm
        y = (np.arange(h) - h / 2) * pixel_size_um
        x = (np.arange(w) - w / 2) * pixel_size_um
        X, Y = np.meshgrid(x, y)

        for i in range(n):
            # Random grating frequency and orientation
            freq = np.random.uniform(*freq_range)  # cycles/µm
            theta = np.random.uniform(0, 2*np.pi)
            kx = freq * np.cos(theta)
            ky = freq * np.sin(theta)
            grating_phase = 2 * np.pi * (kx * X + ky * Y)

            # Random focal length
            f = np.random.uniform(*focal_length_range)  # in µm

            # Random focal power
            p = np.random.uniform(*focal_power_range)

            # Lens phase: quadratic phase profile
            r2 = X**2 + Y**2
            lens_phase = -np.pi * r2 / (wavelength_um * f)

            # Combine and wrap to [0, 2π]
            phase = (grating_phase + lens_phase) % (2 * np.pi)
            images[i] = phase

        return images
        


    def get_next(self, batch_size):
        output = torch.zeros(batch_size, self.system_aperture_count, 2*self.slm_aperture_size, 2*self.slm_aperture_size)

        for i in range(batch_size):
            masks = torch.rand(self.system_aperture_count, 2*self.slm_aperture_size, 2*self.slm_aperture_size)
            sigma = np.random.rand()*(self.sigma_max-self.sigma_min) + self.sigma_min
            masks = functional.gaussian_blur(masks, 2*(int)(np.round(2*sigma))+1, sigma)

            masks = masks.view(self.system_aperture_count, -1)
            masks -= masks.min(1, keepdim=True)[0]
            masks /= masks.max(1, keepdim=True)[0]
            masks = masks.view(self.system_aperture_count, 2*self.slm_aperture_size, 2*self.slm_aperture_size)

            #output[i] = torch.from_numpy(self.generate_blazed_grating_lens_images(self.system_aperture_count, 2*self.slm_aperture_size, 2*self.slm_aperture_size))
            output[i] = masks*2*np.pi
            
        
        enabled_layers = np.zeros((batch_size, self.system_aperture_count))

        if True:
            enabled_layers[:, :] = True


        # Randomly crops down apertures
        if False:
            enabled_layers[:, :] = True
            for i in range(batch_size):
                crop = np.zeros_like(masks)
                for j in range(self.system_aperture_count):
                    size = int(self.slm_aperture_size * 0.7**j)
                    buffer = self.slm_aperture_size - size
                    center = np.random.randint(2*buffer+1, size=2) + [self.slm_aperture_size - buffer, self.slm_aperture_size - buffer] 
                    crop[j][center[0]-size:center[0]+size, center[1]-size:center[1]+size] = 1
                output[i] *= crop
                

        # Randomly enables or disables each layer
        if False:
            while np.sum(enabled_layers) == 0:
                for i in range(self.system_aperture_count):
                    enabled_layers[:, i] = np.random.rand() > 0.5
                    output[:, i] *= enabled_layers[0, i]

        # Only enables one layer
        enabled = 1
        if False:
            for i in range(self.system_aperture_count):
                enabled_layers[:, i] = (i == enabled)
                output[:, i] *= enabled_layers[0, i]
        
        # Randomly enables one Layer
        if False:
            layer = int(np.random.random() * (self.system_aperture_count))
            enabled_layers[:, layer] = True
            for i in range(self.system_aperture_count):
                output[:, i] *= enabled_layers[0, i]

        # Randomly Enables two layers
        if False:
            layer_1 = int(np.random.random() * (self.system_aperture_count))
            enabled_layers[:, layer_1] = True

            layer_2 = int(np.random.random() * (self.system_aperture_count))
            while layer_2 == layer_1:
                layer_2 = int(np.random.random() * (self.system_aperture_count))
            enabled_layers[:, layer_2] = True

            for i in range(self.system_aperture_count):
                output[:, i] *= enabled_layers[0, i]

        # Randomly Enables three layers
        if False:
            layer_1 = int(np.random.random() * (self.system_aperture_count))
            enabled_layers[:, :] = True
            enabled_layers[:, layer_1] = False

            for i in range(self.system_aperture_count):
                output[:, i] *= enabled_layers[0, i]

        # Enables all layers
        if False:
            enabled_layers[:, :] = True
        
        if False:
            x = np.arange(-217, 217) * 9.2e-6
            y = np.arange(-217, 217) * 9.2e-6
            X, Y = np.meshgrid(x, y)
            phase = -(2*np.pi/633e-9) * (X**2 + Y**2)/(2*0.0515) % (2*np.pi)
            lens = torch.from_numpy(phase).to(self.device)
            output[:,0] = lens
            output[:,1] = 0
            output[:,2] = 0
            output[:,3] = 0

        if False:
            output[:,0] = 0
            output[:,1] = 0
            output[:,2] = 0
            output[:,3] = 0

        if False:
            layer = 0
            enabled_layers[:, layer] = True
            for i in range(self.system_aperture_count):
                output[:, i] *= enabled_layers[0, i]
        

        return enabled_layers, output


    def get_first(self, batch_size, bpm=False):
        self.reset()
        return self.get_next(batch_size, bpm=bpm)
