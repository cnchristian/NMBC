import numpy as np
import torch

import matplotlib.pyplot as plt

class ImageHandler:
    def __init__(self, opt, zigzag):
        """
        Initialize the ImageHandler with the given options and necessary object references.

        Args:
            opt (dict): A dictionary containing all system parameters including SLM and beam properties.
            zigzag (object): Zigzag object for retrieving output center coordinates.
        
        Returns:
            None
        """

        self.opt = opt
        self.zigzag = zigzag
        self.device = opt['device']

        self.background_blazed_grating_np = self.generate_blazed_grating_angle(0., opt['background']['deflection_angle_deg'])
        self.background_blazed_grating_torch = torch.from_numpy(self.background_blazed_grating_np).to(opt['device'])
        
        self.slm_aperture_size = opt['slm']['aperture_size_pix']
        self.slm_aperture_sites = opt['slm']['aperture_sites']


    def generate_blazed_grating_angle(self, theta_x_deg, theta_y_deg):
        """
        Generate a blazed grating phase image for the whole SLM based on the provided deflection angles.
        
        Args:
            theta_x_deg (float): Angle in degrees for the x-direction.
            theta_y_deg (float): Angle in degrees for the y-direction.
            
        Returns:
            np.ndarray: Blazed grating phase image.
        """

        theta_x = np.deg2rad(theta_x_deg)  # [rad]
        theta_y = np.deg2rad(theta_y_deg)  # [rad]

        pixel_size_um = self.opt['slm']['pixel_size_um']
        wavelength_um = self.opt['beam']['wavelength_um']
        slm_Nx = self.opt['slm']['width_pix']
        slm_Ny = self.opt['slm']['height_pix']

        slm_x_ = np.linspace(-round((slm_Nx) / 2), slm_Nx - round((slm_Nx) / 2), slm_Nx)
        slm_y_ = np.linspace(-round((slm_Ny) / 2), slm_Ny - round((slm_Ny) / 2), slm_Ny)
        SLM_X_, SLM_Y_ = np.meshgrid(slm_x_, slm_y_)

        slm_img_blazed_grating = (pixel_size_um * 256.0 * (np.sin(theta_x)*SLM_X_ + np.sin(theta_y)*SLM_Y_) / wavelength_um).astype(np.uint8) / 256.0 * 2 * np.pi

        return slm_img_blazed_grating


    def assemble_SLM_image_np(self, X):
        """
        Assemble the SLM image using NumPy functions by setting the apertures at the specified sites on top of the background blazed grating.

        Args:
            X (np.ndarray): Input phase masks for the SLM.

        Returns:
            np.ndarray: Complete SLM phase image ready for display.
        """
        
        background = np.repeat(np.expand_dims(np.expand_dims(self.background_blazed_grating_np, axis=0), axis=0), len(X), axis=0)
        slm_image = self.set_slm_apertures(background, X)

        return slm_image
        

    def assemble_SLM_image_torch(self, X):
        """
        Assemble the SLM image using Torch functions by setting the apertures at the specified sites on top of the background blazed grating.

        Args:
            X (torch.Tensor): Input phase masks for the SLM.

        Returns:
            torch.Tensor: Complete SLM phase image ready for display.
        """

        background = torch.repeat_interleave(torch.unsqueeze(torch.unsqueeze(self.background_blazed_grating_torch, 0), 0), len(X), dim=0)
        slm_image = self.set_slm_apertures(background, X)

        return slm_image


    def set_slm_apertures(self, X, apertures):
        """
        Splice the provided input masks onto the background phase image.
        
        Args:
            X (np.ndarray or torch.Tensor): Background phase image.
            apertures (np.ndarray or torch.Tensor): Input phase masks for the SLM.

        Returns:
            np.ndarray or torch.Tensor: SLM phase image with apertures set at the specified sites.
        """

        for i, site in enumerate(self.slm_aperture_sites):
            X[:, :, site[0]-self.slm_aperture_size:site[0]+self.slm_aperture_size, site[1]-self.slm_aperture_size:site[1]+self.slm_aperture_size] = apertures[:, i:i+1]

        return X
            

    def get_output_aperture(self, X):
        """
        Get the output aperture of the simulated camera plane.

        Args:
            X (torch.Tensor): Beam after propagation through the system and to the camera plane.

        Returns:
            torch.Tensor: Simulated output beam cropped to the camera output aperture size.
        """

        output_aperture = self.opt['output']['aperture_size_pix']
        output_center_x = self.zigzag.output_center_x
        output_center_y = self.zigzag.output_center_y

        return X[:, :, output_center_y-output_aperture:output_center_y+output_aperture, output_center_x-output_aperture:output_center_x+output_aperture]
