from unet import UNet
from fno import FNO_SLM

import utils.image_handler as ih

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib.pyplot as plt


class MBC(nn.Module):
    def __init__(self, opt):
        """
        Initializes the MBC model with the given options.

        Args:
            opt (dict): A dictionary containing the model configuration options.

        Returns:
            None
        """
        
        super().__init__()
        
        #----------- Device ------------#
        self.device = opt['device']

        #----------- System ------------#
        self.system_aperture_count = opt['system']['aperture_count']
        self.system_mirror_distance = opt['system']['mirror_distance_um']
        self.system_output_distance = opt['system']['output_distance_um']

        #------------ Beam -------------#
        self.beam_wavelength = opt['beam']['wavelength_um']
        self.beam_k = 2 * torch.pi / self.beam_wavelength * opt['beam']['refractive_index']
        self.beam_size = opt['beam']['radius_pix']
        self.beam_roc_x = opt['beam']['roc_pix_x']
        self.beam_roc_y = opt['beam']['roc_pix_y']

        #------------- SLM -------------#
        self.slm_Nx = opt['slm']['height_pix']
        self.slm_Ny = opt['slm']['width_pix']
        self.slm_pix = opt['slm']['pixel_size_um']
        self.slm_aperture = opt['slm']['aperture_size_pix']
        self.slm_aperture_sites = opt['slm']['aperture_sites']

        #----------- Camera ------------#
        self.camera_pix = opt['camera']['pixel_size_um']
        self.camera_Nx = opt['camera']['height_pix']
        self.camera_Ny = opt['camera']['width_pix']

        #------------- BPM -------------#
        self.bpm_r_abs = opt['bpm']['r_abs']
        self.bpm_upscaling = opt['bpm']['upscale_factor']
        self.bpm_aperture = opt['bpm']['aperture_size_pix'] * self.bpm_upscaling
        self.bpm_scale_factor = self.slm_pix / (self.camera_pix * self.bpm_upscaling)

        #----------- Output ------------#
        self.output_aperture = opt['output']['aperture_size_pix']
        self.output_center_x = opt['output']['center_x']
        self.output_center_y = opt['output']['center_y']

        #--------- Energy Loss Weight --------#
        self.energy_loss_weight = 1.0

        #-------- Image Handler --------#
        self.IH = ih.ImageHandler(opt, self)

        #--------- Networks ------------#
        self.unet_identity_path = opt['unet']['identity_path']
        self.unet_depth = opt['unet']['depth']
        self.slm_cnns_bound = True
        #self.slm_collective_cnn = FNO_SLM(modes1=16, modes2=16, width=32, num_fno_layers=4, H_dim=512, W_dim=512, in_phi_channels=0).to(self.device)
        #self.slm_individual_cnns = [FNO_SLM(modes1=16, modes2=16, width=32, num_fno_layers=4, H_dim=512, W_dim=512, in_phi_channels=0).to(self.device) for _ in range(self.system_aperture_count)]
        #self.mirror_cnn = FNO_SLM(modes1=16, modes2=16, width=32, num_fno_layers=4, H_dim=512, W_dim=512, in_phi_channels=0).to(self.device)
        self.slm_collective_cnn = UNet(depth=self.unet_depth).to(self.device)
        self.slm_individual_cnns = [UNet(depth=self.unet_depth).to(self.device) for _ in range(self.system_aperture_count)]
        self.mirror_cnn = UNet(depth=self.unet_depth).to(self.device)

        #---------- Initialize ---------#
        #self.initialize_collective_cnn()
        self.set_simulation_grid()
        self.set_input_beam()
        self.set_environment()

        #------ Trainable Input --------#
        self.trainable_input = nn.Parameter(torch.stack((self.input_beam_real, self.input_beam_imag)), requires_grad=True)


    def initialize_collective_cnn(self):
        self.slm_collective_cnn.load_state_dict(torch.load(self.unet_identity_path, weights_only=True))
        self.mirror_cnn.load_state_dict(torch.load(self.unet_identity_path, weights_only=True))

    
    def unbind_slm_cnns(self):
        self.slm_cnns_bound = False
        for slm_cnn in self.slm_individual_cnns:
            slm_cnn.load_state_dict(self.slm_collective_cnn.state_dict())


    def set_simulation_grid(self):
        """
        Generates the simulation grid for both BPM and padded BPM.
        
        Args:
            None

        Returns:
            None
        """

        x_ = torch.arange(-self.bpm_aperture/self.bpm_upscaling, self.bpm_aperture/self.bpm_upscaling, 1.0/self.bpm_upscaling).to(self.device)
        y_ = torch.arange(-self.bpm_aperture/self.bpm_upscaling, self.bpm_aperture/self.bpm_upscaling, 1.0/self.bpm_upscaling).to(self.device)
        [self.X_, self.Y_] = torch.meshgrid(x_, y_)

        padded_x_ = torch.arange(-2*self.bpm_aperture/self.bpm_upscaling, 2*self.bpm_aperture/self.bpm_upscaling, 1.0/self.bpm_upscaling).to(self.device)
        padded_y_ = torch.arange(-2*self.bpm_aperture/self.bpm_upscaling, 2*self.bpm_aperture/self.bpm_upscaling, 1.0/self.bpm_upscaling).to(self.device)
        [self.padded_X_, self.padded_Y_] = torch.meshgrid(padded_x_, padded_y_)


    def set_input_beam(self):  
        """
        Generates the input beam amplitude and phase for the BPM simulation.

        Args:
            None

        Returns:
            None
        """
        #-- 
        R_ = torch.sqrt((self.X_) ** 2 + (self.Y_) ** 2).to(self.device)

        E_amp = torch.exp(-R_ ** 2 / (self.beam_size ** 2))
        E_phase = self.beam_k * ((self.X_ ** 2) / (2 * self.beam_roc_x) + (self.Y_ ** 2) / (2 * self.beam_roc_y))

        beam = (E_amp * torch.exp(1j * E_phase)).unsqueeze(0).unsqueeze(0)

        self.input_beam_real = torch.real(beam)
        self.input_beam_imag = torch.imag(beam)


    def set_environment(self):
        """
        Generates necessary transfer functions and scaling factors for the BPM simulation.

        Args:
            None

        Returns:
            None
        """

        #--------- Propagation ---------#        
        n = 2 * (2*self.bpm_aperture)
        d = self.slm_pix / self.bpm_upscaling #[um]
        du = 1 / (n * d) #[1/um]

        f = torch.fft.fftfreq(n, d, device=self.device)
        Fx, Fy = torch.meshgrid(f, f)
        Fx = Fx.reshape(1, 1, n, n)
        Fy = Fy.reshape(1, 1, n, n)

        intermediate_u_limit = 1 / (np.sqrt((2 * du * self.system_mirror_distance)**2 + 1) * self.beam_wavelength) #[1/um]
        output_u_limit = 1 / (np.sqrt((2 * du * self.system_output_distance)**2 + 1) * self.beam_wavelength) #[1/um]

        self.intermediate_DFR_limit = ((Fy**2 / intermediate_u_limit**2 + Fx**2 * self.beam_wavelength**2) < 1) * ((Fx**2 / intermediate_u_limit**2 + Fy**2 * self.beam_wavelength**2) < 1)
        self.output_DFR_limit = ((Fy**2 / output_u_limit**2 + Fx**2 * self.beam_wavelength**2) < 1) * ((Fx**2 / output_u_limit**2 + Fy**2 * self.beam_wavelength**2) < 1)

        self.intermediate_DFR = torch.exp(1j * self.beam_k * self.system_mirror_distance * torch.sqrt(1 - (self.beam_wavelength * Fx)**2 - (self.beam_wavelength * Fy)**2))
        self.output_DFR = torch.exp(1j * self.beam_k * self.system_output_distance * torch.sqrt(1 - (self.beam_wavelength * Fx)**2 - (self.beam_wavelength * Fy)**2))

        #--- SLM to Camera Transform ---#
        self.upscale_slm_to_bpm = nn.Upsample(scale_factor=self.bpm_upscaling, mode='nearest')
        self.scale_bpm_to_camera = nn.Upsample(scale_factor=self.bpm_scale_factor, mode='bilinear')


    def energy_penalty(self, input_field, output_field):
        """
        Computes the energy penalty between the input and output fields.
        The loss is zero if the output energy is less than or equal to the input.
        
        Args:
            input_field (torch.Tensor): The input field (complex tensor).
            output_field (torch.Tensor): The CNN output field (complex tensor).
        
        Returns:
            torch.Tensor: A scalar energy penalty loss.
        """
        # Compute energy (sum of squared amplitudes) per batch element.
        energy_in  = torch.sum(torch.abs(input_field) ** 2, dim=[1, 2, 3])
        energy_out = torch.sum(torch.abs(output_field) ** 2, dim=[1, 2, 3])
        
        # Penalty is only incurred when the output energy exceeds the input
        penalty = torch.mean(F.relu(energy_out - energy_in))
        return penalty


    def extract_simulation_domain(self, aperture, bpm_img):
        """
        Returns the simulation domain of the SLM image for a given aperture.

        Args:
            aperture (int): The index of the aperture.
            bpm_img (torch.Tensor): The whole phase image applied to the SLM.

        Returns:
            torch.Tensor: The cropped region of the SLM phase image centered on the provided aperture.
        """

        output = torch.ones((len(bpm_img), 1, 2*self.bpm_aperture, 2*self.bpm_aperture), dtype=torch.cfloat).to(self.device)

        bpm_center_x = self.slm_aperture_sites[aperture][0] * self.bpm_upscaling
        bpm_center_y = self.slm_aperture_sites[aperture][1] * self.bpm_upscaling

        image_bl = [max(bpm_center_x - self.bpm_aperture, 0), max(bpm_center_y - self.bpm_aperture, 0)]
        image_tr = [min(bpm_center_x + self.bpm_aperture, self.slm_Nx * self.bpm_upscaling), min(bpm_center_y + self.bpm_aperture, self.slm_Ny * self.bpm_upscaling)]

        cropped_slm_img = bpm_img[:, :, (int)(image_bl[0]):(int)(image_tr[0]), (int)(image_bl[1]):(int)(image_tr[1])]

        output_bl = [max(self.bpm_aperture - bpm_center_x, 0), max(self.bpm_aperture - bpm_center_y, 0)]
        output_tr = [min(self.bpm_aperture - bpm_center_x + self.slm_Nx*self.bpm_upscaling, 2*self.bpm_aperture), min(self.bpm_aperture - bpm_center_y + self.slm_Ny*self.bpm_upscaling, 2*self.bpm_aperture)]

        output[:, :, (int)(output_bl[0]):(int)(output_tr[0]), (int)(output_bl[1]):(int)(output_tr[1])] = cropped_slm_img
        return output #torch.ones_like(output)


    def perform_bpm(self, X, DFR, DFR_limit):
        """
        Performs the BPM propagation using the given DFR and DFR_limit.

        Args:
            X (torch.Tensor): The input image to propagate.
            DFR (torch.Tensor): The diffraction kernel for propagation.
            DFR_limit (torch.Tensor): The diffraction kernel limit for propagation.

        Returns:
            torch.Tensor: The propagated image.
        """

        X_padded = torch.zeros((len(X), 1, 4*self.bpm_aperture, 4*self.bpm_aperture), dtype=torch.cfloat).to(self.device)
        X_padded[:, :, self.bpm_aperture:3*self.bpm_aperture, self.bpm_aperture:3*self.bpm_aperture] = X
        X_padded = torch.fft.fftshift(torch.fft.ifft2(torch.fft.fft2(torch.fft.ifftshift(X_padded, dim=(-2, -1))) * DFR * DFR_limit), dim=(-2, -1))
        
        return X_padded[:, :, self.bpm_aperture:3*self.bpm_aperture, self.bpm_aperture:3*self.bpm_aperture]


    def forward(self, X, slm_cnn_enables, mirror_cnn_enable, debug=False, original_input=False):
        """
        Forward pass of the MBC model.

        Args:
            X (torch.Tensor): Input tensor of shape (batch_size, num_apertures, 2*bpm_aperture, 2*bpm_aperture) where each channel contains a phase mask for the corresponding aperture.
            enable_cnn (bool): Flag to enable CNN processing.

        Returns:
            torch.Tensor: Predicted electric field amplitude at the camera plane.
        """

        energy_loss = 0.0  # Accumulator for energy conservation loss

        #-- Construct SLM Phase Image --#
        slm_phase_image = self.IH.assemble_SLM_image_torch(X)
        if False:
            print("SLM Phase Image")
            plt.imshow(slm_phase_image[0][0].detach().cpu().numpy())
            plt.colorbar()
            plt.show()

        #--- Upscale SLM Phase Image ---#
        bpm_phase_image = self.upscale_slm_to_bpm(slm_phase_image)

        #--  Create Complex SLM Image --#
        bpm_image = torch.exp(1j * bpm_phase_image)

        #################################
        #---------  Propagate ----------#             
        #################################
                  
        #--------- Initial BPM Field ----------#
        if original_input:
            R_ = torch.sqrt((self.X_) ** 2 + (self.Y_) ** 2).to(self.device)

            E_amp = torch.exp(-R_ ** 2 / (self.beam_size ** 2))
            E_phase = self.beam_k * ((self.X_ ** 2) / (2 * self.beam_roc_x) + (self.Y_ ** 2) / (2 * self.beam_roc_y))

            bpm_intermediate = (E_amp * torch.exp(1j * E_phase)).unsqueeze(0).unsqueeze(0)
        else:
            bpm_intermediate = self.trainable_input[0] + 1j * self.trainable_input[1]
        if debug:
            print("Input Field Amp then Angle")
            plt.imshow(torch.abs(bpm_intermediate[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()
            plt.imshow(torch.angle(bpm_intermediate[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()

        #--- Block 1 (Aperture index 3) ---#
        block_input = bpm_intermediate * self.extract_simulation_domain(3, bpm_image)
        if self.slm_cnns_bound:
            block_output = self.slm_collective_cnn(block_input, enable_cnn=slm_cnn_enables[3])
        else:
            block_output = self.slm_individual_cnns[3](block_input, enable_cnn=slm_cnn_enables[3])
        energy_loss += self.energy_loss_weight * self.energy_penalty(block_input, block_output)
        bpm_intermediate = block_output
        if debug:
            print("First SLM Surface then amp and angle")
            plt.imshow(torch.angle(self.extract_simulation_domain(3, bpm_image)[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()
            plt.imshow(torch.abs(bpm_intermediate[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()
            plt.imshow(torch.angle(bpm_intermediate[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()

        bpm_intermediate = self.perform_bpm(bpm_intermediate, self.intermediate_DFR, self.intermediate_DFR_limit)
        
        
        
        #--- Block 2: Mirror CNN ---#
        block_input = bpm_intermediate
        block_output = self.mirror_cnn(bpm_intermediate, enable_cnn=mirror_cnn_enable)
        energy_loss += self.energy_loss_weight * self.energy_penalty(block_input, block_output)
        bpm_intermediate = self.perform_bpm(block_output, self.intermediate_DFR, self.intermediate_DFR_limit)
        

        #--- Block 3 (Aperture index 2) ---#
        block_input = bpm_intermediate * self.extract_simulation_domain(2, bpm_image)
        if self.slm_cnns_bound:
            block_output = self.slm_collective_cnn(block_input, enable_cnn=slm_cnn_enables[2])
        else:
            block_output = self.slm_individual_cnns[2](block_input, enable_cnn=slm_cnn_enables[2])
        energy_loss += self.energy_loss_weight * self.energy_penalty(block_input, block_output)
        bpm_intermediate = block_output
        if debug:
            print("Second SLM Surface then amp and angle")
            plt.imshow(torch.angle(self.extract_simulation_domain(2, bpm_image)[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()
            plt.imshow(torch.abs(bpm_intermediate[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()
            plt.imshow(torch.angle(bpm_intermediate[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()

        bpm_intermediate = self.perform_bpm(bpm_intermediate, self.intermediate_DFR, self.intermediate_DFR_limit)

        
        #--- Block 4: Mirror CNN ---#
        block_input = bpm_intermediate
        block_output = self.mirror_cnn(bpm_intermediate, enable_cnn=mirror_cnn_enable)
        energy_loss += self.energy_loss_weight * self.energy_penalty(block_input, block_output)
        bpm_intermediate = self.perform_bpm(block_output, self.intermediate_DFR, self.intermediate_DFR_limit)
        

        #--- Block 5 (Aperture index 1) ---#
        block_input = bpm_intermediate * self.extract_simulation_domain(1, bpm_image)
        if self.slm_cnns_bound:
            block_output = self.slm_collective_cnn(block_input, enable_cnn=slm_cnn_enables[1])
        else:
            block_output = self.slm_individual_cnns[1](block_input, enable_cnn=slm_cnn_enables[1])
        energy_loss += self.energy_loss_weight * self.energy_penalty(block_input, block_output)
        bpm_intermediate = block_output
        if debug:
            print("Third SLM Surface then amp and angle")
            plt.imshow(torch.angle(self.extract_simulation_domain(1, bpm_image)[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()
            plt.imshow(torch.abs(bpm_intermediate[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()
            plt.imshow(torch.angle(bpm_intermediate[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()
        
        bpm_intermediate = self.perform_bpm(bpm_intermediate, self.intermediate_DFR, self.intermediate_DFR_limit)
        

        
        #--- Block 6: Mirror CNN ---#
        block_input = bpm_intermediate
        block_output = self.mirror_cnn(bpm_intermediate, enable_cnn=mirror_cnn_enable)
        energy_loss += self.energy_loss_weight * self.energy_penalty(block_input, block_output)
        bpm_intermediate = self.perform_bpm(block_output, self.intermediate_DFR, self.intermediate_DFR_limit)
        

        #--- Block 7 (Aperture index 0) ---#
        block_input = bpm_intermediate * self.extract_simulation_domain(0, bpm_image)
        if self.slm_cnns_bound:
            block_output = self.slm_collective_cnn(block_input, enable_cnn=slm_cnn_enables[0])
        else:
            block_output = self.slm_individual_cnns[3](block_input, enable_cnn=slm_cnn_enables[0])
        energy_loss += self.energy_loss_weight * self.energy_penalty(block_input, block_output)
        bpm_intermediate = block_output
        if debug:
            print("Fourth SLM Surface then amp and angle")
            plt.imshow(torch.angle(self.extract_simulation_domain(0, bpm_image)[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()
            plt.imshow(torch.abs(bpm_intermediate[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()
            plt.imshow(torch.angle(bpm_intermediate[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()

        #------- Final BPM Propagation -------#
        bpm_output = self.perform_bpm(bpm_intermediate, self.output_DFR, self.output_DFR_limit)
        if debug:
            print("Output amp and angle")
            plt.imshow(torch.abs(bpm_output[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()
            plt.imshow(torch.angle(bpm_output[0][0]).detach().cpu().numpy())
            plt.colorbar()
            plt.show()

        #################################
        #--------  Post-Process --------#             
        #################################

        #------ Cast to Amplitude ------#
        bpm_output_amp = torch.abs(bpm_output)

        #----- Scale BPM to Camera -----#
        camera_output_amp = self.scale_bpm_to_camera(bpm_output_amp)

        #-----  Extract Aperture -------#
        camera_aperture = camera_output_amp.shape[2] // 2
        camera_aperture_amp = camera_output_amp[:, :, camera_aperture-self.output_aperture:camera_aperture+self.output_aperture, camera_aperture-self.output_aperture:camera_aperture+self.output_aperture]

        #------ Return As Float --------#
        return camera_aperture_amp.float(), energy_loss
