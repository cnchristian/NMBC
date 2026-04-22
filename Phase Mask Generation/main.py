import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import yaml
import numpy as np
from matplotlib import pyplot as plt
import time
import random
import itertools
import h5py

from zigzag_model import MBC
from target_generator import target_generator
import utils.image_handler as ih
from utils.camera_handler import camera
from pkgs.SOLO_Meadowlark_SLM_pkg.SOLO_Meadowlark_SLM_mod import SOLO_Meadowlark_SLM_class

import os


class phase_generator(nn.Module):
    def __init__(self, opt, cnns=False):
        super().__init__()

        self.aperture_count = opt['system']['aperture_count']
        self.aperture_size = opt['slm']['aperture_size_pix']
        self.device = opt['device']

        self.model = MBC(opt)

        self.layer_grating_frequencies = nn.Parameter(torch.zeros(4).to(self.device), requires_grad=True)
        self.layer_grating_directions = nn.Parameter(torch.zeros(4).to(self.device), requires_grad=True)
        self.lens_focal_lengths = nn.Parameter(torch.ones(4).to(self.device) * 1000000, requires_grad=True)

        self.slm_cnn_enables = [False, False, False, False]
        self.mirror_cnn_enable = False

        if cnns:
            model_path = "models/Blazed Grating and Lens/best_model.pth"
            unbound_model = True   

            self.model.load_state_dict(torch.load(model_path, weights_only=True))
            if not unbound_model:
                self.model.unbind_slm_cnns()    

    def generate_blazed_grating_lens_images(
        self, 
        n = 4, h = 434, w = 434,
        pixel_size_um=9.2,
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
        images = torch.zeros(1, n, h, w, dtype=torch.float32)

        # Create physical coordinate grid in µm
        y = (torch.arange(h).to(self.device) - h / 2) * pixel_size_um
        x = (torch.arange(w).to(self.device) - w / 2) * pixel_size_um
        X, Y = torch.meshgrid(x, y)

        freq = self.layer_grating_frequencies
        theta = self.layer_grating_directions
        focal_length = self.lens_focal_lengths

        for i in range(n):
            # Random grating frequency and orientation
            kx = freq[i] * torch.cos(theta[i])
            ky = freq[i] * torch.sin(theta[i])
            grating_phase = 2 * torch.pi * (kx * X + ky * Y)

            # Random focal length
            f = focal_length[i]

            # Lens phase: quadratic phase profile
            r2 = X**2 + Y**2
            lens_phase = -np.pi * r2 / (wavelength_um * f)

            # Combine and wrap to [0, 2π]
            phase = (grating_phase + lens_phase) % (2 * np.pi)
            images[:, i] = phase

        return images
    
    def reset(self):
        self.layer_grating_frequencies = nn.Parameter(torch.rand(4).to(self.device) * 5e-3, requires_grad=True)
        self.layer_grating_directions = nn.Parameter(torch.rand(4).to(self.device) * 2 * torch.pi, requires_grad=True)
        self.lens_focal_lengths = nn.Parameter((torch.rand(4).to(self.device) * 400000) + 100000, requires_grad=True)

    def forward(self):
        return self.model(self.generate_blazed_grating_lens_images(), self.slm_cnn_enables, self.mirror_cnn_enable)[0][0][0]

with open("conf/config.yaml") as f:
    opt = yaml.load(f, Loader=yaml.FullLoader)

PG_raw = phase_generator(opt, cnns=False)
PG_comp = phase_generator(opt, cnns=True)
TG = target_generator(opt)

IH = ih.ImageHandler(opt, PG_raw.model)
resolution = opt['slm']['resolution']
wavelength_um = opt['beam']['wavelength_um']
lut_file = opt['slm']['lut_file']

slm = SOLO_Meadowlark_SLM_class(resolution, lambda0_m=wavelength_um*1e6, global_lut=lut_file)
cam = camera(opt)     
sleep_time = opt['camera']['inter_frame_delay_s'] 


# Generate all combinations of 9 booleans (2^9 = 512)
all_combinations = list(itertools.product([False, True], repeat=9))

# Convert each combination to a 3x3 numpy array
all_3x3_spots = [np.array(comb, dtype=bool).reshape((3, 3)) for comb in all_combinations][1:]
#spot = np.array([[False, False, False, True, False],
#                 [False, True, False, False, True],
#                 [False, True, False, False, False],
#                 [True, False, False, True, False],
#                 [False, True, False, False, True]])

spot = all_3x3_spots[0]
target = torch.from_numpy(TG.craft(spot, sigma_ratio=0.1)).to(PG_raw.device)

dataset = h5py.File("datasets/blazed_grating_lens_pos_only_10363.hdf5", 'r')
output_data = dataset['output']
target = torch.from_numpy(output_data[1622][0]).to(PG_raw.device)

ATTEMPTS = 100
EPOCHS = 500
loss_fn = nn.MSELoss()

best_raw_loss = np.inf
### RAW


input_energy = np.sum(np.pow(np.absolute(PG_raw.model.input_beam_real.detach().cpu().numpy() + 1j*PG_raw.model.input_beam_imag.detach().cpu().numpy()), 2))
output_energy = np.sum(np.pow(target.detach().cpu().numpy(), 2))
target *= np.sqrt(input_energy / output_energy)
for _ in range(ATTEMPTS):
    print("RAW ATTEMPT {}".format(_))
    PG_raw.reset()
    optimizer = Adam([{'params': PG_raw.layer_grating_directions, 'lr': 5e-2}, {'params': PG_raw.layer_grating_frequencies, 'lr': 5e-5}, {'params': PG_raw.lens_focal_lengths, 'lr': 5e3}])

    for epoch in range(EPOCHS):
        optimizer.zero_grad()

        output_raw = PG_raw.forward()
        loss = loss_fn(output_raw, target)

        loss.backward()           
        optimizer.step()         

        if (epoch+1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{EPOCHS}], Loss: {loss.item():.8f}')
    
    if loss.item() < best_raw_loss:
        best_raw_loss = loss.item()
        best_raw_model = PG_raw.state_dict()

PG_raw.load_state_dict(best_raw_model)

### COMP
best_comp_loss = np.inf

input_energy = np.sum(np.pow(np.absolute(PG_comp.model.input_beam_real.detach().cpu().numpy() + 1j*PG_comp.model.input_beam_imag.detach().cpu().numpy()), 2))
output_energy = np.sum(np.pow(target.detach().cpu().numpy(), 2))
target *= np.sqrt(input_energy / output_energy)

for _ in range(ATTEMPTS):
    print("COMP ATTEMPT {}".format(_))
    PG_comp.reset()
    optimizer = Adam([{'params': PG_comp.layer_grating_directions, 'lr': 5e-2}, {'params': PG_comp.layer_grating_frequencies, 'lr': 5e-5}, {'params': PG_comp.lens_focal_lengths, 'lr': 5e3}])

    for epoch in range(EPOCHS):
        optimizer.zero_grad()

        output_comp = PG_comp.forward()
        loss = loss_fn(output_comp, target)

        loss.backward()           
        optimizer.step()         

        if (epoch+1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{EPOCHS}], Loss: {loss.item():.8f}')
    
    if loss.item() < best_comp_loss:
        best_comp_loss = loss.item()
        best_comp_model = PG_comp.state_dict()


PG_comp.load_state_dict(best_comp_model)

### Plot raw Masks
f = plt.figure(figsize=(16, 4))
gs = f.add_gridspec(1, 4)

raw_masks = PG_raw.generate_blazed_grating_lens_images()

# Plot first image
img_0 = f.add_subplot(gs[0, 0])
p0 = img_0.imshow(raw_masks[0, 0].detach().cpu().numpy())
img_0.set_title('Layer 3 Raw')
img_0.axis('off')  # Hide axes
f.colorbar(p0, ax=img_0, location='right', shrink=0.7)

# Plot second image
img_1 = f.add_subplot(gs[0, 1])
p1 = img_1.imshow(raw_masks[0, 1].detach().cpu().numpy())
img_1.set_title('Layer 2 Raw')
img_1.axis('off')  # Hide axes
f.colorbar(p1, ax=img_1, location='right', shrink=0.7)

# Plot third image
img_2 = f.add_subplot(gs[0, 2])
p2 = img_2.imshow(raw_masks[0, 2].detach().cpu().numpy())
img_2.set_title('Layer 1 Raw')
img_2.axis('off')  # Hide axes
f.colorbar(p2, ax=img_2, location='right', shrink=0.7)

# Plot fourth image
img_3 = f.add_subplot(gs[0, 3])
p3 = img_3.imshow(raw_masks[0, 3].detach().cpu().numpy())
img_3.set_title('Layer 0 Raw')
img_3.axis('off')  # Hide axes
f.colorbar(p3, ax=img_3, location='right', shrink=0.7)

# Show the plot
plt.tight_layout()
plt.show(block=False)


### NOW CHECK VS SETUP

slm_img = IH.assemble_SLM_image_np(PG_raw.generate_blazed_grating_lens_images().detach().cpu().numpy())[0][0]
slm_img = (256 * slm_img / (2 * np.pi)).astype(np.uint8)


slm.write(slm_img)
time.sleep(sleep_time)
frame = cam.capture_image()

picture_raw = IH.get_output_aperture(np.expand_dims(np.sqrt(frame), axis=(0,1)))[0][0]

### Plot comp Masks
f = plt.figure(figsize=(16, 4))
gs = f.add_gridspec(1, 4)

comp_masks = PG_comp.generate_blazed_grating_lens_images()

# Plot first image
img_0 = f.add_subplot(gs[0, 0])
p0 = img_0.imshow(comp_masks[0, 0].detach().cpu().numpy())
img_0.set_title('Layer 3 Comp')
img_0.axis('off')  # Hide axes
f.colorbar(p0, ax=img_0, location='right', shrink=0.7)

# Plot second image
img_1 = f.add_subplot(gs[0, 1])
p1 = img_1.imshow(comp_masks[0, 1].detach().cpu().numpy())
img_1.set_title('Layer 2 Comp')
img_1.axis('off')  # Hide axes
f.colorbar(p1, ax=img_1, location='right', shrink=0.7)

# Plot third image
img_2 = f.add_subplot(gs[0, 2])
p2 = img_2.imshow(comp_masks[0, 2].detach().cpu().numpy())
img_2.set_title('Layer 1 Comp')
img_2.axis('off')  # Hide axes
f.colorbar(p2, ax=img_2, location='right', shrink=0.7)

# Plot fourth image
img_3 = f.add_subplot(gs[0, 3])
p3 = img_3.imshow(comp_masks[0, 3].detach().cpu().numpy())
img_3.set_title('Layer 0 Comp')
img_3.axis('off')  # Hide axes
f.colorbar(p3, ax=img_3, location='right', shrink=0.7)

# Show the plot
plt.tight_layout()
plt.show(block=False)


### NOW CHECK VS SETUP
slm_img = IH.assemble_SLM_image_np(PG_comp.generate_blazed_grating_lens_images().detach().cpu().numpy())[0][0]
slm_img = (256 * slm_img / (2 * np.pi)).astype(np.uint8)

slm.write(slm_img)
time.sleep(sleep_time)
frame = cam.capture_image()

picture_comp = IH.get_output_aperture(np.expand_dims(np.sqrt(frame), axis=(0,1)))[0][0]

### Calculate PSNRS
def get_psnr(img_1, img_2):
    img_1 = img_1 / np.mean(img_1, keepdims=True) * np.mean(img_2, keepdims=True)      
    return 10*np.log10(255 / np.mean(img_1 - img_2)**2)

target_to_sim_raw = get_psnr(output_raw.detach().cpu().numpy(), target.detach().cpu().numpy())
target_to_sim_comp = get_psnr(output_comp.detach().cpu().numpy(), target.detach().cpu().numpy())
bpm_to_exp_raw = get_psnr(output_raw.detach().cpu().numpy(), picture_raw)
bpm_to_exp_comp = get_psnr(output_comp.detach().cpu().numpy(), picture_comp)
target_to_exp_raw = get_psnr(output_raw.detach().cpu().numpy(), picture_raw)
target_to_exp_comp = get_psnr(output_comp.detach().cpu().numpy(), picture_comp)

print("PSNR between target and raw simulation: " + str(target_to_sim_raw) + "dB")
print("PSNR between target and compensated simulation: " + str(target_to_sim_comp) + "dB")
print("PSNR between Raw BPM and raw experiment: " + str(bpm_to_exp_raw) + "dB")
print("PSNR between Compensated BPM and compensated experiment: " + str(bpm_to_exp_comp) + "dB")
print("PSNR between target and raw experiment: " + str(target_to_exp_raw) + "dB")
print("PSNR between target and compensated experiment: " + str(target_to_exp_comp) + "dB")


### Plot
f = plt.figure(figsize=(20, 4))
gs = f.add_gridspec(1, 5)

# Plot first image
img_0 = f.add_subplot(gs[0, 0])
p0 = img_0.imshow(target.detach().cpu().numpy())
img_0.set_title('Target Output')
img_0.axis('off')  # Hide axes
f.colorbar(p0, ax=img_0, location='right', shrink=0.7)

# Plot second image
img_1 = f.add_subplot(gs[0, 1])
p1 = img_1.imshow(output_raw.detach().cpu().numpy())
img_1.set_title('Raw BPM Output')
img_1.axis('off')  # Hide axes
f.colorbar(p1, ax=img_1, location='right', shrink=0.7)

# Plot third image
img_2 = f.add_subplot(gs[0, 2])
p2 = img_2.imshow(picture_raw)
img_2.set_title('Raw Experimental Output')
img_2.axis('off')  # Hide axes
f.colorbar(p2, ax=img_2, location='right', shrink=0.7)

# Plot fourth image
img_3 = f.add_subplot(gs[0, 3])
p3 = img_3.imshow(output_comp.detach().cpu().numpy())
img_3.set_title('Compensated BPM Output')
img_3.axis('off')  # Hide axes
f.colorbar(p3, ax=img_3, location='right', shrink=0.7)

# Plot fifth image
img_4 = f.add_subplot(gs[0, 4])
p4 = img_4.imshow(picture_comp)
img_4.set_title('Compensated Experimental Output')
img_4.axis('off')  # Hide axes
f.colorbar(p4, ax=img_4, location='right', shrink=0.7)

# Show the plot
plt.tight_layout()
plt.show(block=False)

predicted_real_output = PG_comp.model(PG_raw.generate_blazed_grating_lens_images(), PG_raw.slm_cnn_enables, PG_raw.mirror_cnn_enable)[0][0][0].detach().cpu().numpy()
f = plt.figure(figsize=(4, 4))
plt.imshow(predicted_real_output)
plt.colorbar()
plt.show()