#%% Imports and model
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from unet import UNet  # Make sure your SLM_CNN is properly implemented and imported
import time
import os

from prettytable import PrettyTable

def count_parameters(model):
    table = PrettyTable(["Modules", "Parameters"])
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        params = parameter.numel()
        table.add_row([name, params])
        total_params += params
    print(table)
    print(f"Total Trainable Params: {total_params}")
    return total_params
    

# --- Configuration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(depth=4).to(device)
count_parameters(model)

batch_size = 8
image_size = 512
epochs = 3000
lr = 1e-3
best_loss = float('inf')

folder_name = time.strftime("%Y%m%d-%H%M%S")
path = "unet_models/{}/".format(folder_name)
os.makedirs(path)

# --- Optimizer and Loss ---
optimizer = optim.Adam(model.parameters(), lr=lr)
loss_fn = nn.MSELoss()

#%% --- Training Loop ---
model.train()
for epoch in range(epochs):
    # Generate random complex batch
    real_part = torch.randn(batch_size, 1, image_size, image_size)
    imag_part = torch.randn(batch_size, 1, image_size, image_size)
    input_field = torch.complex(real_part, imag_part).to(device)
    target_field = input_field.clone()

    # Forward pass
    optimizer.zero_grad()
    output_field = model(input_field)

    # Split real and imag
    loss_real = loss_fn(torch.real(output_field), torch.real(target_field))
    loss_imag = loss_fn(torch.imag(output_field), torch.imag(target_field))

    # --- Energy loss ---
    energy_input = torch.sum(torch.abs(input_field) ** 2, dim=[1, 2, 3])
    energy_output = torch.sum(torch.abs(output_field) ** 2, dim=[1, 2, 3])
    energy_ratio_loss = torch.mean((torch.abs(energy_output - energy_input) / (energy_input + 1e-15)) ** 2)

    # --- Total loss ---
    total_loss = torch.log(loss_real + loss_imag + 1e-30) + energy_ratio_loss

    # Backprop and step
    total_loss.backward()
    optimizer.step()

    # Logging
    if epoch % 10 == 0:
        print(f"Epoch {epoch} | Loss: {total_loss.item():.6f} (Energy penalty: {energy_ratio_loss.item():.6f})")

        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            torch.save(model.state_dict(), path + "unet_identity_best.pth")
            print(f"✅ Saved new best model at epoch {epoch} with loss {best_loss:.6f}")

#%% Beam Generator Function
def generate_gaussian_beam(H, W, w0=100.0, tilt_x=0.05, tilt_y=0.02, curvature=0.0005, device="cpu"):
    """
    Create a 2D Gaussian beam with combined quadratic phase (curvature) and tilt (angle).
    """
    y, x = torch.meshgrid(
        torch.linspace(-H / 2, H / 2 - 1, H),
        torch.linspace(-W / 2, W / 2 - 1, W),
        indexing='ij'
    )
    x = x.to(device)
    y = y.to(device)

    # Gaussian amplitude
    r2 = x ** 2 + y ** 2
    amplitude = torch.exp(-r2 / (w0 ** 2))

    # Phase: tilt + curvature
    phase = tilt_x * x + tilt_y * y + curvature * r2

    # Complex field
    field = amplitude * torch.exp(1j * phase)
    return field.unsqueeze(0).unsqueeze(0).to(torch.complex64)

#%% Evaluation & Visualization
model.eval()

H, W = 512, 512
beam = generate_gaussian_beam(H, W, device=device)

with torch.no_grad():
    output = model(beam)

amp_in = torch.abs(beam[0, 0].cpu()).numpy()
phase_in = torch.angle(beam[0, 0].cpu()).numpy()

amp_out = torch.abs(output[0, 0].cpu()).numpy()
phase_out = torch.angle(output[0, 0].cpu()).numpy()

plt.figure(figsize=(12, 6))

plt.subplot(2, 2, 1)
plt.imshow(amp_in, cmap='viridis')
plt.title("Input Amplitude")
plt.colorbar()

plt.subplot(2, 2, 2)
plt.imshow(phase_in, cmap='twilight')
plt.title("Input Phase")
plt.colorbar()

plt.subplot(2, 2, 3)
plt.imshow(amp_out, cmap='viridis')
plt.title("Output Amplitude")
plt.colorbar()

plt.subplot(2, 2, 4)
plt.imshow(phase_out, cmap='twilight')
plt.title("Output Phase")
plt.colorbar()

plt.tight_layout()
plt.show()
#%%