import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d, self).__init__()
        """
        2D Fourier layer. It does FFT, linear transform, and Inverse FFT.
        modes1: Number of Fourier modes to keep in the first spatial dimension (Height)
        modes2: Number of Fourier modes to keep in the second spatial dimension (Width)
                Note: For rfft2, the effective number of modes in the width dimension is W//2 + 1.
                      This modes2 refers to the number of modes to select from that W//2 + 1 dimension.
        """
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1 
        self.modes2 = modes2 

        # Initialize weights for the Fourier modes
        # Using a common heuristic for scaling complex weights
        stdv = (1. / math.sqrt(self.in_channels))
        # Complex weights can be initialized by creating real and imaginary parts separately
        # or by directly creating a complex tensor and then scaling.
        # For simplicity, torch.randn with dtype=torch.cfloat will create complex numbers
        # with real and imaginary parts drawn from a standard normal distribution.
        self.weights1 = nn.Parameter(stdv * torch.randn(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))

    def forward(self, x):

        print("Spectral weights1 used shape:", self.weights1.shape)

        # x.shape == (batch_size, self.in_channels, H, W)
        batchsize = x.shape[0]
        H, W = x.shape[-2], x.shape[-1]

        # Compute Fourier coefficients using Real FFT for 2D
        # norm='ortho' ensures that the FFT and iFFT are inverse operations scaled properly
        x_ft = torch.fft.rfft2(x, norm='ortho')
        # x_ft.shape == (batch_size, self.in_channels, H, W//2 + 1)

        # Initialize output Fourier tensor
        # This will store the linearly transformed modes
        out_ft = torch.zeros(batchsize, self.out_channels, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)

        # Apply learnable weights to the selected modes
        # We take a block of modes from the top-left corner of the spectrum
        # For the H dimension, modes are from 0 to H-1.
        # For the W dimension (after rfft2), modes are from 0 to W//2.
        # The slice :self.modes1 affects the H dimension.
        # The slice :self.modes2 affects the W//2+1 dimension.
        
        selected_x_ft = x_ft[:, :, :self.modes1, :self.modes2]
        # Perform the complex matrix multiplication for the selected modes
        # einsum is a flexible way to define tensor contractions
        transformed_ft = torch.einsum("bixy,ioxy->boxy", selected_x_ft, self.weights1)

        print("transformed_ft mean:", transformed_ft.abs().mean().item())
        out_ft[:, :, :self.modes1, :self.modes2] = transformed_ft
        
        # Inverse Fourier transform to get back to spatial domain
        # s=(H, W) specifies the original spatial dimensions for irfft2
        x = torch.fft.irfft2(out_ft, s=(H, W), norm='ortho')
        # x.shape should be (batch_size, self.out_channels, H, W)
        return x


class FNO_SLM_Block_Original(nn.Module):
    def __init__(self, channels, modes1, modes2):
        super(FNO_SLM_Block_Original, self).__init__()
        """
        A single FNO layer/block, following the original paper's formulation
        where W is applied to the skip connection (input x).
        channels: Number of input/output channels for this block (d_v)
        modes1, modes2: Mode limits for SpectralConv2d
        """
        self.channels = channels
        self.spectral_conv = SpectralConv2d(channels, channels, modes1, modes2)
        # W is the 1x1 convolution applied to the original input x (skip path)
        self.w = nn.Conv2d(channels, channels, 1) 
        self.activation = nn.GELU() # GELU is a common activation in FNOs


    def forward(self, x):
        # x.shape == (batch_size, self.channels, H, W)
        
        # Path processed by Fourier integral operator K (K(v_k)(x))
        x_k = self.spectral_conv(x)
        
        # Path processed by linear transform W on the input (W v_k(x))
        x_w = self.w(x)
        
        # Add the two paths: K(v_k)(x) + W v_k(x)
        x_out = x_k + x_w
        
        # Apply activation function: sigma( K(v_k)(x) + W v_k(x) )
        x_out = self.activation(x_out)
        # x_out.shape == (batch_size, self.channels, H, W)
        return x_out


class FNO_SLM(nn.Module):
    def __init__(self, modes1, modes2, width, num_fno_layers=4, 
                 in_field_channels=2, in_phi_channels=1, out_field_channels=2,
                 H_dim=None, W_dim=None): # H_dim, W_dim optional for adaptive mode selection
        super(FNO_SLM, self).__init__()

        self.modes1 = modes1
        self.modes2 = modes2 # This modes2 will be used for the W//2+1 dimension by SpectralConv2d
        self.width = width # This is d_v, the number of channels in hidden FNO layers
        self.num_fno_layers = num_fno_layers
        self.in_channels_total = in_field_channels + in_phi_channels
        self.out_field_channels = out_field_channels

        # Optional: Adjust modes based on H_dim and W_dim to prevent errors if modes > actual dimensions
        # This helps if the user provides modes larger than what the FFT output can support.
        if H_dim is not None and self.modes1 > H_dim:
            print(f"Info: modes1 ({self.modes1}) > H_dim ({H_dim}). Adjusting modes1 to {H_dim}.")
            self.modes1 = H_dim
        if W_dim is not None and self.modes2 > W_dim // 2 + 1:
            # For rfft2, width dimension has W//2+1 modes
            effective_max_modes2 = W_dim // 2 + 1
            print(f"Info: modes2 ({self.modes2}) > W_dim//2+1 ({effective_max_modes2}). Adjusting modes2 to {effective_max_modes2}.")
            self.modes2 = effective_max_modes2

        # Lifting layer (P): Lifts from input channels to 'width' (d_v) channels
        # A 1x1 convolution is used for this point-wise channel transformation.
        self.p_conv = nn.Conv2d(self.in_channels_total, self.width, 1)

        # FNO layers (stack of FNO_SLM_Blocks)
        self.fno_blocks = nn.ModuleList()
        for _ in range(self.num_fno_layers):
            self.fno_blocks.append(FNO_SLM_Block_Original(self.width, self.modes1, self.modes2))

        # Projection layer (Q): Projects from 'width' (d_v) channels to output channels
        # Using a small point-wise MLP: Conv1x1 -> Activation -> Conv1x1
        self.q_conv1 = nn.Conv2d(self.width, self.width * 2, 1) # Example: expand before final projection
        self.q_activation = nn.GELU()
        self.q_conv2 = nn.Conv2d(self.width * 2, self.out_field_channels, 1) # Project to output channels

        self.fno_blocks[0].w.weight.register_hook(self.make_grad_hook("linear skip connection 0"))
        self.fno_blocks[1].w.weight.register_hook(self.make_grad_hook("linear skip connection 1"))
        self.fno_blocks[2].w.weight.register_hook(self.make_grad_hook("linear skip connection 2"))
        self.fno_blocks[3].w.weight.register_hook(self.make_grad_hook("linear skip connection 3"))

    def make_grad_hook(self, name):
        def hook(grad):
            print(f"Gradient for {name}: mean={grad.abs().mean().item()}")
        return hook


    def forward(self, x, enable_cnn=True):
        print("entering fno forward")
        if not enable_cnn:
            return x
        # field: (batch_size, 2, H, W) e.g., real/imaginary parts
        # phi:   (batch_size, 1, H, W) e.g., phase delay pattern
        
        # Concatenate along the channel dimension (dim=1 for channels-first)
        #x = torch.cat((field, phi), dim=1)
        x_real = torch.real(x)
        x_imag = torch.imag(x)

        x = torch.cat([x_real, x_imag], dim=1)
        # x.shape: (batch_size, self.in_channels_total, H, W)

        # Lifting layer P
        x = self.p_conv(x)
        print("After lifting:", x.abs().mean().item())
        # x.shape: (batch_size, self.width, H, W)

        # Apply FNO blocks iteratively
        for i, block in enumerate(self.fno_blocks):
            x = block(x)
            print(f"After FNO block {i}:", x.abs().mean().item())
        # x.shape: (batch_size, self.width, H, W)

        # Projection layer Q
        x = self.q_conv1(x)
        print("After q_conv1:", x.abs().mean().item())
        x = self.q_activation(x)
        print("After q_activation:", x.abs().mean().item())
        x = self.q_conv2(x)
        print("After q_conv2:", x.abs().mean().item())
        # x.shape: (batch_size, self.out_field_channels, H, W)
        
        x = (x[:, 0, :, :] + 1j * x[:, 1, :, :]).unsqueeze(dim=1)

        return x