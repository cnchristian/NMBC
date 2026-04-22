import torch
import torch.nn as nn

class SLM_CNN(nn.Module):
    def __init__(self, device):
        """
        Initializes the SLM_CNN class, which implements a U-Net architecture for processing complex images.

        Args:
            device (torch.device): The device (CPU or GPU) on which the model will be run.
        
        Returns:
            None
        """

        super().__init__()
        self.device = device
        self.init_unet()

    
    def generate_side_block(self, in_channels, out_channels):
        """
        Generates a side block of the classic U-Net architecture.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
        
        Returns:
            nn.Sequential: All individual operations packed in a sequential block.
        """

        c1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, device=self.device, dtype=torch.float)
        i1 = nn.InstanceNorm2d(out_channels, device=self.device, dtype=torch.float)
        r1 = nn.LeakyReLU(inplace=True)
        c2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, device=self.device, dtype=torch.float)
        i2 = nn.InstanceNorm2d(out_channels, device=self.device, dtype=torch.float)
        r2 = nn.LeakyReLU(inplace=True)

        nn.init.normal_(c1.weight, std=0.05)
        nn.init.normal_(c2.weight, std=0.05)

        side_block = nn.Sequential(
            c1, i1, r1,
            c2, i2, r2
        )

        return side_block
    

    def generate_down_block(self, in_channels, out_channels):
        """
        Generates a down block of the classic U-Net architecture.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.

        Returns:
            nn.Sequential: All individual operations packed in a sequential block.
        """

        c1 = nn.Conv2d(in_channels, out_channels, kernel_size=5, stride=2, padding=2, device=self.device, dtype=torch.float)
        i1 = nn.InstanceNorm2d(out_channels, device=self.device, dtype=torch.float)

        nn.init.normal_(c1.weight, std=0.05)

        down_block = nn.Sequential(
            c1, i1
        )

        return down_block


    def generate_up_block(self, in_channels, out_channels):
        """
        Generates an up block of the classic U-Net architecture.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.

        Returns:
            nn.Sequential: All individual operations packed in a sequential block.
        """

        c1 = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, device=self.device, dtype=torch.float)
        i1 = nn.InstanceNorm2d(out_channels, device=self.device, dtype=torch.float)

        nn.init.normal_(c1.weight, std=0.05)

        up_block = nn.Sequential(
            c1, i1
        )

        return up_block

    def init_unet(self):
        """
        Initializes all componenets needed to construct the U-Net.
        """

        self.dropout = nn.Dropout(p=0.5)

        self.enter = self.generate_side_block(2, 8)

        self.d1 = self.generate_down_block(8, 8)
        self.s2 = self.generate_side_block(8, 16)
        self.d2 = self.generate_down_block(16, 16)
        self.s3 = self.generate_side_block(16, 32)
        #self.d3 = self.generate_down_block(32, 32)
        #self.s4 = self.generate_side_block(32, 64)
        #self.d4 = self.generate_down_block(64, 64)
        #self.s5 = self.generate_side_block(64, 128)
        #self.d5 = self.generate_down_block(128, 128)
        #self.s6 = self.generate_side_block(128, 256)

        #self.u1 = self.generate_up_block(256, 128)
        #self.s7 = self.generate_side_block(256, 128)
        #self.u2 = self.generate_up_block(128, 64)
        #self.s8 = self.generate_side_block(128, 64)
        #self.u3 = self.generate_up_block(64, 32)
        #self.s9 = self.generate_side_block(64, 32)
        self.u4 = self.generate_up_block(32, 16)
        self.s10 = self.generate_side_block(32, 16)
        self.u5 = self.generate_up_block(16, 8)
        self.s11 = self.generate_side_block(16, 8)

        self.exit = nn.Conv2d(8, 2, kernel_size=1, stride=1, padding=0, device=self.device, dtype=torch.float)


    def forward(self, image, enable_cnn=True):
        """
        Splits the complex input image into amplitude and phase components, processes them through the U-Net architecture, and reconstructs the complex output field.

        Args:
            image (torch.Tensor): Complex input image tensor of shape (batch_size, 1, height, width).
            enable_cnn (bool): If False, return the input image without processing.

        Returns:
            torch.Tensor: Complex output field tensor of shape (batch_size, 1, height, width).
        """

        if not enable_cnn:
            return image
        
        image_amp = torch.abs(image)
        image_phase = torch.angle(image)

        x = torch.cat([image_amp, image_phase], dim=1)

        # Encoder
        x_in = self.enter(x)

        x_d1 = self.d1(x_in)
        x_s2 = self.s2(x_d1)
        x_d2 = self.d2(x_s2)
        x_s3 = self.s3(x_d2)
        #x_d3 = self.d3(x_s3)
        #x_s4 = self.s4(x_d3)
        #x_d4 = self.d4(x_s4)
        #x_s5 = self.s5(x_d4)
        #x_d5 = self.d5(x_s5)
        #x_s6 = self.s6(x_d5)

        #x_p1 = self.dropout(x_s6)

        # Decoder
        #x_u1 = self.u1(x_p1)
        #x_c1 = torch.cat([x_u1, x_s5], dim=1)
        #x_s7 = self.s7(x_c1)

        #x_p2 = self.dropout(x_s7)

        #x_u2 = self.u2(x_p2)
        #x_c2 = torch.cat([x_u2, x_s4], dim=1)
        #x_s8 = self.s8(x_c2)

        #x_p3 = self.dropout(x_s8)

        #x_u3 = self.u3(x_p3)
        #x_c3 = torch.cat([x_u3, x_s3], dim=1)
        #x_s9 = self.s9(x_c3)

        #x_p4 = self.dropout(x_s9)
        x_p4 = self.dropout(x_s3)

        x_u4 = self.u4(x_p4)
        x_c4 = torch.cat([x_u4, x_s2], dim=1)
        x_s10 = self.s10(x_c4)

        x_p5 = self.dropout(x_s10)

        x_u5 = self.u5(x_p5)
        x_c5 = torch.cat([x_u5, x_in], dim=1)
        x_s11 = self.s11(x_c5)

        x_out = self.exit(x_s11)

        output_field = (x_out[:, 0, :, :] * torch.exp(1j * x_out[:, 1, :, :])).unsqueeze(dim=1)
        
        return output_field
