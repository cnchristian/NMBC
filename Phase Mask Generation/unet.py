import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Double conv block with InstanceNorm and optional dropout."""
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super(ConvBlock, self).__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(
        self,
        in_channels=2,
        out_channels=2,
        depth=4,
        base_channels=8,
        down_kernel=5,
        down_stride=2,
        up_kernel=4,
        up_stride=2,
        dropout=0.0
    ):
        super(UNet, self).__init__()

        self.depth = depth

        # Input projection layer
        #self.input_block = ConvBlock(in_channels, base_channels)

        self.down_path = nn.ModuleList()
        self.pool = nn.ModuleList()
        self.up_path = nn.ModuleList()

        # Down path
        prev_ch = in_channels
        for i in range(depth):
            out_ch = base_channels * (2 ** i)
            self.down_path.append(ConvBlock(prev_ch, out_ch))
            self.pool.append(nn.Conv2d(out_ch, out_ch, kernel_size=down_kernel, stride=down_stride, padding=down_stride))
            prev_ch = out_ch

        # Bottom
        self.bottom = ConvBlock(prev_ch, prev_ch * 2)
        prev_ch *= 2

        # Up path
        for i in reversed(range(depth)):
            in_ch = prev_ch
            out_ch = base_channels * (2 ** i)
            self.up_path.append(nn.Sequential(
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=up_kernel, stride=up_stride, padding=1),
                ConvBlock(in_ch, out_ch, dropout=dropout)
            ))
            prev_ch = out_ch

        # Final output
        self.final_conv = nn.Conv2d(prev_ch, out_channels, kernel_size=1)


    def forward(self, x, enable_cnn=True):
        if not enable_cnn:
            return x
        
        x_real = torch.real(x)
        x_imag = torch.imag(x)

        x = torch.cat([x_real, x_imag], dim=1)

        skip_connections = []

        # Down path
        for down, pool in zip(self.down_path, self.pool):
            x = down(x)
            skip_connections.append(x)
            x = pool(x)

        # Bottom
        x = self.bottom(x)

        # Up path
        for up, skip in zip(self.up_path, reversed(skip_connections)):
            x = up[0](x)  # ConvTranspose2d
            x = torch.cat((x, skip), dim=1)
            x = up[1](x)  # ConvBlock

        x = self.final_conv(x)

        x = (x[:, 0, :, :] + 1j * x[:, 1, :, :]).unsqueeze(dim=1)

        return x