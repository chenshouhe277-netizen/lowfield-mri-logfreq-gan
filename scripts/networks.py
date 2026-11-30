"""Network definitions.

- ResUNet: residual U-Net generator for Track A (256 -> 256 denoising).
- PatchGAN_70x70_Discriminator: conditional 70x70 PatchGAN (pix2pix style).
- SR_ResUNet: post-upsampling SRResNet-style generator for Track B (128 -> 256).
  The class name is kept as SR_ResUNet so existing checkpoints still load.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        res = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + res)


class ResUNet(nn.Module):
    """Residual U-Net with 4 down/up-sampling stages and skip connections."""

    def __init__(self, in_ch=1, out_ch=1, base_features=64):
        super().__init__()
        self.inc = ResidualBlock(in_ch, base_features)

        # Encoder
        self.down1 = nn.Sequential(nn.MaxPool2d(2), ResidualBlock(base_features, base_features * 2))       # 128x128
        self.down2 = nn.Sequential(nn.MaxPool2d(2), ResidualBlock(base_features * 2, base_features * 4))   # 64x64
        self.down3 = nn.Sequential(nn.MaxPool2d(2), ResidualBlock(base_features * 4, base_features * 8))   # 32x32
        self.down4 = nn.Sequential(nn.MaxPool2d(2), ResidualBlock(base_features * 8, base_features * 16))  # 16x16 bottleneck

        # Decoder (input channels double after concatenating the skip connection)
        self.up1 = nn.ConvTranspose2d(base_features * 16, base_features * 8, 2, stride=2)
        self.res1 = ResidualBlock(base_features * 16, base_features * 8)
        self.up2 = nn.ConvTranspose2d(base_features * 8, base_features * 4, 2, stride=2)
        self.res2 = ResidualBlock(base_features * 8, base_features * 4)
        self.up3 = nn.ConvTranspose2d(base_features * 4, base_features * 2, 2, stride=2)
        self.res3 = ResidualBlock(base_features * 4, base_features * 2)
        self.up4 = nn.ConvTranspose2d(base_features * 2, base_features, 2, stride=2)
        self.res4 = ResidualBlock(base_features * 2, base_features)

        self.outc = nn.Conv2d(base_features, out_ch, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.res1(torch.cat([self.up1(x5), x4], dim=1))
        x = self.res2(torch.cat([self.up2(x), x3], dim=1))
        x = self.res3(torch.cat([self.up3(x), x2], dim=1))
        x = self.res4(torch.cat([self.up4(x), x1], dim=1))

        # Output constrained to [0, 1]
        return torch.sigmoid(self.outc(x))


class PatchGAN_70x70_Discriminator(nn.Module):
    """Conditional PatchGAN: each output value scores one 70x70 receptive field."""

    def __init__(self, in_channels=2, features=64):
        super().__init__()
        self.layer1 = nn.Sequential(  # receptive field 4x4, stride 2
            nn.Conv2d(in_channels, features, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.layer2 = nn.Sequential(  # 10x10, stride 2
            nn.Conv2d(features, features * 2, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(features * 2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.layer3 = nn.Sequential(  # 22x22, stride 2
            nn.Conv2d(features * 2, features * 4, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(features * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.layer4 = nn.Sequential(  # 46x46, stride 1
            nn.Conv2d(features * 4, features * 8, kernel_size=4, stride=1, padding=1),
            nn.InstanceNorm2d(features * 8),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.layer5 = nn.Conv2d(features * 8, 1, kernel_size=4, stride=1, padding=1)  # 70x70

    def forward(self, img_A, img_B):
        # img_A: generated or clean image; img_B: the degraded input used as the condition
        x = torch.cat([img_A, img_B], dim=1)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.layer5(x)


class SR_ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.prelu = nn.PReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = self.prelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return out + x


class SR_ResUNet(nn.Module):
    """Post-upsampling SRResNet: features are extracted at 128x128, then PixelShuffle x2 to 256x256."""

    def __init__(self, in_channels=1, out_channels=1, num_features=64, num_res_blocks=12):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, num_features, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
        )
        self.body = nn.Sequential(*[SR_ResidualBlock(num_features) for _ in range(num_res_blocks)])
        self.body_tail = nn.Sequential(
            nn.Conv2d(num_features, num_features, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features),
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(num_features, num_features * 4, kernel_size=3, stride=1, padding=1),
            nn.PixelShuffle(upscale_factor=2),
            nn.PReLU(),
        )
        self.tail = nn.Conv2d(num_features, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        head_feat = self.head(x)                       # [B, 64, 128, 128]
        body_feat = self.body_tail(self.body(head_feat)) + head_feat
        return self.tail(self.upsample(body_feat))     # [B, 1, 256, 256]
