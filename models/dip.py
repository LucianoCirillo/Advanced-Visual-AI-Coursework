import torch
import torch.nn as nn
import torch.nn.functional as F

# DIP encoder decoder architecture from LAB 2
class DIP(nn.Module):
    def __init__(self, input_depth = 3, channels = 32, skip_channels = 4, num_scales = 5):

        super().__init__()

        self.encoders = nn.ModuleList()
        self.skips = nn.ModuleList()
        self.decoders = nn.ModuleList()

        in_channels = input_depth
        for i in range(num_scales):

            # encoder: downsample and extract image features
            self.encoders.append(nn.Sequential(
                nn.Conv2d(in_channels, channels, 3, stride = 2, padding = 1, padding_mode = "reflect"),
                nn.BatchNorm2d(channels),
                nn.LeakyReLU(0.2),
                nn.Conv2d(channels, channels, 3, padding = 1, padding_mode = "reflect"),
                nn.BatchNorm2d(channels),
                nn.LeakyReLU(0.2)
            ))

            # skip connection and preserve spatial information
            self.skips.append(nn.Sequential(
                nn.Conv2d(in_channels, skip_channels, 1),
                nn.BatchNorm2d(skip_channels),
                nn.LeakyReLU(0.2)
            ))

            # decoder, combining skip and deeper
            self.decoders.append(nn.Sequential(
                nn.BatchNorm2d(channels + skip_channels),

                nn.Conv2d(channels + skip_channels, channels, 3, padding = 1, padding_mode = "reflect"),
                nn.BatchNorm2d(channels),
                nn.LeakyReLU(0.2),

                nn.Conv2d(channels, channels, 1),
                nn.BatchNorm2d(channels),
                nn.LeakyReLU(0.2)
            ))

            in_channels = channels

        # map the final features to RGB pixel values in [0, 1]
        self.output = nn.Sequential(
            nn.Conv2d(channels, 3, 1),
            nn.Sigmoid()
        )


    def forward(self, x):

        skip_features = []

        # encoder
        for encoder, skip in zip(self.encoders, self.skips):
            skip_features.append(skip(x))
            x = encoder(x)

        # decoder
        for decoder, skip in zip(
            reversed(self.decoders), reversed(skip_features)         
        ):

            # upsample to match the spatial dimensions of the skip features

            x = F.interpolate(
                x, size = skip.shape[-2:],
                mode = "bilinear", align_corners = False
            )

            # concatenate deeper features with skip features
            x = torch.cat([skip, x], dim = 1)

            # process the combined features
            x = decoder(x)

        # generate the RGB output image
        return self.output(x)




