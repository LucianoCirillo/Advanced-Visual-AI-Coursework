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

# training
def train_dip(lr, device, super_res_factor = 8, num_iter = 500):

    # determine the target HR image dimensions
    lr_height, lr_width = lr.shape[1:]
    hr_height = lr_height * super_res_factor
    hr_width = lr_width * super_res_factor

    # initialise DIP network
    net = DIP().to(device)

    # generate fixed random noise as the network input
    net_input = torch.rand(1, 3, hr_height, hr_width, device = device) * 0.1

    # add a batch dimension to the LR image
    lr = lr.unsqueeze(0).to(device)

    # initialise the loss function and optimiser
    mse = nn.MSELoss()
    optimiser = torch.optim.Adam(net.parameters(), lr = 0.01)
    net.train()

    for i in range(num_iter):
        optimiser.zero_grad()

        # predicted HR image
        out = net(net_input)

        # downsample the predicted HR image to the LR dimensions
        out_lr = F.interpolate(
            out,
            size = (lr_height, lr_width),
            mode = "bicubic",
            align_corners = False,
            antialias = True                
        )

        # calculate loss 
        total_loss = mse(out_lr, lr)

        # update parameters
        total_loss.backward()
        optimiser.step()

    return net, net_input



# reconstruction
def reconstruct_dip(net, net_input):

    # generate final HR image without gradients
    with torch.no_grad():
        sr = net(net_input)

        # remove batch dimension and move to CPU
        sr = sr.squeeze(0).cpu()

    return sr



