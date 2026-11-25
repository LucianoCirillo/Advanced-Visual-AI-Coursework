import numpy as np
import torch
import torch.nn as nn

# code reused and modified from Lab 7


# individual sine layer with sine activation function
class SineLayer(nn.Module):

    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):

        super().__init__()
        self.omega_0 = omega_0 # frequency factor for sine activation function
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias) # initialize linear layer and weights
        self.init_weights()

    def init_weights(self):

        # initialize weights without recording operations in the computational graph 
        with torch.no_grad():

            if self.is_first:

                # initialize weights for the first layer using a uniform distribution
                self.linear.weight.uniform_(-1 / self.in_features, 1 / self.in_features)

            else:

                # initialize weights for subsequent layers using a uniform distribution scaled by omega_0
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0,
                                            np.sqrt(6 / self.in_features) / self.omega_0)

    def forward(self, input):

        return torch.sin(self.omega_0 * self.linear(input)) # linear transformation followed by sine activation function



# SIREN network mapping spatial coordinates to RGB values
class Siren(nn.Module):

    def __init__(self, in_features, hidden_features, hidden_layers, out_features, outermost_linear=False, first_omega_0=30, hidden_omega_0=30.):

        super().__init__()
        self.net = [] # initialize an empty list to hold the layers of the network
        # map input coordinates to hidden features in first layer
        self.net.append(SineLayer(in_features, hidden_features, is_first=True, omega_0=first_omega_0))

        # add hidden layers to the network
        for i in range(hidden_layers):
            self.net.append(SineLayer(hidden_features, hidden_features, is_first=False, omega_0=hidden_omega_0))

        # choose whether to use a linear layer or a sine layer for the output layer based on the outermost_linear flag
        if outermost_linear:
            # linear ouput layer mapping hidden features to rgb values
            final_linear = nn.Linear(hidden_features, out_features)

            # initialize the weights of the final linear layer using a uniform distribution scaled by hidden_omega_0
            with torch.no_grad():

                final_linear.weight.uniform_(-np.sqrt(6 / hidden_features) / hidden_omega_0,
                                             np.sqrt(6 / hidden_features) / hidden_omega_0)
            self.net.append(final_linear)

        else:

            # alternatively, use a sine layer for the output layer mapping hidden features to rgb values
            self.net.append(SineLayer(hidden_features, out_features, is_first=False, omega_0=hidden_omega_0))

        # combine the layers into a sequential model
        self.net = nn.Sequential(*self.net)

    def forward(self, coords):

        # predict pixel values for the given coordinates using the SIREN network
        output = self.net(coords)
        return output


# create a grid of coordinates for the image, with values ranging from -1 to 1
# normalized spatial coordinates while preserving the aspect ratio of the image
def get_mgrid(sidelen1, sidelen2, dim=2):

    if sidelen1 >= sidelen2:

        # generate a square grid using the image height as the larger dimension
        tensors = tuple(dim * [torch.linspace(-1, 1, steps=sidelen1)])
        mgrid = torch.stack(torch.meshgrid(*tensors, indexing="ij"), dim=-1)

        # crop along the width to match the image dimensions
        minor = int((sidelen1 - sidelen2) / 2)
        mgrid = mgrid[:, minor:sidelen2 + minor]

    if sidelen1 < sidelen2:

        # generate a square grid using the image width as the larger dimension
        tensors = tuple(dim * [torch.linspace(-1, 1, steps=sidelen2)])
        mgrid = torch.stack(torch.meshgrid(*tensors, indexing="ij"), dim=-1)

        # crop along the height to match the rectangular image dimensions
        minor = int((sidelen2 - sidelen1) / 2)
        mgrid = mgrid[minor:sidelen1 + minor, :]

    # flatten from (H, W, dim) to (H*W, dim) for input to the SIREN network
    mgrid = mgrid.reshape(-1, dim)

    return mgrid