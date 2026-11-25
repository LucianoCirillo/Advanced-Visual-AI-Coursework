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

# training function
def train_inr(lr, device, total_steps_sr = 2000):

    # get the height and width of the low-resolution image
    lr_height, lr_width = lr.shape[1:]

    # create a grid of coordinates for the low-resolution image
    lr_coords = get_mgrid(lr_height, lr_width, 2)

    # normalise and flatten LR pixel values
    lr_pixels = lr * 2 - 1
    lr_pixels = lr_pixels.permute(1, 2, 0).reshape(-1, 3)

    # move training data to the specified device (GPU or CPU)
    lr_coords = lr_coords.to(device)
    lr_pixels = lr_pixels.to(device)

    # initialise a new SIREN model for the current image
    sr_siren = Siren(in_features=2, out_features=3, hidden_features=256, hidden_layers=3, outermost_linear=True).to(device)

    # define the optimizer for training the SIREN model
    optim_sr = torch.optim.Adam(params = sr_siren.parameters(), lr=1e-4)

    sr_siren.train() # set the model to training mode

    # train SIREN on the LR image
    for step in range(total_steps_sr):

        # predict RGB values for LR coordinates
        model_output_lr = sr_siren(lr_coords)

        # calculate MSE loss
        loss_sr = ((model_output_lr - lr_pixels) ** 2).mean()

        # update network weights using backpropagation
        optim_sr.zero_grad()
        loss_sr.backward() 
        optim_sr.step()

    return sr_siren


# reconstruction function

def reconstruct_inr(sr_siren, lr, device, super_res_factor = 8):

    # get the height and width of the low-resolution image
    lr_height, lr_width = lr.shape[1:]

    # calculate the height and width of the high-resolution image
    hr_height, hr_width = lr_height * super_res_factor, lr_width * super_res_factor

    # create a grid of coordinates for the high-resolution image
    hr_coords = get_mgrid(hr_height, hr_width, 2)

    sr_siren.eval()

    # process HR coordinates in chunks to reduce memory usage
    chunk_size = 65536 #(2**16)
    sr_outputs = []

    with torch.no_grad():

        for i in range(0, len(hr_coords), chunk_size):

            # move a chunk of HR coordinates to the device (GPU or CPU)
            coords = hr_coords[i:i + chunk_size].to(device)

            # predict RGB values for the HR coordinates
            super_resolved_output = sr_siren(coords)
            sr_outputs.append(super_resolved_output.cpu())

    # combine the predicted pixel values
    sr = torch.cat(sr_outputs, dim=0)

    # reshape predicted pixel values to the original HR image dimensions
    sr = sr.reshape(hr_height, hr_width, 3).permute(2, 0, 1)

    # de-normalize the predicted pixel values to the range [0, 1]
    sr = ((sr + 1) / 2).clamp(0, 1)

    return sr
    