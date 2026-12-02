import torch
import torch.nn as nn
from tqdm import tqdm 

# ESPCN architecture adapted from Shi et al. (2016)

class ESPCN(nn.Module):

    def __init__(self, super_res_factor = 8):
        super().__init__()

        # extract features from the LR image
        self.conv1 = nn.Conv2d(3, 64, kernel_size = 5, padding = 2)
        self.conv2 = nn.Conv2d(64, 32, kernel_size = 3, padding = 1)

        # PixelShuffle requires 3*r^2 output channels for RGB upscaling by r
        self.conv3 = nn.Conv2d(
            32,
            3 * super_res_factor ** 2,
            kernel_size = 3,
            padding = 1
        )

        self.activation = nn.Tanh()

        # rearrange channels to increase spatial resolution
        self.pixel_shuffle = nn.PixelShuffle(super_res_factor)

    def forward(self, x):

        x = self.activation(self.conv1(x))
        x = self.activation(self.conv2(x))
        x = self.conv3(x)

        # convert LR feature maps into an HR RGB image
        x = self.pixel_shuffle(x)

        return x




# train ESPCN using paired LR and HR training patches
def train_espcn(
    train_loader,
    device,
    super_res_factor = 8,
    num_epochs = 100,
    checkpoint_path = None
):

    net = ESPCN(super_res_factor).to(device)
    mse = nn.MSELoss()
    optimiser = torch.optim.Adam(net.parameters(), lr = 0.001)
    losses = []
    start_epoch = 0

    # load checkpoint if previous training exists
    if checkpoint_path is not None and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location = device)
        net.load_state_dict(checkpoint["model_state_dict"])
        optimiser.load_state_dict(checkpoint["optimiser_state_dict"])
        start_epoch = checkpoint["epoch"]
        losses = checkpoint["losses"]
        print(f"Resuming training from epoch {start_epoch + 1}")
    net.train()

    for epoch in range(start_epoch, num_epochs):

        total_loss = 0

        for lr, hr in tqdm(
            train_loader,
            desc = f"Epoch {epoch + 1}/{num_epochs}"
        ):

            lr = lr.to(device)
            hr = hr.to(device)
            optimiser.zero_grad()

            # generate super-resolved patches
            sr = net(lr)

            # supervised training using the corresponding HR patch as ground truth
            loss = mse(sr, hr)
            loss.backward()
            optimiser.step()
            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)
        losses.append(average_loss)
        print(f"Epoch {epoch + 1}: Loss = {average_loss:.6f}")

        # save checkpoint after each completed epoch
        if checkpoint_path is not None:

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": net.state_dict(),
                "optimiser_state_dict": optimiser.state_dict(),
                "losses": losses
            }, checkpoint_path)

    return net, losses



# reconstruct an HR image using the trained ESPCN network
def reconstruct_espcn(net, lr, device):

    lr = lr.unsqueeze(0).to(device)
    net.eval()

    # generate the super-resolved image
    with torch.no_grad():

        sr = net(lr)
        sr = sr.squeeze(0).cpu()

    # ensure pixel values are in the valid range
    sr = sr.clamp(0, 1)

    return sr