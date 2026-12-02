import torch
import torch.nn.functional as F

def add_noise(lr, sigma):

    # convert the noise standard deviation to the [0,1] pixel range
    sigma = sigma / 255.0
    noise = torch.randn_like(lr) * sigma

    # add noise and maintain valid pixel values
    noisy_lr = (lr + noise).clamp(0, 1)

    return noisy_lr

def downscale(lr, hr):

    # crop odd LR dimensions to ensure exact downscaling by a factor of 2
    height, width = lr.shape[1:]
    height = height - height % 2
    width = width - width % 2

    # crop LR and HR images to maintain spatial alignment
    lr = lr[:, :height, :width]
    hr = hr[:, :height * 8, :width * 8]

    # downscale the LR image by a factor of 2
    lr_x16 = F.interpolate(
        lr.unsqueeze(0),
        scale_factor = 0.5,
        mode = "bicubic", 
        align_corners = False,
        antialias = True
    )

    # remove batch dimension and maintain valid pixel values
    lr_x16 = lr_x16.squeeze(0).clamp(0,1)

    return lr_x16, hr