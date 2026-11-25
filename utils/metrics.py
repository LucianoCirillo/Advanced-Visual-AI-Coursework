import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def calculate_psnr(sr, hr):

    # convert tensors to numpy arrays
    sr = sr.detach().cpu().numpy()
    hr = hr.detach().cpu().numpy()

    # calculate PSNR
    return psnr(hr, sr, data_range=1.0)

def calculate_ssim(sr, hr):

    # convert from (C, H, W) to (H, W, C)
    sr = sr.detach().cpu().permute(1, 2, 0).numpy()
    hr = hr.detach().cpu().permute(1, 2, 0).numpy()

    # calculate SSIM
    return ssim(hr, sr, data_range=1.0, channel_axis=-1)

def calculate_lpips(sr, hr, lpips_model):

    # convert pixels from [0, 1] to [-1, 1]
    sr = sr * 2 - 1
    hr = hr * 2 - 1

    # add batch dimension
    sr = sr.unsqueeze(0)
    hr = hr.unsqueeze(0)

    # calculate LPIPS
    with torch.no_grad():
        lpips_value = lpips_model(sr, hr)

    return lpips_value.item()
    