"""Shared evaluation metrics: PSNR, radially averaged power spectrum (RAPS) and high-frequency spectral error."""
import numpy as np
import torch


def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return torch.tensor(100.0)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


def get_radial_power_spectrum(image_tensor):
    """1-D radially averaged Fourier magnitude of a single [1, 1, H, W] image."""
    fft2 = torch.fft.fftshift(torch.fft.fft2(image_tensor.float(), norm="ortho"))
    amplitude = torch.abs(fft2).squeeze()
    H, W = amplitude.shape
    Y, X = torch.meshgrid(torch.arange(H, device=image_tensor.device),
                          torch.arange(W, device=image_tensor.device), indexing="ij")
    R = torch.round(torch.sqrt((X - W // 2) ** 2 + (Y - H // 2) ** 2)).long()
    tbin = torch.bincount(R.flatten(), weights=amplitude.flatten())
    nr = torch.bincount(R.flatten())
    return (tbin / (nr + 1e-8)).cpu().numpy()


def compute_high_freq_error(pred_tensor, target_tensor, high_freq_threshold=32):
    """RMSE between the RAPS curves of prediction and target for radii >= high_freq_threshold.

    For 256x256 images the radius runs to ~181 (corner); 128 is the Nyquist radius along the axes.
    """
    raps_pred = get_radial_power_spectrum(pred_tensor)
    raps_target = get_radial_power_spectrum(target_tensor)
    return float(np.sqrt(np.mean((raps_pred[high_freq_threshold:] - raps_target[high_freq_threshold:]) ** 2)))
