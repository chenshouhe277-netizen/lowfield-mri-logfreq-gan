"""Step 5: train Track B (128 -> 256 super-resolution with denoising).

Loss weights used for the four models in the report (lambda_l1 = 20 for all):
  Baseline1_L1   : gan=0.0, freq=0.0
  Baseline2_GAN  : gan=0.5, freq=0.0
  Baseline3_Mask : gan=0.5, freq=5.0, FREQ_TYPE='mask'  (linear magnitude, hard low-pass mask r<=32)
  Ours_Log       : gan=0.5, freq=5.0, FREQ_TYPE='log'   (log magnitude, Gaussian weight sigma=32)
Set the configuration below before each run.
"""
import os, sys, cv2, torch
import torch.nn as nn
import torch.optim as optim
import torch.fft
from torch.utils.data import Dataset, DataLoader

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)
from networks import SR_ResUNet, PatchGAN_70x70_Discriminator
from pytorch_msssim import ms_ssim

# ---- Experiment configuration -------------------------------------------
LAMBDA_L1 = 20.0
LAMBDA_GAN = 0.5
LAMBDA_SSIM = 0.0
LAMBDA_FREQ = 5.0
FREQ_TYPE = "log"          # 'mask' or 'log'
SAVE_NAME = "TrackB_Ours_log_Best.pth"
# --------------------------------------------------------------------------


def get_base_dir():
    return os.path.abspath(os.path.join(script_dir, "..")) if "scripts" in script_dir else os.path.abspath(script_dir)


class SRDataset(Dataset):
    def __init__(self, track_path):
        self.clean_dir = os.path.join(track_path, "clean_256")
        self.noisy_dir = os.path.join(track_path, "noisy_128")
        self.files = sorted(os.listdir(self.clean_dir))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        return (torch.tensor(cv2.imread(os.path.join(self.noisy_dir, self.files[idx]), 0) / 255.0).unsqueeze(0).float(),
                torch.tensor(cv2.imread(os.path.join(self.clean_dir, self.files[idx]), 0) / 255.0).unsqueeze(0).float())


def frequency_loss(fake, clean, criterion, freq_type, device):
    fake_fft = torch.fft.fftshift(torch.fft.fft2(fake.float(), norm="ortho"))
    clean_fft = torch.fft.fftshift(torch.fft.fft2(clean.float(), norm="ortho"))
    _, _, H, W = fake_fft.shape
    Y, X = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    R = torch.sqrt((X - W // 2) ** 2 + (Y - H // 2) ** 2)   # radial frequency

    if freq_type == "mask":
        # Baseline 3: hard mask on radius <= 32, linear magnitude
        mask = (R <= 32.0).float()
        return criterion(torch.abs(fake_fft) * mask, torch.abs(clean_fft) * mask)
    # Ours: Gaussian radial weight (sigma = 32) on log magnitude
    mask = torch.exp(-(R ** 2) / (2 * 32.0 ** 2)).float()
    return criterion(torch.log(torch.abs(fake_fft) + 1e-8) * mask, torch.log(torch.abs(clean_fft) + 1e-8) * mask)


def train_track_B():
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required (mixed-precision training).")
    device = torch.device("cuda")
    base_dir = get_base_dir()
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    print(f"Config -> L1:{LAMBDA_L1} | GAN:{LAMBDA_GAN} | SSIM:{LAMBDA_SSIM} | Freq:{LAMBDA_FREQ} ({FREQ_TYPE}) | save as {SAVE_NAME}")

    dataset = SRDataset(os.path.join(base_dir, "dataset/track_B/train_val/"))
    t_size = int(0.9 * len(dataset))
    t_data, v_data = torch.utils.data.random_split(dataset, [t_size, len(dataset) - t_size])
    train_loader = DataLoader(t_data, batch_size=8, shuffle=True, num_workers=4)   # lower to 4 on OOM
    val_loader = DataLoader(v_data, batch_size=8, shuffle=False)

    netG = SR_ResUNet().to(device)
    netD = PatchGAN_70x70_Discriminator().to(device)
    optG = optim.Adam(netG.parameters(), lr=0.0001, betas=(0.5, 0.999))
    optD = optim.Adam(netD.parameters(), lr=0.0004, betas=(0.5, 0.999))
    # Halve both learning rates after 50 epochs
    schedulerG = optim.lr_scheduler.StepLR(optG, step_size=50, gamma=0.5)
    schedulerD = optim.lr_scheduler.StepLR(optD, step_size=50, gamma=0.5)

    scaler = torch.amp.GradScaler("cuda")
    criterion_GAN, criterion_L1 = nn.MSELoss(), nn.L1Loss()
    best_val_loss, epochs = float("inf"), 100   # no early stopping in Track B

    for epoch in range(epochs):
        netG.train()
        netD.train()
        total_g_loss = 0

        for noisy, clean in train_loader:
            noisy, clean = noisy.to(device), clean.to(device)
            # The 128x128 input is bilinearly upsampled only to serve as the discriminator's condition
            noisy_up = nn.functional.interpolate(noisy, size=(256, 256), mode="bilinear", align_corners=False)

            if LAMBDA_GAN > 0:
                optD.zero_grad()
                with torch.amp.autocast("cuda"):
                    fake = netG(noisy)
                    pred_real = netD(clean, noisy_up)
                    pred_fake = netD(fake.detach(), noisy_up)
                    loss_D = (criterion_GAN(pred_real, torch.ones_like(pred_real))
                              + criterion_GAN(pred_fake, torch.zeros_like(pred_fake))) * 0.5
                scaler.scale(loss_D).backward()
                scaler.step(optD)

            optG.zero_grad()
            with torch.amp.autocast("cuda"):
                fake = netG(noisy)
                loss_G = criterion_L1(fake, clean) * LAMBDA_L1
                if LAMBDA_GAN > 0:
                    pred = netD(fake, noisy_up)
                    loss_G = loss_G + criterion_GAN(pred, torch.ones_like(pred)) * LAMBDA_GAN
                if LAMBDA_SSIM > 0:
                    loss_G = loss_G + (1 - ms_ssim(fake, clean, data_range=1.0, size_average=True)) * LAMBDA_SSIM
                if LAMBDA_FREQ > 0:
                    loss_G = loss_G + frequency_loss(fake, clean, criterion_L1, FREQ_TYPE, device) * LAMBDA_FREQ

            scaler.scale(loss_G).backward()
            scaler.step(optG)
            scaler.update()
            total_g_loss += loss_G.item()

        schedulerG.step()
        schedulerD.step()

        netG.eval()
        with torch.no_grad():
            val_loss = sum(criterion_L1(netG(n.to(device)), c.to(device)).item() for n, c in val_loader) / len(val_loader)
        print(f"Epoch [{epoch + 1}/{epochs}] | G loss: {total_g_loss / len(train_loader):.4f} "
              f"| Val L1: {val_loss:.4f} | LR_G: {schedulerG.get_last_lr()[0]:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(netG.state_dict(), os.path.join(ckpt_dir, SAVE_NAME))
            print(f"  New best validation L1; saved {SAVE_NAME}")


if __name__ == "__main__":
    train_track_B()
