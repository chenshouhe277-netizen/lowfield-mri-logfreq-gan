"""Step 4: train Track A (256 -> 256 denoising and RF-artifact removal).

Loss weights used for the four models in the report:
  Baseline1_L1   : gan=0.0, ssim=0.0,  freq=0.0
  Baseline2_GAN  : gan=0.5, ssim=0.0,  freq=0.0
  Baseline3_SSIM : gan=0.5, ssim=10.0, freq=0.0
  Ours_Log       : gan=0.5, ssim=0.0,  freq=10.0
(lambda_l1 = 100 for all.) Set the weights and SAVE_NAME below before each run.
"""
import os, sys, cv2, torch
import torch.nn as nn
import torch.optim as optim
import torch.fft
from torch.utils.data import Dataset, DataLoader

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)
from networks import ResUNet, PatchGAN_70x70_Discriminator
from pytorch_msssim import ms_ssim

# ---- Experiment configuration -------------------------------------------
LAMBDA_L1 = 100.0
LAMBDA_GAN = 0.5
LAMBDA_SSIM = 0.0
LAMBDA_FREQ = 10.0
SAVE_NAME = "TrackA_Ours_log_Best.pth"
# --------------------------------------------------------------------------


def get_base_dir():
    return os.path.abspath(os.path.join(script_dir, "..")) if "scripts" in script_dir else os.path.abspath(script_dir)


class PairedDataset(Dataset):
    def __init__(self, track_path):
        self.clean_dir = os.path.join(track_path, "clean")
        self.noisy_dir = os.path.join(track_path, "noisy")
        self.files = os.listdir(self.clean_dir)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        return (torch.tensor(cv2.imread(os.path.join(self.noisy_dir, self.files[idx]), 0) / 255.0).unsqueeze(0).float(),
                torch.tensor(cv2.imread(os.path.join(self.clean_dir, self.files[idx]), 0) / 255.0).unsqueeze(0).float())


def log_frequency_loss(fake, clean, criterion):
    """L1 distance between log Fourier magnitudes over the full spectrum."""
    fake_fft = torch.fft.fft2(fake.float(), norm="ortho")    # float32 avoids ComplexHalf under AMP
    clean_fft = torch.fft.fft2(clean.float(), norm="ortho")
    return criterion(torch.log(torch.abs(fake_fft) + 1e-8), torch.log(torch.abs(clean_fft) + 1e-8))


def train_track_A():
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required (mixed-precision training).")
    device = torch.device("cuda")
    base_dir = get_base_dir()
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    print(f"Config -> L1:{LAMBDA_L1} | GAN:{LAMBDA_GAN} | SSIM:{LAMBDA_SSIM} | Freq:{LAMBDA_FREQ} | save as {SAVE_NAME}")

    dataset = PairedDataset(os.path.join(base_dir, "dataset/track_A/train_val/"))
    t_size = int(0.9 * len(dataset))
    t_data, v_data = torch.utils.data.random_split(dataset, [t_size, len(dataset) - t_size])
    train_loader = DataLoader(t_data, batch_size=16, shuffle=True, num_workers=8)
    val_loader = DataLoader(v_data, batch_size=16, shuffle=False)

    netG = ResUNet().to(device)
    netD = PatchGAN_70x70_Discriminator().to(device)
    # TTUR: discriminator learns 4x faster than the generator
    optG = optim.Adam(netG.parameters(), lr=0.0001, betas=(0.5, 0.999))
    optD = optim.Adam(netD.parameters(), lr=0.0004, betas=(0.5, 0.999))

    scaler = torch.amp.GradScaler("cuda")
    criterion_GAN, criterion_L1 = nn.MSELoss(), nn.L1Loss()

    best_val_loss = float("inf")
    total_epochs, patience, epochs_no_improve = 100, 25, 0

    for epoch in range(total_epochs):
        netG.train()
        netD.train()
        total_g_loss = 0

        for noisy, clean in train_loader:
            noisy, clean = noisy.to(device), clean.to(device)

            # Discriminator (only when the adversarial term is used)
            if LAMBDA_GAN > 0:
                optD.zero_grad()
                with torch.amp.autocast("cuda"):
                    fake = netG(noisy)
                    pred_real = netD(clean, noisy)
                    pred_fake = netD(fake.detach(), noisy)
                    loss_D = (criterion_GAN(pred_real, torch.ones_like(pred_real))
                              + criterion_GAN(pred_fake, torch.zeros_like(pred_fake))) * 0.5
                scaler.scale(loss_D).backward()
                scaler.step(optD)

            # Generator
            optG.zero_grad()
            with torch.amp.autocast("cuda"):
                fake = netG(noisy)
                loss_G = criterion_L1(fake, clean) * LAMBDA_L1
                if LAMBDA_GAN > 0:
                    pred = netD(fake, noisy)
                    loss_G = loss_G + criterion_GAN(pred, torch.ones_like(pred)) * LAMBDA_GAN
                if LAMBDA_SSIM > 0:
                    loss_G = loss_G + (1 - ms_ssim(fake, clean, data_range=1.0, size_average=True)) * LAMBDA_SSIM
                if LAMBDA_FREQ > 0:
                    loss_G = loss_G + log_frequency_loss(fake, clean, criterion_L1) * LAMBDA_FREQ

            scaler.scale(loss_G).backward()
            scaler.step(optG)
            scaler.update()
            total_g_loss += loss_G.item()

        # Validation and checkpointing on validation L1
        netG.eval()
        with torch.no_grad():
            val_loss = sum(criterion_L1(netG(n.to(device)), c.to(device)).item() for n, c in val_loader) / len(val_loader)
        print(f"Epoch [{epoch + 1}/{total_epochs}] | G loss: {total_g_loss / len(train_loader):.4f} | Val L1: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss, epochs_no_improve = val_loss, 0
            torch.save(netG.state_dict(), os.path.join(ckpt_dir, SAVE_NAME))
            print("  New best validation L1; checkpoint saved.")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping: no improvement for {patience} epochs.")
                break

    print(f"Finished. Best checkpoint: {SAVE_NAME}")


if __name__ == "__main__":
    train_track_A()
