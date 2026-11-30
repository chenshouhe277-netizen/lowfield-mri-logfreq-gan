"""Step 3: pilot study on 200 Track A pairs.

Trains two extreme baselines side by side for 100 epochs:
  - pure regression (L1 only): expected to be stable but over-smoothed
  - pure adversarial (LSGAN only, no pixel loss): expected to produce unstable high-frequency detail
and saves a comparison grid: noisy | L1 | GAN | clean.
"""
import os, cv2, torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torchvision.utils import save_image
from networks import ResUNet, PatchGAN_70x70_Discriminator


def get_base_dir():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(script_dir, "..")) if "scripts" in script_dir else os.path.abspath(script_dir)


def run_pilot():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = get_base_dir()
    pilot_out = os.path.join(base_dir, "pilot_results")
    os.makedirs(pilot_out, exist_ok=True)

    clean_dir = os.path.join(base_dir, "dataset/track_A/train_val/clean")
    noisy_dir = os.path.join(base_dir, "dataset/track_A/train_val/noisy")
    if not os.path.exists(clean_dir) or len(os.listdir(clean_dir)) == 0:
        return print(f"No data found in {clean_dir}; run 02_generate_dataset.py first.")

    files = sorted(os.listdir(clean_dir))[:200]
    noisy_batch, clean_batch = [], []
    for f in files:
        noisy_batch.append(torch.tensor(cv2.imread(os.path.join(noisy_dir, f), 0) / 255.0).unsqueeze(0))
        clean_batch.append(torch.tensor(cv2.imread(os.path.join(clean_dir, f), 0) / 255.0).unsqueeze(0))

    # Kept on CPU; batches are moved to the GPU inside the loop
    noisy_t = torch.stack(noisy_batch).to(dtype=torch.float32)
    clean_t = torch.stack(clean_batch).to(dtype=torch.float32)
    dataloader = DataLoader(TensorDataset(noisy_t, clean_t), batch_size=8, shuffle=True)

    # Route 1: pure regression
    net_Reg = ResUNet().to(device)
    opt_Reg = optim.Adam(net_Reg.parameters(), lr=0.0005)
    criterion_L1 = nn.L1Loss()

    # Route 2: pure generation
    netG_GAN = ResUNet().to(device)
    netD = PatchGAN_70x70_Discriminator().to(device)
    optG_GAN = optim.Adam(netG_GAN.parameters(), lr=0.0002)
    optD = optim.Adam(netD.parameters(), lr=0.0002)
    criterion_GAN = nn.MSELoss()

    epochs = 100
    print(f"Training both pilot models on {device} ...")
    for ep in range(epochs):
        loss_Reg_total, loss_G_total = 0, 0
        for noisy_b, clean_b in dataloader:
            noisy_b, clean_b = noisy_b.to(device), clean_b.to(device)

            # Regression model
            opt_Reg.zero_grad()
            loss_Reg = criterion_L1(net_Reg(noisy_b), clean_b)
            loss_Reg.backward()
            opt_Reg.step()

            # Discriminator
            optD.zero_grad()
            fake_gan = netG_GAN(noisy_b)
            pred_real = netD(clean_b, noisy_b)
            pred_fake = netD(fake_gan.detach(), noisy_b)
            loss_D = (criterion_GAN(pred_real, torch.ones_like(pred_real))
                      + criterion_GAN(pred_fake, torch.zeros_like(pred_fake))) * 0.5
            loss_D.backward()
            optD.step()

            # Generator (adversarial loss only)
            optG_GAN.zero_grad()
            pred_fake_for_G = netD(fake_gan, noisy_b)
            loss_G = criterion_GAN(pred_fake_for_G, torch.ones_like(pred_fake_for_G))
            loss_G.backward()
            optG_GAN.step()

            loss_Reg_total += loss_Reg.item()
            loss_G_total += loss_G.item()

        if (ep + 1) % 10 == 0:
            print(f"Epoch {ep + 1}/{epochs} | L1 model loss: {loss_Reg_total / len(dataloader):.4f} "
                  f"| GAN generator loss: {loss_G_total / len(dataloader):.4f}")

    net_Reg.eval()
    netG_GAN.eval()
    test_noisy, test_clean = noisy_t[:4].to(device), clean_t[:4].to(device)
    with torch.no_grad():
        test_fake_reg = net_Reg(test_noisy)
        test_fake_gan = netG_GAN(test_noisy)

    # Rows: noisy | pure L1 | pure GAN | clean 1.5T
    comparison = torch.cat([test_noisy, test_fake_reg, test_fake_gan, test_clean], dim=0)
    save_path = os.path.join(pilot_out, "pilot_comparison.png")
    save_image(comparison, save_path, nrow=4, normalize=False)
    print(f"Pilot comparison saved to {save_path}")


if __name__ == "__main__":
    run_pilot()
