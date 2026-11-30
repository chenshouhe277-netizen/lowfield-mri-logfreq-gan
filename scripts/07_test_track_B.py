"""Step 7: evaluate Track B (128 -> 256) on the held-out test split.

Reports PSNR, SSIM, LPIPS (VGG) and high-frequency spectral error for the four models.
Also reports an exploratory residual fusion, L1 + FUSION_LAMBDA * (Log - L1); because its
weight was chosen by looking at test results (see 08_search_fusion_lambda.py), it is not part
of the main comparison.
"""
import os, sys, cv2, torch, warnings
import numpy as np
import matplotlib.pyplot as plt
import lpips
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.utils import save_image
from pytorch_msssim import ssim
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)
from networks import SR_ResUNet
from metrics import calculate_psnr, get_radial_power_spectrum, compute_high_freq_error

warnings.filterwarnings("ignore")

MODELS = {
    "Baseline1_L1": "TrackB_Baseline1_Best.pth",
    "Baseline2_GAN": "TrackB_Baseline2_Best.pth",
    "Baseline3_Mask": "TrackB_Baseline3_Best.pth",
    "Ours_Log": "TrackB_Ours_log_Best.pth",
}
FUSION_LAMBDA = 0.5


def get_base_dir():
    return os.path.abspath(os.path.join(script_dir, "..")) if "scripts" in script_dir else os.path.abspath(script_dir)


class SRTestDataset(Dataset):
    def __init__(self, track_path):
        self.clean_dir = os.path.join(track_path, "clean_256")
        self.noisy_dir = os.path.join(track_path, "noisy_128")
        self.files = sorted(os.listdir(self.clean_dir))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        return (torch.tensor(cv2.imread(os.path.join(self.noisy_dir, self.files[idx]), 0) / 255.0).unsqueeze(0).float(),
                torch.tensor(cv2.imread(os.path.join(self.clean_dir, self.files[idx]), 0) / 255.0).unsqueeze(0).float())


def plot_spectral_curves(images, save_dir):
    styles = {"clean": ("k--", "Ground truth (1.5T)", 2.5), "Baseline1_L1": ("b-", "L1", 1.5),
              "Baseline2_GAN": ("r-", "L1 + GAN", 1.5), "Ours_Log": ("g-", "Ours (log-frequency)", 1.5),
              "Fusion": ("m-", "Fusion (exploratory)", 2.0)}
    plt.figure(figsize=(10, 6))
    plt.yscale("log")
    for key, (style, label, lw) in styles.items():
        if key in images:
            raps = get_radial_power_spectrum(images[key])
            plt.plot(np.arange(len(raps)), raps, style, label=label, linewidth=lw)
    # The 128x128 input's Nyquist limit corresponds to radius 64 on the 256x256 output grid
    plt.axvline(x=64, color="gray", linestyle=":", label="Input Nyquist (r = 64)")
    plt.axvline(x=32, color="lightgray", linestyle="--", label="HF-error threshold (r = 32)")
    plt.title("Radially averaged power spectrum (RAPS), Track B")
    plt.xlabel("Spatial frequency radius")
    plt.ylabel("Amplitude (log scale)")
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    path = os.path.join(save_dir, "TrackB_RAPS.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    print(f"RAPS plot saved to {path}")


def test_track_B():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = get_base_dir()
    out_dir = os.path.join(base_dir, "test_results")
    os.makedirs(out_dir, exist_ok=True)

    dataset = SRTestDataset(os.path.join(base_dir, "dataset/track_B/test/"))
    n = len(dataset)
    if n == 0:
        return print("Test split is empty.")

    loaded = {}
    for name, ckpt in MODELS.items():
        path = os.path.join(base_dir, "checkpoints", ckpt)
        if os.path.exists(path):
            net = SR_ResUNet().to(device)
            net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            loaded[name] = net.eval()
        else:
            print(f"Missing checkpoint for {name} ({ckpt}); its column will be black.")

    loss_fn_vgg = lpips.LPIPS(net="vgg").to(device)
    names = list(MODELS) + ["Fusion"]
    metrics = {k: {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0, "spectral": 0.0} for k in names}
    fig_input, fig_clean = [], []
    fig_results = {k: [] for k in names}
    first = {}

    def score(name, pred, clean):
        metrics[name]["psnr"] += calculate_psnr(pred, clean).item()
        metrics[name]["ssim"] += ssim(pred, clean, data_range=1.0, size_average=True).item()
        metrics[name]["spectral"] += compute_high_freq_error(pred, clean)
        metrics[name]["lpips"] += loss_fn_vgg(pred * 2.0 - 1.0, clean * 2.0 - 1.0).item()

    with torch.no_grad():
        for i in tqdm(range(n), desc="Evaluating"):
            noisy_128, clean_256 = dataset[i]
            noisy_128, clean_256 = noisy_128.unsqueeze(0).to(device), clean_256.unsqueeze(0).to(device)
            if i < 4:
                fig_input.append(F.interpolate(noisy_128, size=(256, 256), mode="nearest"))
                fig_clean.append(clean_256)
            if i == 0:
                first["clean"] = clean_256

            outputs = {}
            for name in MODELS:
                if name in loaded:
                    fake = loaded[name](noisy_128)
                    outputs[name] = fake
                    score(name, fake, clean_256)
                    if i < 4:
                        fig_results[name].append(fake)
                    if i == 0:
                        first[name] = fake
                elif i < 4:
                    fig_results[name].append(torch.zeros_like(clean_256))

            if "Baseline1_L1" in outputs and "Ours_Log" in outputs:
                fused = torch.clamp(outputs["Baseline1_L1"]
                                    + FUSION_LAMBDA * (outputs["Ours_Log"] - outputs["Baseline1_L1"]), 0.0, 1.0)
                score("Fusion", fused, clean_256)
                if i < 4:
                    fig_results["Fusion"].append(fused)
                if i == 0:
                    first["Fusion"] = fused
            elif i < 4:
                fig_results["Fusion"].append(torch.zeros_like(clean_256))

    print(f"\n{'Model':<15} | {'PSNR':>8} | {'SSIM':>7} | {'LPIPS':>7} | {'HF error':>8}")
    for name in names:
        m = {k: v / n for k, v in metrics[name].items()}
        if m["psnr"] > 0:
            print(f"{name:<15} | {m['psnr']:8.2f} | {m['ssim']:7.4f} | {m['lpips']:7.4f} | {m['spectral']:8.4f}")

    plot_spectral_curves(first, out_dir)

    grid = []
    for i in range(4):
        grid += [fig_input[i]] + [fig_results[k][i] for k in names] + [fig_clean[i]]
    path = os.path.join(out_dir, "TrackB_comparison.png")
    save_image(torch.cat(grid, dim=0), path, nrow=7, normalize=False)
    print(f"Comparison figure saved to {path} (columns: input | L1 | GAN | Mask | Ours | Fusion | clean)")


if __name__ == "__main__":
    test_track_B()
