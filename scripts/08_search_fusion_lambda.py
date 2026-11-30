"""Step 8 (exploratory): perception-distortion trade-off of residual fusion in Track B.

fused = L1_output + lambda * (Log_output - L1_output), lambda in {0.0, 0.1, ..., 1.0}.
Plots PSNR and LPIPS against lambda. Note: this sweep runs on the test split, so it describes
the trade-off; any lambda picked from it should be re-validated on a separate validation split.
"""
import os, sys, cv2, torch, warnings
import numpy as np
import matplotlib.pyplot as plt
import lpips
from torch.utils.data import Dataset
from pytorch_msssim import ssim
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)
from networks import SR_ResUNet
from metrics import calculate_psnr, compute_high_freq_error

warnings.filterwarnings("ignore")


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


def load(path, device):
    net = SR_ResUNet().to(device)
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return net.eval()


def search_fusion_lambda():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = get_base_dir()
    out_dir = os.path.join(base_dir, "test_results")
    os.makedirs(out_dir, exist_ok=True)

    dataset = SRTestDataset(os.path.join(base_dir, "dataset/track_B/test/"))
    n = len(dataset)
    if n == 0:
        return print("Test split is empty.")

    netG_L1 = load(os.path.join(base_dir, "checkpoints", "TrackB_Baseline1_Best.pth"), device)
    netG_Log = load(os.path.join(base_dir, "checkpoints", "TrackB_Ours_log_Best.pth"), device)
    loss_fn_vgg = lpips.LPIPS(net="vgg").to(device)

    lambdas = np.round(np.arange(0.0, 1.1, 0.1), 1)
    results = {lam: {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0, "spectral": 0.0} for lam in lambdas}

    with torch.no_grad():
        for i in tqdm(range(n), desc="Sweeping lambda"):
            noisy_128, clean_256 = dataset[i]
            noisy_128, clean_256 = noisy_128.unsqueeze(0).to(device), clean_256.unsqueeze(0).to(device)
            img_l1, img_log = netG_L1(noisy_128), netG_Log(noisy_128)
            residual = img_log - img_l1
            for lam in lambdas:
                fused = torch.clamp(img_l1 + lam * residual, 0.0, 1.0)
                results[lam]["psnr"] += calculate_psnr(fused, clean_256).item()
                results[lam]["ssim"] += ssim(fused, clean_256, data_range=1.0, size_average=True).item()
                results[lam]["spectral"] += compute_high_freq_error(fused, clean_256)
                results[lam]["lpips"] += loss_fn_vgg(fused * 2.0 - 1.0, clean_256 * 2.0 - 1.0).item()

    print(f"\n{'Lambda':>6} | {'PSNR':>8} | {'SSIM':>7} | {'LPIPS':>7} | {'HF error':>8}")
    psnr_curve, lpips_curve = [], []
    for lam in lambdas:
        m = {k: v / n for k, v in results[lam].items()}
        psnr_curve.append(m["psnr"])
        lpips_curve.append(m["lpips"])
        print(f"{lam:6.1f} | {m['psnr']:8.2f} | {m['ssim']:7.4f} | {m['lpips']:7.4f} | {m['spectral']:8.4f}")

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.set_xlabel("Fusion lambda (0.0 = L1 only, 1.0 = log-frequency model only)")
    ax1.set_ylabel("PSNR (dB, higher is better)", color="tab:blue")
    l1 = ax1.plot(lambdas, psnr_curve, color="tab:blue", marker="o", linewidth=2.5, label="PSNR")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax2 = ax1.twinx()
    ax2.set_ylabel("LPIPS (lower is better)", color="tab:red")
    l2 = ax2.plot(lambdas, lpips_curve, color="tab:red", marker="s", linewidth=2.5, label="LPIPS")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax1.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=2)
    plt.title("Perception-distortion trade-off of residual fusion (Track B)", pad=25)
    fig.tight_layout()
    path = os.path.join(out_dir, "TrackB_fusion_tradeoff.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Trade-off curve saved to {path}")


if __name__ == "__main__":
    search_fusion_lambda()
