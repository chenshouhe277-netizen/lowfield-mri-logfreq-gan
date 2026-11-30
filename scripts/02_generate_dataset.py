"""Step 2: build paired training data with a physics-driven low-field degradation.

For every 1.5T slice:
  1. clip at P99_THRESHOLD and normalise to [0, 1]
  2. centre-crop to 256x256 (clean target)
  3. add complex-domain Gaussian noise, then inject an RF spike in k-space (zipper artifact)
  4. Track A pair: noisy 256 -> clean 256;  Track B pair: noisy 128 (area downsampling) -> clean 256
"""
import os, glob, cv2, pydicom
import numpy as np
from tqdm import tqdm

# Value printed by 01_eda_check.py
P99_THRESHOLD = 596.62


def add_physics_degradation(clean_img):
    # Independent Gaussian noise on the real and imaginary channels (low-SNR acquisition)
    noise_std = 1.0 / 10
    noisy_complex = (clean_img + np.random.normal(0, noise_std, clean_img.shape)) \
        + 1j * np.random.normal(0, noise_std, clean_img.shape)
    # RF interference: a single off-centre spike in k-space produces a stripe (zipper) artifact
    k_space = np.fft.fftshift(np.fft.fft2(np.abs(noisy_complex)))
    k_space[clean_img.shape[0] // 2, clean_img.shape[1] // 2 + 30] += np.max(np.abs(k_space)) * 0.3
    final_noisy = np.abs(np.fft.ifft2(np.fft.ifftshift(k_space)))
    final_noisy = np.clip(final_noisy, 0, np.percentile(final_noisy, 99.5))
    return (final_noisy - np.min(final_noisy)) / (np.max(final_noisy) - np.min(final_noisy) + 1e-8)


def process_folder(split_name):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if "scripts" in script_dir:
        raw_dir = os.path.abspath(os.path.join(script_dir, f"../raw_1_5T/{split_name}"))
        out_base = os.path.abspath(os.path.join(script_dir, "../dataset"))
    else:
        raw_dir = os.path.abspath(os.path.join(script_dir, f"raw_1_5T/{split_name}"))
        out_base = os.path.abspath(os.path.join(script_dir, "dataset"))

    # set() removes duplicates on case-insensitive file systems (e.g. Windows matches *.ima and *.IMA twice)
    raw_files = list(set(glob.glob(os.path.join(raw_dir, "*.ima")) + glob.glob(os.path.join(raw_dir, "*.IMA"))))

    print(f"Processing split '{split_name}' from {raw_dir}: {len(raw_files)} slices")
    if len(raw_files) == 0:
        print("No slices found; skipping.")
        return

    for sub in ["track_A", "track_B"]:
        for t in (["clean", "noisy"] if sub == "track_A" else ["clean_256", "noisy_128"]):
            os.makedirs(os.path.join(out_base, f"{sub}/{split_name}/{t}"), exist_ok=True)

    for i, f in enumerate(tqdm(raw_files, desc=f"Generating {split_name}")):
        try:
            img = pydicom.dcmread(f).pixel_array.astype(float)
            img = np.clip(img, 0, P99_THRESHOLD)
            img = (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-8)

            start_h, start_w = (img.shape[0] - 256) // 2, (img.shape[1] - 256) // 2
            clean_256 = img[start_h:start_h + 256, start_w:start_w + 256]
            noisy_256 = add_physics_degradation(clean_256)
            noisy_128 = cv2.resize(noisy_256, (128, 128), interpolation=cv2.INTER_AREA)

            base = f"scan_{split_name}_{i:04d}.png"
            cv2.imwrite(os.path.join(out_base, f"track_A/{split_name}/clean/{base}"), (clean_256 * 255).astype(np.uint8))
            cv2.imwrite(os.path.join(out_base, f"track_A/{split_name}/noisy/{base}"), (noisy_256 * 255).astype(np.uint8))
            cv2.imwrite(os.path.join(out_base, f"track_B/{split_name}/clean_256/{base}"), (clean_256 * 255).astype(np.uint8))
            cv2.imwrite(os.path.join(out_base, f"track_B/{split_name}/noisy_128/{base}"), (noisy_128 * 255).astype(np.uint8))
        except Exception as e:
            print(f"Error processing {f}: {e}")


if __name__ == "__main__":
    process_folder("train_val")
    process_folder("test")
    print("Done. Paired data written to dataset/.")
