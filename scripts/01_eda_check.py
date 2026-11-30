"""Step 1: estimate a global intensity clipping threshold.

Samples up to 100 training DICOM (.ima) slices, takes the 99.5th percentile of each,
and prints the mean. Use the printed value as P99_THRESHOLD in 02_generate_dataset.py.
"""
import os, glob, pydicom
import numpy as np


def run_eda():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Works whether the script is run from scripts/ or from the repository root
    if "scripts" in script_dir:
        raw_dir = os.path.join(script_dir, "../raw_1_5T/train_val/")
    else:
        raw_dir = os.path.join(script_dir, "raw_1_5T/train_val/")
    raw_dir = os.path.abspath(raw_dir)
    print(f"Scanning: {raw_dir}")

    files = list(set(glob.glob(os.path.join(raw_dir, "*.ima")) + glob.glob(os.path.join(raw_dir, "*.IMA"))))
    if not files:
        print(f"No .ima files found in {raw_dir} (sub-folders are not scanned).")
        return

    print(f"Found {len(files)} slices; sampling 100 for intensity statistics.")
    sample_files = np.random.choice(files, min(100, len(files)), replace=False)

    max_vals = []
    for f in sample_files:
        try:
            img = pydicom.dcmread(f).pixel_array.astype(float)
            max_vals.append(np.percentile(img, 99.5))
        except Exception as e:
            print(f"Failed to read {os.path.basename(f)}: {e}")

    if max_vals:
        print(f"Suggested global clipping threshold (P99_THRESHOLD): {np.mean(max_vals):.2f}")
    else:
        print("All reads failed; check the pydicom installation.")


if __name__ == "__main__":
    run_eda()
