# Low-Field (0.5T) Lumbar MRI Enhancement with a Log-Frequency Constrained GAN

Independent research project, Nanyang Technological University (Mar – Jun 2026).
Author: Shouhe Chen. Supervisor: Prof. Guangming Pan.

Deep learning restoration of simulated 0.5T lumbar MRI. A pilot study showed two opposite failure
modes: pure L1 regression is stable but over-smooths disc margins and endplates, while a pure GAN
sharpens the image but amplifies unstable high-frequency pseudo-detail. The method combines a
residual generator, a conditional 70x70 PatchGAN and a **log-Fourier-magnitude loss** that keeps
the generated spectrum close to the 1.5T target.

## Method

Generator objective:

```
L_G = λ_rec · ||G(x) − y||₁  +  λ_adv · L_LSGAN  +  λ_freq · || w ⊙ (log|F(G(x))| − log|F(y)|) ||₁
```

- **Track A** (256 → 256 denoising): residual U-Net; `w = 1` over the full spectrum.
- **Track B** (128 → 256 super-resolution): post-upsampling SRResNet (PixelShuffle ×2); `w` is a
  Gaussian radial weight with σ = 32, so the frequency term mainly constrains low and mid frequencies.

**Degradation model** (`scripts/02_generate_dataset.py`), applied to 1.5T slices to create paired data:

1. Clip at a global intensity threshold (mean 99.5th percentile = 596.62) and normalise to [0, 1].
2. Add independent Gaussian noise (σ = 0.1) to the real and imaginary channels.
3. Inject an off-centre spike into k-space to reproduce an RF-interference zipper artifact.
4. Track B input: area-downsample the degraded image to 128 × 128.

## Results

Track A, iso-resolution denoising (256 → 256):

| Model | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | HF error ↓ |
| --- | --- | --- | --- | --- |
| Noisy input | 17.93 | 0.2765 | 0.5726 | 0.0524 |
| L1 | **30.09** | **0.8210** | 0.3344 | 0.0092 |
| L1 + GAN | 29.97 | 0.8174 | 0.3398 | **0.0077** |
| L1 + GAN + MS-SSIM | 28.39 | 0.7936 | 0.3653 | 0.0114 |
| **Ours (L1 + GAN + log-frequency)** | 29.69 | 0.8185 | **0.3311** | **0.0077** |

Track B, super-resolution (128 → 256):

| Model | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | HF error ↓ |
| --- | --- | --- | --- | --- |
| L1 | **28.74** | **0.8036** | 0.3598 | 0.0117 |
| L1 + GAN | 26.85 | 0.7748 | 0.3713 | 0.0140 |
| L1 + GAN + linear magnitude, hard mask | 26.92 | 0.7273 | 0.3222 | 0.0093 |
| **Ours (L1 + GAN + log-frequency)** | 26.60 | 0.7188 | **0.3083** | **0.0064** |

HF error = RMSE between the radially averaged power spectra (RAPS) of output and target for radii ≥ 32.
The L1 model wins on PSNR/SSIM, which reward conservative, smooth outputs; the log-frequency model
gives the best perceptual similarity and spectral fidelity. This is the perception–distortion
trade-off (Blau & Michaeli, CVPR 2018).

![Pilot study](figures/fig1_pilot_study.jpg)
![Track A comparison](figures/fig2_trackA_comparison.jpg)
![Track A error heatmap](figures/fig3_trackA_error_heatmap.jpg)
![Track A RAPS](figures/fig4_trackA_raps.jpg)
![Track B comparison](figures/fig5_trackB_comparison.jpg)

## Data source and scope

The source files match the lumbar subset of [Brain MRI Dataset for Tumor Detection and Analysis, version 33](https://www.kaggle.com/datasets/sudipde25/mri-dataset-for-detection-and-analysis/versions/33), distributed on Kaggle by Sudo (`sudipde25`, dataset 7572424). Despite its title, the archive includes lumbar spine examinations.

Within `MRI_Dataset/`, select DICOM files with the `.ima` extension that meet **both** criteria:

- The examination folder immediately below the numbered folder starts with `L-SPINE`.
- The path contains `T2_TSE_SAG`.

The sequence criterion alone also selects 375 files from other body regions. Applying both criteria yields 6,206 files, including 45 with `POSDISP` series prefixes. Their CRC32 checksums and uncompressed sizes match the project index. The source images were acquired at 1.5 T. The degraded inputs are simulations derived from magnitude images. No paired 0.5 T acquisitions were used.

The results above describe the original project. The later independent Track B analysis removed 215 duplicate development slices, grouped images by examination, trained with three random seeds and evaluated 46 stripe frequencies. Those results are separate from the tables above.

The source DICOM files are excluded from this repository. For the original preprocessing script, place files directly in the following folders, preserving the development/test separation and using unique filenames within each folder:

```
raw_1_5T/
  train_val/   *.ima   (4,826 files before deduplication)
  test/        *.ima   (1,380 files)
```

The archive alone does not specify the historical file assignments or noise draws. For a new split, keep all slices from the same examination together and record the file assignments and generated pairs.

## Usage

```bash
pip install -r requirements.txt
cd scripts
python 01_eda_check.py          # prints the clipping threshold used in 02
python 02_generate_dataset.py   # writes paired PNGs to dataset/track_A and dataset/track_B
python 03_pilot_study.py        # L1-only vs GAN-only pilot on 200 pairs
python 04_train_track_A.py      # edit the loss weights at the top for each model
python 05_train_track_B.py
python 06_test_track_A.py
python 07_test_track_B.py
python 08_search_fusion_lambda.py   # exploratory
```

Training scripts use mixed precision and need a CUDA GPU. Checkpoints go to `checkpoints/`, figures to `test_results/`.

## Limitations

- Low-field inputs are **simulated** from 1.5T images; real 0.5T scanners have scanner- and sequence-specific noise and artifacts.
- The RF artifact is a single fixed k-space spike; noise level is fixed.
- One anatomy (lumbar spine); no radiologist reader study or downstream task evaluation.
- Validation splits are random at slice level, and the fusion sweep in `08` runs on the test split.
- Single training run per model; no confidence intervals yet.

## License

Code released under the MIT License (see `LICENSE`).
