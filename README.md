[README.md](https://github.com/user-attachments/files/35513202/README.md)
# SHIVA-WMH: White Matter Hyperintensity Segmentation (Colab Inference Demo)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/<your-repo>/blob/main/SHIVA_WMH_Full_Colab.ipynb)

An end-to-end, one-click **Google Colab** pipeline that segments **White Matter Hyperintensities (WMH)** in brain MRI using the pretrained **SHIVA-WMH 3D Residual U-Net** (T1 + FLAIR → voxel-wise WMH probability), evaluated against expert annotations from the **MICCAI WMH Segmentation Challenge 2017** dataset.

> ⚠️ **Research use only.** The segmentations produced by these models must **not** be used for clinical purposes.

---

## 📌 Table of Contents
- [Background](#-background)
- [What this repo does](#-what-this-repo-does)
- [Pipeline](#-pipeline)
- [Model](#-model)
- [Dataset](#-dataset)
- [Quick start (Google Colab)](#-quick-start-google-colab)
- [Notebook walkthrough](#-notebook-walkthrough)
- [Outputs](#-outputs)
- [Results](#-results)
- [Repository structure](#-repository-structure)
- [Troubleshooting](#-troubleshooting)
- [Credits, licences & citations](#-credits-licences--citations)

---

## 🧠 Background

**White Matter Hyperintensities (WMH)** are bright regions on FLAIR MRI scans and are a well-established marker of **cerebral small vessel disease**, associated with increased risk of stroke, dementia and mortality. Manual delineation is slow and subjective, so automatic segmentation is essential for large studies.

This project runs the pretrained **SHIVA-WMH** deep-learning models (developed by Fealinx and the GIN laboratory, Univ. Bordeaux) on public MRI data and measures how well they agree with expert manual segmentations.

---

## ✅ What this repo does

- Runs the complete inference pipeline in **Google Colab** with a free **T4 GPU**: no local setup needed.
- Automatically finds the **project code**, **pretrained models** and **dataset** in Google Drive (or downloads them).
- Extracts **only one subject** from the ~8 GB dataset, and can **rescue complete subjects from an incomplete/cut-off zip download**.
- Applies the preprocessing the models expect (orientation, resampling, normalisation, cropping).
- Runs a **5-fold ensemble** using the authors' official `predict_one_file.py`.
- Reports **WMH volume**, **Dice score**, **precision** and **recall**, plus **overlay visualisations**.
- Saves all outputs back to Google Drive.

---

## 🔄 Pipeline

```
 T1.nii.gz ─┐
            ├─► Reorient (RAS) ─► Resample to 1 mm³ ─► Normalise [0,1] (99th pct) ─► Crop/Pad 160×214×176
 FLAIR.nii.gz┘                                                                              │
                                                                                            ▼
                                     Stack as 2 channels  (1, 160, 214, 176, 2)
                                                                                            │
                     ┌──────────────┬──────────────┬──────────────┬──────────────┐          ▼
                     │  Fold 0      │  Fold 1      │  Fold 2      │  Fold 3 / 4  │  3D ResUnet × 5
                     └──────┬───────┴──────┬───────┴──────┬───────┴──────┬───────┘
                            └──────────────┴──── average ─┴──────────────┘
                                                   │
                                     WMH probability map (0–1)
                                                   │
                                       Threshold @ 0.5 → binary mask
                                                   │
                         WMH volume (mL) · Dice / Precision / Recall vs expert · overlays
```

---

## 🏗️ Model

| Property | Value |
|---|---|
| Model version | **v5 T1+FLAIR-WMH** (currently recommended by the SHIVA authors) |
| Architecture | **3D Residual U-Net**: `ResUnet3D-8.7.2-1.5` |
| Parameters | ~8.4 M |
| Input | `160 × 214 × 176 × 2` (T1 + FLAIR, 1 mm isotropic, intensities in [0, 1]) |
| Output | `160 × 214 × 176 × 1` voxel-wise WMH probability |
| Ensemble | 5 folds (cross-validation models), predictions averaged |
| Format | TensorFlow SavedModel (TF ≥ 2.17) |

**How it works**
- **Encoder:** 3D convolutions + downsampling learn *what* lesions look like.
- **Decoder:** upsampling restores full resolution to locate *where* they are.
- **Skip connections** carry fine spatial detail from encoder to decoder.
- **Residual blocks** (`F(x) + x`) make the deep network easier to train.
- **3D kernels** use information from neighbouring slices, not just single 2D slices.
- **Two modalities:** WMH are *bright on FLAIR* and *dark on T1*; combining both reduces false positives.

**Comparison with the published model**

| | Published paper (v0) | This repo (v5) |
|---|---|---|
| Architecture | 3D U-Net (`Unet3Dv2`) | 3D Residual U-Net (`ResUnet3D`) |
| Parameters | ~40 M | ~8.4 M |
| Framework | TensorFlow 2.7 / Keras (`.h5`) | TensorFlow ≥ 2.17 (SavedModel) |

The notebook also supports the older `.h5` models (v0/v1). Install `tf-keras` first (`pip install tf-keras`).

---

## 📂 Dataset

**MICCAI WMH Segmentation Challenge 2017** (UMC Utrecht, VU Amsterdam, NUHS Singapore).
- 60 training subjects (3 scanners) with expert manual WMH annotations; the test set and its annotations were released after the challenge closed.
- Download: <https://doi.org/10.34894/AECRSD> (mirror: [Academic Torrents](https://academictorrents.com/details/a6d90ae5a9ff4cc8184f122048495fd6bd18d6ba))
- Licence: CC BY-NC 4.0

Each subject folder (e.g. `training/Utrecht/0/`):

```
0/
├── wmh.nii.gz          # expert mask: 0 = background, 1 = WMH, 2 = other pathology
├── orig/               # raw images (not used)
└── pre/
    ├── FLAIR.nii.gz    # bias-corrected FLAIR           ✅ used
    ├── T1.nii.gz       # T1 registered to the FLAIR      ✅ used
    └── 3DT1.nii.gz     # raw 3D T1, NOT aligned           ❌ ignored
```

> Note: the SHIVA models were trained by their authors on their own research data, **not** on this dataset, so this demo also tests how well the models work on unseen scanners.

---

## 🚀 Quick start (Google Colab)

### 1. Prepare Google Drive
Create a folder `My Drive/SHIVA_demo/` and upload:

```
My Drive/
└── SHIVA_demo/
    ├── dataset.zip              # MICCAI WMH dataset (full or partial download)
    └── <v5-model-zip>.zip       # pretrained models, see link below
```

- **Pretrained models (v5):** download from the link in the [SHIVA_WMH repository](https://github.com/pboutinaud/SHIVA_WMH) README.
- **Project code:** optional; if `SHIVA_WMH-main.zip` is not in Drive, the notebook clones it from GitHub.
- Do **not** unzip anything; the notebook identifies each zip by its contents.

### 2. Run the notebook
1. Open `SHIVA_WMH_Full_Colab.ipynb` in Colab (badge above, or *File → Upload notebook*).
2. **Runtime → Change runtime type → T4 GPU**.
3. Optionally edit the **⚙️ Settings** cell:

```python
DATASET_ZIP = "dataset.zip"                          # zip in My Drive/SHIVA_demo/
DATA_LINK   = "https://academictorrents.com/download/a6d90ae5a9ff4cc8184f122048495fd6bd18d6ba.torrent"  # fallback
SPLIT, SITE, SUBJECT = "training", "Utrecht", "0"    # which patient
MODEL_LINK  = ""                                     # or leave empty and put model zip in Drive
THRESHOLD   = 0.5
```

4. **Runtime → Run all** and allow Drive access.

The first run takes ~10–25 min (dataset extraction). Later runs reuse the cached subject and take ~2 min.

---

## 📒 Notebook walkthrough

| # | Section | What happens |
|---|---|---|
| ⚙️ | Settings | Paths, links, subject choice, threshold |
| 1 | Setup | GPU check, installs `nibabel`/`aria2`, mounts Drive, helper functions |
| 2 | Project code | Locates `predict_one_file.py` (Drive zip or GitHub clone) |
| 3 | Models | Extracts model zip, finds the 5 folds (SavedModel or `.h5`) |
| 4 | Dataset | Extracts only the chosen subject; **rescue mode** stream-reads incomplete zips and keeps only complete subjects; caches the subject in Drive |
| 5 | File selection | Picks `pre/FLAIR`, `pre/T1`, `wmh` from the **same** subject; verifies equal shapes; falls back to FLAIR-only mode if no T1 |
| 6 | Preprocessing | RAS reorientation → 1 mm resampling → head mask → 99th-percentile normalisation → crop/pad to 160×214×176 |
| 7 | Inference | Runs `predict_one_file.py` with 2 input channels and 5 folds; averages predictions |
| 8 | Results | Threshold → WMH volume, Dice, precision, recall; overlay of the 4 slices with most WMH |
| 9 | Save | Writes outputs to Drive |

**Preprocessing details**

| Step | Why |
|---|---|
| Reorient to RAS | Scanners store volumes in different orientations; the model expects one consistent orientation |
| Resample to 1 × 1 × 1 mm | Models were trained on 1 mm isotropic voxels (dataset FLAIR has 3 mm slices); mask uses nearest-neighbour so it stays binary |
| Normalise to [0, 1] with max = 99th percentile | MRI intensities have no absolute units; the percentile avoids "hot-spot" outliers (as in training) |
| Crop / pad to 160 × 214 × 176 | Fixed network input size, brain centred |

---

## 📤 Outputs

Saved to `My Drive/SHIVA_demo/results_<SITE>_<SUBJECT>/`:

| File | Description |
|---|---|
| `wmh_prob.nii.gz` | Ensemble WMH probability map (0–1) |
| `wmh_mask.nii.gz` | Binary WMH mask (probability > threshold) |
| `overlay.png` | FLAIR slices with prediction (red) and expert mask (blue) |

`.nii.gz` files can be viewed in [ITK-SNAP](http://www.itksnap.org/) or [3D Slicer](https://www.slicer.org/).

**Metrics**
- **WMH volume (mL)** = predicted voxels ÷ 1000 (voxels are 1 mm³)
- **Dice** = 2·|P ∩ G| / (|P| + |G|): overlap with the expert mask (0 = none, 1 = perfect)
- **Precision** = |P ∩ G| / |P|: how much of the prediction is real WMH
- **Recall** = |P ∩ G| / |G|: how much of the real WMH was found

---

## 📊 Results

<!-- Fill in after running the notebook -->

| Subject | Predicted WMH (mL) | Expert WMH (mL) | Dice | Precision | Recall |
|---|---|---|---|---|---|
| training/Utrecht/0 | – | – | – | – | – |

![Overlay](results/overlay.png)

---

## 🗂️ Repository structure

```
.
├── SHIVA_WMH_Full_Colab.ipynb   # complete Colab pipeline (this project)
├── predict_one_file.py          # official SHIVA inference script
├── model_info_*.json            # model metadata (versions v0–v5)
├── results/                     # example outputs / figures
└── README.md
```

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `0 model folds found` | Upload the model zip to `My Drive/SHIVA_demo/` (not a subfolder) or set `MODEL_LINK` |
| `dataset.zip is not a valid zip` / zip smaller than expected | Download was cut off; the notebook's rescue mode recovers complete subjects automatically. If none are complete, delete the zip and let the notebook download via `DATA_LINK` |
| Downloaded file "is not a zip (probably a web page)" | The link is a share page, not a direct download; download in the browser and upload to Drive |
| Dataverse link expired | Dataverse download links are temporary; use the permanent `DATA_LINK` mirror |
| `Files have different shapes` | T1/FLAIR not from the same subject or not registered; use the `pre/` files |
| No GPU detected | Runtime → Change runtime type → T4 GPU |
| Empty / nonsensical prediction | Check the preprocessing preview; the brain should be centred and upright |

---

## 📜 Credits, licences & citations

- **SHIVA-WMH models & inference script:** Philippe Boutinaud (Fealinx) and the GIN laboratory (UMR5293, Univ. Bordeaux, CEA, CNRS): <https://github.com/pboutinaud/SHIVA_WMH>
  Models licensed under **CC BY-NC-SA 4.0**; registered with the APP under IDDN.FR.001.240030.000.S.P.2022.000.31230.
- **Dataset:** MICCAI WMH Segmentation Challenge 2017, UMC Utrecht: <https://wmh.isi.uu.nl>, licensed under **CC BY-NC 4.0**.

If you use this work, please cite:

```bibtex
@inproceedings{tsuchida2022shivawmh,
  title     = {Early detection of white matter hyperintensities using SHIVA-WMH detector},
  author    = {Tsuchida, A. and Verrecchia, V. and Boutinaud, P. and Debette, S. and Tzourio, C. and Joliot, M.},
  booktitle = {Organization for Human Brain Mapping (OHBM)},
  address   = {Glasgow},
  year      = {2022},
  note      = {doi:10.1002/hbm.26548}
}

@article{kuijf2019wmh,
  title   = {Standardized Assessment of Automatic Segmentation of White Matter Hyperintensities and Results of the WMH Segmentation Challenge},
  author  = {Kuijf, H. J. and others},
  journal = {IEEE Transactions on Medical Imaging},
  volume  = {38},
  number  = {11},
  pages   = {2556--2568},
  year    = {2019}
}
```

---

**Author:** Sagar Kumar Sadana, M.Tech (AI & Data Science), IIIT Bangalore

This repository is for academic demonstration only and inherits the non-commercial licence terms of the models and dataset above.
