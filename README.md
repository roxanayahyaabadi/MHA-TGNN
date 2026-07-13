# MHA-TGNN: Driver Gaze Zone Estimation Using Multi-Head Attention Graph Neural Network

![Framework Overview](FrameworkPic.png)

Official implementation of **"Driver Gaze Zone Estimation Using Multi-Head Attention Graph Neural Network"** (R. Yahyaabadi and S. Nikan, Western University).

MHA-TGNN is a lightweight, landmark-based gaze-zone classifier for driver monitoring systems. Instead of mapping raw image pixels to gaze zones with heavy CNN/Transformer backbones, each face is represented as a **graph**: 478 MediaPipe FaceMesh landmarks are the nodes, and edges encode the spatial relationships (direction and distance) between them. A multi-head attention Transformer GNN then classifies the graph into one of **nine in-cabin attention zones** (e.g., road, mirrors, infotainment, steering wheel).

**Highlights**

- End-to-end pipeline (landmark extraction + graph construction + classifier): **6.86M parameters, 3.97 GFLOPs, ~84 MB memory, ~57 fps** — suitable for edge deployment (e.g., Jetson Nano).
- **82.56%** micro accuracy on DMD (RGB→RGB, leave-one-subject-out) and **79.68%** on DGW (pretrained on GazeCapture + augmentation).
- Modality-flexible (RGB/IR) and strong **cross-modality** generalization (train RGB → test IR and vice versa), since graphs are modality-invariant once landmarks are extracted.
- **Interpretable**: attention maps concentrate on physiologically meaningful landmarks (pupil, eyelids, iris, temples).
- **Privacy-preserving**: raw images can be discarded after landmark extraction.

---

## Method Overview

The pipeline follows four stages:

1. **Landmark extraction** — MediaPipe FaceMesh (BlazeFace backbone, `refine_landmarks=True`) extracts 478 3D landmarks `(x, y, z)` per frame, saved as CSV rows: `filename, x0, y0, z0, …, x477, y477, z477, Label`.
2. **Graph construction** — Each frame becomes a directed graph with N = 478 nodes (plus self-loops). The default topology is a **prior knowledge-aware** wiring of 996 directed edges connecting the pupils to other facial landmarks and the nose tip to the eyelids. Each edge carries **4 geometric attributes**: the unit direction vector (ux, uy, uz) and the log-compressed distance log(1 + d).
3. **MHA-TGNN classifier** — Three stacked `TransformerConv` layers (H = 8 attention heads; per-layer widths 512 → 256 → 64) with ELU activations, followed by a `GlobalAttention` pooling layer and a fully connected 9-way output head.
4. **Training strategy** — Optional pretraining on **GazeCapture** (2D gaze regression) followed by fine-tuning on DMD/DGW (9-class classification), using **Class-Balanced Focal Loss** (β = 0.995, γ = 1.5) to handle class imbalance. Optimization: Adam (lr = 1e-3), StepLR (×0.5 every 20 epochs), batch size 64, 50 epochs.

---

## Repository Structure

```
MHA-TGNN/
├── FrameworkPic.png                      # Framework overview figure
├── LandmarkExtraction_DMD.py             # Step 1a: extract valid frames + landmarks from DMD videos
├── LandmarkExtraction_DGW.py             # Step 1b: extract landmarks from DGW images
├── LandmarkEx_Flipped.py                 # Step 1c: flip DGW images + re-extract landmarks (cross-dataset alignment)
├── DataAugmentation_DGW.py               # Step 2: landmark extraction over augmented DGW folders
├── MHA-TGNN_FromScratch.py               # Step 3a: train MHA-TGNN from scratch (DMD/DGW)
├── MHA-TGNN_Finetuned.py                 # Step 3b: fine-tune GazeCapture-pretrained model on DMD/DGW
├── CrossDataset.py                       # Step 4: cross-dataset evaluation (DMD ↔ DGW, aligned 7-zone labels)
├── MB-TaylorFormerV2.py                  # Optional: deblur DGW images before landmark extraction
├── Ablation Study/                       # Ablations on graph topology and GNN architecture
│   ├── Topology_CompleteGraph.py
│   ├── Topology_KNN.py
│   ├── Topology_EdgeAttributes.py
│   ├── Topology_KNN-EdgeAttributes.py
│   ├── Architecture_H16.py
│   ├── Architecture_L2.py
│   ├── Architecture_L4.py
│   └── Architecture_FC128.py
├── Imbalanced_Data/
│   └── DGW.py                            # DGW training with CB-Focal loss (imbalance handling)
├── MobileViT/                            # MobileViT-small baseline (CNN-ViT comparison)
│   ├── DGW.py
│   └── DMD_RGBandIR.py
└── Deblurring/
    ├── README.md
    └── LandmarkEx_MB-TaylorFormerV2.py   # Deblur (MB-TaylorFormerV2) + landmark extraction pipeline
```

---

## Requirements

```bash
pip install torch torch-geometric mediapipe opencv-python pandas numpy scikit-learn matplotlib networkx timm torchinfo fvcore thop
```

Tested on Python 3.x with a 12th Gen Intel i7-12700, 32 GB RAM, and an NVIDIA RTX 3060 (12 GB).

## Datasets

| Dataset | Role | Description |
|---|---|---|
| [DMD](https://dmd.vicomtech.org/) | Train / evaluate | Session 6 (gaze), 15 annotated subjects, RGB + IR, 9 gaze zones. Evaluated with leave-one-subject-out cross-validation. |
| [DGW](https://sites.google.com/view/drivergazeprediction/home) | Train / evaluate | 338 participants, RGB in-the-wild, 9 gaze zones, official train/val splits. |
| [GazeCapture](https://gazecapture.csail.mit.edu/) | Pretraining | ~1.49M filtered frames with 2D gaze labels; used for the gaze-regression pretraining stage. |

> All scripts use hard-coded Windows-style paths (e.g., `D:\DGW\...`). **Edit the path variables at the top of each script** to point to your local dataset locations before running.

---

## Step-by-Step Usage

### Step 1 — Landmark Extraction

**DMD** — `LandmarkExtraction_DMD.py`
Reads each DMD Session-6 video together with its OpenLABEL gaze-annotation JSON, keeps only frames with a valid gaze-zone label (discarding `not_valid` frames), and saves them for landmark extraction. Zone labels 1–9 correspond to: left mirror, left, front, center mirror, front right, right mirror, right, infotainment, steering wheel.

**DGW** — `LandmarkExtraction_DGW.py`
Runs MediaPipe FaceMesh (`static_image_mode=True`, `refine_landmarks=True`, `min_detection_confidence=0.5`) over the DGW image folders (one folder per zone, 1–9) and writes a CSV with 478 × 3 coordinates plus the label per image. Images where no face is detected are logged to a failure file.

**Flipped DGW** — `LandmarkEx_Flipped.py`
Horizontally flips every DGW train/val image and re-extracts landmarks. This is a preprocessing step for **cross-dataset validation** (Step 4): DGW and DMD use mirrored cabin layouts, so flipping aligns the head–eye geometry between the two datasets.

### Step 2 — Data Augmentation (DGW)

`DataAugmentation_DGW.py`
Because DGW is smaller and the attention-based model benefits from more data, the training set is expanded with **geometry-preserving** augmentations only: intensity adjustment (dark/light), sharpening, Gaussian filtering/noise, contrast modification, and histogram equalization. Geometric transforms are avoided because they would distort landmark relationships. The script then extracts landmarks from both the original and augmented folders into a single training CSV. On DGW, augmentation lifts the fine-tuned model from 73.43% to **79.68%** accuracy.

### Step 3 — Training MHA-TGNN

**From scratch** — `MHA-TGNN_FromScratch.py`
Builds graphs from the landmark CSVs (prior knowledge-aware topology, 996 edges, direction + distance edge attributes), then trains the full MHA-TGNN (3 × `TransformerConv`, 8 heads, widths 512/256/64, `GlobalAttention` pooling, FC-9 head) with Class-Balanced Focal Loss (β = 0.995, γ = 1.5, label smoothing 0.05), Adam (lr = 1e-3), StepLR (×0.5 / 20 epochs), batch size 64, 50 epochs. For DMD it performs **leave-one-subject-out** K-fold evaluation and reports per-fold accuracy plus confusion matrices.

**Pretrained + fine-tuned** — `MHA-TGNN_Finetuned.py`
Loads a model pretrained on **GazeCapture** as a 2D gaze regressor, drops the regression head (`fc.weight`/`fc.bias`), attaches a new 9-class classification head, and fine-tunes all layers on DMD or DGW with the same optimization recipe. The gaze-direction features learned on GazeCapture act as a strong prior and improve generalization, especially when zone-labeled data is limited.

**Cross-modality (DMD)**: both training scripts support the four evaluation scenarios reported in the paper — RGB→RGB, IR→IR, RGB→IR, IR→RGB — by pointing the train/test CSV paths to the corresponding modality.

### Step 4 — Cross-Dataset Validation

`CrossDataset.py`
Trains on one dataset and tests on the other (DMD→DGW and DGW→DMD). Since the two datasets have different cabin layouts, the script uses the flipped DGW landmarks (Step 1c) and remaps/merges zones into a **consistent 7-zone label space** (e.g., DGW {1,2} → DMD 3, DGW 3 → DMD 9, DMD {1,2} → DGW 9, etc.). Uses the fixed prior-knowledge topology with edge attributes. Paper result: DGW→DMD reaches 60.45% micro accuracy / 53.36 macro F1, outperforming the reverse direction.

### Optional — Deblurring Pipeline

`MB-TaylorFormerV2.py` and `Deblurring/LandmarkEx_MB-TaylorFormerV2.py`
Preprocess DGW by deblurring every image with **MB-TaylorFormerV2** (Transformer-based image restoration, `gopro-XL.pth` weights loaded from a locally cloned MB-TaylorFormerV2 repo), then extract the 478 landmarks from the deblurred images. This targets motion blur and low-quality frames in DGW. See `Deblurring/README.md` for details, including per-image timing metrics.

---

## Ablation Study (`Ablation Study/`)

These scripts reproduce the paper's ablation table. The baseline is the prior knowledge-aware graph (478 nodes, 996 edges, no edge attributes) with H = 8 heads, L = 3 layers, FC = 64.

**Graph topology:**

| Script | Topology | Notes |
|---|---|---|
| `Topology_EdgeAttributes.py` | Prior knowledge-aware + edge attributes | **Best configuration**: 82.56% micro acc., 77.16 macro F1 on DMD. Adds unit direction + log-distance per edge. |
| `Topology_CompleteGraph.py` | Complete graph (114,003 edges) | Global connectivity; degrades performance due to noisy/redundant edges and over-smoothing. |
| `Topology_KNN.py` | k-NN, k = 8 (3,824 edges), no edge attributes | Data-driven locality; neighbors can flicker under pose noise. |
| `Topology_KNN-EdgeAttributes.py` | k-NN + edge attributes | Still below the prior-knowledge graph — Euclidean neighbors lack facial semantics. |

**GNN architecture:**

| Script | Change vs. baseline |
|---|---|
| `Architecture_H16.py` | 16 attention heads (vs. 8) |
| `Architecture_L2.py` | 2 TransformerConv layers (vs. 3) |
| `Architecture_L4.py` | 4 TransformerConv layers (vs. 3) |
| `Architecture_FC128.py` | Final FC width 128 (vs. 64) |

Key finding: enlarging heads/layers/FC does **not** guarantee better accuracy (risk of overfitting), while adding geometric **edge attributes** to the anatomically informed graph gives the largest gain.

## Imbalanced Data (`Imbalanced_Data/DGW.py`)

Standalone DGW training script emphasizing the **Class-Balanced Focal Loss**: focal loss with γ = 1.5 focuses on hard samples, and class-balanced reweighting with β = 0.995 (effective-number-of-samples) corrects for the uneven per-zone frame counts (≈2.3k–4.7k for DGW, ≈1.8k–3.4k for DMD).

## Baselines (`MobileViT/`)

MobileViT-small (CNN-ViT hybrid, via `timm`) baselines used for comparison:

- `MobileViT/DGW.py` — trains/evaluates MobileViT-small on DGW (256×256 inputs, ImageNet-pretrained, 9-way head, same optimizer/loss recipe).
- `MobileViT/DMD_RGBandIR.py` — DMD version covering the four RGB/IR cross-modality scenarios (IR frames replicated to 3 channels); reports accuracy, confusion matrices, parameter counts, and FLOPs.

(MobileNetV2 and SqueezeNet1.0 CNN baselines follow the same protocol, as described in the paper.)

---

## Results Summary

**DMD (leave-one-subject-out, micro accuracy %):**

| Model | RGB→RGB | IR→IR | RGB→IR | IR→RGB | #Params | GFLOPs | Memory |
|---|---|---|---|---|---|---|---|
| **MHA-TGNN (from scratch)** | **82.56** | **72.72** | **69.14** | **70.63** | 6.86M | 3.97 | 84.2 MB |
| MHA-TGNN (pretrained) | 74.68 | 66.56 | 58.00 | 66.13 | 6.86M | 3.97 | 84.2 MB |
| MobileViT-small | 73.15 | 59.44 | 41.86 | 55.62 | 4.94M | 1.89 | 167 MB |
| MobileNetV2 | 67.57 | 55.54 | 29.28 | 46.64 | 3.40M | 0.31 | 40 MB |
| SqueezeNet1.0 | 48.39 | 26.02 | 15.49 | 22.28 | 0.74M | 0.73 | 18 MB |

**DGW (validation set, accuracy %):**

| Model | Accuracy | #Params |
|---|---|---|
| **MHA-TGNN (pretrained on GazeCapture, after augmentation)** | **79.68** | 6.86M |
| MHA-TGNN (pretrained, before augmentation) | 73.43 | 6.86M |
| MobileViT-small (after aug.) | 71.30 | 4.94M |
| 3C-CoViT [Li et al.] | 68.74 | 20.23M |
| ERW-Net [Yang et al.] | 65.31 | — |

Attention-weight analysis confirms that the model consistently focuses on landmarks around the **eyes and temples**, in both RGB and IR modalities.

---

## Citation

If you use this code or find our work helpful, please cite:

```bibtex
@article{yahyaabadi2026mhatgnn,
  title   = {Driver Gaze Zone Estimation Using Multi-Head Attention Graph Neural Network},
  author  = {Yahyaabadi, Roksana and Nikan, Soodeh},
  journal = {},
  year    = {2026}
}
```

## Contact

- Roksana Yahyaabadi — ryahyaab@uwo.ca
- Soodeh Nikan — snikan@uwo.ca

AiX Lab, Department of Electrical and Computer Engineering, Western University, London, ON, Canada

