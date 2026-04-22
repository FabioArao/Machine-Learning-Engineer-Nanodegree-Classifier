---
title: CIFAR-10 Image Classifier — Design Spec
date: 2026-04-22
status: approved
---

## Overview

A new Jupyter notebook (`CIFAR10_Image_Classifier.ipynb`) that completes the CIFAR-10 image classification assignment. It mirrors the starter notebook structure but is written in a "curious student" voice: clean code, personal observations in markdown cells, sparse inline comments only where non-obvious. Target: ≥45% test accuracy (stretch: >70%). Runs on local Mac, CPU only.

## Notebook Structure

| Cell | Type | Purpose |
|------|------|---------|
| 1 | Markdown | Intro + personal framing |
| 2 | Code | Imports (unchanged from starter) |
| 3 | Markdown | "Load the Dataset" with note on augmentations |
| 4 | Code | Transforms + datasets + dataloaders |
| 5 | Markdown | "Explore the Dataset" |
| 6 | Code | `show5()` helper (copied from starter, uses normalized images — looks washed out but is expected) + shape print (`len(trainset)`, tensor shape) |
| 7 | Markdown | "Build the Model" with architecture rationale |
| 8 | Code | `SimpleCNN` class |
| 9 | Markdown | "Loss & Optimizer" |
| 10 | Code | Loss, optimizer, device setup |
| 11 | Markdown | "Training" with note on loss tracking |
| 12 | Code | Training loop (20 epochs) |
| 13 | Markdown | "Loss Curve" |
| 14 | Code | matplotlib loss plot |
| 15 | Markdown | "Evaluation" |
| 16 | Code | Test accuracy computation |
| 17 | Markdown | "Save the Model" |
| 18 | Code | `torch.save()` |
| 19 | Markdown | "Build vs. Buy Recommendation" (≥3 sentences) |

## Model Architecture — SimpleCNN

```
Input: [B, 3, 32, 32]

Conv(3→32, 3×3, pad=1) → BatchNorm2d(32) → ReLU → MaxPool(2×2)  → [B, 32, 16, 16]
Conv(32→64, 3×3, pad=1) → BatchNorm2d(64) → ReLU → MaxPool(2×2) → [B, 64, 8, 8]
Conv(64→128, 3×3, pad=1) → BatchNorm2d(128) → ReLU → MaxPool(2×2) → [B, 128, 4, 4]

Flatten → [B, 2048]
Linear(2048 → 256) → ReLU → Dropout(0.3)
Linear(256 → 10)   ← raw logits, no softmax
```

Loss: `nn.CrossEntropyLoss()` (expects raw logits — no softmax in forward).

BatchNorm is not required by the spec but stabilises CPU training and is worth a student note.

## Data Pipeline

**Train transforms (in order):**
1. `RandomHorizontalFlip()`
2. `RandomCrop(32, padding=4)`
3. `ToTensor()`
4. `Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))`

**Test transforms:**
1. `ToTensor()`
2. Same `Normalize`

**DataLoaders:**
- `batch_size=64`
- `shuffle=True` for train, `False` for test
- `num_workers=0` (macOS fork safety — `num_workers=2` can deadlock locally)

Data root: `./data`, `download=True`.

## Training Configuration

| Setting | Value | Reason |
|---------|-------|--------|
| Optimizer | Adam, lr=1e-3 | Robust default, good convergence without tuning |
| Scheduler | StepLR(step_size=7, gamma=0.1) | Drops lr at epoch 7 and 14 to refine |
| Epochs | 20 | Conservative for CPU; enough for >60% accuracy |
| Seeds | `torch.manual_seed(42)`, `np.random.seed(42)` | Reproducibility |
| Device | `cuda` if available, else `cpu` | Auto-detects GPU |

## Evaluation

- `model.eval()` + `torch.no_grad()` over test DataLoader
- Accuracy = correct predictions / total samples
- Must be ≥45%; expected ~68–72% with BatchNorm + LR schedule

## Outputs

- Loss curve plot (per-epoch average loss vs. epoch number)
- Printed test accuracy
- Saved weights: `checkpoints/model.pth` (create dir with `os.makedirs('checkpoints', exist_ok=True)` before saving)

## Student Voice Guidelines

- Markdown cells: first-person observations ("I noticed...", "This tripped me up at first...")
- Inline comments: only where the WHY is non-obvious (e.g., why `num_workers=0`, why no softmax in forward)
- No comment blocks, no over-explanation of obvious PyTorch API calls
- Build-vs-buy recommendation written as a student reflecting on the result

## Acceptance Checklist (from rubric)

- [ ] transforms list with ToTensor() present
- [ ] At least one augmentation in train transforms
- [ ] DataLoader for both train and test
- [ ] Shape/size of training data printed
- [ ] `plt.imshow()` used on a sample image
- [ ] Model class with forward method outputting 10-class logits
- [ ] CrossEntropyLoss used
- [ ] Optimizer from torch.optim
- [ ] Training loop feeds data via DataLoader and computes batch loss
- [ ] Test accuracy ≥ 45%
- [ ] Per-epoch average loss recorded and plotted
- [ ] Test DataLoader used for predictions vs. true labels
- [ ] ≥3-sentence build-vs-buy recommendation
- [ ] torch.save() called on trained weights
- [ ] Notebook runs top-to-bottom without errors
