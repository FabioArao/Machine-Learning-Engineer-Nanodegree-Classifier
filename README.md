# CIFAR-10 Image Classifier

A convolutional neural network built from scratch to classify images from the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset into 10 categories. This project is part of the Udacity Machine Learning Engineer Nanodegree.

## Classes

`plane` · `car` · `bird` · `cat` · `deer` · `dog` · `frog` · `horse` · `ship` · `truck`

## Model Architecture

A three-block CNN with batch normalisation:

```
Conv(3→32, 3×3) → BatchNorm → ReLU → MaxPool    # 32×32 → 16×16
Conv(32→64, 3×3) → BatchNorm → ReLU → MaxPool   # 16×16 → 8×8
Conv(64→128, 3×3) → BatchNorm → ReLU → MaxPool  # 8×8 → 4×4
Flatten → FC(2048→256) → ReLU → Dropout(0.3) → FC(256→10)
```

## Training

| Setting | Value |
|---------|-------|
| Loss | CrossEntropyLoss |
| Optimizer | Adam (lr=1e-3) |
| Scheduler | StepLR (step 7, γ=0.1) |
| Epochs | 20 |
| Batch size | 64 |

## Results

| Model | Test Accuracy |
|-------|--------------|
| Detectocorp baseline | 70% |
| This model | TBD (run notebook to evaluate) |

## Getting Started

### Requirements

```bash
pip install torch torchvision matplotlib numpy jupyter
```

### Run

```bash
jupyter notebook CIFAR10_Image_Classifier.ipynb
```

Select **Kernel → Restart & Run All**. CIFAR-10 will be downloaded automatically to `./data/` on first run (~170 MB). Training takes roughly 20–40 minutes on CPU.

Trained weights are saved to `checkpoints/model.pth`.

## Files

| File | Description |
|------|-------------|
| `CIFAR10_Image_Classifier.ipynb` | Main notebook — full implementation |
| `CIFAR-10_Image_Classifier-STARTER.ipynb` | Original Udacity starter template |
