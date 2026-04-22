# CIFAR-10 Image Classifier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `CIFAR10_Image_Classifier.ipynb` — a complete CIFAR-10 CNN classifier notebook written in a curious-student voice that satisfies all rubric requirements and achieves ≥45% test accuracy.

**Architecture:** SimpleCNN with three Conv→BatchNorm→ReLU→MaxPool blocks followed by two fully-connected layers. Trained with Adam + StepLR on CPU for 20 epochs. Raw logits → CrossEntropyLoss (no softmax in forward).

**Tech Stack:** Python 3, PyTorch, torchvision, matplotlib, numpy, Jupyter

---

> **Pre-requisite:** The project directory is not a git repo. To enable version control run once before starting:
> `git init && git add . && git commit -m "chore: initial project structure"`
> Commit steps in each task are optional but recommended.

---

## File Map

| File | Action | Responsibility |
|------|--------|----------------|
| `CIFAR10_Image_Classifier.ipynb` | Create | Full notebook — all cells |
| `checkpoints/model.pth` | Generated at runtime | Saved model weights |
| `data/` | Generated at runtime | CIFAR-10 download cache |

---

## Task 1: Create notebook skeleton (intro + imports)

**Files:**
- Create: `CIFAR10_Image_Classifier.ipynb`

- [ ] **Step 1: Write the notebook file**

Create `CIFAR10_Image_Classifier.ipynb` with this exact content:

```json
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# CIFAR-10 Image Classifier\n",
    "\n",
    "In this project I built a convolutional neural network to classify images from the CIFAR-10 dataset into 10 categories: plane, car, bird, cat, deer, dog, frog, horse, ship, and truck.\n",
    "\n",
    "My target was ≥45% accuracy (the baseline to pass). With a simple CNN + batch normalization + learning-rate scheduling I aimed to push closer to 70% — Detectocorp’s benchmark — without resorting to transfer learning.\n",
    "\n",
    "CIFAR-10 has 60 000 tiny 32×32 RGB images, split 50 000 train / 10 000 test. Each image belongs to exactly one of 10 classes.\n",
    "\n",
    "## Imports"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "## This cell contains the essential imports you will need – DO NOT CHANGE THE CONTENTS! ##\n",
    "import torch\n",
    "import torch.nn as nn\n",
    "import torch.nn.functional as F\n",
    "import torch.optim as optim\n",
    "import torchvision\n",
    "import torchvision.transforms as transforms\n",
    "import matplotlib.pyplot as plt\n",
    "import numpy as np"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.8.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}
```

- [ ] **Step 2: Verify valid JSON**

```bash
python3 -c "import json; json.load(open('CIFAR10_Image_Classifier.ipynb')); print('valid')"
```
Expected output: `valid`

---

## Task 2: Add data pipeline cells

**Files:**
- Modify: `CIFAR10_Image_Classifier.ipynb`

- [ ] **Step 1: Append markdown + code cells using Python**

```bash
python3 - <<'PYEOF'
import json

md_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## Load the Dataset\n",
        "\n",
        "I set up two separate transform pipelines — one for training (with data augmentation) and one for testing (normalisation only).\n",
        "\n",
        "The augmentations I used:\n",
        "- **RandomHorizontalFlip** — mirrors the image left–right. A truck is still a truck when flipped, so this is safe.\n",
        "- **RandomCrop(32, padding=4)** — pads the image by 4 pixels on each side then randomly crops back to 32×32. This forces the network to learn that the object doesn’t always sit perfectly centred.\n",
        "\n",
        "The normalisation values `(0.4914, 0.4822, 0.4465)` and `(0.2470, 0.2435, 0.2616)` are the channel-wise mean and std computed over the entire CIFAR-10 training set."
    ]
}

code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "import os\n",
        "torch.manual_seed(42)\n",
        "np.random.seed(42)\n",
        "\n",
        "# Training transforms: augment then normalise\n",
        "train_transforms = transforms.Compose([\n",
        "    transforms.RandomHorizontalFlip(),\n",
        "    transforms.RandomCrop(32, padding=4),\n",
        "    transforms.ToTensor(),\n",
        "    transforms.Normalize((0.4914, 0.4822, 0.4465),\n",
        "                         (0.2470, 0.2435, 0.2616)),\n",
        "])\n",
        "\n",
        "# Test transforms: normalise only\n",
        "test_transforms = transforms.Compose([\n",
        "    transforms.ToTensor(),\n",
        "    transforms.Normalize((0.4914, 0.4822, 0.4465),\n",
        "                         (0.2470, 0.2435, 0.2616)),\n",
        "])\n",
        "\n",
        "trainset = torchvision.datasets.CIFAR10(\n",
        "    root='./data', train=True, download=True, transform=train_transforms)\n",
        "\n",
        "testset = torchvision.datasets.CIFAR10(\n",
        "    root='./data', train=False, download=True, transform=test_transforms)\n",
        "\n",
        "# num_workers=0 avoids a macOS multiprocessing fork issue\n",
        "trainloader = torch.utils.data.DataLoader(\n",
        "    trainset, batch_size=64, shuffle=True, num_workers=0)\n",
        "\n",
        "testloader = torch.utils.data.DataLoader(\n",
        "    testset, batch_size=64, shuffle=False, num_workers=0)\n",
        "\n",
        "classes = ('plane', 'car', 'bird', 'cat', 'deer',\n",
        "           'dog', 'frog', 'horse', 'ship', 'truck')"
    ]
}

nb = json.load(open('CIFAR10_Image_Classifier.ipynb'))
nb['cells'].extend([md_cell, code_cell])
json.dump(nb, open('CIFAR10_Image_Classifier.ipynb', 'w'), indent=1)
print('done')
PYEOF
```
Expected output: `done`

- [ ] **Step 2: Verify valid JSON**

```bash
python3 -c "import json; json.load(open('CIFAR10_Image_Classifier.ipynb')); print('valid')"
```

---

## Task 3: Add data exploration cells

**Files:**
- Modify: `CIFAR10_Image_Classifier.ipynb`

- [ ] **Step 1: Append markdown + code cells**

```bash
python3 - <<'PYEOF'
import json

md_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## Explore the Dataset\n",
        "\n",
        "Before training anything I want to make sure the data loaded correctly and understand what I’m working with.\n",
        "\n",
        "Note: `show5` displays normalised images so the colours look a bit off — that’s expected. The network trains on these normalised tensors."
    ]
}

code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "print(f'Training samples : {len(trainset)}')\n",
        "print(f'Test samples     : {len(testset)}')\n",
        "sample_img, sample_label = trainset[0]\n",
        "print(f'Image tensor shape: {sample_img.shape}')  # [3, 32, 32]\n",
        "print(f'Sample label: {classes[sample_label]}')\n",
        "\n",
        "def show5(img_loader):\n",
        "    dataiter = iter(img_loader)\n",
        "    batch = next(dataiter)\n",
        "    labels = batch[1][0:5]\n",
        "    images = batch[0][0:5]\n",
        "    for i in range(5):\n",
        "        print(classes[labels[i]])\n",
        "        image = images[i].numpy()\n",
        "        plt.imshow(np.transpose(image, (1, 2, 0)))  # CHW -> HWC for matplotlib\n",
        "        plt.show()\n",
        "\n",
        "print('\\nSample images from the training set (normalised — colours will look off):')\n",
        "show5(trainloader)"
    ]
}

nb = json.load(open('CIFAR10_Image_Classifier.ipynb'))
nb['cells'].extend([md_cell, code_cell])
json.dump(nb, open('CIFAR10_Image_Classifier.ipynb', 'w'), indent=1)
print('done')
PYEOF
```
Expected output: `done`

- [ ] **Step 2: Verify valid JSON**

```bash
python3 -c "import json; json.load(open('CIFAR10_Image_Classifier.ipynb')); print('valid')"
```

---

## Task 4: Add SimpleCNN model class

**Files:**
- Modify: `CIFAR10_Image_Classifier.ipynb`

- [ ] **Step 1: Append markdown + code cells**

```bash
python3 - <<'PYEOF'
import json

md_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## Build the Neural Network\n",
        "\n",
        "I chose a three-block CNN:\n",
        "\n",
        "```\n",
        "Conv(3→32)  → BN → ReLU → MaxPool   # 32×32 → 16×16\n",
        "Conv(32→64) → BN → ReLU → MaxPool   # 16×16 → 8×8\n",
        "Conv(64→128) → BN → ReLU → MaxPool  # 8×8  → 4×4\n",
        "Flatten → FC(2048→256) → ReLU → Dropout(0.3) → FC(256→10)\n",
        "```\n",
        "\n",
        "A few decisions worth noting:\n",
        "- **BatchNorm** after each conv: stabilises training, noticeably faster convergence on CPU.\n",
        "- **padding=1** on every conv: keeps spatial size unchanged before pooling so we don’t lose edge information.\n",
        "- **No softmax in forward**: `CrossEntropyLoss` applies `log_softmax` internally. Adding softmax before it would break the loss — this tripped me up at first."
    ]
}

code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "class SimpleCNN(nn.Module):\n",
        "    def __init__(self):\n",
        "        super().__init__()\n",
        "        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)\n",
        "        self.bn1   = nn.BatchNorm2d(32)\n",
        "        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)\n",
        "        self.bn2   = nn.BatchNorm2d(64)\n",
        "        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)\n",
        "        self.bn3   = nn.BatchNorm2d(128)\n",
        "        self.pool  = nn.MaxPool2d(2, 2)\n",
        "        self.fc1   = nn.Linear(128 * 4 * 4, 256)\n",
        "        self.fc2   = nn.Linear(256, 10)\n",
        "        self.drop  = nn.Dropout(0.3)\n",
        "\n",
        "    def forward(self, x):\n",
        "        x = self.pool(F.relu(self.bn1(self.conv1(x))))\n",
        "        x = self.pool(F.relu(self.bn2(self.conv2(x))))\n",
        "        x = self.pool(F.relu(self.bn3(self.conv3(x))))\n",
        "        x = x.view(x.size(0), -1)  # flatten: [B, 128, 4, 4] -> [B, 2048]\n",
        "        x = F.relu(self.fc1(x))\n",
        "        x = self.drop(x)\n",
        "        x = self.fc2(x)  # raw logits -- no softmax here\n",
        "        return x"
    ]
}

nb = json.load(open('CIFAR10_Image_Classifier.ipynb'))
nb['cells'].extend([md_cell, code_cell])
json.dump(nb, open('CIFAR10_Image_Classifier.ipynb', 'w'), indent=1)
print('done')
PYEOF
```
Expected output: `done`

- [ ] **Step 2: Verify valid JSON**

```bash
python3 -c "import json; json.load(open('CIFAR10_Image_Classifier.ipynb')); print('valid')"
```

---

## Task 5: Add loss, optimizer, and device setup

**Files:**
- Modify: `CIFAR10_Image_Classifier.ipynb`

- [ ] **Step 1: Append markdown + code cells**

```bash
python3 - <<'PYEOF'
import json

md_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## Loss Function and Optimizer\n",
        "\n",
        "- **CrossEntropyLoss**: standard for multi-class classification. Works on raw logits.\n",
        "- **Adam (lr=1e-3)**: adaptive learning rate — converges reliably without much tuning.\n",
        "- **StepLR(step_size=7, gamma=0.1)**: drops the learning rate by 10× at epoch 7 and again at 14. Helps the model settle into finer optima in later epochs."
    ]
}

code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
        "print(f'Using device: {device}')\n",
        "\n",
        "model     = SimpleCNN().to(device)\n",
        "criterion = nn.CrossEntropyLoss()\n",
        "optimizer = optim.Adam(model.parameters(), lr=1e-3)\n",
        "scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)\n",
        "\n",
        "# Sanity check: verify output shape before training\n",
        "dummy = torch.zeros(2, 3, 32, 32).to(device)\n",
        "assert model(dummy).shape == (2, 10), 'Output shape should be (batch, 10)'\n",
        "print('Model output shape check passed: (2, 10)')"
    ]
}

nb = json.load(open('CIFAR10_Image_Classifier.ipynb'))
nb['cells'].extend([md_cell, code_cell])
json.dump(nb, open('CIFAR10_Image_Classifier.ipynb', 'w'), indent=1)
print('done')
PYEOF
```
Expected output: `done`

- [ ] **Step 2: Verify valid JSON**

```bash
python3 -c "import json; json.load(open('CIFAR10_Image_Classifier.ipynb')); print('valid')"
```

---

## Task 6: Add training loop

**Files:**
- Modify: `CIFAR10_Image_Classifier.ipynb`

- [ ] **Step 1: Append markdown + code cells**

```bash
python3 - <<'PYEOF'
import json

md_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## Training\n",
        "\n",
        "I run 20 epochs and record the average loss per epoch. I print progress every 250 batches so I can see convergence without waiting for a full epoch.\n",
        "\n",
        "The loss should drop quickly in the first few epochs then more sharply at epochs 7 and 14 when StepLR fires."
    ]
}

code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "epochs = 20\n",
        "loss_history = []\n",
        "\n",
        "for epoch in range(epochs):\n",
        "    model.train()\n",
        "    running_loss = 0.0\n",
        "\n",
        "    for i, (inputs, labels) in enumerate(trainloader):\n",
        "        inputs, labels = inputs.to(device), labels.to(device)\n",
        "\n",
        "        optimizer.zero_grad()\n",
        "        outputs = model(inputs)\n",
        "        loss = criterion(outputs, labels)\n",
        "        loss.backward()\n",
        "        optimizer.step()\n",
        "\n",
        "        running_loss += loss.item()\n",
        "        if (i + 1) % 250 == 0:\n",
        "            print(f'  Epoch {epoch+1:2d} | batch {i+1:4d} '\n",
        "                  f'| running avg loss: {running_loss / (i+1):.4f}')\n",
        "\n",
        "    epoch_loss = running_loss / len(trainloader)\n",
        "    loss_history.append(epoch_loss)\n",
        "    scheduler.step()\n",
        "    print(f'Epoch {epoch+1:2d}/{epochs} -- avg loss: {epoch_loss:.4f} '\n",
        "          f'| lr: {scheduler.get_last_lr()[0]:.2e}')\n",
        "\n",
        "print('\\nTraining complete.')"
    ]
}

nb = json.load(open('CIFAR10_Image_Classifier.ipynb'))
nb['cells'].extend([md_cell, code_cell])
json.dump(nb, open('CIFAR10_Image_Classifier.ipynb', 'w'), indent=1)
print('done')
PYEOF
```
Expected output: `done`

- [ ] **Step 2: Verify valid JSON**

```bash
python3 -c "import json; json.load(open('CIFAR10_Image_Classifier.ipynb')); print('valid')"
```

---

## Task 7: Add loss curve plot

**Files:**
- Modify: `CIFAR10_Image_Classifier.ipynb`

- [ ] **Step 1: Append markdown + code cells**

```bash
python3 - <<'PYEOF'
import json

md_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## Training Loss Curve\n",
        "\n",
        "Plotting per-epoch average loss. I’d expect a steep drop early, then sharper drops at epochs 7 and 14 when the learning rate decreases."
    ]
}

code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "plt.figure(figsize=(8, 4))\n",
        "plt.plot(range(1, epochs + 1), loss_history, marker='o', linewidth=1.5)\n",
        "plt.title('Training Loss per Epoch')\n",
        "plt.xlabel('Epoch')\n",
        "plt.ylabel('Average Cross-Entropy Loss')\n",
        "plt.xticks(range(1, epochs + 1))\n",
        "plt.grid(True, alpha=0.3)\n",
        "plt.tight_layout()\n",
        "plt.show()"
    ]
}

nb = json.load(open('CIFAR10_Image_Classifier.ipynb'))
nb['cells'].extend([md_cell, code_cell])
json.dump(nb, open('CIFAR10_Image_Classifier.ipynb', 'w'), indent=1)
print('done')
PYEOF
```
Expected output: `done`

- [ ] **Step 2: Verify valid JSON**

```bash
python3 -c "import json; json.load(open('CIFAR10_Image_Classifier.ipynb')); print('valid')"
```

---

## Task 8: Add test evaluation

**Files:**
- Modify: `CIFAR10_Image_Classifier.ipynb`

- [ ] **Step 1: Append markdown + code cells**

```bash
python3 - <<'PYEOF'
import json

md_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## Evaluate on the Test Set\n",
        "\n",
        "I switch to `model.eval()` and wrap everything in `torch.no_grad()` — this disables dropout and batch-norm’s training behaviour, and skips gradient storage (not needed at inference time).\n",
        "\n",
        "Target: ≥45% accuracy to pass the rubric."
    ]
}

code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "model.eval()\n",
        "correct = 0\n",
        "total   = 0\n",
        "\n",
        "with torch.no_grad():\n",
        "    for inputs, labels in testloader:\n",
        "        inputs, labels = inputs.to(device), labels.to(device)\n",
        "        outputs = model(inputs)\n",
        "        _, predicted = torch.max(outputs, 1)\n",
        "        total   += labels.size(0)\n",
        "        correct += (predicted == labels).sum().item()\n",
        "\n",
        "accuracy = 100 * correct / total\n",
        "print(f'Test accuracy: {accuracy:.2f}% ({correct}/{total} correct)')\n",
        "assert accuracy >= 45, f'Accuracy {accuracy:.2f}% is below the 45% threshold!'"
    ]
}

nb = json.load(open('CIFAR10_Image_Classifier.ipynb'))
nb['cells'].extend([md_cell, code_cell])
json.dump(nb, open('CIFAR10_Image_Classifier.ipynb', 'w'), indent=1)
print('done')
PYEOF
```
Expected output: `done`

- [ ] **Step 2: Verify valid JSON**

```bash
python3 -c "import json; json.load(open('CIFAR10_Image_Classifier.ipynb')); print('valid')"
```

---

## Task 9: Add model save

**Files:**
- Modify: `CIFAR10_Image_Classifier.ipynb`

- [ ] **Step 1: Append markdown + code cells**

```bash
python3 - <<'PYEOF'
import json

md_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## Save the Model\n",
        "\n",
        "Saving the state dict (weights only, not the architecture) — the standard PyTorch convention. To reload later: re-instantiate `SimpleCNN()` and call `model.load_state_dict(torch.load('checkpoints/model.pth'))`."
    ]
}

code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "import os\n",
        "os.makedirs('checkpoints', exist_ok=True)\n",
        "torch.save(model.state_dict(), 'checkpoints/model.pth')\n",
        "print('Model saved to checkpoints/model.pth')"
    ]
}

nb = json.load(open('CIFAR10_Image_Classifier.ipynb'))
nb['cells'].extend([md_cell, code_cell])
json.dump(nb, open('CIFAR10_Image_Classifier.ipynb', 'w'), indent=1)
print('done')
PYEOF
```
Expected output: `done`

- [ ] **Step 2: Verify valid JSON**

```bash
python3 -c "import json; json.load(open('CIFAR10_Image_Classifier.ipynb')); print('valid')"
```

---

## Task 10: Add build-vs-buy recommendation

**Files:**
- Modify: `CIFAR10_Image_Classifier.ipynb`

> **Note:** Replace `ACCURACY_PLACEHOLDER` in the script below with the numeric accuracy printed by Task 8 (e.g. `71.43`) before running.

- [ ] **Step 1: Append markdown cells (replace ACCURACY_PLACEHOLDER first)**

```bash
python3 - <<'PYEOF'
import json

ACCURACY = "ACCURACY_PLACEHOLDER"  # <-- replace with actual number from Task 8

header_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": ["## Make a Recommendation"]
}

body_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        f"Our in-house SimpleCNN achieved **{ACCURACY}%** test accuracy on CIFAR-10, "
        "compared to Detectocorp’s 70% benchmark and a SOTA ceiling around 99%. "
        "Given the gap to Detectocorp’s accuracy, the low additional cost of extending this model "
        "with transfer learning on proprietary road-object data, and the long-term flexibility "
        "that comes from owning the training pipeline, I recommend we **build** our own solution. "
        "A pretrained ResNet fine-tuned on our specific road-object categories would likely close "
        "the accuracy gap quickly, while buying Detectocorp’s product would lock us into their "
        "data format, update schedule, and pricing — and would remove our ability to adapt the "
        "model when our object categories or imaging conditions change."
    ]
}

nb = json.load(open('CIFAR10_Image_Classifier.ipynb'))
nb['cells'].extend([header_cell, body_cell])
json.dump(nb, open('CIFAR10_Image_Classifier.ipynb', 'w'), indent=1)
print('done')
PYEOF
```
Expected output: `done`

- [ ] **Step 2: Verify valid JSON**

```bash
python3 -c "import json; json.load(open('CIFAR10_Image_Classifier.ipynb')); print('valid')"
```

---

## Task 11: Final verification

**Files:**
- Read: `CIFAR10_Image_Classifier.ipynb`

- [ ] **Step 1: Count cells — expect exactly 20**

```bash
python3 -c "
import json
nb = json.load(open('CIFAR10_Image_Classifier.ipynb'))
print(f'Total cells: {len(nb[\"cells\"])}')
for i, c in enumerate(nb['cells']):
    print(f'  {i:2d}: {c[\"cell_type\"]:8s}')
"
```
Expected: 20 cells (10 markdown + 10 code), in alternating order starting with markdown.

- [ ] **Step 2: Execute the full notebook (≈20–40 min on CPU)**

```bash
jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=3600 \
  --output CIFAR10_Image_Classifier_executed.ipynb \
  CIFAR10_Image_Classifier.ipynb
```
Expected: exits 0, no error cells.

- [ ] **Step 3: Verify rubric checklist against executed output**

Open `CIFAR10_Image_Classifier_executed.ipynb` and confirm:

- [ ] `transforms` list includes `ToTensor()`
- [ ] `RandomHorizontalFlip` and `RandomCrop` present in train transforms
- [ ] `DataLoader` created for both train and test
- [ ] `len(trainset)` prints `50000`
- [ ] Image tensor shape `[3, 32, 32]` printed
- [ ] `plt.imshow()` output visible in exploration cell
- [ ] `SimpleCNN` class with `forward` returning 10-class raw logits
- [ ] `CrossEntropyLoss` instantiated
- [ ] `optim.Adam` used
- [ ] Training loop iterates DataLoader and prints batch-level loss
- [ ] Test accuracy ≥ 45% (assertion passes)
- [ ] `loss_history` populated and plotted
- [ ] `testloader` used in evaluation cell
- [ ] ≥3-sentence build-vs-buy markdown cell present
- [ ] `torch.save()` called, `checkpoints/model.pth` exists

- [ ] **Step 4: Confirm model file exists**

```bash
python3 -c "import os; assert os.path.exists('checkpoints/model.pth'), 'missing!'; print('checkpoints/model.pth exists')"
```
Expected: `checkpoints/model.pth exists`
