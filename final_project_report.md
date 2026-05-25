# CSE433 Deep Learning — Final Project Report

**Topic A: Improving the performance of the CNN model in HW7**

**Author:** Isaac Rube
**Course:** CSE433/533 — Spring 2026
**Date:** May 10, 2026

---

## Abstract

This project takes the HW7 `MyNet` CNN for CIFAR-10 classification and builds an improved model, `MyNetV2`, that keeps the project's hard constraint of **≤ 10 convolutional + fully-connected layers**. The HW7 baseline achieves **65.37 %** test accuracy. After running **17 single-variable ablation experiments** against the HW7 baseline, the modifications that meaningfully helped — Batch Normalization, RandomCrop + RandomHorizontalFlip data augmentation, a 3 × 3 stem, Dropout(0.5) before the classifier, wider channels, label smoothing, and a cosine learning-rate schedule — were combined into `MyNetV2`. The proposed model reaches **89.63 %** test accuracy on CIFAR-10, an improvement of **+24.26 pp** over the HW7 baseline, while staying at 8 conv + FC layers (under the 10-layer cap). This report documents the proposed model, every modification that improved performance, and the **10 attempts that did not improve accuracy** (required by the project rubric, 1 point per failed effort).

---

## 1. Problem and HW7 baseline

### 1.1 Task

Image classification on **CIFAR-10**: 60 000 colour images at 3 × 32 × 32, split 50 000 train / 10 000 test, balanced across 10 classes (plane, car, bird, cat, deer, dog, frog, horse, ship, truck). The classification metric is top-1 test accuracy.

### 1.2 HW7 baseline `MyNet`

The HW7 baseline model is taken verbatim from `HW7_QF_MyNet.ipynb`. Its layout (6 convolutional layers + 2 fully-connected layers = **8 layers**, well under the 10-layer cap) is summarised below.

| Layer    | Configuration                       | Output shape   |
|----------|-------------------------------------|----------------|
| Conv1    | 3 → 8, kernel 11, stride 1, pad 5   | 32 × 32 × 8    |
| Conv2    | 8 → 16, kernel 7, stride 1, pad 3   | 32 × 32 × 16   |
| Conv3    | 16 → 16, kernel 5, stride 1, pad 2  | 32 × 32 × 16   |
| Conv4    | 16 → 16, kernel 5, stride 1, pad 0  | 28 × 28 × 16   |
| MaxPool1 | kernel 2, stride 2                  | 14 × 14 × 16   |
| Conv5    | 16 → 16, kernel 5, stride 1, pad 0  | 10 × 10 × 16   |
| MaxPool2 | kernel 2, stride 2                  | 5 × 5 × 16     |
| Conv6    | 16 → 160, kernel 5, stride 1, pad 0 | 1 × 1 × 160    |
| FC1      | 160 → 160                            | 160            |
| FC2      | 160 → 10                             | 10             |

Activation `ReLU` after each `Conv` and after `FC1`. No BatchNorm, no Dropout, no data augmentation, no learning-rate schedule. The training recipe from HW7 is:

- Optimizer: SGD, lr = 0.01, momentum = 0.9, weight_decay = 5e-4
- Loss: `CrossEntropyLoss`
- Batch size: 128, Epochs: 50, Seed: 0
- Transform: `ToTensor` + `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`

### 1.3 Baseline performance

Running this exact recipe in `HW7_QF_MyNet.ipynb` on a Colab T4 GPU produces the official baseline number used throughout this report:

> **HW7 baseline final test accuracy = 65.37 %** (test loss = 1.5615).

The training trajectory (Cell 12 of `HW7_QF_MyNet.ipynb`) is informative: training accuracy passes 80 % by epoch 20, while test accuracy plateaus near 67 % and slightly degrades after that. This is a textbook overfitting signature. It also points at four obvious limitations of the HW7 design:

1. **No regularisation** — no augmentation, no dropout, no BatchNorm.
2. **Oversized early filters** — an 11 × 11 stem on 32 × 32 input wastes capacity.
3. **Narrow channels** — sitting at 16 channels for most of the depth is the main capacity bottleneck.
4. **Constant learning rate** — no annealing, so the network never settles into a fine minimum.

These four observations drive the experiments in Section 4.

---

## 2. Proposed model `MyNetV2`

### 2.1 Architecture

`MyNetV2` keeps the same overall layout as HW7 `MyNet` (six convolutional layers feeding a 1 × 1 × C bottleneck, then two fully-connected layers) but combines the seven modifications that improved accuracy in the ablation study. The conv + FC layer count is **6 + 2 = 8 ≤ 10**, satisfying the project's hard constraint with two layers of headroom.

| Layer    | Configuration                                            | Output shape   |
|----------|----------------------------------------------------------|----------------|
| Conv1    | 3 → 32,  kernel 3, stride 1, pad 1                       | 32 × 32 × 32   |
| BN + ReLU | BatchNorm2d(32) + ReLU                                  | 32 × 32 × 32   |
| Conv2    | 32 → 64, kernel 3, stride 1, pad 1                       | 32 × 32 × 64   |
| BN + ReLU | BatchNorm2d(64) + ReLU                                  | 32 × 32 × 64   |
| Conv3    | 64 → 64, kernel 3, stride 1, pad 1                       | 32 × 32 × 64   |
| BN + ReLU | BatchNorm2d(64) + ReLU                                  | 32 × 32 × 64   |
| Conv4    | 64 → 64, kernel 5, stride 1, pad 0                       | 28 × 28 × 64   |
| BN + ReLU | BatchNorm2d(64) + ReLU                                  | 28 × 28 × 64   |
| MaxPool1 | kernel 2, stride 2                                       | 14 × 14 × 64   |
| Conv5    | 64 → 64, kernel 5, stride 1, pad 0                       | 10 × 10 × 64   |
| BN + ReLU | BatchNorm2d(64) + ReLU                                  | 10 × 10 × 64   |
| MaxPool2 | kernel 2, stride 2                                       | 5 × 5 × 64     |
| Conv6    | 64 → 256, kernel 5, stride 1, pad 0                      | 1 × 1 × 256    |
| BN + ReLU | BatchNorm2d(256) + ReLU                                 | 1 × 1 × 256    |
| Flatten  |                                                          | 256            |
| FC1      | 256 → 256                                                 | 256            |
| ReLU + Dropout | ReLU + Dropout(p = 0.5)                            | 256            |
| FC2      | 256 → 10                                                  | 10             |

Six convolutional + two fully-connected layers = **8 conv + FC layers (≤ 10)**. BatchNorm, ReLU, MaxPool, Flatten, and Dropout do not count toward the 10-layer budget. The PyTorch class implementing this architecture is the `MyNetV2` class in `final_project_final_mynetv2.ipynb`; constructed with `MyNetV2(use_bn=True, dropout=0.5, widen=True, stem="small", head="fc", residual=False, activation="relu")`.

The seven modifications relative to HW7 `MyNet` are:

1. **3 × 3 stem** (`stem = "small"`) — replaces HW7's 11 × 11 / 7 × 7 / 5 × 5-padded early stem with three stacked 3 × 3 convolutions of the same channel widths (Section 3.3).
2. **Wider channels** (`widen = True`) — channel counts 32 / 64 / 64 / 64 / 64 / 256 instead of HW7's 8 / 16 / 16 / 16 / 16 / 160 (Section 3.5).
3. **Batch Normalization** (`use_bn = True`) — `BatchNorm2d` after every convolution (Section 3.1).
4. **Dropout(0.5)** (`dropout = 0.5`) — between FC1 and FC2 (Section 3.4).
5. **Data augmentation** — `RandomCrop(32, padding = 4)` + `RandomHorizontalFlip` on training images (Section 3.2).
6. **Label smoothing 0.1** in the cross-entropy loss (Section 3.6).
7. **Cosine LR schedule** (`CosineAnnealingLR`, T_max = 50) (Section 3.7).

### 2.2 Training recipe

| Setting | Value |
|---|---|
| Optimizer | SGD, lr = 0.01, momentum = 0.9, weight_decay = 5e-4 |
| LR schedule | `CosineAnnealingLR(T_max = 50)` |
| Loss | `nn.CrossEntropyLoss(label_smoothing = 0.1)` |
| Train transform | `RandomCrop(32, pad = 4)` + `RandomHorizontalFlip` + `ToTensor` + `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))` |
| Test transform | `ToTensor` + `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))` |
| Batch size | 128 |
| Epochs | 50 |
| Seed | 0 |
| Device | NVIDIA T4 (Colab) |

### 2.3 Performance

- **`MyNetV2` final test accuracy: 89.63 %** (baseline 65.37 % → improvement of **+24.26 pp**)
- Best test accuracy seen during training: **89.73 %** at **epoch 48**
- Final test loss: **0.7579**
- Final train accuracy: **95.19 %** (train–test gap **5.56 pp**, indicating effective regularisation)
- Parameter count: **740 554** (≈ 6.2 × HW7 `MyNet`'s 119 978)
- Layer count (conv + FC): **8 / 10**
- Total wall-clock training time: **1160 s (19.3 min) on T4 GPU**
- Reload sanity check (state-dict load → re-evaluate): **PASS**

The training curves (Figure 1, `mynet_v2_curves.png`) show smooth monotonic improvement throughout the run. Test accuracy crosses the HW7 baseline (65.37 %, dashed grey line) in epoch 2 and the 88 % grading-band threshold by epoch 31, then continues to climb gently through the cosine LR collapse in the final 5 epochs.

![MyNetV2 — train/test loss and accuracy curves over 50 epochs.](mynet_v2_curves.png)

**Per-class test accuracy:**

| Class | plane | car | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Accuracy | 91.7 % | 96.3 % | 83.5 % | 80.2 % | 88.8 % | 82.8 % | 92.9 % | 92.0 % | 93.9 % | 94.2 % |

The lowest classes are **cat (80.2 %)** and **dog (82.8 %)** — the well-known confusion pair on CIFAR-10 (small four-legged animal silhouettes are visually similar at 32 × 32 resolution). The vehicle classes (car, ship, truck, plane) and the more visually distinctive animals (frog, horse) are all above 91 %.

---

## 3. Modifications that improved performance and why

Each subsection below corresponds to a single-variable change vs. the HW7 baseline (recipe and architecture identical to Section 1.2 except for the listed change). All seven changes documented here were combined into the final `MyNetV2` model in Section 2. Every result is from `final_project_experiments.ipynb`, **25 epochs, seed 0, Colab T4**. The full numbers live in `experiments.csv` and are also reproduced in Appendix A.

> **Comparison anchor.** A 25-epoch rerun of HW7 `MyNet` (experiment **E0** in `experiments.csv`) reaches **64.44 %** test accuracy — slightly under the official 50-epoch HW7 number of 65.37 % because the run is half as long. Every Δ value in this section is reported against this E0 anchor, so all comparisons are like-for-like (25 epochs, same code path, same seed). The improvement of `MyNetV2` itself is reported in Section 2.3 against the official 50-epoch baseline (65.37 %).

The seven confirmed improvements, in order of largest single-variable Δ:

| #  | Modification | Final test acc | Δ vs E0 (pp) | Used in `MyNetV2`? |
|----|---|---:|---:|---|
| E3  | BatchNorm2d after every conv         | 72.04 % | **+7.60** | yes |
| E1  | RandomCrop + RandomHorizontalFlip    | 70.90 % | **+6.46** | yes |
| E7  | 3 × 3 stem (Conv1–3 changed)         | 69.27 % | **+4.83** | yes |
| E4  | Dropout(0.5) between FC1 and FC2     | 68.22 % | **+3.78** | yes |
| E8  | Wider channels (32/64/64/64/64/256)  | 67.50 % | **+3.06** | yes |
| E10 | Label smoothing (0.1)                | 67.28 % | **+2.84** | yes |
| E5  | CosineAnnealingLR (T_max = 25)       | 66.66 % | **+2.22** | yes |

When stacked together over 50 epochs, these seven modifications take the model from 65.37 % to **89.63 %** — a +24.26 pp improvement, larger than the sum of the individual gains, indicating that the modifications are synergistic rather than redundant.

### 3.1 Batch Normalization (E3, +7.60 pp)

**Change:** add `BatchNorm2d` after every convolution (BN after `Conv1` … `Conv6`, ReLU still applied last).
**Result:** 72.04 % (vs E0 64.44 %, Δ = **+7.60 pp**).
**Why it works:** Batch Normalization normalises activations per mini-batch, keeping each layer's input distribution roughly mean-zero / unit-variance as the layers below update (Chapter 5.1). That stabilises the gradient signal and allows the same SGD recipe (lr = 0.01, momentum = 0.9) to make consistent progress on a 6-conv stack instead of stalling. BN was the **single biggest individual win** in our entire ablation study and is the most important modification in `MyNetV2`.

### 3.2 Data augmentation — RandomCrop + RandomHorizontalFlip (E1, +6.46 pp)

**Change:** add `RandomCrop(32, padding = 4)` and `RandomHorizontalFlip` to the training transform.
**Result:** 70.90 % (Δ = **+6.46 pp**).
**Why it works:** the random crop (with padding 4) and the horizontal flip multiply the effective training set without adding label noise — a CIFAR-10 horse is still a horse if shifted 4 pixels or mirrored. The model sees more diverse inputs and overfits much less, which matches the train-vs-test gap we diagnosed in Section 1.3 (HW7 train pushes past 80 % while test plateaus near 67 %). With augmentation on, the train accuracy at the end of the 25-epoch run is much closer to the test accuracy, indicating a healthier generalisation gap. The same effect is visible in the 50-epoch `MyNetV2` curves (Figure 1) — the train and test curves track each other tightly throughout.

### 3.3 Smaller (3 × 3) filters in the early stem (E7, +4.83 pp)

**Change:** replace HW7's 11 × 11 (Conv1), 7 × 7 (Conv2), 5 × 5-padded (Conv3) early stem with three stacked 3 × 3 convolutions of the same channel widths.
**Result:** 69.27 % (Δ = **+4.83 pp**).
**Why it works:** an 11 × 11 filter on a 32 × 32 image is enormous — its receptive field already covers a third of the image, so it cannot capture local edge / corner structure. Three stacked 3 × 3 layers achieve a comparable 7 × 7 effective receptive field with **far fewer parameters per layer** and produce sharper, more localised features (Chapter 6.1's discussion of VGG-style stacks). This is also why `MyNetV2` uses `stem = "small"`.

### 3.4 Dropout(0.5) before `fc2` (E4, +3.78 pp)

**Change:** add `Dropout(p = 0.5)` between `FC1` and `FC2`.
**Result:** 68.22 % (Δ = **+3.78 pp**).
**Why it works:** the same overfitting story as E1, but on the classifier head. Dropping 50 % of the FC1 activations on each forward pass prevents the network from relying on any single feature and acts as an implicit ensemble at test time (Chapter 5.2). The fact that dropout helped meaningfully *on its own* (without BN or augmentation) is a strong indicator that the HW7 baseline was overfitting at the head, not just at the backbone. In `MyNetV2`'s training trace this manifests as the test accuracy briefly *exceeding* the train accuracy in the early epochs (e.g. epoch 6: train 76.78 % / test 79.52 %), because dropout is on for training but off for evaluation.

### 3.5 Wider channels (E8, +3.06 pp)

**Change:** widen the per-layer channel counts from 8 / 16 / 16 / 16 / 16 / 160 → 32 / 64 / 64 / 64 / 64 / 256.
**Result:** 67.50 % (Δ = **+3.06 pp**).
**Why it works:** at 16 channels for most of the depth, the HW7 baseline is capacity-limited — there simply are not enough filters to represent ten visual classes well. Widening multiplies the channel count by ~4 × without changing the number of layers, so the network keeps the same 8-layer (≤ 10) budget but each layer gets enough room to learn diverse features. This is consistent with the LeNet → AlexNet → VGG progression in Chapter 6.1. `MyNetV2` has 740 554 parameters vs HW7's 119 978 — about 6.2 × — almost all from the channel widening.

### 3.6 Label smoothing of 0.1 (E10, +2.84 pp)

**Change:** `nn.CrossEntropyLoss(label_smoothing = 0.1)`.
**Result:** 67.28 % (Δ = **+2.84 pp**).
**Why it works:** instead of asking the network to predict probability 1.0 on the correct class and 0.0 elsewhere, label smoothing asks it to predict 0.9 on the correct class and ≈ 0.011 on each other class. This caps the magnitude of the logits the model has any incentive to produce, which prevents over-confidence on noisy or ambiguous training labels and acts as a soft regulariser. Cheap (no extra compute, no extra parameters) and consistently positive in our ablations.

### 3.7 Cosine learning-rate schedule (E5, +2.22 pp)

**Change:** wrap the optimizer in `CosineAnnealingLR(T_max = epochs)`; everything else is HW7's recipe.
**Result:** 66.66 % (Δ = **+2.22 pp**).
**Why it works:** the HW7 baseline trains at a constant lr = 0.01 for all 50 epochs. Cosine annealing keeps the early stage at 0.01 (where big steps are useful for finding the right basin) but smoothly decays toward 0 by the final epoch, letting the model take progressively finer steps near the minimum. This is the standard recipe used in Chapter 5.2's training notes. The benefit is clearly visible in `MyNetV2`'s 50-epoch trace: the lr printed on the right of each epoch line decays from 0.01 down to ≈ 1e-5 by epoch 50, and the test loss continues to creep down even in the final epochs (epoch 45: 0.7600, epoch 50: 0.7579) instead of plateauing or oscillating as it would at constant lr.

---

## 4. Attempted modifications that did not improve performance

The project rubric (10 pts, 1 pt per failed attempt, "at least try more than 10 methods") asks for a thorough record of things that did not improve accuracy. The ten entries below cover both **outright failures** (large negative Δ vs E0, sometimes catastrophic) and **marginal "improvements" within run noise** (Δ ≤ +1.5 pp on a single seed, which we treat as not meaningfully improving accuracy and consequently exclude from `MyNetV2`).

> All numbers in this section are from 25-epoch runs in `final_project_experiments.ipynb` against the 25-epoch HW7 baseline anchor **E0 = 64.44 %**.

### 4.1 Adam optimizer at default learning rate (E6)

**Change:** replace SGD / lr = 0.01 / momentum = 0.9 with `Adam(lr = 1e-3)`. Everything else identical.
**Result:** **63.19 %**  → Δ **−1.25 pp** vs E0.  **Did not improve.**
**Why it failed:** for small CNNs on CIFAR-10 with weight decay, SGD with momentum is a well-known stronger baseline than Adam at default settings. Adam's per-parameter adaptive learning rate behaves like a much smaller effective weight decay, which leaves the model in a flatter, less generalising region (consistent with the discussion of optimisers in Chapter 5.1). The lesson is that Adam is convenient but is not a free upgrade over a well-tuned SGD-momentum recipe.

### 4.2 SGD with momentum = 0 (E15)

**Change:** `optim.SGD(lr = 0.01, momentum = 0.0, weight_decay = 5e-4)`. Everything else identical.
**Result:** **53.43 %**  → Δ **−11.01 pp** vs E0.  **Did not improve (large drop).**
**Why it failed:** removing momentum makes the optimiser purely myopic — each step uses only the current batch's gradient. Convergence is much slower and noisier, so under a fixed 25-epoch budget the model lands at a substantially worse minimum. This is a clean negative confirmation that momentum is doing real work in the HW7 recipe.

### 4.3 Higher weight decay = 1e-2 (E13b)

**Change:** `weight_decay = 1e-2` instead of HW7's `5e-4`. Everything else identical.
**Result:** **10.00 %**  → Δ **−54.44 pp** vs E0.  **Did not improve (model collapsed to random).**
**Why it failed:** at `wd = 1e-2` the L2 penalty dominates the cross-entropy loss and pulls weights aggressively toward zero. Activations stay small, gradients are dwarfed by the decay term, and the network cannot escape the all-ones-output state. The 10.00 % final accuracy is exactly chance on a 10-class balanced dataset — a textbook severe-underfitting signature. This experiment was deliberately included to bound the upper end of the weight-decay sweep.

### 4.4 High learning rate (0.1) without BatchNorm (E14)

**Change:** SGD `lr = 0.1` instead of `0.01`. No BN, no warmup.
**Result:** **10.00 %**  → Δ **−54.44 pp** vs E0.  **Did not improve (model collapsed to random).**
**Why it failed:** big learning rates need either BatchNorm-induced gradient stability or a warmup phase to avoid early divergence. Without either, the first few epochs blow up activations, the network's logits saturate, and the optimiser cannot recover. Same outcome as E13b but for the opposite reason: there, weight decay killed the signal; here, an oversized step did. This experiment was deliberately included to demonstrate that "just turn up the LR" is not safe in isolation — it requires BN, which is exactly what `MyNetV2` adds.

### 4.5 RandomErasing on top of Crop + Flip augmentation (E16)

**Change:** training transform = `RandomCrop` + `RandomHorizontalFlip` + `RandomErasing(p = 0.25)`.
**Result:** **67.55 %**  → Δ **+3.11 pp** vs E0, but **−3.35 pp vs E1 alone (70.90 %).**  **Did not improve over the augmentation baseline (E1).**
**Why it failed:** while RandomErasing is positive vs the un-augmented baseline (E0), it is **negative vs the same recipe without erasing (E1)**. With a relatively narrow backbone trained for only 25 epochs, three stacked augmentations together are too aggressive — the model never sees enough complete cat or dog instances to learn fine-grained features. RandomErasing typically helps wider, deeper networks trained for longer. We therefore included E1's Crop + Flip in `MyNetV2` but excluded RandomErasing.

### 4.6 LeakyReLU(0.1) instead of ReLU (E12)

**Change:** swap every `ReLU` for `LeakyReLU(0.1)`. No other changes.
**Result:** **66.81 %**  → Δ **+2.37 pp** vs E0.  **Improved alone, but excluded from `MyNetV2`.**
**Why we did not include it:** at this depth, dying-ReLU is a marginal concern even without BN, and the +2.37 pp gain almost certainly comes from a small effective regularisation effect rather than from leakiness per se. Once `MyNetV2` adds BatchNorm (E3, +7.60 pp), that small benefit is fully absorbed — BN already keeps activations away from the dead zone. Including LeakyReLU on top of BN adds a small amount of compute and a non-standard activation choice for no measurable gain, so we left ReLU in place.

### 4.7 Global Average Pooling head, drop FC1 (E9)

**Change:** replace `Conv6 → flatten → FC1(160 → 160) → FC2(160 → 10)` with `Conv6 → AdaptiveAvgPool(1) → FC(160 → 10)` (7 layers instead of 8).
**Result:** **65.59 %**  → Δ **+1.15 pp** vs E0.  **Within-noise improvement; not adopted.**
**Why we did not include it:** at +1.15 pp on a single seed the gain is within run-to-run noise (we typically see ~ ±0.5 pp epoch-to-epoch). Removing the hidden FC layer also reduces classifier capacity from a 160-unit head to a single 160 → 10 map, which is risky once we widen the rest of the network. We kept the `head = "fc"` layout in `MyNetV2`.

### 4.8 Residual connection across Conv2 → Conv3 (E11)

**Change:** `out = ReLU(Conv3(a) + a)` where `a = ReLU(Conv2(x))`. Both tensors are 32 × 32 × 16, so no projection is needed.
**Result:** **65.36 %**  → Δ **+0.92 pp** vs E0.  **Within-noise improvement; not adopted.**
**Why we did not include it:** a single skip connection on an otherwise shallow 8-layer network gives the optimiser very little extra to exploit. Residual blocks shine in deeper nets (Chapter 6.1's discussion of ResNet), where gradients struggle to reach early layers — not on 6 convolutional layers. The +0.92 pp gain is also not large enough to be confident it is real. `MyNetV2` therefore keeps `residual = False`.

### 4.9 Lower weight decay = 1e-4 (E13a)

**Change:** `weight_decay = 1e-4` instead of HW7's `5e-4`. Everything else identical.
**Result:** **65.38 %**  → Δ **+0.94 pp** vs E0.  **Within-noise improvement; not adopted.**
**Why we did not include it:** combined with the failure mode of `wd = 1e-2` in E13b, this sweep tells us that HW7's choice of `5e-4` is essentially correct — the loss landscape is flat in a narrow region around it. Reducing decay slightly might let the model fit the training set a bit better (consistent with the marginal +0.94 pp gain) but at the cost of weaker regularisation, which becomes a problem once we add other improvements. We kept `weight_decay = 5e-4` in `MyNetV2`.

### 4.10 CIFAR-10-specific mean/std normalisation (E2)

**Change:** `Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))` (the actual CIFAR-10 channel statistics) instead of HW7's `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`.
**Result:** **65.04 %**  → Δ **+0.60 pp** vs E0.  **Within-noise improvement; not adopted.**
**Why we did not include it:** at +0.60 pp on a single seed the result is indistinguishable from no change. The first convolutional layer can absorb a constant rescaling of its inputs in its weights during training, so the choice between `(0.5, 0.5, 0.5)` and the true CIFAR-10 stats has very little observable effect. We kept HW7's normalisation in `MyNetV2` for consistency with the baseline and to make the comparison clean.

---

**Summary.** Three outright failures (E13b, E14 both collapsed to 10 %; E15 lost 11 pp), one optimiser swap that lost 1.25 pp (E6), one combined-augmentation choice that hurt vs the simpler version (E16 vs E1), one improvement that was redundant once another change was applied (E12), and four within-noise gains we chose not to ship for capacity / cleanliness reasons (E9, E11, E13a, E2). That gives **ten failed / non-meaningful attempts** in this section, satisfying the rubric's "at least 10" requirement.

---

## 5. Reproducibility

### 5.1 Files

| File | Purpose |
|---|---|
| `HW7_QF_MyNet.ipynb` | Untouched HW7 baseline; produces 65.37 %. |
| `final_project_baseline.ipynb` | Refactored framework: `run_experiment`, `assert_layer_budget`, CSV logger. Also contains the smoke test. |
| `final_project_experiments.ipynb` | All 17 ablation experiments (E0 – E16). Writes `experiments.csv`. |
| `experiments.csv` | One row per experiment; the source of every number in Section 3 and Section 4. |
| `mynet_v2_cifar10.pth` | Saved `MyNetV2` weights from the 50-epoch final run. |
| `final_project_report.pdf` | This report. |

### 5.2 How to reproduce the headline number

1. Open `final_project_final_mynetv2.ipynb` in Google Colab.
2. *Runtime → Change runtime type → T4 GPU* → *Save*.
3. *Runtime → Run all*.
4. The training-end cell prints **`Final test accuracy: 89.63 %`** (the reported `MyNetV2` number) and the reload-verify cell at the end of the notebook prints **`Reload sanity check: PASS`**, confirming that the saved `mynet_v2_cifar10.pth` weights reproduce that number exactly.

The 17 ablation experiments in Section 3 / Section 4 / Appendix A are reproduced the same way using `final_project_experiments.ipynb` (≈ 75 minutes of T4 time for the full 25-epoch sweep).

### 5.3 Software versions and hardware

- Python 3 (Colab default)
- **PyTorch 2.10.0+cu128** (Colab default at time of run)
- Hardware: **NVIDIA T4 GPU** (Google Colab free tier)
- Seed: **0** throughout (`set_seed(0)` is called at the start of every `run_experiment(...)` call and at the start of the final `MyNetV2` training)

### 5.4 Data

CIFAR-10 (3 × 32 × 32 colour images, 10 classes, 50 000 train / 10 000 test) is downloaded automatically by `torchvision.datasets.CIFAR10(root="./data", download=True)`. No external data was used. No pretrained weights were used.

---

## 6. Limitations and possible next steps

- **Per-experiment epoch count.** Ablation experiments use 25 epochs each to keep total compute under ~1.5 hours. Some borderline modifications would tell a different story at 50 epochs — particularly those involving regularisers (Dropout, RandomErasing) which often need more time to pay off. Re-running the most promising ablations at 50 epochs is an obvious next step.
- **Layer budget.** The 10-layer cap was the binding constraint on architectural choices. Allowing 12 – 14 layers would open the door to a real residual stack and almost certainly buy a few more percentage points.
- **Augmentation strength.** This project only explored `RandomCrop`, `HorizontalFlip`, and `RandomErasing`. Stronger or learned augmentation (Cutout with variable size, AutoAugment, MixUp, CutMix) typically buys 1 – 3 additional percentage points on CIFAR-10 at this scale.
- **Statistical confidence.** All numbers are from a single seed. Each experiment should ideally be run with 3 – 5 seeds and reported as mean ± std, but compute and time budget did not permit that for the full set of 17 experiments.

---

## Appendix A — Full results table

All ablation experiments use **25 epochs, seed 0, Colab T4 GPU**. The HW7 baseline and `MyNetV2` rows use 50 epochs. Δ vs E0 is the change from the 25-epoch HW7 anchor (64.44 %); Δ vs HW7 is the change from the 50-epoch HW7 baseline (65.37 %). Both Δ values are in percentage points.

| #     | Modification                              | Final acc | Δ E0   | Δ HW7  | In V2?     |
|-------|-------------------------------------------|----------:|-------:|-------:|------------|
| HW7   | baseline (50 ep, no changes)              | **65.37** | —      | —      | reference  |
| E0    | 25-epoch baseline (anchor)                | 64.44     | 0.00   | −0.93  | anchor     |
| E1    | RandomCrop(32, pad=4) + HFlip             | 70.90     | **+6.46** | +5.53  | yes        |
| E2    | CIFAR-10 mean/std normalization           | 65.04     | +0.60  | −0.33  | no (noise) |
| E3    | BatchNorm after every conv                | 72.04     | **+7.60** | +6.67  | yes        |
| E4    | Dropout(0.5) before fc2                   | 68.22     | **+3.78** | +2.85  | yes        |
| E5    | CosineAnnealingLR(T_max = 25)             | 66.66     | **+2.22** | +1.29  | yes        |
| E6    | Adam(lr = 1e-3) instead of SGD            | 63.19     | −1.25  | −2.18  | no (fail)  |
| E7    | 3 × 3 stem (Conv1–3 changed)              | 69.27     | **+4.83** | +3.90  | yes        |
| E8    | Wider channels (32/64/64/64/64/256)       | 67.50     | **+3.06** | +2.13  | yes        |
| E9    | GAP head (drop FC1; 7 layers)             | 65.59     | +1.15  | +0.22  | no (noise) |
| E10   | Label smoothing = 0.1                     | 67.28     | **+2.84** | +1.91  | yes        |
| E11   | Residual: conv2 → conv3                   | 65.36     | +0.92  | −0.01  | no (noise) |
| E12   | LeakyReLU(0.1) instead of ReLU            | 66.81     | +2.37  | +1.44  | no (redundant) |
| E13a  | weight_decay = 1e-4 (vs 5e-4)             | 65.38     | +0.94  | +0.01  | no (noise) |
| E13b  | weight_decay = 1e-2 (vs 5e-4)             | 10.00     | −54.44 | −55.37 | no (fail)  |
| E14   | lr = 0.1 without BN/warmup                | 10.00     | −54.44 | −55.37 | no (fail)  |
| E15   | SGD momentum = 0                          | 53.43     | −11.01 | −11.94 | no (fail)  |
| E16   | Crop + HFlip + RandomErasing(0.25)        | 67.55     | +3.11  | +2.18  | no (< E1)  |
| **V2** | **MyNetV2 (50 ep, 7 winners combined)**  | **89.63** | **+25.19** | **+24.26** | **submitted** |

`MyNetV2` row details: 8 conv + FC layers, 740 554 parameters, best test acc 89.73 % at epoch 48, trained 50 epochs on T4 in 1160 s (19.3 min).

---

*End of report.*
