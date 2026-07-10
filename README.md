# Solar Panel Thermal Anomaly Triage

**Lightweight on-site anomaly classification for photovoltaic farms using infrared imagery.**
Computer Vision · Deep Learning · Explainable AI · Class Imbalance · PyTorch / Keras

<img width="1774" height="887" alt="HEADER" src="https://github.com/user-attachments/assets/41722a2b-f753-4f9c-a816-071fea30db2c" />

## Overview

This project investigates whether computer vision can run a **triage** step directly on drone hardware at a solar farm, rather than shipping every image off-site for classification.

A 10 MW farm has ~25,000 panels, and a single failing cell drags down the whole panel's output. Today, a drone photographs every panel and the images are sent to a specialist company for classification which is a slow, expensive round trip that delays repairs and reduces the green electricity reaching the grid. The idea here is a small, fast model that runs **on the drone**, flags the panels that *might* be faulty, and forwards only that subset to the heavyweight off-site models. That means faster turnaround and less lost generation.

Because a missed fault (a false negative) is far more costly than sending a few extra images for a second look, the whole system is tuned to prioritise **recall** rather than raw accuracy.

## Headline result

The best candidate for constrained drone hardware was a **padded Micro-CNN**, a small, purpose-built convolutional network, *not* a large pre-trained one:

| Metric | Value |
| --- | --- |
| Recall (baseline) | **0.818** |
| Recall (with Focal Loss) | **0.909** |
| PR-AUC | **0.925** |
| Inference latency | **3.02 ms** |
| Model size on disk | **4.91 MB** |

In practice this means the triage model catches ~82% of anomalous panels on-site, letting an operator action same-day repairs while sending only a filtered set of images downstream.

## The dataset

- **20,000 thermal images**: 10,000 anomalous, 10,000 nominal (balanced for binary classification).
- Each image is **24 × 40 × 1** (low-resolution infrared), which flattens to a 960-dimensional vector for the tabular models.
- **11 anomaly sub-classes** (e.g. cell, vegetation, diode, cell-multi, shadowing, cracking, offline-module, hot-spot, soiling), which are heavily imbalanced - vegetation has 1,639 samples, soiling only 204.
- Split **50 / 20 / 30** (train / validation / test), with the same random split reused across every model for a fair comparison.
- Images were captured in the field, so brightness and contrast vary with cloud cover, sun glare, and time of day.

## Approach

Rather than committing to one architecture, this study **benchmarks a spread of approaches** against the recall-first, latency-constrained brief.

**Tabular models** (on the flattened 960-D vectors)
- **K-Means** clustering (unsupervised)
- **LightGBM** (supervised gradient-boosted trees)

**Image preprocessing for the tabular models**
- **CLAHE** (contrast-limited adaptive histogram equalisation)
- **Gamma correction** (1.5 and 2.0)
- **Edge detection** Sobel and Laplacian, blended 70/30 with the raw image
- **White Top-hat transform** to suppress environmental artefacts like sun glare

**Deep-learning models**
- **Micro-CNN** (custom, shallow) native, padded, and interpolated variants
- **MLPs** tiny and large/regularised
- **Pre-trained backbones** ResNet-50 and MobileNetV2, plus truncated variants

**Handling class imbalance and the recall priority**
- Inference-threshold adjustment
- Asymmetric class-loss weighting
- **Focal Loss** (to force attention onto hard, low-contrast samples)
- Sampling strategies (hard under-sampling, over-sampling)

Models were judged on four axes: **recall** (prioritised), **precision**, **inference latency** (averaged over 500 runs to exclude load time), and **storage size**.

<img width="1774" height="887" alt="Model Pipeline Diagram" src="https://github.com/user-attachments/assets/7b08e3ba-b230-458d-bba3-794afc5d6d25" />

*Inference pipeline: a thermal image is preprocessed, classified by the CNN as Normal or Anomalous, then passed through Grad-CAM to expose which regions drove the decision.*

## Results

The comparison across the main deep-learning candidates (recall and latency are the two axes that matter for a triage model):

| Model | Recall ↑ | PR-AUC ↑ | Latency ↓ | Comment |
| --- | --- | --- | --- | --- |
| **Micro-CNN (padded)**  | **0.818** | **0.925** | **3.02 ms** | Best trade-off; 4.91 MB on disk |
| Micro-CNN (padded) + Focal Loss | 0.909 | - | ~3 ms | Focal Loss lifted hard sub-classes (Hot-Spot 0.52 → 0.83) |
| MobileNetV2 (padded) | 0.728 | - | 45.27 ms | Kernels largely miss the cell |
| ResNet-50 (padded) | 0.642 | 0.626 | 54.58 ms | Collapses toward random (~0.50) |
| Large MLP (regularised) | 1.000 | 0.707 | 53.13 ms | Precision 0.500 - flags *everything* as anomalous |

On the tabular side, **LightGBM** reached a baseline accuracy of ~0.819, and lowering its decision threshold pushed recall to 0.95 (at the cost of precision). **K-Means** with Gamma-2.0 preprocessing hit a recall of 0.837 but produced 1,008 false positives — it isolates bright anomalies but has no sense of the panel's spatial layout, so any surviving glare gets clustered as a defect.

<img width="1536" height="1024" alt="Evaluation Results" src="https://github.com/user-attachments/assets/c23a3d2a-c1e7-469c-87dd-ff44c91b56bc" />

*Evaluation: confusion matrix and Precision–Recall analysis. PR-AUC is emphasised over accuracy because the task is recall-first on an imbalanced set of sub-classes.*

<img width="1536" height="1024" alt="Training Results" src="https://github.com/user-attachments/assets/89062924-6f65-4351-8d15-0aaf57ec8e27" />

*Training and validation curves for the Micro-CNN, showing stable convergence without significant overfitting.*

<img width="724" height="2172" alt="Anomalies" src="https://github.com/user-attachments/assets/743eb5b3-743e-448a-b75a-670d22dfd66a" />

*Representative inference results on held-out thermal images, each labelled Anomaly / No Anomaly.*

## Explainability

Every model was interrogated to understand *why* it made its calls, not just how often it was right.

- **Grad-CAM** on the CNNs, to see which spatial regions drove each classification.
- **SHAP** on LightGBM, mapping feature importance back onto the 24 × 40 image as pixel intensities.
- A **make-shift Grad-CAM** for the flattened tabular models, plotting each pixel's distance from its assigned K-Means centroid.
- **First-layer feature maps** and a **visual confusion matrix** broken down by sub-class.

<img width="1706" height="922" alt="Explainability (Grad-CAM) Image" src="https://github.com/user-attachments/assets/4841c32c-2095-4527-844c-a561bb7f5ad8" />

These maps surfaced a genuine weakness rather than just confirming success: the padded Micro-CNN's activations often land on the **boundary between the panel and its padding**, meaning the network partly uses the padding as a proxy for where the cell is. This is exactly the kind of finding that a headline accuracy number would hide.

## Key findings

- **Deeper is not better here.** Architectural depth did not translate into performance on 24 × 40 thermal imagery. To feed ResNet-50 / MobileNetV2, the images have to be interpolated up to 224 × 224, which blurs them and invents pixels; the deep models then overfit that noise and collapse toward random ~0.50 probabilities.
- **Spatial topography matters.** CNNs clearly beat the flattened tabular models and MLPs, because treating pixels as an isolated 1-D vector throws away the 2-D structure that separates a real hotspot from ambient glare.
- **The decision boundary can matter more than the model.** For LightGBM, simply lowering the inference threshold moved recall from 0.75 to 0.95, the trees were already extracting useful features; the default 0.5 cut-off was just too conservative for a false-negative-averse task.
- **Focal Loss earned its place.** It specifically rescued the hardest, lowest-contrast sub-classes (Hot-Spot and Offline-Module), producing a more reliable model than asymmetric weighting alone.

## Limitations & ethical considerations

- **Any recall below 1.0 has a real cost.** Every false negative is an undetected fault, lost generation for the operator and less renewable energy on the grid. Equally, a high false-positive rate would flood the off-site models and negate the whole point of on-site triage.
- **Geographic bias.** With vegetation over-represented (1,639) and soiling under-represented (204), the model risks performing well in green, rural sites but poorly in arid regions where dust/soiling dominates.
- **Panel-material confound.** The dataset metadata doesn't distinguish thin-film from crystalline-silicon panels, and some faults (e.g. hot-spots) are tied to specific module types, so the model may be learning proxy features of the *material* rather than the *anomaly*, which would hurt generalisation on a farm with different hardware.

## Tech stack

- **Language:** Python
- **Modelling:** Keras / TensorFlow (CNNs, MLPs), scikit-learn (K-Means), LightGBM
- **Computer vision & preprocessing:** OpenCV, NumPy (CLAHE, gamma, Sobel/Laplacian, top-hat)
- **Explainability:** Grad-CAM (`tf-keras-vis`), SHAP
- **Visualisation:** Matplotlib

<img width="1536" height="1024" alt="Technologies used" src="https://github.com/user-attachments/assets/54567be6-56ea-4b56-9086-cb8d6d25b13b" />

## Context

Completed for **KV5036: Computer Vision**, BSc Data Science, Northumbria University.

## Contact

**Brandon Henson**
📧 brandonkhenson0304@gmail.com
🔗 [github.com/23021379](https://github.com/23021379)
