# Visualizing the Loss Landscape of Neural Networks

## Project Overview

This project presents a scaled reproduction of the paper
"Visualizing the Loss Landscape of Neural Nets"
(Li et al., NeurIPS 2018).

The main objective is to investigate how network depth
and skip connections affect the loss landscape,
optimization, and classification performance of neural
networks.

## Original Paper

- Title: Visualizing the Loss Landscape of Neural Nets
- Authors: Hao Li, Zheng Xu, Gavin Taylor,
  Christoph Studer, and Tom Goldstein
- Published: NeurIPS 2018
- Paper: https://arxiv.org/abs/1712.09913

## Experimental Setup

- Framework: PyTorch
- Dataset: CIFAR-10
- Architectures:
  - ResNet-20 with skip connections
  - ResNet-20 without skip connections
  - ResNet-56 with skip connections
  - ResNet-56 without skip connections
- Random seeds: 42, 123, 2026
- Training epochs: 50
- Batch size: 128
- Optimizer: SGD with Nesterov momentum
- Initial learning rate: 0.1
- Momentum: 0.9
- Weight decay: 0.0005

A total of 12 models were trained across four
architectural configurations and three random seeds.

Loss landscapes were generated using filter-wise
normalization and a fixed subset of 2,048 training images.

## Repository Structure

```text
loss-landscape-reproduction/
├── Loss_Landscape_Final.ipynb
├── models/
├── results/
├── landscapes/
├── figures/
├── requirements.txt
└── README.md
```

- `models/`: Trained model weights
- `results/`: Training histories and statistical results
- `landscapes/`: Saved loss landscape matrices
- `figures/`: Generated experimental figures

## Main Results

Test accuracy across three random seeds
(mean ± standard deviation):

| Architecture | Test Accuracy (%) |
|---|---:|
| ResNet-20 with skip | 90.77 ± 0.13 |
| ResNet-20 without skip | 89.17 ± 0.28 |
| ResNet-56 with skip | 92.06 ± 0.22 |
| ResNet-56 without skip | 81.48 ± 1.83 |

The results show that increasing network depth improves
test accuracy when skip connections are present, while
removing skip connections leads to significantly worse
observed performance in the deeper architecture.

## Loss Landscape Visualization

![Loss Landscape Comparison](figures/landscape_comparison_seed42.png)

## Effect of Network Depth

![Landscape Metrics](figures/landscape_metrics.png)

![Accuracy Comparison](figures/accuracy_comparison.png)

## Validation Experiments

Two additional experiments were conducted:

- Evaluation dataset-size sensitivity.
- Random direction sensitivity.

These experiments investigate the robustness of the
observed loss landscape properties.

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Notebook

Open `Loss_Landscape_Final.ipynb` from the repository
directory.

The notebook supports two execution modes:

- `reuse`: Regenerates the analysis and figures using
  the provided experimental artifacts.
- `compute`: Generates missing experimental artifacts.
  A GPU is required for expensive computations.

The default mode is `reuse`.

The reuse workflow was tested locally and in Google
Colab. Full computation from scratch using the final
organized notebook has not been retested.

## Limitations

This project uses a reduced training schedule, two network
depths, three training seeds, and two random direction
pairs compared with the original study.

Training and landscape computations were performed using
Google Colab and a local NVIDIA RTX 4060 Laptop GPU.

The visualized loss landscapes represent two-dimensional
parameter-space slices rather than the complete
high-dimensional loss surface.

## Conclusion

The experimental results support the original paper's
qualitative finding that skip connections help deeper
neural networks maintain smoother loss landscapes and
improve optimization performance.