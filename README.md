# Visualizing the Loss Landscape of Neural Nets — Reproduction

This repository contains a PyTorch reproduction of selected experiments from the paper:

> Hao Li, Zheng Xu, Gavin Taylor, Christoph Studer and Tom Goldstein. [Visualizing the Loss Landscape of Neural Nets](https://arxiv.org/abs/1712.09913). NeurIPS, 2018.

The project investigates the effects of network depth and skip connections on loss landscapes and optimization performance using CIFAR-10.

## Setup

Install the required dependencies:

```bash
pip install -r requirements.txt
```

The implementation supports local execution and Google Colab. A GPU is required for training and landscape computation, while existing results can be visualized using a CPU.

## Experimental Setup

- **Dataset:** CIFAR-10
- **Architectures:** ResNet-20 and ResNet-56, with and without skip connections
- **Epochs:** 50
- **Batch size:** 128
- **Optimizer:** SGD with Nesterov momentum
- **Learning rate:** 0.1
- **Learning rate milestones:** 25, 40
- **Momentum:** 0.9
- **Weight decay:** 0.0005
- **Random seeds:** 42, 123, 2026

A total of 12 models were trained using Google Colab and an NVIDIA RTX 4060 Laptop GPU.

## Pre-trained Models

The `models/` directory contains the trained model weights, including BatchNorm buffers.

After defining the network architecture in the notebook, a model can be loaded using:

```python
model = ResNet(depth=56, use_skip=True)

model.load_state_dict(torch.load(
    "models/resnet56_skip_seed42.pth",
    map_location="cpu",
    weights_only=True
))

model.eval()
```

## Loss Landscape Visualization

Loss surfaces are generated along two filter-normalized random directions around the trained parameters.

- Perturbation range: [-1, 1]
- Main grid resolution: 51 × 51
- Alternative grid resolution: 21 × 21
- Evaluation dataset: 2,048 unaugmented training images

The computed surfaces are stored in `.npz` files.

### 2D Loss Contours

![2D Loss Landscapes](figures/landscape_comparison_seed42.png)

### 3D Loss Surfaces

![3D Loss Landscapes](figures/landscape_3d_seed42.png)

Displayed loss values are capped at 10 for visualization.

## Experimental Results

Test accuracy reported as mean ± standard deviation across three seeds:

| Architecture | Test Accuracy (%) |
|---|---:|
| ResNet-20 | 90.77 ± 0.13 |
| ResNet-20-noshort | 89.17 ± 0.28 |
| ResNet-56 | 92.06 ± 0.22 |
| ResNet-56-noshort | 81.48 ± 1.83 |

![Accuracy Comparison](figures/accuracy_comparison.png)

![Landscape Metrics](figures/landscape_metrics.png)

Additional experiments evaluate dataset-size sensitivity and random direction sensitivity.

The results support the original paper's qualitative findings within a reduced experimental setting.

## Repository Structure

```text
├── Loss_Landscape_Final.ipynb
├── models/
├── landscapes/
├── results/
├── figures/
├── requirements.txt
├── .gitignore
└── README.md
```

## Running the Notebook

Open `Loss_Landscape_Final.ipynb` from the repository directory.

The notebook supports two execution modes:

- `MODE = "reuse"` — Regenerate analysis and figures using existing experimental results.
- `MODE = "compute"` — Generate missing experimental artifacts using a GPU.

The default mode is `reuse`, which has been tested in Google Colab and Visual Studio Code. Full computation from scratch using the final notebook has not been retested.

## Citation

```bibtex
@inproceedings{visualloss,
    title={Visualizing the Loss Landscape of Neural Nets},
    author={Li, Hao and Xu, Zheng and Taylor, Gavin
            and Studer, Christoph and Goldstein, Tom},
    booktitle={Neural Information Processing Systems},
    year={2018}
}
```
