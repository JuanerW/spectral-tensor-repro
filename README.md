# Spectral Tensor Layers: a reproduction

Reproduction of Liu et al., *Spectral Tensor Layers for Communication-Free Distributed Deep Learning*.
**Report:** [`report/main.pdf`](report/main.pdf)

**Idea:** split every image into B DCT bands (2x2 polyphase + DCT), train one network per band with no
communication between nodes, then average the band predictions at test time.

## Results (top-1 %, spectral = B=4 ensemble)

| Setting | Full | Spectral |
|---|---|---|
| CIFAR-10, MLP | 58.04 | **61.64** |
| CIFAR-10, CNN | **91.26** | 88.50 |
| ImageNet-100, AlexNet (60 ep) | 66.22 | **67.96** |

## Code

| File | Purpose |
|---|---|
| `stn_experiments.py` | MLP / CNN on MNIST and CIFAR-10 |
| `alexnet_spectral_colab.py` | AlexNet on ImageNet-100 (streaming, resumable) |
| `alexnet_spectral_colab.ipynb` | Colab notebook: downloads data and runs it |
| `alexnet_imagenet100_results.ipynb` | Tables and plots from `results/` |
| `results/` | Raw results of every run |
| `report/` | LaTeX source and figures |

## Weights

Trained weights (fp16) are on the [Releases page](https://github.com/JuanerW/spectral-tensor-repro/releases).
File name = `<dataset>_<arch>_<method>_e<epochs>_s<seed>_b<band>.pt` (band 0 for `full`).

```python
import torch
sd = torch.load("cifar10_cnn_spectral_e30_s0_b0.pt")
model.load_state_dict({k: v.float() for k, v in sd.items()})
```

## Run

```bash
pip install torch torchvision numpy
python stn_experiments.py --dataset cifar10 --arch cnn --methods full,spectral --adapt --epochs 30
python stn_experiments.py --dataset cifar10 --arch fc  --methods full,spectral --epochs 30

# ImageNet-100 (~16 GB): kaggle datasets download -d ambityga/imagenet100
python alexnet_spectral_colab.py --setting 2 --data-root PATH/imagenet100 --epochs 60 --methods full,spectral4
```
MNIST and CIFAR-10 download automatically. Hardware: one RTX 4070 Ti SUPER (16 GB).
