# Reproducing Spectral Tensor Layers for Communication-Free Distributed Deep Learning

Reproduction of Liu et al., *Spectral Tensor Layers for Communication-Free Distributed Deep Learning*
(COMS 4810 final project). Report: [`report/main.pdf`](report/main.pdf).

Each image is split into B DCT bands (2x2 polyphase + length-4 DCT), one network is trained per band with
no communication, and the band predictions are fused at test time.

## Headline results

| Setting | Full | Spectral (B=4, inv_loss) |
|---|---|---|
| MNIST, FC (3 seeds) | 98.55 | **98.63** |
| CIFAR-10, FC (3 seeds) | 58.04 | **61.64** |
| MNIST, CNN (3 seeds) | **99.61** | 99.51 |
| CIFAR-10, CNN (3 seeds) | **91.26** | 88.50 |
| AlexNet, ImageNet-100, 60 ep | 66.22 | **67.96** |

## Files

| File | What |
|---|---|
| `stn_experiments.py` | FC / CNN on MNIST and CIFAR-10 (full, spectral, polyphase, haar) |
| `alexnet_spectral_colab.py` | AlexNet full vs spectral-4/16 on Imagenette / ImageNet-100 / ImageNet-1K, streaming cache, resumable |
| `alexnet_spectral_colab.ipynb` | Colab notebook: installs, downloads data, runs the script |
| `alexnet_imagenet100_results.ipynb` | AlexNet tables and plots from `results/` |
| `fc_spectral.ipynb`, `fc_cnn_spectral.ipynb` | FC / CNN experiments as notebooks |
| `results/` | Raw JSON results of every run, and per-node result files |
| `report/` | LaTeX source, figures (`make_figs.py`) and PDF |

### About the "checkpoints" in `results/`
Each finished node stores `results/.../nodes/<method>_b<band>.pt` with its validation loss, test accuracy,
MACs, training time and its **test / hold-out softmax probabilities** (`pte`, `pva`). Every ensemble number
in the report is recomputed from these files without retraining. Model weights were not kept (the
mid-training `*_ckpt.pt` is deleted once a node finishes; AlexNet weights are ~230 MB per node).

## Reproduce

```bash
pip install torch torchvision numpy

# MNIST / CIFAR-10 (data downloads automatically)
python stn_experiments.py --dataset mnist   --arch fc  --methods full,spectral --seed 0
python stn_experiments.py --dataset cifar10 --arch cnn --methods full,spectral,polyphase --adapt --seed 0

# ImageNet-100: kaggle datasets download -d ambityga/imagenet100  (~16 GB), arrange as DIR/train/<wnid>, DIR/val/<wnid>
python alexnet_spectral_colab.py --setting 2 --data-root DIR --epochs 60 --methods full,spectral4
```

Re-running the same AlexNet command resumes from the last epoch. Hardware used: one RTX 4070 Ti SUPER (16 GB),
about 30 s per AlexNet epoch on ImageNet-100.
