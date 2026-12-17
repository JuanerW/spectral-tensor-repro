# Spectral Tensor Layers: a reproduction

Reproduction of Liu et al., *Spectral Tensor Layers for Communication-Free Distributed Deep Learning*.
**Report:** [`report/main.pdf`](report/main.pdf)

**Idea:** split every image into B DCT bands (2x2 polyphase + DCT), train one network per band with no
communication between nodes, then average the band predictions at test time.

## Results

Top-1 test accuracy (%). Spectral and polyphase are B=4 ensembles with inverse-loss weights; polyphase is our control,
the same split *without* the DCT. MNIST / CIFAR-10: mean ± std over seeds 0-2. ImageNet-100: seed 0 only.

| Setting | Full | Spectral (DCT) | Polyphase (no DCT) |
|---|---|---|---|
| MNIST, MLP | 98.55 ± .11 | 98.63 ± .02 | **98.73 ± .07** |
| CIFAR-10, MLP | 58.04 ± .09 | **61.64 ± .13** | 60.93 ± .12 |
| MNIST, CNN | 99.61 ± .05 | 99.51 ± .04 | **99.62 ± .01** |
| CIFAR-10, CNN | **91.26 ± .08** | 88.50 ± .14 | 88.86 ± .05 |
| ImageNet-100, AlexNet (60 epochs) | 66.22 | **67.96** | 67.24 |

Where the ensemble beats the full model, most of the gain comes from splitting and ensembling, not from the DCT. On
AlexNet the DCT-vs-polyphase gap (0.72) is not significant (p = 0.14). The method does not match the full CNN on CIFAR-10.
All numbers are rebuilt from the saved results in [`report_tables.ipynb`](report_tables.ipynb).

## Code

| File | Purpose |
|---|---|
| `stn_experiments.py` | MLP / CNN on MNIST and CIFAR-10 |
| `alexnet_spectral_colab.py` | AlexNet on ImageNet-100 (streaming, resumable) |
| `alexnet_spectral_colab.ipynb` | Colab notebook: downloads data and runs it |
| `report_tables.ipynb` | Rebuilds the result tables, ablations and significance tests from `results/` (no training) |
| `alexnet_imagenet100_results.ipynb` | More AlexNet plots (its loss curves need the training logs, which are not in the repo) |
| `report/check_fig1.py` | Recomputes the numeric example of the split figure and the test-set band energies |
| `results/` | Raw results of every run in the report |
| `archive/` | Early scripts and exploratory runs, not used in the report |
| `report/` | LaTeX source and figures |

## Weights

Trained weights (fp16, seed 0) are on Hugging Face: [https://huggingface.co/Hanyuuuu/spectral-tensor-repro](https://huggingface.co/Hanyuuuu/spectral-tensor-repro)
(`small/` = MLP/CNN, `alexnet/` = AlexNet on ImageNet-100).

```python
import torch
sd = torch.load("alexnet/spectral4_b0.pt")
model.load_state_dict({k: v.float() for k, v in sd.items()})
```

## Run

```bash
pip install -r requirements.txt     # for GPU training, install the CUDA build of PyTorch first
jupyter nbconvert --to notebook --execute --inplace report_tables.ipynb   # tables from saved results
python report/check_fig1.py
```

MNIST and CIFAR-10 download automatically. Every command below was run with `--seed 0`, `1` and `2`:

```bash
# MLP (15 epochs on MNIST, 30 on CIFAR-10)
python stn_experiments.py --dataset mnist   --arch fc --methods full,spectral,polyphase --epochs 15 --seed 0
python stn_experiments.py --dataset cifar10 --arch fc --methods full,spectral,polyphase --epochs 30 --seed 0
# CNN (10 epochs on MNIST, 30 on CIFAR-10); --adapt keeps the branch feature maps at full size
python stn_experiments.py --dataset mnist   --arch cnn --methods full,spectral,polyphase,haar --adapt --epochs 10 --seed 0
python stn_experiments.py --dataset cifar10 --arch cnn --methods full,spectral,polyphase,haar --adapt --epochs 30 --seed 0
# Narrow full MLP
python stn_experiments.py --dataset cifar10 --arch fc --methods full --fc_full_width 1024 --epochs 30 --seed 0 --tag _fw1024
```

`results/` is complete: every method and seed in the report is there, trained with the full settings above. We ran the methods
in separate jobs, so one command above can correspond to several files (e.g. `..._full-spectral_s0_fc_w64.json` and
`..._polyphase_s0_fc_w64.json`); `report_tables.ipynb` combines them.
The longer CNN run uses `--methods full,spectral --adapt --epochs 60 --seed 0`. The two augmentation checks (CIFAR-10 CNN,
`--methods full,spectral,polyphase --adapt --epochs 30 --seed 0`) add `--parity_aug` or `--noaug`.

```bash
# AlexNet, seed 0. ImageNet-100 (~16 GB): kaggle datasets download -d ambityga/imagenet100
python alexnet_spectral_colab.py --setting 2 --data-root PATH/imagenet100 --epochs 60 --methods full,spectral4,polyphase4
python alexnet_spectral_colab.py --setting 2 --data-root PATH/imagenet100 --epochs 30 --methods full,spectral4,spectral16
```

Finished AlexNet nodes are loaded from `results/`; delete that run's folder there to retrain from scratch.
GPU kernels are not deterministic, so repeated runs with the same seed can differ by about 0.3 points.
Hardware: one RTX 4070 Ti SUPER (16 GB), about 30 minutes per AlexNet node for 60 epochs.
