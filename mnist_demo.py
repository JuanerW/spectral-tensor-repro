"""MNIST step-by-step demo of the spectral tensor network (Liu et al., TNNLS 2025).

Steps:
  1. Split each 28x28 image into 4 sub-images (14x14) by 2x2 polyphase sampling.
  2. DCT across the 4 sub-images -> 4 spectral sub-datasets (low freq + 3 detail bands).
  3. Train 4 independent sub-networks, one per sub-dataset (no communication).
  4. Combine their softmax outputs with weights from Eq. (13), computed on a held-out validation set.

Run:  python mnist_demo.py --arch fc     (or --arch cnn)
"""
import argparse, math, time
import torch, torch.nn as nn, torch.nn.functional as F, torchvision

dev = "cuda" if torch.cuda.is_available() else "cpu"
ap = argparse.ArgumentParser()
ap.add_argument("--arch", choices=["fc", "cnn"], default="fc")
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--width", type=int, default=None, help="FC hidden width (paper: 784 baseline / 49 branch)")
args = ap.parse_args()
torch.manual_seed(0)

# ---------------- Data: 55k train / 5k validation / 10k test
tr = torchvision.datasets.MNIST("./data", train=True, download=True)
te = torchvision.datasets.MNIST("./data", train=False, download=True)
norm = lambda d: ((d.float() / 255 - 0.1307) / 0.3081).unsqueeze(1).to(dev)  # (N,1,28,28)
X, Y = norm(tr.data), tr.targets.to(dev)
perm = torch.randperm(len(Y), device=dev)
Xtr, Ytr, Xva, Yva = X[perm[5000:]], Y[perm[5000:]], X[perm[:5000]], Y[perm[:5000]]
Xte, Yte = norm(te.data), te.targets.to(dev)

# ---------------- Step 1+2: polyphase split + DCT along the 4-dim
def dct4():
    k, n = torch.arange(4.).view(-1, 1), torch.arange(4.).view(1, -1)
    M = torch.cos(math.pi * (2 * n + 1) * k / 8) * math.sqrt(2 / 4)
    M[0] /= math.sqrt(2)
    return M.to(dev)                                            # orthonormal 4x4 DCT-II

def spectral(x):                                                # (N,1,28,28) -> (N,4,1,14,14)
    subs = torch.stack([x[..., 0::2, 0::2], x[..., 0::2, 1::2],
                        x[..., 1::2, 0::2], x[..., 1::2, 1::2]], 1)
    return torch.einsum("bq,nqchw->nbchw", dct4(), subs)

Str, Sva, Ste = spectral(Xtr), spectral(Xva), spectral(Xte)

# ---------------- Models (8 layers, ReLU, as in the paper)
def make_model(in_shape):
    if args.arch == "fc":
        d = in_shape.numel()
        w = args.width or (784 if d == 784 else 49)
        dims = [d] + [w] * 7
        layers = [nn.Flatten()]
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        return nn.Sequential(*layers, nn.Linear(w, 10))
    blk = lambda a, b: [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU()]
    return nn.Sequential(*blk(1, 32), *blk(32, 32), nn.MaxPool2d(2), *blk(32, 64), *blk(64, 64),
                         nn.MaxPool2d(2), *blk(64, 128), *blk(128, 128), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 10))

@torch.no_grad()
def predict(m, x):
    m.eval()
    return torch.cat([m(x[i:i + 5000]).softmax(1) for i in range(0, len(x), 5000)])

def train(xtr, xva, xte, tag):
    m = make_model(xtr.shape[1:]).to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    steps = args.epochs * math.ceil(len(Ytr) / 128)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    t0 = time.time()
    for _ in range(args.epochs):
        m.train()
        for idx in torch.randperm(len(Ytr), device=dev).split(128):
            loss = F.cross_entropy(m(xtr[idx]), Ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    pva, pte = predict(m, xva), predict(m, xte)
    va_loss = F.nll_loss(pva.clamp_min(1e-12).log(), Yva).item()
    acc = (pte.argmax(1) == Yte).float().mean().item()
    n = sum(p.numel() for p in m.parameters())
    print(f"{tag:10s} params={n:>9,d}  val_loss={va_loss:.4f}  test_acc={acc*100:.2f}%  time={time.time()-t0:.0f}s")
    return va_loss, pte, n

# ---------------- Baseline on full 28x28 images
print(f"=== arch={args.arch}, epochs={args.epochs}")
_, p_base, n_base = train(Xtr, Xva, Xte, "baseline")

# ---------------- Step 3: 4 independent branches (could run on 4 machines, zero communication)
losses, probs, n_br = [], [], 0
for b in range(4):
    l, p, n = train(Str[:, b], Sva[:, b], Ste[:, b], f"branch {b}")
    losses.append(l); probs.append(p); n_br += n

# ---------------- Step 4: weighted combination, Eq. (13), weights from validation loss
L, P = torch.tensor(losses), torch.stack(probs)
rank = torch.argsort(torch.argsort(L)) + 1                     # a(q): 1 = lowest loss
schemes = {"equal": torch.ones(4), "1/loss": 1 / L,
           "geometric(p=.5)": 0.5 ** rank.float(), "select-best": (rank == 1).float()}
print(f"--- ensemble (total branch params={n_br:,d} vs baseline {n_base:,d}, ratio {n_base/n_br:.1f}x)")
for name, w in schemes.items():
    w = (w / w.sum()).to(dev)
    acc = ((w.view(4, 1, 1) * P).sum(0).argmax(1) == Yte).float().mean().item()
    print(f"{name:16s} acc={acc*100:.2f}%  weights={[round(v, 3) for v in w.tolist()]}")
