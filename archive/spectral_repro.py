"""Reproduction of "Spectral Tensor Layers for Communication-Free Distributed Deep Learning"
(Liu, Wang, Yuan, Han, TNNLS 2025) on MNIST and CIFAR-10.

Pipeline (Fig. 1 / Alg. 1-2 of the paper):
  1. Split each image into B=4 sub-images by 2x2 polyphase decomposition
     (x[0::2,0::2], x[0::2,1::2], x[1::2,0::2], x[1::2,1::2]) -> tensor (N, 4, C, H/2, W/2).
     This matches the paper's ImageNet setup (224x224x3 -> 112x112x3x4).
  2. Apply an orthonormal DCT along the B dimension -> 4 spectral sub-datasets.
  3. Train B independent sub-networks (zero communication), one per spectral sub-dataset.
  4. Ensemble: y = sum_b w_b * softmax(f_b(x_b)), with weighting schemes of Eq. (13).

Baselines: conventional FC / CNN on the full image.

Usage:
  python spectral_repro.py --dataset mnist --arch fc
  python spectral_repro.py --dataset cifar10 --arch cnn --epochs 30
"""
import argparse, json, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- data
def load(dataset, root):
    if dataset == "mnist":
        tr = torchvision.datasets.MNIST(root, train=True, download=True)
        te = torchvision.datasets.MNIST(root, train=False, download=True)
        xtr, xte = tr.data.unsqueeze(1).float() / 255, te.data.unsqueeze(1).float() / 255
        ytr, yte = tr.targets.clone(), te.targets.clone()
        mean, std = torch.tensor([0.1307]), torch.tensor([0.3081])
    else:
        tr = torchvision.datasets.CIFAR10(root, train=True, download=True)
        te = torchvision.datasets.CIFAR10(root, train=False, download=True)
        xtr = torch.tensor(tr.data).permute(0, 3, 1, 2).float() / 255
        xte = torch.tensor(te.data).permute(0, 3, 1, 2).float() / 255
        ytr, yte = torch.tensor(tr.targets), torch.tensor(te.targets)
        mean, std = torch.tensor([0.4914, 0.4822, 0.4465]), torch.tensor([0.2470, 0.2435, 0.2616])
    norm = lambda x: (x - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)
    return norm(xtr).to(DEV), ytr.to(DEV), norm(xte).to(DEV), yte.to(DEV)


def augment(x, dataset):
    """GPU augmentation for CIFAR: random crop (pad 4) + horizontal flip. None for MNIST."""
    if dataset != "cifar10":
        return x
    n, _, h, w = x.shape
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (n,), device=x.device)
    j = torch.randint(0, 9, (n,), device=x.device)
    rows = (i.view(n, 1) + torch.arange(h, device=x.device)).view(n, 1, h, 1)
    cols = (j.view(n, 1) + torch.arange(w, device=x.device)).view(n, 1, 1, w)
    out = xp[torch.arange(n, device=x.device).view(n, 1, 1, 1),
             torch.arange(x.shape[1], device=x.device).view(1, -1, 1, 1), rows, cols]
    flip = torch.rand(n, device=x.device) < 0.5
    out[flip] = out[flip].flip(3)
    return out


def dct_matrix(B):
    """Orthonormal DCT-II matrix (B x B)."""
    k = torch.arange(B).float().view(-1, 1)
    n = torch.arange(B).float().view(1, -1)
    M = torch.cos(math.pi * (2 * n + 1) * k / (2 * B)) * math.sqrt(2 / B)
    M[0] /= math.sqrt(2)
    return M


def spectral_split(x, transform="dct"):
    """(N,C,H,W) -> (N,4,C,H/2,W/2): polyphase split then linear transform along the 4-dim."""
    subs = torch.stack([x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2],
                        x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]], 1)
    if transform == "none":
        return subs
    L = dct_matrix(4).to(x.device)
    return torch.einsum("bq,nqchw->nbchw", L, subs)


# ---------------------------------------------------------------- models
class FC(nn.Module):
    """N-layer FC net (paper: N=8 layers, ReLU)."""
    def __init__(self, d_in, width, n_layers=8, n_cls=10):
        super().__init__()
        dims = [d_in] + [width] * (n_layers - 1)
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers.append(nn.Linear(dims[-1], n_cls))
        self.net = nn.Sequential(nn.Flatten(), *layers)

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    """8-layer CNN: 6 conv (3 stages) + 2 FC, BN + ReLU."""
    def __init__(self, c_in, width=64, n_cls=10):
        super().__init__()
        def blk(a, b):
            return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
        w = width
        self.features = nn.Sequential(
            *blk(c_in, w), *blk(w, w), nn.MaxPool2d(2),
            *blk(w, 2 * w), *blk(2 * w, 2 * w), nn.MaxPool2d(2),
            *blk(2 * w, 4 * w), *blk(4 * w, 4 * w), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(4 * w, 4 * w), nn.ReLU(inplace=True),
                                  nn.Dropout(0.2), nn.Linear(4 * w, n_cls))

    def forward(self, x):
        return self.head(self.features(x))


def build(arch, x_example, args):
    if arch == "fc":
        return FC(x_example[0].numel(), args.fc_width, args.fc_layers)
    return CNN(x_example.shape[1], args.cnn_width)


# ---------------------------------------------------------------- training
def train_one(make_x, ytr, xte_view, yte, arch, args, tag):
    """make_x(aug: bool) -> training inputs for this (sub)network."""
    torch.manual_seed(args.seed)
    model = build(arch, xte_view[:2], args).to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(ytr) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.15)
    n_params = sum(p.numel() for p in model.parameters())
    torch.cuda.synchronize(); t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        x = make_x(True)
        perm = torch.randperm(len(ytr), device=DEV)
        for k in range(0, len(ytr), args.bs):
            idx = perm[k:k + args.bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    torch.cuda.synchronize(); t_train = time.time() - t0
    # final training loss (used for loss-based weighting, Eq. 13) and test probabilities
    tr_loss = evaluate(model, make_x(False), ytr)[1]
    te_acc, te_loss, te_prob = evaluate(model, xte_view, yte, return_prob=True)
    print(f"  [{tag}] params={n_params/1e6:.3f}M  train_loss={tr_loss:.4f}  "
          f"test_acc={te_acc*100:.2f}%  time={t_train:.1f}s", flush=True)
    return dict(params=n_params, train_loss=tr_loss, test_acc=te_acc, time=t_train), te_prob


@torch.no_grad()
def evaluate(model, x, y, return_prob=False):
    model.eval()
    probs = []
    for k in range(0, len(y), 2000):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probs.append(model(x[k:k + 2000]).float().softmax(1))
    p = torch.cat(probs)
    acc = (p.argmax(1) == y).float().mean().item()
    loss = F.nll_loss(p.clamp_min(1e-12).log(), y).item()
    return (acc, loss, p) if return_prob else (acc, loss)


def ensemble_weights(losses, scheme, p=0.5):
    """Eq. (13): equal / inverse-loss / geometric / select-the-best."""
    losses = torch.tensor(losses)
    Q = len(losses)
    if scheme == "equal":
        w = torch.ones(Q)
    elif scheme == "inv_loss":
        w = 1 / losses
    elif scheme == "geometric":
        order = torch.argsort(torch.argsort(losses)) + 1  # a(q): rank by ascending loss, 1..Q
        w = p ** order.float()
    elif scheme == "best":
        w = (losses == losses.min()).float()
    return w / w.sum()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mnist", "cifar10"], default="mnist")
    ap.add_argument("--arch", choices=["fc", "cnn"], default="fc")
    ap.add_argument("--transform", choices=["dct", "none"], default="dct")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--fc_width", type=int, default=None)
    ap.add_argument("--fc_layers", type=int, default=8)
    ap.add_argument("--cnn_width", type=int, default=64)
    ap.add_argument("--geo_p", type=float, default=0.5)
    ap.add_argument("--skip_baseline", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default="./data")
    ap.add_argument("--out", default="./results")
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True

    xtr, ytr, xte, yte = load(args.dataset, args.root)
    res = dict(config=vars(args).copy())
    base_w = args.fc_width

    # ---- conventional baseline on full images
    if not args.skip_baseline:
        if args.arch == "fc":  # paper: width = input dim (784 MNIST); 4096 for CIFAR
            args.fc_width = base_w or (784 if args.dataset == "mnist" else 4096)
        print(f"== Baseline {args.arch.upper()} on full {args.dataset}")
        res["baseline"], _ = train_one(lambda a: augment(xtr, args.dataset) if a else xtr,
                                       ytr, xte, yte, args.arch, args, "baseline")

    # ---- spectral tensor network: B=4 independent branches
    if args.arch == "fc":  # paper: branch width 49 (MNIST) / 256 (CIFAR)
        args.fc_width = base_w or (49 if args.dataset == "mnist" else 256)
    xte_s = spectral_split(xte, args.transform)
    print(f"== Spectral ({args.transform}) {args.arch.upper()}: 4 branches, sub-image {tuple(xte_s.shape[2:])}")
    branches, probs = [], []
    for b in range(4):
        mk = lambda a, b=b: spectral_split(augment(xtr, args.dataset) if a else xtr,
                                           args.transform)[:, b].contiguous()
        r, p = train_one(mk, ytr, xte_s[:, b].contiguous(), yte, args.arch, args, f"branch {b}")
        branches.append(r); probs.append(p)
    res["branches"] = branches
    P = torch.stack(probs)  # (B, N, L)
    res["ensemble"] = {}
    for s in ["equal", "inv_loss", "geometric", "best"]:
        w = ensemble_weights([r["train_loss"] for r in branches], s, args.geo_p).to(DEV)
        acc = ((w.view(-1, 1, 1) * P).sum(0).argmax(1) == yte).float().mean().item()
        res["ensemble"][s] = dict(acc=acc, weights=w.tolist())
        print(f"  ensemble[{s:9s}] acc={acc*100:.2f}%  w={[round(v,3) for v in w.tolist()]}")
    tot = sum(r["params"] for r in branches)
    print(f"  spectral total params={tot/1e6:.3f}M (per branch {branches[0]['params']/1e6:.3f}M), "
          f"parallel time (max branch)={max(r['time'] for r in branches):.1f}s")
    if "baseline" in res:
        print(f"  baseline params={res['baseline']['params']/1e6:.3f}M, time={res['baseline']['time']:.1f}s")

    os.makedirs(args.out, exist_ok=True)
    fn = os.path.join(args.out, f"{args.dataset}_{args.arch}_{args.transform}.json")
    json.dump(res, open(fn, "w"), indent=2)
    print("saved", fn)


if __name__ == "__main__":
    main()
