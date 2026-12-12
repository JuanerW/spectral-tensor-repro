"""Communication-free distributed training via spectral data splitting -- core-idea experiments.

Every method below trains B=4 (or 1) models with ZERO communication between them, then ensembles.
  full      : 1 model on full-resolution images (reference, single node)
  spectral  : 4 models, each on one DCT band of the 2x2 polyphase split (the paper's idea)
  polyphase : 4 models, each on one raw polyphase sub-image (same split, no DCT) -> does the transform matter?
  shard     : 4 models on full-res images, each sees 1/4 of the samples -> naive communication-free baseline
Ensemble weights are computed from validation loss (Eq. 13 of the paper).

python stn_experiments.py --dataset mnist   --epochs 15
python stn_experiments.py --dataset cifar10 --epochs 40
"""
import argparse, json, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F, torchvision

dev = "cuda"
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["mnist", "cifar10"], default="mnist")
ap.add_argument("--methods", default="full,spectral,polyphase,shard")
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--wd", type=float, default=5e-4)
ap.add_argument("--width", type=int, default=64)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--arch", choices=["cnn", "fc"], default="cnn")
ap.add_argument("--fc_full_width", type=int, default=4096)
ap.add_argument("--fc_branch_width", type=int, default=1024)
ap.add_argument("--parity_aug", action="store_true", help="augmentation that preserves 2x2 polyphase parity (even shifts; flip+1px)")
ap.add_argument("--noaug", action="store_true", help="no data augmentation (paper does not mention any)")
ap.add_argument("--upsample", action="store_true", help="upsample each band back to full res -> branch uses the exact baseline CNN")
ap.add_argument("--paper_opt", action="store_true", help="paper optimizer: Adam, constant lr 0.01, batch 64")
ap.add_argument("--tag", default="")
ap.add_argument("--adapt", action="store_true", help="adapt branch CNN to half-res input")
args = ap.parse_args()
torch.backends.cudnn.benchmark = True
torch.manual_seed(args.seed)
CIFAR = args.dataset == "cifar10"

# ------------------------------------------------------------------ data (kept on GPU, uint8 -> small)
if CIFAR:
    tr = torchvision.datasets.CIFAR10("./data", True, download=True)
    te = torchvision.datasets.CIFAR10("./data", False, download=True)
    Xall, Yall = torch.tensor(tr.data).permute(0, 3, 1, 2), torch.tensor(tr.targets)
    Xte, Yte = torch.tensor(te.data).permute(0, 3, 1, 2), torch.tensor(te.targets)
    MEAN, STD = [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]
else:
    tr = torchvision.datasets.MNIST("./data", True, download=True)
    te = torchvision.datasets.MNIST("./data", False, download=True)
    Xall, Yall, Xte, Yte = tr.data.unsqueeze(1), tr.targets, te.data.unsqueeze(1), te.targets
    MEAN, STD = [0.1307], [0.3081]
Xall, Yall, Xte, Yte = Xall.to(dev), Yall.to(dev), Xte.to(dev), Yte.to(dev)
perm = torch.randperm(len(Yall), device=dev)
Xtr, Ytr, Xva, Yva = Xall[perm[5000:]], Yall[perm[5000:]], Xall[perm[:5000]], Yall[perm[:5000]]
mean = torch.tensor(MEAN, device=dev).view(1, -1, 1, 1); std = torch.tensor(STD, device=dev).view(1, -1, 1, 1)


def prep(xb, train):
    """uint8 batch -> normalized float, with per-batch augmentation (crop+flip) for CIFAR."""
    x = (xb.float() / 255 - mean) / std
    if train and CIFAR and not args.noaug:
        n = x.shape[0]
        xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
        flip = torch.rand(n, device=dev) < 0.5
        if args.parity_aug:
            # rows/cols of crop keep original parity: plain crop needs even offsets; flipped crop needs odd col offset
            i, j = 2 * torch.randint(0, 5, (2,)).tolist()[0], 2 * torch.randint(0, 5, (1,)).item()
            jf = 2 * torch.randint(0, 4, (1,)).item() + 1
            plain = xp[:, :, i:i + 32, j:j + 32]
            flipped = xp.flip(3)[:, :, i:i + 32, jf:jf + 32]
            x = torch.where(flip.view(-1, 1, 1, 1), flipped, plain)
        else:
            i, j = torch.randint(0, 9, (2,)).tolist()          # one random shift per batch is cheap;
            x = xp[:, :, i:i + 32, j:j + 32]                    # add per-sample flips for diversity
            x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    return x


k_, n_ = torch.arange(4.).view(-1, 1), torch.arange(4.).view(1, -1)
DCT = torch.cos(math.pi * (2 * n_ + 1) * k_ / 8) * math.sqrt(0.5); DCT[0] /= math.sqrt(2); DCT = DCT.to(dev)


HAAR = torch.tensor([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]], device=dev) / 2.


def view(x, method, b):
    """What node b sees for a given method."""
    if method in ("full", "shard"):
        return x
    v = _view(x, method, b)
    return F.interpolate(v, scale_factor=2, mode="nearest") if args.upsample else v


def _view(x, method, b):
    subs = torch.stack([x[..., 0::2, 0::2], x[..., 0::2, 1::2], x[..., 1::2, 0::2], x[..., 1::2, 1::2]], 1)
    if method == "polyphase":
        return subs[:, b]
    if method == "haar":                                    # separable 2x2 DCT == Haar: LL, LH, HL, HH
        return torch.einsum("q,nqchw->nchw", HAAR[b], subs)
    return torch.einsum("q,nqchw->nchw", DCT[b], subs)     # spectral band b


# ------------------------------------------------------------------ model: 8-layer CNN (6 conv + 2 FC)
def make_model(c_in, half_res=False):
    """half_res + --adapt: drop the first pooling so a 16x16 branch keeps the same feature-map sizes
    as the full-res baseline after its first stage (branch still cheaper: stage 1 runs at 1/4 the pixels)."""
    if args.arch == "fc":                                   # 8-layer FC net, ReLU (paper Sec. V-B)
        d = c_in * (16 * 16 if half_res else 32 * 32) if CIFAR else c_in * (14 * 14 if half_res else 28 * 28)
        w = args.fc_branch_width if half_res else args.fc_full_width
        dims = [d] + [w] * 7
        layers = [nn.Flatten()]
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers, nn.Linear(w, 10)).to(dev)
    w = args.width
    pool1 = nn.Identity() if (half_res and args.adapt) else nn.MaxPool2d(2)
    blk = lambda a, b: [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
    return nn.Sequential(*blk(c_in, w), *blk(w, w), pool1,
                         *blk(w, 2 * w), *blk(2 * w, 2 * w), nn.MaxPool2d(2),
                         *blk(2 * w, 4 * w), *blk(4 * w, 4 * w), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(4 * w, 4 * w), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(4 * w, 10)
                         ).to(dev).to(memory_format=torch.channels_last)


@torch.no_grad()
def predict(m, X, method, b):
    m.eval()
    out = []
    for k in range(0, len(X), 2500):
        with torch.autocast("cuda", torch.bfloat16):
            out.append(m(view(prep(X[k:k + 2500], False), method, b)).float().softmax(1))
    return torch.cat(out)


def train_node(method, b, idx_pool):
    torch.manual_seed(args.seed * 100 + b)
    m = make_model(Xtr.shape[1], half_res=method not in ("full", "shard") and not args.upsample)
    macs = count_macs(m, view(prep(Xtr[:1], False), method, b))
    if args.paper_opt:
        opt = torch.optim.Adam(m.parameters(), 0.01)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    else:
        opt = torch.optim.AdamW(m.parameters(), args.lr, weight_decay=args.wd)
        steps = args.epochs * math.ceil(len(idx_pool) / args.bs)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.2)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(args.epochs):
        m.train()
        for idx in idx_pool[torch.randperm(len(idx_pool), device=dev)].split(args.bs):
            with torch.autocast("cuda", torch.bfloat16):
                loss = F.cross_entropy(m(view(prep(Xtr[idx], True), method, b)), Ytr[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    torch.cuda.synchronize(); t = time.time() - t0
    wdir = "weights"; os.makedirs(wdir, exist_ok=True)   # final weights (fp16) for release
    tag = f"{args.dataset}_{args.arch}_{method}_e{args.epochs}_s{args.seed}_b{b}{args.tag}"
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in m.state_dict().items()}, f"{wdir}/{tag}.pt")
    pva, pte = predict(m, Xva, method, b), predict(m, Xte, method, b)
    vloss = F.nll_loss(pva.clamp_min(1e-9).log(), Yva).item()
    acc = (pte.argmax(1) == Yte).float().mean().item()
    print(f"  {method:9s} node {b}: val_loss={vloss:.4f} test_acc={acc*100:.2f}% "
          f"MACs/img={macs/1e6:.1f}M time={t:.0f}s", flush=True)
    return dict(val_loss=vloss, test_acc=acc, time=t, macs=macs), pte, pva


def count_macs(m, x):
    """Multiply-accumulates per image for Conv2d/Linear layers."""
    total, hooks = [0], []
    def hk(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            total[0] += out[0].numel() * mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1] // mod.groups
        else:
            total[0] += mod.in_features * mod.out_features
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            hooks.append(mod.register_forward_hook(hk))
    m.eval()
    with torch.no_grad():
        m(x[:1])
    for h in hooks: h.remove()
    return total[0]


def learned_weights(Pva):
    """Simplex weights minimizing validation NLL of the mixture (post-hoc, no training communication)."""
    a = torch.zeros(Pva.shape[0], device=dev, requires_grad=True)
    opt = torch.optim.Adam([a], 0.05)
    for _ in range(300):
        w = a.softmax(0)
        loss = F.nll_loss((w.view(-1, 1, 1) * Pva).sum(0).clamp_min(1e-9).log(), Yva)
        opt.zero_grad(); loss.backward(); opt.step()
    return a.softmax(0).detach()


def stacked(Pva, P, epochs=300):
    """Learned combiner: linear layer on concatenated branch log-probs (4x10 -> 10), fit on validation only.
    Initialized to equal-weight log-prob averaging; L2-regularized toward that init."""
    B = Pva.shape[0]
    feat = lambda Q: Q.clamp_min(1e-9).log().permute(1, 0, 2).reshape(Q.shape[1], -1)
    Fva, Fte = feat(Pva), feat(P)
    lin = nn.Linear(B * 10, 10).to(dev)
    with torch.no_grad():
        init = torch.cat([torch.eye(10, device=dev) / B] * B, 1)
        lin.weight.copy_(init); lin.bias.zero_()
    opt = torch.optim.Adam(lin.parameters(), 0.01)
    for _ in range(epochs):
        loss = F.cross_entropy(lin(Fva), Yva) + 1e-3 * (lin.weight - init).pow(2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (lin(Fte).argmax(1) == Yte).float().mean().item()


def ensemble(losses, P, Pva):
    L = torch.tensor(losses); rank = torch.argsort(torch.argsort(L)) + 1
    out = {}
    for name, w in {"equal": torch.ones(len(L)), "inv_loss": 1 / L,
                    "geometric": 0.5 ** rank.float(), "best": (rank == 1).float()}.items():
        w = (w / w.sum()).to(dev)
        out[name] = ((w.view(-1, 1, 1) * P).sum(0).argmax(1) == Yte).float().mean().item()
    w = learned_weights(Pva)
    out["learned"] = ((w.view(-1, 1, 1) * P).sum(0).argmax(1) == Yte).float().mean().item()
    out["stacked"] = stacked(Pva, P)
    print("  learned weights:", [round(v, 3) for v in w.tolist()])
    return out


results = dict(config=vars(args))
all_idx = torch.arange(len(Ytr), device=dev)
for method in args.methods.split(","):
    print(f"== {method}", flush=True)
    B = 1 if method == "full" else 4
    nodes, probs, pvas = [], [], []
    shards = all_idx[torch.randperm(len(all_idx), device=dev)].chunk(4)
    for b in range(B):
        r, p, pv = train_node(method, b, shards[b] if method == "shard" else all_idx)
        nodes.append(r); probs.append(p); pvas.append(pv)
    ens = ensemble([r["val_loss"] for r in nodes], torch.stack(probs), torch.stack(pvas)) if B > 1 else {"single": nodes[0]["test_acc"]}
    par_time = max(r["time"] for r in nodes)
    results[method] = dict(nodes=nodes, ensemble=ens, parallel_time=par_time)
    print(f"  -> ensemble: " + "  ".join(f"{k}={v*100:.2f}%" for k, v in ens.items())
          + f"   | parallel wall-clock={par_time:.0f}s", flush=True)

os.makedirs("results", exist_ok=True)
json.dump(results, open(f"results/stn_{args.dataset}_{args.methods.replace(',', '-')}_s{args.seed}{'_adapt' if args.adapt else ''}_{args.arch}_w{args.width}{args.tag}.json", "w"), indent=2)

print("\n================ SUMMARY", args.dataset)
print(f"{'method':10s} {'best single node':>17s} {'ensemble(best scheme)':>22s} {'parallel time':>14s}")
for m in args.methods.split(","):
    r = results[m]
    print(f"{m:10s} {max(n['test_acc'] for n in r['nodes'])*100:16.2f}% "
          f"{max(r['ensemble'].values())*100:21.2f}% {r['parallel_time']:13.0f}s")
