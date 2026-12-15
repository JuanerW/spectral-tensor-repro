"""AlexNet vs AlexNet-spectral (paper Sec. V-D), runs on Colab or locally.

Same recipe as Desktop/alexnet_spectral.py (the run we reproduced):
224x224 crop -> B = 4 (2x2) or 16 (4x4) polyphase sub-images -> DCT across them -> one AlexNet per band
(conv1 stride 4 -> 2 -> 1, then AdaptiveAvgPool2d(6) so every branch ends at 6x6x256), trained independently -> inverse-val-loss ensemble (Eq. 13).
SGD lr 0.01, momentum 0.9 nesterov, wd 5e-4, OneCycle (15% warmup), label smoothing 0.1, bf16 autocast.

  --setting 1   SMALL. Imagenette (10 ImageNet classes, ~9.5k train images), the subset we reproduced:
                bs 128, 30 epochs. Downloaded automatically, held in RAM (~2 GB).
  --setting 2   MEDIUM. ImageNet-100 (100 ImageNet classes, ~126k train images, 5k test images): bs 128, 30 epochs.
                Needs --data-root DIR with DIR/train/<wnid>/*.JPEG and DIR/val/<wnid>/*.JPEG (the notebook
                downloads it from Kaggle, ~16 GB). Decoded ONCE into a uint8 file on the local disk (~26 GB),
                then every epoch and every node reads that file, so JPEG decoding is no longer the bottleneck.
  --setting 3   FULL. ImageNet-1K (1000 classes, 1.28M train images): bs 256 (paper), 90 epochs.
                Needs --data-root DIR with DIR/train/<wnid>/*.JPEG and DIR/val/ either in class folders
                or flat + --val-csv LOC_val_solution.csv (Kaggle layout). Too big to cache, so decoded on the fly.
All settings train full + spectral4 + spectral16 by default.

Each setting writes to its own folder, so they can run at the same time in separate Colab windows.
Each node checkpoints every epoch; re-running the same command resumes.

Colab, one cell per window:
    from google.colab import drive; drive.mount('/content/drive')
    !python alexnet_spectral_colab.py --setting 1
    !python alexnet_spectral_colab.py --setting 2 --data-root /content/imagenet100
    !python alexnet_spectral_colab.py --setting 3 --data-root /content/imagenet
Split a setting across windows:  --nodes full   /   --nodes spectral4   /   --nodes spectral16:0-7  ...
Override anything:  --epochs 10 --bs 128 --methods full,spectral4
"""
import argparse, csv, json, math, os, sys, tarfile, time, urllib.request

# =============================================================================
# Step 0. Settings and command-line options
# -----------------------------------------------------------------------------
# A "setting" is a preset (dataset + epochs + batch size). Every value can still
# be overridden on the command line, e.g. --epochs 10.
# "holdout" is the part of the TRAIN set we keep aside to score each branch.
# Those scores become the ensemble weights (we never peek at the test set).
# =============================================================================
# holdout: a fraction (< 1) of the train set, or a number of images per class (>= 1).
# data: 'ram' = decode once, keep in RAM | 'cache' = decode once to a file on disk | 'stream' = decode every epoch.
SETTINGS = {
    1: dict(name='imagenette', epochs=30, bs=128, holdout=0.10, data='ram', root=''),
    2: dict(name='imagenet100', epochs=30, bs=128, holdout=50, data='cache', root='imagenet100'),
    3: dict(name='imagenet1k', epochs=90, bs=256, holdout=10, data='stream', root='imagenet'),
}
# Are we on Colab? `!python script.py` runs in a subprocess, so google.colab is not
# imported there; Colab's environment variables catch that case.
COLAB = 'google.colab' in sys.modules or 'COLAB_RELEASE_TAG' in os.environ or 'COLAB_GPU' in os.environ

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--setting', type=int, choices=[1, 2, 3], required=True)
ap.add_argument('--methods', default='full,spectral4,spectral16')
ap.add_argument('--nodes', default='', help='train only these: full, spectral4, spectral16:0-7, spectral4:2 (comma list)')
ap.add_argument('--epochs', type=int); ap.add_argument('--bs', type=int)
ap.add_argument('--lr', type=float, default=0.01); ap.add_argument('--wd', type=float, default=5e-4)
ap.add_argument('--fc', type=int, default=4096); ap.add_argument('--branch_fc', type=int, default=0)
ap.add_argument('--store', type=int, default=256)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--data-root', default='', help='settings 2/3: dataset folder with train/ and val/')
ap.add_argument('--val-csv', default='', help='setting 3: labels for a flat val/ folder (Kaggle LOC_val_solution.csv)')
ap.add_argument('--work-dir', default='')
ap.add_argument('--cache-dir', default='', help='where downloads and decoded caches go; use a fast SSD (random reads)')
ap.add_argument('--workers', type=int, default=os.cpu_count())
ap.add_argument('--quick', action='store_true', help='smoke test: 2 epochs, 2000 train images')
args = ap.parse_args()
S = SETTINGS[args.setting]
# Command-line values take priority; otherwise use the preset.
args.epochs = args.epochs or (2 if args.quick else S['epochs'])
args.bs = args.bs or S['bs']
if os.name == 'nt' and args.workers:
    args.workers = 0   # on Windows each worker re-runs the whole script at spawn, so load in the main process (Colab/Linux use workers)


# =============================================================================
# Step 1. Where to save results
# -----------------------------------------------------------------------------
# On Colab we save to Google Drive, so results survive a disconnect.
# Folder layout:  BASE/TAG/config.json, BASE/TAG/nodes/*.pt, BASE/TAG/summary.json
# TAG encodes the main hyperparameters, so different runs never overwrite each other.
# =============================================================================
def find_drive():
    """Return the MyDrive path if Google Drive is mounted (Colab only), else None."""
    if not COLAB:
        return None
    if not os.path.isdir('/content/drive/MyDrive'):
        try:
            from google.colab import drive; drive.mount('/content/drive')
        except Exception:
            pass
    if os.path.isdir('/content/drive/MyDrive'):
        return '/content/drive/MyDrive'
    print('WARNING: Colab detected but Google Drive is not mounted; results are lost if the runtime resets.\n'
          '         Run  from google.colab import drive; drive.mount("/content/drive")  in a cell first.')
    return None


drv = find_drive()
BASE = args.work_dir or (f'{drv}/alexnet_spectral' if drv else ('/content/alexnet_spectral' if COLAB else 'results/alexnet_spectral'))
TAG = f"setting{args.setting}_{S['name']}_e{args.epochs}_bs{args.bs}_lr{args.lr}_fc{args.fc}-{args.branch_fc or args.fc}_s{args.seed}{'_quick' if args.quick else ''}"
OUT = f'{BASE}/{TAG}'
DATA_DIR = args.cache_dir or ('/content/data' if COLAB else 'data')
os.makedirs(f'{OUT}/nodes', exist_ok=True); os.makedirs(DATA_DIR, exist_ok=True)
json.dump(vars(args), open(f'{OUT}/config.json', 'w'), indent=2)

# Heavy imports come after argument parsing, so `--help` is instant.
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF

dev = 'cuda'
torch.backends.cudnn.benchmark = True    # let cuDNN pick the fastest conv kernels (input size is fixed)
# Mixed precision: compute in 16-bit for a ~2x speedup. bf16 (A100/L4) needs no loss scaling;
# fp16 (T4) needs a GradScaler, see train_node().
AMP = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16   # T4 has no bf16
print(f"{'Colab' if COLAB else 'local'} | {torch.cuda.get_device_name()} | setting {args.setting} ({S['name']}) "
      f"| {args.epochs} ep, bs {args.bs}\noutput: {OUT}", flush=True)


# =============================================================================
# Step 2. Data
# -----------------------------------------------------------------------------
# All three data classes expose the same small interface, so the training code does
# not care which one it gets:
#   .nc                  number of classes
#   .n_train             number of training images
#   .train_batches()     yields (uint8 images on GPU, labels), shuffled
#   .eval_batches(split) yields uint8 images for split 'val' (holdout) or 'test'
#   .labels(split)       all labels of that split, in eval_batches order
# Images stay uint8 (4x smaller than float) until prep() runs on the GPU.
# =============================================================================
def load_image(path):
    """Same preprocessing as the reproduced run: resize short side to STORE, center crop, uint8 CHW."""
    im = Image.open(path); im.draft('RGB', (args.store, args.store)); im = im.convert('RGB')
    return TF.pil_to_tensor(TF.center_crop(TF.resize(im, args.store), args.store))


# ------------------------------------------------------------------ data, setting 1: Imagenette in RAM
class RamData:
    """Imagenette is small (~13k images), so we decode it once, save one tensor file,
    and keep everything in RAM. This removes the JPEG decoding bottleneck."""
    URL = 'https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz'

    def __init__(self):
        # Cache lookup order: local disk -> copy on Drive -> build from scratch (download + decode).
        cache = f'{DATA_DIR}/imagenette_s{args.store}.pt'
        drive_cache = f'{BASE}/data/imagenette_s{args.store}.pt'
        if not os.path.exists(cache) and os.path.exists(drive_cache):
            print('using cached tensor from', drive_cache); cache = drive_cache
        if not os.path.exists(cache):
            self.build(cache)
            if drv:
                os.makedirs(f'{BASE}/data', exist_ok=True); import shutil; shutil.copy(cache, drive_cache)
        D = torch.load(cache)
        Xall, Yall = D['train']; self.Xte, Yte = D['val']          # Imagenette "val" is the test set
        self.nc = len(D['classes'])
        # Split the train set into train + holdout with a fixed seed, so every branch sees the same split.
        p = torch.randperm(len(Yall), generator=torch.Generator().manual_seed(args.seed))
        nva = int(len(Yall) * S['holdout'])
        tr, va = p[nva:], p[:nva]
        if args.quick: tr = tr[:2000]
        # pin_memory: page-locked RAM makes CPU->GPU copies faster. This helps the eval copies (slices);
        # train batches use indexing (Xtr[idx]), which creates an ordinary unpinned copy.
        self.Xtr, self.Xva = Xall[tr].pin_memory(), Xall[va].pin_memory(); self.Xte = self.Xte.pin_memory()
        self.Ytr, self.Yva, self.Yte = Yall[tr].to(dev), Yall[va].to(dev), Yte.to(dev)
        self.n_train = len(tr)
        print(f'train {len(tr)}  holdout {nva}  test {len(Yte)}  classes {self.nc}', flush=True)

    def build(self, cache):
        src = f'{DATA_DIR}/imagenette2-320'
        if not os.path.isdir(src):
            print('downloading Imagenette ...', flush=True)
            tgz = f'{DATA_DIR}/imagenette2-320.tgz'; urllib.request.urlretrieve(self.URL, tgz)
            with tarfile.open(tgz) as t: t.extractall(DATA_DIR)
            os.remove(tgz)
        out = {}
        for split in ['train', 'val']:
            root = f'{src}/{split}'; classes = sorted(os.listdir(root)); xs, ys = [], []
            for c, name in enumerate(classes):
                for fn in sorted(os.listdir(f'{root}/{name}')):
                    xs.append(load_image(f'{root}/{name}/{fn}')); ys.append(c)
            out[split] = (torch.stack(xs), torch.tensor(ys)); print(split, tuple(out[split][0].shape), flush=True)
        out['classes'] = classes; torch.save(out, cache)

    def train_batches(self):
        for idx in torch.randperm(self.n_train).split(args.bs):
            yield self.Xtr[idx].to(dev, non_blocking=True), self.Ytr[idx.to(dev)]

    def eval_batches(self, split):
        X = self.Xva if split == 'val' else self.Xte
        for k in range(0, len(X), 250):
            yield X[k:k + 250].to(dev, non_blocking=True)

    def labels(self, split): return self.Yva if split == 'val' else self.Yte


# ------------------------------------------------------------------ data, setting 3: ImageNet streamed from disk
class Files(torch.utils.data.Dataset):
    """A list of (path, label). Each image is decoded when the DataLoader asks for it."""
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        try:
            return load_image(p), y
        except Exception:   # a few ImageNet files are broken; use a black image instead of crashing
            return torch.zeros(3, args.store, args.store, dtype=torch.uint8), y


class StreamData:
    """Full ImageNet (~1.28M images, ~140 GB) does not fit in RAM, so it is read from disk.
    DataLoader workers decode JPEGs in parallel; keep the data on the fast local Colab disk,
    not on Drive (Drive reads are far too slow)."""
    def __init__(self):
        root = args.data_root or (f"/content/{S['root']}" if COLAB else S['root'])
        if not os.path.isdir(f'{root}/train'):
            sys.exit(f'setting {args.setting} needs the dataset at {root}/train/<wnid>/*.JPEG (pass --data-root)')
        classes = sorted(os.listdir(f'{root}/train')); cid = {c: i for i, c in enumerate(classes)}
        self.nc = len(classes)
        # Holdout: the first h images of each class after a seeded shuffle (e.g. 10 per class).
        rng = np.random.default_rng(args.seed); train, hold = [], []
        for c in classes:
            fs = sorted(os.listdir(f'{root}/train/{c}')); fs = [fs[k] for k in rng.permutation(len(fs))]
            h = S['holdout'] if S['holdout'] >= 1 else int(len(fs) * S['holdout'])
            hold += [(f'{root}/train/{c}/{f}', cid[c]) for f in fs[:h]]
            train += [(f'{root}/train/{c}/{f}', cid[c]) for f in fs[h:]]
        if args.quick: train = [train[k] for k in rng.permutation(len(train))[:2000]]
        # Test set = official ImageNet val (50k for ImageNet-1K, 5k for ImageNet-100). Two layouts are supported:
        #   val/<wnid>/*.JPEG  (class folders)   or   val/*.JPEG + a CSV with labels (Kaggle).
        vdir = f'{root}/val'
        if all(os.path.isdir(f'{vdir}/{c}') for c in classes[:5]):
            test = [(f'{vdir}/{c}/{f}', cid[c]) for c in classes for f in sorted(os.listdir(f'{vdir}/{c}'))]
        else:
            if not args.val_csv: sys.exit('val/ is flat: pass --val-csv LOC_val_solution.csv (ImageId,PredictionString)')
            rows = list(csv.DictReader(open(args.val_csv)))
            test = sorted((f"{vdir}/{r['ImageId']}.JPEG", cid[r['PredictionString'].split()[0]]) for r in rows)
        self.sets = {'train': Files(train), 'val': Files(hold), 'test': Files(test)}
        self.y = {k: torch.tensor([y for _, y in self.sets[k].items], device=dev) for k in ('val', 'test')}
        self.n_train = len(train)
        print(f'train {len(train)}  holdout {len(hold)}  test {len(test)}  classes {self.nc}  workers {args.workers}', flush=True)

    def _dl(self, split, bs, shuffle):
        return torch.utils.data.DataLoader(self.sets[split], bs, shuffle=shuffle, num_workers=args.workers,
                                           pin_memory=True, prefetch_factor=4 if args.workers else None)

    def train_batches(self):
        for x, y in self._dl('train', args.bs, True):
            yield x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)

    def eval_batches(self, split):
        for x, _ in self._dl(split, 250, False):
            yield x.to(dev, non_blocking=True)

    def labels(self, split): return self.y[split]


# ------------------------------------------------------------------ data, setting 2: ImageNet-100 cached on disk
class CachedData(StreamData):
    """Same file lists as StreamData, but every image is decoded ONCE into a uint8 .npy file on the
    local disk (ImageNet-100: ~26 GB). Training then reads ready-made pixels from that file, which is
    several times faster than decoding JPEGs every epoch, and the cost is shared by all nodes.
    The file stays on /content (not Drive), so a new Colab runtime rebuilds it (~10-20 min).
    The file is read with plain file reads, not memory-mapped: mapping a 26 GB file makes the
    process's memory use grow with every page touched, which can exhaust RAM on a 50-80 GB machine."""
    IMG = None   # bytes per image, set in __init__

    def __init__(self):
        super().__init__()
        self.IMG = 3 * args.store * args.store
        self.files, self.offset, self.n = {}, {}, {}
        for split, ds in self.sets.items():
            f = f"{DATA_DIR}/{S['name']}_s{args.store}_seed{args.seed}_{split}{len(ds)}.npy"
            if not os.path.exists(f):
                self.build(ds, f, split)
            with open(f, 'rb') as fh:           # read the .npy header to find where the pixels start
                np.lib.format.read_magic(fh); np.lib.format.read_array_header_1_0(fh); self.offset[split] = fh.tell()
            self.files[split], self.n[split] = f, len(ds)
        self.Ytr = torch.tensor([y for _, y in self.sets['train'].items], device=dev)

    def build(self, ds, f, split):
        shape = (len(ds), 3, args.store, args.store)
        print(f'decoding {split}: {len(ds)} images -> {f} ({np.prod(shape)/1e9:.1f} GB, one time only)', flush=True)
        k, t0 = 0, time.time()
        with open(f + '.tmp', 'wb') as fh:      # write the .npy header, then append images in order
            np.lib.format.write_array_header_1_0(fh, dict(descr='|u1', fortran_order=False, shape=shape))
            for x, _ in torch.utils.data.DataLoader(ds, 256, num_workers=args.workers):   # workers decode in parallel
                fh.write(x.numpy().tobytes()); k += len(x)
                if k % 25600 < 256: print(f'  {k}/{len(ds)}  {k/(time.time()-t0):.0f} img/s', flush=True)
        os.replace(f + '.tmp', f)    # rename only when complete, so a half-written file is never used

    def _read(self, split, idx):
        """Read images idx (sorted array, or a slice) from the cache file into a uint8 tensor."""
        if isinstance(idx, slice):
            idx = np.arange(idx.start, min(idx.stop, self.n[split]))
        for attempt in range(30):        # retry when the OS is briefly out of memory (other programs running)
            try:
                out = np.empty((len(idx), 3, args.store, args.store), np.uint8); break
            except MemoryError:
                if attempt == 29: raise
                time.sleep(2)
        flat = out.reshape(len(idx), -1)
        with open(self.files[split], 'rb', buffering=0) as fh:
            k = 0
            while k < len(idx):          # merge runs of consecutive indices into one read
                j = k
                while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1: j += 1
                # Read in pieces of <= 8 images: one huge unbuffered read can fail with EINVAL on Windows
                # under memory pressure. On an error, reopen the file and retry.
                for c in range(k, j + 1, 8):
                    e = min(c + 8, j + 1)
                    for attempt in range(20):
                        try:
                            fh.seek(self.offset[split] + int(idx[c]) * self.IMG)
                            fh.readinto(memoryview(flat[c:e]).cast('B')); break
                        except OSError:
                            if attempt == 19: raise
                            time.sleep(3); fh.close(); fh = open(self.files[split], 'rb', buffering=0)
                k = j + 1
        return torch.from_numpy(out)

    def train_batches(self):
        # Shuffled batches; each batch's indices are sorted so the disk reads are more sequential.
        # A few threads read the next batches while the GPU trains on the current one.
        from concurrent.futures import ThreadPoolExecutor
        batches = [i.sort().values.numpy() for i in torch.randperm(self.n_train).split(args.bs)]
        with ThreadPoolExecutor(4) as ex:
            futs = [ex.submit(self._read, 'train', b) for b in batches[:4]]
            for k, b in enumerate(batches):
                x = futs[k].result()
                if k + 4 < len(batches): futs.append(ex.submit(self._read, 'train', batches[k + 4]))
                yield x.to(dev, non_blocking=True), self.Ytr[torch.from_numpy(b).to(dev)]

    def eval_batches(self, split):
        for k in range(0, self.n[split], 250):
            yield self._read(split, slice(k, k + 250)).to(dev, non_blocking=True)


D = {'ram': RamData, 'cache': CachedData, 'stream': StreamData}[S['data']]()

# =============================================================================
# Step 3. Pre-processing and the spectral split (the core idea of the paper)
# =============================================================================
# Standard ImageNet mean/std per RGB channel.
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def prep(x, train):
    """uint8 (N,3,S,S) on GPU -> normalized 224x224; random crop + flip when training, center crop otherwise."""
    x = x.float().div_(255); Sz = args.store
    if train:
        i, j = torch.randint(0, Sz - 224 + 1, (2,)).tolist()
        x = x[:, :, i:i + 224, j:j + 224]
        flip = torch.rand(x.shape[0], device=dev) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    else:
        o = (Sz - 224) // 2; x = x[:, :, o:o + 224, o:o + 224]
    return (x - MEAN) / STD


def dct_matrix(n):
    """Orthonormal DCT-II matrix (n x n). Row k is the k-th cosine basis vector.
    Orthonormal means M @ M.T = I: the transform loses no information."""
    k, m = torch.arange(float(n)).view(-1, 1), torch.arange(float(n)).view(1, -1)
    M = torch.cos(math.pi * (2 * m + 1) * k / (2 * n)) * math.sqrt(2 / n); M[0] /= math.sqrt(2)
    return M.to(dev)


DCTS = {4: dct_matrix(4), 16: dct_matrix(16)}


def n_branches(method):
    """'full' -> 1, 'spectral4' / 'polyphase4' -> 4, 'spectral16' -> 16."""
    return 1 if method == 'full' else int(method.removeprefix('spectral').removeprefix('polyphase'))


def view(x, method, b):
    """Band b of the B-point DCT across the polyphase sub-images (only that band is computed).

    Example, spectral4 (B = 4, r = 2) on a 224x224 image:
      1. Polyphase split: take every 2nd pixel starting at (0,0), (0,1), (1,0), (1,1).
         This gives 4 sub-images of 112x112. Together they hold every pixel exactly once.
      2. DCT across the 4 sub-images, pixel by pixel:
         band 0 = (scaled) average of the 4 sub-images  -> the low-frequency content,
         bands 1..3 = differences between them           -> the high-frequency detail.
      3. Branch b (its own AlexNet) only ever sees band b. Branches never talk to each other.

    Control 'polyphase4': step 1 only, so branch b gets the raw sub-image b (no DCT).
    """
    if method == 'full':
        return x                                         # baseline: one AlexNet on the whole image
    B = n_branches(method); r = math.isqrt(B)  # B = 4 -> r = 2 (2x2 grid), B = 16 -> r = 4
    subs = torch.stack([x[..., a::r, c::r] for a in range(r) for c in range(r)], 1)   # (N, B, 3, 224/r, 224/r)
    if method.startswith('polyphase'):
        return subs[:, b]
    # Weighted sum of the B sub-images with the weights of DCT row b,
    # i.e. output b of an orthonormal DCT across the B sub-images at each pixel position.
    return torch.einsum('q,nqchw->nchw', DCTS[B][b], subs)                      # (N, 3, 224/r, 224/r)


# =============================================================================
# Step 4. The model
# =============================================================================
def alexnet(res, fc):
    """Standard AlexNet. Only conv1's stride changes with the input size (4 / 2 / 1 for 224 / 112 / 56 px),
    so all branches reach a similar feature-map size before pooling (6x6 for full, 5x5 for spectral).
    AdaptiveAvgPool2d(6) then makes every branch 6x6x256, so the FC layers have the same shape.
    fc = width of the two hidden fully-connected layers (4096 in the original AlexNet)."""
    stride = {224: 4, 112: 2, 56: 1}[res]
    return nn.Sequential(
        nn.Conv2d(3, 64, 11, stride, 2), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2),
        nn.Conv2d(64, 192, 5, padding=2), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2),
        nn.Conv2d(192, 384, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2),
        nn.AdaptiveAvgPool2d(6), nn.Flatten(),          # force 6x6 (spectral branches arrive at 5x5)
        nn.Dropout(0.5), nn.Linear(256 * 36, fc), nn.ReLU(inplace=True),
        nn.Dropout(0.5), nn.Linear(fc, fc), nn.ReLU(inplace=True),
        nn.Linear(fc, D.nc)).to(dev).to(memory_format=torch.channels_last)


def count_macs(m, x):
    """Multiply-accumulates for one image (conv + linear layers), counted with forward hooks."""
    tot, hs = [0], []
    def hk(mod, i, o):
        tot[0] += (o[0].numel() * mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
                   if isinstance(mod, nn.Conv2d) else mod.in_features * mod.out_features)
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)): hs.append(mod.register_forward_hook(hk))
    m.eval()
    with torch.no_grad(): m(x[:1])
    for h in hs: h.remove()
    return tot[0]


# =============================================================================
# Step 5. Training one node
# -----------------------------------------------------------------------------
# A "node" is one network: 'full_b0' for the baseline, 'spectral4_b0' ... 'spectral4_b3', etc.
# Each node is trained on its own, so nodes can run on different GPUs / Colab windows.
# =============================================================================
@torch.no_grad()
def predict(m, split, method, b):
    """Class probabilities (softmax) for every image of a split."""
    m.eval(); out = []
    for xb in D.eval_batches(split):
        with torch.autocast('cuda', AMP):
            out.append(m(view(prep(xb, False), method, b)).float().softmax(1))
    return torch.cat(out)


def train_node(method, b):
    """Train node (method, band b) and return its results.
    Two files per node:  <name>_ckpt.pt = mid-training checkpoint (deleted when finished),
                         <name>.pt      = final result (holdout loss, test acc, test probabilities)."""
    name = f'{method}_b{b}'; done, ck = f'{OUT}/nodes/{name}.pt', f'{OUT}/nodes/{name}_ckpt.pt'
    if os.path.exists(done):        # already finished in an earlier run: just reload it
        r = torch.load(done, weights_only=False); print(f'  {name}: done earlier, test_acc={r["test_acc"]*100:.2f}%'); return r
    torch.manual_seed(args.seed * 100 + b)    # different init per branch, reproducible
    res = 224 if method == 'full' else 224 // math.isqrt(n_branches(method))
    m = alexnet(res, args.fc if method == 'full' else (args.branch_fc or args.fc))
    npar = sum(q.numel() for q in m.parameters())
    mc = count_macs(m, view(prep(torch.zeros(1, 3, args.store, args.store, dtype=torch.uint8, device=dev), False), method, b))
    # Optimizer + schedule. OneCycle: lr rises from lr/25 to lr over the first 15% of steps, then decays to ~0.
    opt = torch.optim.SGD(m.parameters(), args.lr, momentum=0.9, weight_decay=args.wd, nesterov=True)
    steps_ep = math.ceil(D.n_train / args.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_ep, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=AMP == torch.float16)   # no-op under bf16; its state is not checkpointed (fine for bf16)
    ep0, t_train = 0, 0.0
    if os.path.exists(ck):          # resume after a Colab disconnect
        s = torch.load(ck, map_location=dev, weights_only=False)
        m.load_state_dict(s['model']); opt.load_state_dict(s['opt']); sch.load_state_dict(s['sch'])
        ep0, t_train = s['epoch'], s['time']; print(f'  {name}: resuming at epoch {ep0}', flush=True)
    for ep in range(ep0, args.epochs):
        m.train(); torch.cuda.synchronize(); t0 = time.time(); tot = n = 0
        for xb, yb in D.train_batches():
            # image -> augment + normalize -> take band b -> AlexNet -> loss
            with torch.autocast('cuda', AMP):
                loss = F.cross_entropy(m(view(prep(xb, True), method, b)), yb, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            # .item() forces a GPU sync, so read the loss only every 20 steps
            tot += loss.item() if n % 20 == 0 else 0; n += 1
        torch.cuda.synchronize(); t_train += time.time() - t0
        avg = tot / math.ceil(n / 20)
        if not math.isfinite(avg):
            sys.exit(f'  {name}: loss {avg} at epoch {ep+1}, training diverged (lower --lr)')
        print(f'  {name} ep {ep+1}/{args.epochs} loss {avg:.3f} ({t_train:.0f}s)', flush=True)
        # Save to a .tmp file, then rename it, so a disconnect during saving cannot corrupt the checkpoint.
        torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), epoch=ep + 1, time=t_train), ck + '.tmp')
        os.replace(ck + '.tmp', ck)
    # Training done: score on the holdout (-> ensemble weight) and on the test set.
    # Keep the test probabilities so the ensemble can be computed later without the model.
    pva, pte = predict(m, 'val', method, b), predict(m, 'test', method, b)
    r = dict(val_loss=F.nll_loss(pva.clamp_min(1e-9).log(), D.labels('val')).item(),
             test_acc=(pte.argmax(1) == D.labels('test')).float().mean().item(),
             params=npar, macs=mc, time=t_train, pte=pte.half().cpu())
    torch.save(r, done)
    os.makedirs(f'{OUT}/weights', exist_ok=True)   # final weights (fp16), kept for release
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in m.state_dict().items()}, f'{OUT}/weights/{name}.pt')
    if os.path.exists(ck): os.remove(ck)
    print(f"  {method:10s} node {b:2d}: val_loss={r['val_loss']:.4f} test_acc={r['test_acc']*100:.2f}% "
          f"params={npar/1e6:.2f}M MACs/img={mc/1e6:.0f}M time={t_train:.0f}s", flush=True)
    return r


# =============================================================================
# Step 6. Ensemble: combine the branches of one spectral model
# -----------------------------------------------------------------------------
# Final prediction = argmax of a weighted average of the branch probabilities.
# Weighting schemes (weights are normalized to sum to 1):
#   equal      all branches the same
#   inv_loss   1 / holdout loss  (paper Eq. 13, the main number)
#   geometric  raw weights 1/2, 1/4, 1/8, ... by holdout-loss rank (best branch largest), then normalized
#   best       only the branch with the lowest holdout loss
# =============================================================================
def ensemble(nodes):
    P = torch.stack([r['pte'].to(dev).float() for r in nodes]); Yte = D.labels('test')
    # rank 1 = lowest holdout loss
    L = torch.tensor([r['val_loss'] for r in nodes]); rank = torch.argsort(torch.argsort(L)) + 1
    out = {}
    for k, w in {'equal': torch.ones(len(L)), 'inv_loss': 1 / L, 'geometric': 0.5 ** rank.float(), 'best': (rank == 1).float()}.items():
        w = (w / w.sum()).to(dev); out[k] = ((w.view(-1, 1, 1) * P).sum(0).argmax(1) == Yte).float().mean().item()
    return out


# =============================================================================
# Step 7. Main: pick the nodes, train them, summarize
# -----------------------------------------------------------------------------
# --nodes lets several Colab windows share the work, e.g.
#   window A: --nodes full      window B: --nodes spectral16:0-7      window C: --nodes spectral16:8-15
# All windows write to the same Drive folder; the summary only uses methods whose nodes are all finished.
# =============================================================================
methods = args.methods.split(',')
nbands = n_branches
jobs = [(mth, b) for mth in methods for b in range(nbands(mth))]
if args.nodes:
    keep = set()
    for spec in args.nodes.split(','):
        mth, _, rng_ = spec.partition(':')
        if rng_:
            lo, _, hi = rng_.partition('-'); keep |= {(mth, b) for b in range(int(lo), int(hi or lo) + 1)}
        else:
            keep |= {(mth, b) for b in range(nbands(mth))}
    jobs = [j for j in jobs if j in keep]
print('nodes to train:', ', '.join(f'{m}_b{b}' for m, b in jobs), flush=True)
for mth, b in jobs:
    train_node(mth, b)

# Summary (only methods whose nodes are all finished). Re-run with any --nodes to refresh it.
results = dict(config=vars(args))
print('\n================ SUMMARY (inv_loss ensemble)')
for mth in methods:
    files = [f'{OUT}/nodes/{mth}_b{b}.pt' for b in range(nbands(mth))]
    if not all(os.path.exists(f) for f in files):
        print(f'{mth:12s} {sum(map(os.path.exists, files))}/{len(files)} nodes finished, waiting for the rest'); continue
    nodes = [torch.load(f, weights_only=False) for f in files]
    ens = ensemble(nodes) if len(nodes) > 1 else {'single': nodes[0]['test_acc']}
    for r in nodes: r.pop('pte')
    results[mth] = dict(nodes=nodes, ensemble=ens, total_params=sum(r['params'] for r in nodes),
                        parallel_time=max(r['time'] for r in nodes))
    print(f"{mth:12s} best node {max(r['test_acc'] for r in nodes)*100:6.2f}%  "
          f"ensemble {ens.get('inv_loss', ens.get('single'))*100:6.2f}%  "
          f"total params {results[mth]['total_params']/1e6:6.1f}M  parallel time {results[mth]['parallel_time']:.0f}s")
    if len(nodes) > 1:
        print('             all schemes: ' + '  '.join(f'{k}={v*100:.2f}%' for k, v in ens.items()))
json.dump(results, open(f'{OUT}/summary.json', 'w'), indent=2)
print('saved', f'{OUT}/summary.json')
