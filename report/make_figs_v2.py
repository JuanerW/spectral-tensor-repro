"""Report figures. Run from the repo root after CIFAR-10 is in data/: python report/make_figs_v2.py"""
import json, pickle
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .6, 'savefig.bbox': 'tight', 'savefig.pad_inches': .02})
OUT = 'report/figs/'
q = np.arange(4)
C = np.array([np.cos(np.pi * (2 * q + 1) * b / 8) for b in range(4)]) * np.sqrt(.5); C[0] /= np.sqrt(2)
split = lambda x: np.stack([x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]])
img = pickle.load(open('data/cifar-10-batches-py/test_batch', 'rb'), encoding='bytes')[b'data'][7]
img = img.reshape(3, 32, 32).transpose(1, 2, 0)
R0, C0 = 14, 8                                                  # example patch: red channel, rows 14-17, columns 8-11
patch = img[R0:R0 + 4, C0:C0 + 4, 0].astype(int)
P = split(patch); B = np.einsum('bq,qhw->bhw', C, P)
maps = split(img); bands = np.einsum('bq,qhwc->bhwc', C, maps.astype(float))
energy = (bands ** 2).sum((1, 2, 3)); energy *= 100 / energy.sum()
print('patch\n', patch, '\nfirst samples', P[:, 0, 0], '->', np.round(B[:, 0, 0], 1), '\nenergy', energy.round(1))
assert np.allclose(np.einsum('bq,bhw->qhw', C, B), P)          # perfect reconstruction

# Figure 1, same data and layout as figs/fig1_split.pdf (the version used in the report, which this does not overwrite)
W, H = 6.75, 2.47; INK, BLUE = '#1B2A41', '#1F5F8B'
COL = ['#C3DDF3', '#FBD9A8', '#BFE3CF', '#DCD0F2']              # polyphase index q = 0..3
fig = plt.figure(figsize=(W, H))
def axes(x, y, w, h): return fig.add_axes([x / W, y / H, w / W, h / H])
def text(x, y, s, **k): fig.text(x / W, y / H, s, ha='center', va='center', **{'color': INK, **k})
def arrow(x0, x1, y): fig.add_artist(matplotlib.patches.FancyArrowPatch((x0 / W, y / H), (x1 / W, y / H), transform=fig.transFigure,
                                     arrowstyle='-|>', mutation_scale=7, color=BLUE, lw=1))
def cells(x, y, w, h, M, color, fmt, k):
    """Draw matrix M; the top-left k x k block (the worked example) is outlined."""
    ax = axes(x, y, w, h); n = len(M); ax.set_xlim(0, n); ax.set_ylim(0, n); ax.axis('off')
    for r in range(n):
        for c in range(n):
            ax.add_patch(plt.Rectangle((c, n - 1 - r), 1, 1, fc=color(r, c), ec='white', lw=.8))
            ax.text(c + .5, n - .5 - r, fmt(M[r, c]), ha='center', va='center', fontsize=7, color=INK, weight='bold' if r < k and c < k else 'normal')
    ax.add_patch(plt.Rectangle((0, n - k), k, k, fc='none', ec=INK, lw=1.2, clip_on=False))
def picture(x, y, s, im, box, **k):
    ax = axes(x, y, s, s); ax.imshow(im, **k); ax.axis('off')
    ax.add_patch(plt.Rectangle((box[1] - .5, box[0] - .5), box[2], box[2], fc='none', ec='#FFD21F', lw=1.2))
num = lambda v: f'{v:.1f}'.removesuffix('.0').replace('-', '\u2212')
XM, XB = [1.28 + .575 * i for i in range(4)], [4.16 + .665 * i for i in range(4)]
for x, t, u in ((.54, '(a) Input image', '32 × 32 × 3'), (2.40, '(b) Polyphase maps', '16 × 16 × 3 per map'), (5.42, '(c) Spectral bands', '16 × 16 × 3 per band')):
    text(x, 2.37, t, fontsize=9.5, weight='bold'); text(x, 2.20, u, fontsize=7.5)
picture(.09, 1.20, .89, img, (R0, C0, 4)); arrow(1.03, 1.23, 1.64); arrow(3.60, 4.04, 1.56)
text(3.82, 1.83, '4-point'); text(3.82, 1.69, 'DCT-II', weight='bold'); text(3.82, 1.26, 'Energy', fontsize=7.5)
v = np.abs(bands[1:].mean(-1)).max()
for i in range(4):
    picture(XM[i], 1.39, .5, maps[i], (R0 // 2, C0 // 2, 2))
    text(XM[i] + .25, 1.99, f'$x_{{{i // 2}{i % 2}}}$', fontsize=9); text(XM[i] + .25, 1.26, f'$q={i}$', fontsize=7.5)
    picture(XB[i], 1.39, .5, bands[i].mean(-1), (R0 // 2, C0 // 2, 2), **(dict(cmap='gray') if i == 0 else dict(cmap='RdBu_r', vmin=-v, vmax=v)))
    text(XB[i] + .25, 1.99, f'$\\tilde x_{i}$', fontsize=9); text(XB[i] + .25, 1.26, f'{energy[i]:.1f}%', fontsize=7.5)
    cells(XM[i], .25, .5, .43, P[i], lambda r, c: COL[i], str, 1)
    cells(XB[i] - .06, .25, .62, .43, B[i], lambda r, c: '#EEF1F4', num, 1)
fig.add_artist(plt.Line2D([.005, .995], [1.10 / H] * 2, color='#A9BCCB', lw=.7))
text(.54, .96, '4 × 4 input patch', weight='bold'); text(2.40, .96, '2 × 2 samples per map', weight='bold'); text(5.42, .96, '2 × 2 coefficients per band', weight='bold')
cells(.07, .10, .94, .74, patch, lambda r, c: COL[2 * (r % 2) + c % 2], str, 2)
arrow(1.05, 1.24, .46); arrow(3.60, 4.04, .44); text(3.82, .56, 'DCT-II', fontsize=7.5); text(3.82, .31, 'Eq. (1)', fontsize=7.5)
plt.savefig(OUT + 'fig1_split_regenerated.pdf', bbox_inches=None); plt.savefig(OUT + 'fig1_preview.png', dpi=200, bbox_inches=None); plt.close()

A = lambda e: [100 * n['test_acc'] for n in json.load(open(
    f'results/alexnet_spectral/setting2_imagenet100_e{e}_bs128_lr0.01_fc4096-4096_s0/summary.json'))['spectral4']['nodes']]
b30, b60 = A(30), A(60); x = np.arange(4); w = .36
fig, a = plt.subplots(figsize=(3.25, 1.3))
a.bar(x - w/2, b30, w, color='#9A9A9A', label='30 epochs'); a.bar(x + w/2, b60, w, color='#E07B39', label='60 epochs')
for i in x: a.text(i + w/2, b60[i] + 1, f'+{b60[i]-b30[i]:.1f}', ha='center', fontsize=7)
a.set_xticks(x, ['Band 0\n(low-low)', 'Band 1\n(mainly vertical)', 'Band 2\n(high-high)', 'Band 3\n(mainly horizontal)'], fontsize=6.5)
a.set_ylim(20, 85); a.set_ylabel('Accuracy (%)'); a.legend(frameon=False, ncol=2, loc='upper right', borderaxespad=0)
plt.savefig(OUT + 'alexnet_branches.pdf'); plt.close()
