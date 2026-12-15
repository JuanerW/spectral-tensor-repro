"""Figures for main_v2.tex. Run from the project root: python report/make_figs_v2.py"""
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
patch = np.round(img.mean(-1)[8:12, 4:8]).astype(int)
P = split(patch); B = np.einsum('bq,qhw->bhw', C, P)
print('patch\n', patch, '\nfirst samples', P[:, 0, 0], '->', np.round(B[:, 0, 0], 1))
assert np.allclose(np.einsum('bq,bhw->qhw', C, B), P)          # perfect reconstruction

COL = ['#BFD3EC', '#F6CFB2', '#C9E3C4', '#E3CDE8']              # polyphase index q = 0..3
fig = plt.figure(figsize=(6.9, 1.75))
def cells(ax, M, color, fmt, hl=None, fs=7):
    n = len(M)
    for r in range(n):
        for c in range(n):
            ax.add_patch(plt.Rectangle((c, n - 1 - r), 1, 1, fc=color(r, c), ec='white', lw=1))
            ax.text(c + .5, n - .5 - r, fmt(M[r, c]), ha='center', va='center', fontsize=fs,
                    weight='bold' if hl and hl(r, c) else 'normal')
    ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_aspect('equal'); ax.axis('off')
num = lambda v: f'{v:.1f}'.replace('-', '−')
a = fig.add_axes([0, .10, .19, .72])
cells(a, patch, lambda r, c: COL[2 * (r % 2) + c % 2], str, lambda r, c: r < 2 and c < 2)
fig.text(.095, .93, r'$4\times4$ input patch $x$', ha='center')
for i in range(4):
    r, c = divmod(i, 2)
    for x0, M, f, col, name in ((.245, P, str, COL[i], f'$x_{i}$'), (.475, B, num, '#E4E4E4', f'$\\tilde x_{i}$')):
        s = .078 if x0 < .4 else .105
        a = fig.add_axes([x0 + c * (s + .012), .47 - r * .44, s, .36])
        a.set_aspect('auto'); cells(a, M[i], lambda *_: col, f, lambda r, c: r == 0 and c == 0, 6.5)
        a.set_aspect('auto'); a.set_title(name, pad=1.5, fontsize=7.5)
fig.text(.329, .955, 'Step 1: polyphase', ha='center'); fig.text(.586, .955, 'Step 2: 4-point DCT-II', ha='center')
for x in (.197, .423):
    fig.text(x + .018, .43, r'$\rightarrow$', ha='center', va='center', fontsize=13)
bands = np.einsum('bq,qhw->bhw', C, split(img.mean(-1)))
ims = [img, *bands]; tit = ['input', 'band 0', 'band 1', 'band 2', 'band 3']
sub = ['', 'low-low', 'vertical', 'high-high', 'horizontal']
pos = [(.735, .30, .0), *[(.825 + .09 * (k % 2), .50 - .48 * (k // 2), 0) for k in range(4)]]
for k, (x0, y0, _) in enumerate(pos):
    a = fig.add_axes([x0, y0, .085, .335]); v = np.abs(ims[k]).max()
    if k == 0: a.imshow(img)
    elif k == 1: a.imshow(ims[k], cmap='gray')
    else: a.imshow(ims[k], cmap='RdBu_r', vmin=-v, vmax=v)
    a.axis('off'); a.set_title(tit[k] if k == 0 else f'{k-1}: {sub[k]}', pad=1.5, fontsize=7)
plt.savefig(OUT + 'fig1_split_v2.pdf'); plt.savefig('report/figs/fig1_v2.png', dpi=200); plt.close()

A = lambda e: [100 * n['test_acc'] for n in json.load(open(
    f'results/alexnet_spectral/setting2_imagenet100_e{e}_bs128_lr0.01_fc4096-4096_s0/summary.json'))['spectral4']['nodes']]
b30, b60 = A(30), A(60); x = np.arange(4); w = .36
fig, a = plt.subplots(figsize=(3.25, 1.3))
a.bar(x - w/2, b30, w, color='#9A9A9A', label='30 epochs'); a.bar(x + w/2, b60, w, color='#E07B39', label='60 epochs')
for i in x: a.text(i + w/2, b60[i] + 1, f'+{b60[i]-b30[i]:.1f}', ha='center', fontsize=7)
a.set_xticks(x, ['Band 0\n(low-low)', 'Band 1\n(mainly vertical)', 'Band 2\n(high-high)', 'Band 3\n(mainly horizontal)'], fontsize=6.5)
a.set_ylim(20, 85); a.set_ylabel('Accuracy (%)'); a.legend(frameon=False, ncol=2, loc='upper right', borderaxespad=0)
plt.savefig(OUT + 'alexnet_branches.pdf'); plt.close()
