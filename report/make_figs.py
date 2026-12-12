"""Regenerate report figures. Run from the project root: python report/make_figs.py"""
import json, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})
FULL, SPEC, GREY = '#3B6FB6', '#E07B39', '#9A9A9A'
OUT = 'report/figs/'
R = 'results/'
L = lambda f: json.load(open(R + f + '.json'))
def acc(d, m, k='inv_loss'):
    e = d[m]['ensemble']; return 100 * e.get(k, e.get('single'))

# ---------------------------------------------------------------- Fig 1: the spectral split
with open('data/cifar-10-batches-py/test_batch', 'rb') as fh:
    tb = pickle.load(fh, encoding='bytes')
img = tb[b'data'][7].reshape(3, 32, 32).transpose(1, 2, 0).astype(float) / 255
poly = np.stack([img[0::2, 0::2], img[0::2, 1::2], img[1::2, 0::2], img[1::2, 1::2]])
q = np.arange(4)
C = np.array([np.cos(np.pi * (2 * q + 1) * b / 8) for b in range(4)])
C[0] *= np.sqrt(1 / 4); C[1:] *= np.sqrt(2 / 4)
bands = np.einsum('bq,qhwc->bhwc', C, poly)
energy = (bands ** 2).sum((1, 2, 3)); energy = 100 * energy / energy.sum()
fig, axs = plt.subplots(1, 5, figsize=(3.3, 0.95), gridspec_kw=dict(wspace=0.08))
axs[0].imshow(img, interpolation='nearest'); axs[0].set_title('input', pad=2)
for b in range(4):
    x = bands[b].mean(-1)
    v = np.abs(x).max() if b else None
    axs[b + 1].imshow(x, cmap='gray' if b == 0 else 'RdBu_r', vmin=None if b == 0 else -v, vmax=v,
                      interpolation='nearest')
    axs[b + 1].set_title(f'band {b}', pad=2)
    axs[b + 1].set_xlabel(f'{energy[b]:.1f}% energy', labelpad=1, fontsize=6.5)
for a in axs: a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
plt.savefig(OUT + 'bands.pdf'); plt.close()

# ---------------------------------------------------------------- Fig 2: FC / CNN accuracy
rows = []
for arch in ['fc', 'cnn']:
    for ds, name in [('mnist', 'MNIST'), ('cifar10', 'CIFAR-10')]:
        runs = [L(f'stn_{ds}_full-spectral_s{s}_fc_w64') if arch == 'fc' else
                L(f'stn_{ds}_full-spectral-polyphase_s{s}_adapt') for s in range(3)]
        rows.append((f'{name}, {arch.upper()}', [acc(d, 'full') for d in runs], [acc(d, 'spectral') for d in runs]))
fig, axs = plt.subplots(1, 4, figsize=(6.9, 1.55), gridspec_kw=dict(wspace=0.45))
for ax, (n, f, s) in zip(axs, rows):
    m, sd = [np.mean(f), np.mean(s)], [np.std(f), np.std(s)]
    span = max(1.0, abs(m[0] - m[1]) * 2.2)          # same visual scale rule for every panel
    lo = min(m) - span * 0.55
    ax.bar([0, 1], m, yerr=sd, width=0.62, color=[FULL, SPEC], capsize=2.5, error_kw=dict(lw=0.7))
    for i in range(2):
        ax.text(i, m[i] + sd[i] + span * 0.04, f'{m[i]:.2f}', ha='center', va='bottom', fontsize=7)
    d = m[1] - m[0]
    ax.set_title(f'{n}   ($\\Delta$ {d:+.2f})', color='black')
    ax.set_ylim(lo, max(m) + span * 0.45); ax.set_xticks([0, 1], ['Full', 'Spectral'])
axs[0].set_ylabel('Test accuracy (%)')
plt.savefig(OUT + 'fc_cnn.pdf'); plt.close()

# ---------------------------------------------------------------- Fig 3: AlexNet ImageNet-100
A = lambda e: json.load(open(f'{R}alexnet_spectral/setting2_imagenet100_e{e}_bs128_lr0.01_fc4096-4096_s0/summary.json'))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.35, 1.55), gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.42))
x = np.array([0, 1]); w = 0.36
fu, sp = [65.44, 66.22], [64.70, 67.96]
b1 = a1.bar(x - w / 2, fu, w, color=FULL, label='Full')
b2 = a1.bar(x + w / 2, sp, w, color=SPEC, label='Spectral-4')
for bars in (b1, b2):
    for r in bars: a1.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.15, f'{r.get_height():.1f}',
                           ha='center', va='bottom', fontsize=6.5)
a1.set_xticks(x, ['30 ep', '60 ep']); a1.set_ylim(62, 69.5); a1.set_ylabel('Top-1 accuracy (%)')
a1.set_title('Ensemble vs. full', pad=3); a1.legend(frameon=False, loc='upper left', handlelength=1, borderaxespad=0)
br30, br60 = [64.18, 55.04, 32.92, 54.54], [65.80, 60.28, 42.92, 60.76]
xb = np.arange(4)
a2.bar(xb - w / 2, br30, w, color=GREY, label='30 ep')
a2.bar(xb + w / 2, br60, w, color=SPEC, label='60 ep')
for i in range(4):
    a2.text(xb[i] + w / 2, br60[i] + 0.8, f'+{br60[i]-br30[i]:.1f}', ha='center', va='bottom', fontsize=6.5)
a2.set_xticks(xb, ['0\n(low)', '1', '2\n(high)', '3']); a2.set_ylim(25, 84)
a2.set_xlabel('Spectral band', labelpad=1); a2.set_title('Single branches', pad=3)
a2.legend(frameon=False, loc='upper right', ncol=2, handlelength=1, borderaxespad=0, columnspacing=0.8)
plt.savefig(OUT + 'alexnet.pdf'); plt.close()
print('energy per band (%):', np.round(energy, 2))
