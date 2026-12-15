"""Recompute the numbers in Figure 1. Run from the repo root: python report/check_fig1.py
Image: CIFAR-10 test image 7. Example patch: red channel, rows 14-17, columns 8-11."""
import numpy as np, torchvision

img = torchvision.datasets.CIFAR10('data', train=False, download=True).data[7].astype(float)   # 32 x 32 x 3
q = np.arange(4)
C = np.sqrt(.5) * np.cos(np.pi * (2 * q + 1) * q[:, None] / 8); C[0] /= np.sqrt(2)             # orthonormal DCT-II
split = lambda x: np.stack([x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]])       # polyphase maps

patch = img[14:18, 8:12, 0]
x = split(patch); X = np.tensordot(C, x, 1)
print('patch\n', patch.astype(int), '\nDCT bands 0-3\n', X.round(1))
assert np.allclose(x[:, 0, 0], [93, 73, 158, 118])
assert np.allclose(X[:, 0, 0], [221, -39.3, -10, 48.8], atol=.05)
assert np.allclose(np.tensordot(C.T, X, 1), x)                  # C is orthogonal: perfect reconstruction

energy = (np.tensordot(C, split(img), 1) ** 2).sum((1, 2, 3)); energy *= 100 / energy.sum()
print('energy per band (%)', energy.round(1))
assert round(energy[0], 1) == 98.9
print('Figure 1 numbers OK')
