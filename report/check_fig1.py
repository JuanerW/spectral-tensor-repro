"""Recompute the numbers in Figure 1 and the test-set band energies of Section 2. Run from the repo root: python report/check_fig1.py
Image: CIFAR-10 test image 7. Example patch: red channel, rows 14-17, columns 8-11."""
import numpy as np, torchvision

test = torchvision.datasets.CIFAR10('data', train=False, download=True).data.astype(float)      # 10000 x 32 x 32 x 3
img = test[7]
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

# Section 2: share of the raw-pixel energy (no mean subtraction), summed over the whole test set
x = np.stack([test[:, i::2, j::2] for i in (0, 1) for j in (0, 1)])
total = np.array([(np.tensordot(c, x, 1) ** 2).sum() for c in C]); total *= 100 / total.sum()
print('test-set energy per band (%)', total.round(2))
assert total.round(1).tolist() == [98.5, 0.7, 0.1, 0.6]
print('Section 2 energies OK')
