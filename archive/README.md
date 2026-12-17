# Archive

Early scripts and exploratory runs. Nothing here is used for the report's numbers; `report_tables.ipynb` in the repo root
reads only `results/`.

- `spectral_repro.py`, `mnist_demo.py`, `fc_spectral.ipynb`, `fc_cnn_spectral.ipynb`, `plot_fc.py`: first versions, replaced by
  `stn_experiments.py` and `report_tables.ipynb`. Run `plot_fc.py` from the repo root.
- `results/mnist_*_dct.json`, `stn_cifar10.json`, `stn_mnist.json`, `*_haar-spectral.json`, `*_spectral_s*_cnn_w64.json`: CNN branches
  that keep the first pooling (no `--adapt`), or other early runs.
- `results/*_w32*`: CNN of width 32. `*_R2paper`: Adam with constant learning rate 0.01, batch 64,
  no augmentation. `*_R3up`: bands upsampled to full size. `*_P2parity_up`: the same, with
  augmentation that preserves the polyphase parity.
- `report/`: figure script and figures of the first report draft, replaced by `report/make_figs_v2.py`.
