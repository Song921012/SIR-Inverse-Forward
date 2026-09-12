# Results

This directory contains the generated numerical outputs used by the paper.

- `threshold_dynamics/`: extinction and persistence benchmark data and figures.
- `inverse_reconstruction/`: PDE-constrained inverse reconstruction and noise-robustness figures.
- `distributional_uq/`: distributional uncertainty quantification data and threshold-risk figures.
- `neural_inverse/`: neural UDE inverse outputs and trained transmission-network weights.
- `bundle_pinn/`: bundle PINN outputs and trained network weights.
- `convergence_summary.json`: grid and burn-in convergence checks.

The `.npz` files contain arrays used to draw the figures. The `.json` files contain compact numerical summaries. The `.pt` files contain trained PyTorch model weights. Rendered figures are stored as `.pdf` and `.png`; TIFF files are not tracked.
