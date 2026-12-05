# Journal

## 2026-12-05 - Step 1: source

- Downloaded the `GNN` folder of the authors' repository (246 MB) at commit `d751eb9`.
  The raw graph files (several GB) are not needed, because prepared datasets are included.

## 2026-12-05 - Step 2: software environment

- Windows 11, Intel i7-1165G7, 16 GB RAM, no CUDA GPU (training on CPU).
- Python 3.12.6 virtual environment; installation took 148 seconds.
- Exact versions in `requirements_installed.txt`.

## 2026-12-03 - Compatibility problems (found in an earlier trial run)

The authors' script `main_rgcn.py` was run on this computer in a separate test folder
before this project was set up. Logs: `logs/feasibility_2026-12-03/`.

| # | Error | Cause | Solution |
|---|---|---|---|
| 1 | `ModuleNotFoundError: No module named 'sklearn'` | The code imports scikit-learn, which was not in the install list used. | Added `scikit-learn` to `requirements.txt`. |
| 2 | `AttributeError: 'float' object has no attribute 'split'` | pandas reads the text `None` in `master.csv` as a missing value. | `keep_default_na=False` (`patches/01`). |
| 3 | `UnpicklingError: Weights only load failed` | Newer PyTorch refuses by default to load the prepared dataset files. | `weights_only=False` for the dataset file from the authors' repository (`patches/02`). |
| 4 | `RuntimeError: Parent directory model does not exist` | The script saves into a `model` folder that does not exist. | Own run script saves to its own folder (`repro/`). |

Also, `gnn.py` imports `torch_scatter` without using it. The line was removed instead of
installing another package (`patches/03`).
