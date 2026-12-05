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

## 2026-12-05 - Step 3: checked the run script against the authors' scripts

| Difference found | Action |
|---|---|
| The trial run script used learning rate 0.001 for GraphSAGE; `main_sage.py` uses 0.0005. | Corrected. Trial results for GraphSAGE are not used. |
| The trial run script dropped the last incomplete training batch; the authors' scripts keep it. | Keep it (drop only if it would hold a single graph). |
| The authors' scripts create a learning-rate scheduler but never call it. | No scheduler is used. |
| The authors' scripts default to 300 epochs; the article says 100. | Epochs are set explicitly for each run. |

## 2026-12-05 - Step 4: prepared the experiment queue

- Scope: graph-level regression on the DFG dataset, targets DSP, LUT, FF, CP;
  models GraphSAGE, GCN and RGCN; 50 epochs, one seed.
- Additional experiment: GraphSAGE trained with 50 % and 25 % of the training data (DSP and CP).
  No experiment on the amount of training data was found in the article.
- All four DFG datasets were loaded and a short timing run made before starting.
- `repro/run_queue.ps1` runs the experiments in two parallel queues and can resume.
- The computer is set to not sleep while plugged in.

## 2026-12-05 - Step 5: changed the plan for the additional experiment

- The planned experiment (less training data) was replaced before any run: its direction is
  easy to guess. New plan: compare sum, mean and max graph pooling (GraphSAGE, DSP and CP).
  The article says "sum or mean pooling" and shows no comparison. To be confirmed with the lecturer.
- The run queue is split into three parts: main (GraphSAGE, GCN), pooling, RGCN.

## 2026-12-05 - Observation about the authors' model code

- In `sage.py` the node representation sums the layer outputs `0 ... num_layer-1`, which leaves
  out the output of the last convolution layer. Checked: with 5 layers, the 5th layer receives no
  gradient. `rgcn.py` uses the same summing loop. The code is kept unchanged.
- GraphSAGE does not use edge features (the edge encoder receives no gradient).
