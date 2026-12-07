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

## 2026-12-05 - Step 6: main runs (GraphSAGE and GCN)

- Starting `.\repro\run_queue.ps1 -Lane A` from Command Prompt only opened the script as a
  text file. Solution: `pwsh -ExecutionPolicy Bypass -File .\repro\run_queue.ps1 -Lane A`.
- Two queues in parallel, 10:13 to 16:50; all 8 runs finished (about 80 to 170 s per epoch).
- Test MAPE in %; article values are Table 2, DFG:

| Target | SAGE article | SAGE mine | GCN article | GCN mine |
|---|---|---|---|---|
| DSP | 15.18 | 17.66 | 16.31 | 19.01 |
| LUT | 14.01 | 48.82 | 16.49 | 62.38 |
| FF | 17.11 | 51.96 | 21.27 | 57.82 |
| CP | 6.12 | 6.67 | 6.12 | 6.79 |

- DSP and CP are close to the article. LUT and FF were not reproduced.
- GraphSAGE has a lower error than GCN on all four targets (CP almost equal).

## 2026-12-05 - Step 7: looked into the LUT and FF difference

- LUT labels range from 0.001 to 11.5 and FF from 0.002 to 17.3 (I found no stated unit).
  Training minimises the squared error, so very small values count little in training
  but a lot in a percentage error.
- LUT and FF: the smallest fifth of test programs has a mean error of about 200 to 270 %
  and gives 83 to 87 % of the total error. The median error is 7.6 to 10.1 %.
  Details: `results/error_by_target_size.txt` (made by `repro/summarise_results.py`).
- The authors' code reports RMSE; I found no MAPE calculation in it. I do not know how the
  article treated very small values, so the cause of the gap to the article is not proven.
- Zero labels are left out of MAPE (percentage error is undefined). No other values were
  removed.

## 2026-12-06 - Step 8: additional experiment, graph pooling (GraphSAGE, DSP and CP)

- The article says "sum or mean pooling" and shows no comparison. Same setting as the main
  runs (50 epochs, seed 0), only the pooling changed. Sum = the main runs.
- Problem: Windows restarted itself for an update at 02:31 and stopped the last run
  (CP, max pooling, after epoch 46 of 50). Solution: the same command was started again; the
  run continued from the saved epoch 46 and finished.
- Test results:

| Target | Pooling | MAPE % | RMSE | Best epoch |
|---|---|---|---|---|
| DSP | sum | 17.66 | 2.077 | 41 |
| DSP | mean | 20.59 | 2.523 | 38 |
| DSP | max | 64.03 | 7.216 | 48 |
| CP | sum | 6.67 | 0.672 | 47 |
| CP | mean | 6.66 | 0.666 | 37 |
| CP | max | 14.57 | 1.292 | 36 |

- Sum is best for DSP. Sum and mean are practically equal for CP (6.67 and 6.66). Max is
  clearly worst for both. Only one seed was run, so the variation between runs was not measured.
- Possible reason (not tested): DSP is a count of units, which a sum of node contributions can
  follow, while max keeps only the largest node value. The DSP max run had its best epoch at 48
  of 50, so it may not have finished learning.

## 2026-12-07 - Step 9: RGCN training became about 7 times slower

- RGCN epochs took about 270 to 350 s, then about 1750 to 2150 s from around epoch 8, in both
  queues. Starting the runs again (resume) did not help.
- Checked: laptop on mains power, 4.6 GB RAM free, processor at normal speed, no thermal limit.
  A first guess (Windows lowering power while unattended) was wrong.
- Cause: the saved RGCN models held many subnormal numbers (about 21 000 weights and 117 000
  optimiser momentum values), which this CPU processes very slowly. The GraphSAGE model that
  was checked has none. RGCN is the only one of the three trained with weight decay (1e-5);
  that this produces the tiny numbers is my assumption, not tested.
- Test from the saved DSP model: 5.06 s per batch before, 0.60 s with
  `torch.set_flush_denormal(True)`.
- Solution: that line was added to `repro/run_experiment.py`; the RGCN runs were resumed.
  The earlier RGCN epochs ran without it, and so did all GraphSAGE and GCN runs.
- Effect on results, checked: from the same saved DSP model, 20 training batches with and
  without flushing (same random seed) gave identical predictions for all 1912 test programs
  (MAPE 16.79959 % both times). This covers 20 batches, not a whole training run.

## 2026-12-07 - Step 10: RGCN results

- All four RGCN runs finished (DSP and LUT by 17:27, FF and CP by 17:41). Flushing of tiny
  numbers was active for DSP from epoch 25, FF from epoch 24, and all of LUT and CP.
- One epoch in each queue took 4480 s: the Windows power log shows the laptop in standby from
  about 15:26 to 16:31. Training continued afterwards.
- Test MAPE in %, article = Table 2, DFG:

| Target | Article | Mine |
|---|---|---|
| DSP | 13.27 | 16.83 |
| LUT | 13.03 | 59.00 |
| FF | 15.09 | 47.79 |
| CP | 6.14 | 6.80 |

- Of my three models, RGCN is best for DSP and FF, but not for LUT (GraphSAGE 48.82) or CP
  (GraphSAGE 6.67, all three within 0.13). The article's advantage of RGCN was therefore only
  partly reproduced (one seed each).
