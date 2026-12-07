# Intelligent Systems - Homework 2

Reproducing experiments from a scientific article: predicting FPGA resource use
(DSP, LUT, FF) and timing (CP) from program graphs with graph neural networks.

## Sources

- Article: N. Wu, H. Yang, Y. Xie, P. Li, C. Hao, "High-Level Synthesis Performance
  Prediction using GNNs: Benchmarking, Modeling, and Advancing", DAC 2022,
  https://arxiv.org/abs/2201.06848
- Authors' code: https://github.com/lydiawunan/HLS-Perf-Prediction-with-GNNs
  (MIT licence), commit `d751eb9349f2bf3671046a158004fd0500469e3b`.
  Only the `GNN` folder is downloaded, into `code/`. It is not copied here.

## Results

Graph-level regression on the DFG dataset; 50 epochs, one seed, CPU only.
Test error (MAPE, %), shown as article (Table 2) / this reproduction:

| Target | GraphSAGE | GCN | RGCN |
|---|---|---|---|
| DSP | 15.18 / 17.66 | 16.31 / 19.01 | 13.27 / 16.83 |
| CP | 6.12 / 6.67 | 6.12 / 6.79 | 6.14 / 6.80 |
| LUT | 14.01 / 48.82 | 16.49 / 62.38 | 13.03 / 59.00 |
| FF | 17.11 / 51.96 | 21.27 / 57.82 | 15.09 / 47.79 |

DSP and CP are close to the article. LUT and FF were not reproduced: designs with very
small true values cause over 80 % of that error (`results/error_by_target_size.txt`).

Additional experiment, not shown in the article: graph pooling with GraphSAGE (MAPE, %).

| Pooling | DSP | CP |
|---|---|---|
| sum | 17.66 | 6.67 |
| mean | 20.59 | 6.66 |
| max | 64.03 | 14.57 |

## What is here

| Path | Content |
|---|---|
| `JOURNAL.md` | Steps, problems and solutions |
| `patches/` | Changes made to the authors' code |
| `repro/` | Scripts that run the experiments |
| `results/` | Results of the runs |
| `logs/` | Terminal output |

## How to run (Windows, PowerShell 7)

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/lydiawunan/HLS-Perf-Prediction-with-GNNs.git code
git -C code fetch --depth 1 origin d751eb9349f2bf3671046a158004fd0500469e3b
git -C code checkout d751eb9349f2bf3671046a158004fd0500469e3b
git -C code sparse-checkout set GNN
git -C code apply ../patches/01_pandas_master_csv.patch ../patches/02_torch_load.patch ../patches/03_unused_torch_scatter.patch
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then, in two separate windows:

```
pwsh -ExecutionPolicy Bypass -File .\repro\run_queue.ps1 -Lane A
pwsh -ExecutionPolicy Bypass -File .\repro\run_queue.ps1 -Lane B
```

Without `-Part`, GraphSAGE and GCN are run. Add `-Part pooling` for the additional
experiment or `-Part rgcn` for RGCN. After the main runs, compare with the article
(prediction only):

```
.\.venv\Scripts\python.exe repro\summarise_results.py
```
