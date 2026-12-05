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
