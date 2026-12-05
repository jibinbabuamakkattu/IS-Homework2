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
