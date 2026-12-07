"""Compare the main runs with Table 2 of the article and show where the error comes from.

Run after the main queues have finished (prediction only, no training):
  .venv/Scripts/python.exe repro/summarise_results.py

Writes into results/:
  comparison_with_article.csv  test MAPE next to the article's DFG values
  error_by_target_size.txt     test error split by the size of the true value
"""
import argparse
import csv
import json
import os
import sys
import warnings

import numpy as np
import torch
from torch_geometric.loader import DataLoader

import run_experiment as R

warnings.filterwarnings("ignore")

TARGETS = ["dsp", "lut", "ff", "cp"]
# Article, Table 2, DFG columns (MAPE in %)
ARTICLE = {
    "sage": {"dsp": 15.18, "lut": 14.01, "ff": 17.11, "cp": 6.12},
    "gcn": {"dsp": 16.31, "lut": 16.49, "ff": 21.27, "cp": 6.12},
    "rgcn": {"dsp": 13.27, "lut": 13.03, "ff": 15.09, "cp": 6.14},
}
RESULTS = R.HERE.parent / "results"


def main():
    os.chdir(R.GNN_DIR)
    torch.set_num_threads(4)
    R.node_encoder.full_node_feature_dims = R.features.get_node_feature_dims()
    R.node_encoder.full_edge_feature_dims = R.features.get_edge_feature_dims()

    table, lines = [], []
    for target in TARGETS:
        data = R.PygGraphPropPredDataset(name=f"dfg_{target}")
        split = data.get_idx_split()
        train_set = data[split["train"]]
        loader = DataLoader(data[split["test"]], batch_size=64)
        for name in ARTICLE:
            tag = f"{name}_dfg_{target}_base_s0_f100_L5"
            saved = json.loads((RESULTS / f"{tag}_result.json").read_text())
            model = R.build_model(name, train_set, argparse.Namespace(layers=5, hidden=300, pooling="sum"))[0]
            checkpoint = torch.load(RESULTS / f"{tag}.ckpt", weights_only=False)  # written by run_experiment.py
            model.load_state_dict(checkpoint["best"]["state"])
            model.eval()
            with torch.no_grad():
                pairs = [(b.y.view(-1), model(b).view(-1)) for b in loader]
            true = torch.cat([y for y, _ in pairs]).double().numpy()
            predicted = torch.cat([p for _, p in pairs]).double().numpy()
            used = true != 0
            true, predicted = true[used], predicted[used]
            error = 100 * np.abs(predicted - true) / np.abs(true)

            table.append({
                "model": name,
                "target": target,
                "article_mape": ARTICLE[name][target],
                "my_mape": round(saved["test_mape"], 2),
                "difference": round(saved["test_mape"] - ARTICLE[name][target], 2),
                "my_median_error": round(float(np.median(error)), 2),
                "best_epoch": saved["best_epoch"],
            })
            lines.append(
                f"{name} {target}: mean error {error.mean():.2f} % (saved run: {saved['test_mape']:.2f} %), "
                f"median error {np.median(error):.2f} %, zero values left out: {int((~used).sum())}"
            )
            order = np.argsort(true, kind="stable")
            for number, part in enumerate(np.array_split(order, 5), start=1):
                lines.append(
                    f"    fifth {number}: true values {true[part].min():.4g} to {true[part].max():.4g}   "
                    f"mean error {error[part].mean():7.2f} %   share of all error {100 * error[part].sum() / error.sum():5.1f} %"
                )

    with (RESULTS / "comparison_with_article.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (RESULTS / "error_by_target_size.txt").write_text("\n".join(lines) + "\n")
    print((RESULTS / "comparison_with_article.csv").read_text())
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
