"""Train one (model, graph type, target, approach) combination from Wu et al., DAC 2022.

Model classes and prepared datasets come from the authors' repository (../code/GNN).
This runner adds: MAPE as reported in the article, resume after interruption,
and evaluation of CDFG models on the real-case programs.

Example:  python run_experiment.py --model rgcn --graphs dfg --target cp --epochs 100
"""
import argparse, csv, json, os, random, sys, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
GNN_DIR = HERE.parent / "code" / "GNN"
sys.path.insert(0, str(GNN_DIR))

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.utils import degree

import node_encoder, features, features_binary, features_numerical
from dataset_pyg import PygGraphPropPredDataset

FEATURES = {"base": (features, ""), "infused": (features_binary, "_binary"), "rich": (features_numerical, "_numerical")}


def build_model(name, train_set, a):
    kw = dict(num_tasks=1, num_layer=a.layers, emb_dim=a.hidden, drop_ratio=0.5, graph_pooling=a.pooling)
    if name == "rgcn":
        import rgcn
        return rgcn.Net(**kw), 0.001, 1e-5  # model, learning rate, weight decay (as in main_rgcn.py)
    if name == "pna":
        import pna
        deg = torch.zeros(80, dtype=torch.long)
        for g in train_set:
            d = degree(g.edge_index[1], num_nodes=g.num_nodes, dtype=torch.long)
            h = torch.bincount(d, minlength=deg.numel())
            if h.numel() > deg.numel():
                deg = torch.cat([deg, torch.zeros(h.numel() - deg.numel(), dtype=torch.long)])
            deg[: h.numel()] += h
        return pna.Net(deg=deg, **kw), 0.001, 0.0
    if name == "sage":
        import sage
        return sage.Net(**kw), 0.0005, 0.0  # as in main_sage.py
    from gnn import GNN
    return GNN(gnn_type=name, virtual_node=False, **kw), 0.001, 0.0  # as in main_gnn.py


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    y, p = [], []
    for b in loader:
        p.append(model(b).view(-1))
        y.append(b.y.view(-1))
    y, p = torch.cat(y).double().numpy(), torch.cat(p).double().numpy()
    nz = y != 0  # percentage error is undefined when the true value is zero
    return {
        "mape": float(100 * np.mean(np.abs(p[nz] - y[nz]) / np.abs(y[nz]))),
        "mae": float(np.mean(np.abs(p - y))),
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "zero_targets_excluded": int((~nz).sum()),
        "n": int(len(y)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rgcn", "pna", "sage", "gcn", "gin"], required=True)
    ap.add_argument("--graphs", choices=["dfg", "cdfg"], required=True)
    ap.add_argument("--target", choices=["dsp", "lut", "ff", "cp"], required=True)
    ap.add_argument("--approach", choices=list(FEATURES), default="base")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-fraction", type=float, default=1.0)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--pooling", choices=["sum", "mean", "max"], default="sum")  # sum is the code default
    ap.add_argument("--hidden", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results", help="results folder, relative to this script")
    ap.add_argument("--bench-batches", type=int, default=0, help="only time N training batches, then stop")
    a = ap.parse_args()

    os.chdir(GNN_DIR)
    # Treat subnormal numbers (below about 1e-38) as zero. Without this, RGCN training became
    # about 8 times slower on this CPU. Must be set before the first parallel computation.
    torch.set_flush_denormal(True)
    torch.set_num_threads(a.threads)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    feat, suffix = FEATURES[a.approach]
    node_encoder.full_node_feature_dims = feat.get_node_feature_dims()
    node_encoder.full_edge_feature_dims = feat.get_edge_feature_dims()

    dataset = PygGraphPropPredDataset(name=f"{a.graphs}_{a.target}{suffix}")
    split = dataset.get_idx_split()
    train_idx = split["train"]
    if a.train_fraction < 1:
        order = torch.randperm(len(train_idx), generator=torch.Generator().manual_seed(a.seed))
        train_idx = train_idx[order[: int(a.train_fraction * len(train_idx))]]
    train_set = dataset[train_idx]
    train_loader = DataLoader(train_set, batch_size=a.batch_size, shuffle=True,
                              drop_last=len(train_set) % a.batch_size == 1)  # a batch of one graph would fail
    valid_loader = DataLoader(dataset[split["valid"]], batch_size=64)
    test_loader = DataLoader(dataset[split["test"]], batch_size=64)

    model, learning_rate, weight_decay = build_model(a.model, train_set, a)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = torch.nn.MSELoss()

    if a.bench_batches:
        model.train()
        it = iter(train_loader)
        for i in range(a.bench_batches + 3):  # first 3 batches are warm-up
            if i == 3:
                t0 = time.time()
            b = next(it)
            optimizer.zero_grad(); loss_fn(model(b), b.y.view(-1, 1)).backward(); optimizer.step()
        per = (time.time() - t0) / a.bench_batches
        print(json.dumps({"model": a.model, "graphs": a.graphs, "threads": a.threads, "sec_per_batch": round(per, 4),
                          "batches_per_epoch": len(train_loader), "est_train_sec_per_epoch": round(per * len(train_loader), 1),
                          "parameters": sum(p.numel() for p in model.parameters())}))
        return

    tag = f"{a.model}_{a.graphs}_{a.target}_{a.approach}_s{a.seed}_f{int(a.train_fraction*100)}_L{a.layers}" + ("" if a.pooling == "sum" else f"_{a.pooling}")
    out = HERE / a.out
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path, curve_path = out / f"{tag}.ckpt", out / f"{tag}_curve.csv"
    start, best = 1, {"rmse": float("inf"), "epoch": 0, "state": None}
    if ckpt_path.exists():  # resume (file is written by this script only)
        c = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(c["model"]); optimizer.load_state_dict(c["optimizer"])
        torch.set_rng_state(c["rng"]); start, best = c["epoch"] + 1, c["best"]
        print(f"resuming from epoch {start}")
    else:
        curve_path.write_text("epoch,train_mse,valid_mape,valid_mae,valid_rmse,seconds\n")

    for epoch in range(start, a.epochs + 1):
        t0, total, count = time.time(), 0.0, 0
        model.train()
        for b in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(b), b.y.view(-1, 1))
            loss.backward(); optimizer.step()
            total += loss.item(); count += 1
        v = evaluate(model, valid_loader)
        if v["rmse"] < best["rmse"]:
            best = {"rmse": v["rmse"], "epoch": epoch, "state": {k: t.clone() for k, t in model.state_dict().items()}}
        secs = time.time() - t0
        with curve_path.open("a") as f:
            f.write(f"{epoch},{total/count:.5f},{v['mape']:.3f},{v['mae']:.4f},{v['rmse']:.4f},{secs:.1f}\n")
        print(f"epoch {epoch:3d}  train_mse {total/count:9.4f}  valid_mape {v['mape']:8.2f}%  valid_rmse {v['rmse']:.4f}  {secs:.0f}s", flush=True)
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state(),
                    "epoch": epoch, "best": best}, tmp)
        os.replace(tmp, ckpt_path)

    model.load_state_dict(best["state"])
    result = {**{k: v for k, v in vars(a).items() if k != "bench_batches"}, "best_epoch": best["epoch"]}
    result.update({f"test_{k}": v for k, v in evaluate(model, test_loader).items()})
    if a.graphs == "cdfg":  # same model on the real-case programs (generalisation test)
        real = PygGraphPropPredDataset(name=f"cdfg_{a.target}_all{suffix}")
        loader = DataLoader(real[real.get_idx_split()["test"]], batch_size=64)
        result.update({f"real_{k}": v for k, v in evaluate(model, loader).items()})
    (out / f"{tag}_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
