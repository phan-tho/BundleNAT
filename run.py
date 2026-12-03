import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import load_data
from model import BundleNAT, MatrixFactorization


def parse_args():
    parser = argparse.ArgumentParser(description="Simple BundleNAT training pipeline")
    parser.add_argument("-dataset", "--dataset", default="dummy",
                        choices=["dummy", "youshu", "netease", "custom"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--bundle-size", type=int, default=5)
    parser.add_argument("--candidate-size", type=int, default=100)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--gcn-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pretrain-epochs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    for name in ["embedding_dim", "heads", "layers", "gcn_layers", "pretrain_epochs",
                 "epochs", "batch_size", "threads"]:
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if (2 * args.embedding_dim) % args.heads:
        parser.error("2 * embedding-dim must be divisible by heads")
    if not 0 <= args.dropout < 1 or args.lr <= 0 or args.weight_decay < 0:
        parser.error("Need 0 <= dropout < 1, lr > 0, weight-decay >= 0")
    return args


def multi_hot(targets, num_items):
    labels = torch.zeros(targets.size(0), num_items, device=targets.device)
    return labels.scatter_(1, targets, 1.0)


def predict(logits, candidates, bundle_size):
    candidate_scores = logits.gather(1, candidates)
    positions = candidate_scores.topk(bundle_size, dim=1).indices
    return candidates.gather(1, positions)


@torch.no_grad()
def evaluate(model, loader, criterion, device, bundle_size):
    model.eval()
    total_loss, hits, overlaps, exact, count = 0.0, 0, 0, 0, 0
    compatibility = model.compatibility(model.graph)
    for users, candidates, targets in loader:
        users, candidates, targets = [x.to(device) for x in (users, candidates, targets)]
        logits = model(users, candidates, compatibility)
        labels = multi_hot(targets, logits.size(1))
        total_loss += criterion(logits, labels).item() * len(users)
        predicted = predict(logits, candidates, bundle_size)
        correct = (predicted.unsqueeze(2) == targets.unsqueeze(1)).any(dim=2).sum(dim=1)
        hits += correct.sum().item()
        overlaps += (correct > 0).sum().item()
        exact += (correct == bundle_size).sum().item()
        count += len(users)
    precision = hits / (count * bundle_size)
    return {
        "loss": total_loss / count,
        "precision@k": precision, "recall@k": precision,
        "hit@k": overlaps / count, "exact_match": exact / count,
    }


def format_metrics(metrics):
    return " ".join(f"{key}={value:.4f}" for key, value in metrics.items())


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | Dataset: {args.dataset}")

    # 1. Prepare user-item interactions, bundle examples, and training-only graph.
    data = load_data(args.dataset, args.data_dir, args.bundle_size,
                     args.candidate_size, args.seed)
    loaders = {
        split: DataLoader(data[split], batch_size=args.batch_size,
                          shuffle=split in {"train", "bpr"})
        for split in ["bpr", "train", "val", "test"]
    }
    print(f"Users={data['num_users']} Items={data['num_items']} "
          f"Train/Val/Test={len(data['train'])}/{len(data['val'])}/{len(data['test'])} "
          f"Graph edges={data['graph']._nnz()}")

    # 2. Pretrain preference embeddings with MF-BPR.
    preference = MatrixFactorization(data["num_users"], data["num_items"],
                                     args.embedding_dim).to(device)
    optimizer = torch.optim.Adam(preference.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    pretrain_history = []
    for epoch in range(1, args.pretrain_epochs + 1):
        preference.train()
        total_loss = 0.0
        for users, positives, negatives in loaders["bpr"]:
            users, positives, negatives = [x.to(device) for x in (users, positives, negatives)]
            loss = preference.bpr_loss(users, positives, negatives)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(users)
        mean_loss = total_loss / len(data["bpr"])
        pretrain_history.append(mean_loss)
        print(f"BPR {epoch:03d}/{args.pretrain_epochs}: loss={mean_loss:.4f}")

    # 3. Freeze preference embeddings; train GCN + encoder + one-shot decoder.
    model = BundleNAT(preference, data["graph"], args.heads, args.layers,
                      args.gcn_layers, args.dropout).to(device)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()
    best_recall = -1.0
    history = []
    checkpoint_path = args.output_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for users, candidates, targets in loaders["train"]:
            users, candidates, targets = [x.to(device) for x in (users, candidates, targets)]
            logits = model(users, candidates)
            loss = criterion(logits, multi_hot(targets, data["num_items"]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(users)
        train_loss = total_loss / len(data["train"])
        val = evaluate(model, loaders["val"], criterion, device, args.bundle_size)
        history.append({"epoch": epoch, "train_loss": train_loss, "val": val})
        print(f"NAT {epoch:03d}/{args.epochs}: train_loss={train_loss:.4f} | "
              f"val {format_metrics(val)}")
        if val["recall@k"] > best_recall:
            best_recall = val["recall@k"]
            torch.save({
                "model": model.state_dict(), "epoch": epoch, "val": val,
                "args": {k: str(v) if isinstance(v, Path) else v
                         for k, v in vars(args).items()},
                "num_users": data["num_users"], "num_items": data["num_items"],
                "user_ids": data["user_ids"], "item_ids": data["item_ids"],
            }, checkpoint_path)

    # 4. Restore the best validation checkpoint and evaluate the test split once.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    test = evaluate(model, loaders["test"], criterion, device, args.bundle_size)
    print(f"\nBest epoch: {checkpoint['epoch']} | Test {format_metrics(test)}")
    result = {
        "config": checkpoint["args"], "best_epoch": checkpoint["epoch"],
        "best_val": checkpoint["val"], "test": test,
        "bpr_loss": pretrain_history, "history": history,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2))

    # 5. Show one generated bundle using original dataset IDs.
    model.eval()
    user, candidates, target = data["test"][0]
    with torch.no_grad():
        logits = model(user.view(1).to(device), candidates.unsqueeze(0).to(device))
        generated = predict(logits, candidates.unsqueeze(0).to(device), args.bundle_size)[0]
    item_ids = data["item_ids"]
    print(f"User: {data['user_ids'][user.item()]}")
    print(f"Target:    {[item_ids[i] for i in target.tolist()]}")
    print(f"Generated: {[item_ids[i] for i in generated.tolist()]}")
    print(f"Saved: {checkpoint_path} and {args.output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
