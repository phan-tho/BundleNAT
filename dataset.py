from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset


class BundleDataset(Dataset):
    def __init__(self, records):
        self.users = torch.tensor([r[0] for r in records], dtype=torch.long)
        self.candidates = torch.tensor([r[1] for r in records], dtype=torch.long)
        self.targets = torch.tensor([r[2] for r in records], dtype=torch.long)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, index):
        return self.users[index], self.candidates[index], self.targets[index]


class BPRDataset(Dataset):
    def __init__(self, interactions, num_items):
        self.interactions = interactions
        self.num_items = num_items
        self.history = defaultdict(set)
        for user, item in interactions:
            self.history[user].add(item)
        if any(len(items) == num_items for items in self.history.values()):
            raise ValueError("BPR needs at least one unobserved item per user.")

    def __len__(self):
        return len(self.interactions)

    def __getitem__(self, index):
        user, positive = self.interactions[index]
        negative = np.random.randint(self.num_items)
        while negative in self.history[user]:
            negative = np.random.randint(self.num_items)
        return user, positive, negative


def make_dummy(seed):
    rng = np.random.default_rng(seed)
    num_users, num_items = 24, 120
    bundles = {}
    for bundle in range(96):
        topic = bundle // 16
        pool = np.arange(topic * 20, (topic + 1) * 20)
        bundles[bundle] = rng.choice(pool, size=10, replace=False).tolist()
    user_item, user_bundle = [], []
    for user in range(num_users):
        topic = user % 6
        items = rng.choice(np.arange(topic * 20, (topic + 1) * 20), 12, replace=False)
        user_item.extend((user, int(item)) for item in items)
        selected = rng.choice(np.arange(topic * 16, (topic + 1) * 16), 12, replace=False)
        user_bundle.extend((user, int(bundle)) for bundle in selected)
    return user_item, user_bundle, bundles, num_users, num_items


def read_pairs(path):
    pairs = []
    with Path(path).open() as file:
        for line_number, line in enumerate(file, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            fields = line.replace(",", " ").split()
            if len(fields) != 2:
                raise ValueError(f"{path}:{line_number}: expected two integer IDs.")
            try:
                pairs.append(tuple(map(int, fields)))
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: IDs must be integers.") from error
    if not pairs:
        raise ValueError(f"No interactions in {path}.")
    return sorted(set(pairs))


def load_raw(data_dir):
    root = Path(data_dir)
    user_item = read_pairs(root / "user_item.txt")
    user_bundle = read_pairs(root / "user_bundle.txt")
    bundle_item = read_pairs(root / "bundle_item.txt")
    user_ids = sorted({u for u, _ in user_item + user_bundle})
    item_ids = sorted({i for _, i in user_item + bundle_item})
    users = {old: new for new, old in enumerate(user_ids)}
    items = {old: new for new, old in enumerate(item_ids)}
    bundles = defaultdict(set)
    for bundle, item in bundle_item:
        bundles[bundle].add(items[item])
    missing = {b for _, b in user_bundle} - bundles.keys()
    if missing:
        raise ValueError(f"Missing bundle-item affiliations for {len(missing)} bundles.")
    user_item = [(users[u], items[i]) for u, i in user_item]
    user_bundle = [(users[u], b) for u, b in user_bundle]
    bundles = {b: sorted(ids) for b, ids in bundles.items()}
    return user_item, user_bundle, bundles, user_ids, item_ids


def build_graph(bundles, train_bundle_ids, num_items):
    rows, columns = [], []
    for column, bundle in enumerate(sorted(train_bundle_ids)):
        item_ids = bundles[bundle]
        rows.extend(item_ids)
        columns.extend([column] * len(item_ids))
    incidence = sp.coo_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, columns)),
        shape=(num_items, len(train_bundle_ids)),
    ).tocsr()
    adjacency = incidence @ incidence.T
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inv_sqrt = np.zeros_like(degree)
    inv_sqrt[degree > 0] = degree[degree > 0] ** -0.5
    scale = sp.diags(inv_sqrt)
    graph = (scale @ adjacency @ scale).tocoo()
    indices = torch.from_numpy(np.stack([graph.row, graph.col]).astype(np.int64))
    return torch.sparse_coo_tensor(
        indices, torch.from_numpy(graph.data), (num_items, num_items),
    ).coalesce()


def load_data(name, data_dir, bundle_size, candidate_size, seed):
    rng = np.random.default_rng(seed)
    if name == "dummy":
        user_item, user_bundle, bundles, num_users, num_items = make_dummy(seed)
        user_ids, item_ids = list(range(num_users)), list(range(num_items))
    else:
        user_item, user_bundle, bundles, user_ids, item_ids = load_raw(data_dir)
        num_users, num_items = len(user_ids), len(item_ids)
    if not 1 <= bundle_size <= candidate_size <= num_items:
        raise ValueError("Need 1 <= bundle-size <= candidate-size <= number of items.")

    records, source_bundles, seen = [], [], set()
    all_items = np.arange(num_items)
    for user, bundle in user_bundle:
        if len(bundles[bundle]) < bundle_size:
            continue
        target = rng.choice(bundles[bundle], bundle_size, replace=False)
        key = (user, tuple(sorted(target.tolist())))
        if key in seen:
            continue
        seen.add(key)
        negatives = rng.choice(
            np.setdiff1d(all_items, target), candidate_size - bundle_size, replace=False,
        )
        candidates = rng.permutation(np.concatenate([target, negatives]))
        records.append((user, candidates.tolist(), target.tolist()))
        source_bundles.append(bundle)
    if len(records) < 10:
        raise ValueError("Need at least 10 eligible user-bundle examples for splitting.")

    # 80/20 train/test; reserve 10% of the training portion for validation.
    order = rng.permutation(len(records))
    test_start = int(0.8 * len(order))
    val_start = int(0.9 * test_start)
    train_idx, val_idx, test_idx = np.split(order, [val_start, test_start])
    splits = [BundleDataset([records[i] for i in idx])
              for idx in [train_idx, val_idx, test_idx]]
    train_bundle_ids = {source_bundles[i] for i in train_idx}
    graph = build_graph(bundles, train_bundle_ids, num_items)
    return {
        "train": splits[0], "val": splits[1], "test": splits[2],
        "bpr": BPRDataset(user_item, num_items), "graph": graph,
        "num_users": num_users, "num_items": num_items,
        "user_ids": user_ids, "item_ids": item_ids,
    }
