"""Mini two-tower retrieval on KuaiRand-Pure (PyTorch + pandas).
Train on early standard positives; evaluate on later standard positives.
Only training-positive users/items are supported (warm-start baseline).
"""
import argparse
from pathlib import Path
import math
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def load_positives(path):
    df = pd.read_csv(path, usecols=['user_id', 'video_id', 'is_click'])
    return df.loc[df.is_click.eq(1), ['user_id', 'video_id']].copy()


def load_data(root):
    train = load_positives(root / 'log_standard_4_08_to_4_21_pure.csv')
    test = load_positives(root / 'log_standard_4_22_to_5_08_pure.csv')
    if train.empty:
        raise ValueError('No training positives')
    users = {v: i for i, v in enumerate(train.user_id.unique())}
    items = {v: i for i, v in enumerate(train.video_id.unique())}
    # Fit mappings only on training positives: no untrained ID embeddings.
    def encode(df):
        return df.assign(user_id=df.user_id.map(users), video_id=df.video_id.map(items))
    train = encode(train)
    test = test.drop_duplicates()  # unique relevant items per user
    total = len(test)
    test = encode(test).dropna().astype('int64')
    print(f'Warm test positive-pair coverage: {len(test)}/{total}')
    if test.empty:
        raise ValueError('No warm test positives')
    pairs = torch.tensor(train.to_numpy(), dtype=torch.long)
    return pairs, test, len(users), len(items)


class Tower(nn.Module):
    def __init__(self, n, d=64):
        super().__init__()
        self.embedding = nn.Embedding(n, d)
        self.mlp = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, d))

    def forward(self, ids):
        return F.normalize(self.mlp(self.embedding(ids)), dim=-1)


class TwoTower(nn.Module):
    def __init__(self, n_users, n_items, d=64):
        super().__init__()
        self.user_tower = Tower(n_users, d)
        self.item_tower = Tower(n_items, d)

    def forward(self, users, items):
        return self.user_tower(users), self.item_tower(items)


def retrieval_loss(u, v, users, items, log_q=None, temperature=0.07):
    logits = u @ v.T / temperature
    if log_q is not None:
        logits = logits - log_q[items][None, :]
    # Avoid treating another occurrence of the same item or user's paired
    # positive as a negative. Other unobserved positives may still occur.
    eye = torch.eye(len(users), dtype=torch.bool, device=users.device)
    collision = ((users[:, None] == users[None, :]) |
                 (items[:, None] == items[None, :])) & ~eye
    logits = logits.masked_fill(collision, float('-inf'))
    return F.cross_entropy(logits, torch.arange(len(users), device=users.device))


@torch.no_grad()
def evaluate(model, test, n_items, device, ks=(10, 50)):
    """Macro user Recall/NDCG, over warm catalog; repeats are allowed."""
    model.eval()
    catalog = model.item_tower(torch.arange(n_items, device=device))
    truth = test.groupby('user_id').video_id.agg(set).to_dict()
    user_ids = list(truth)
    sums = {f'{metric}@{k}': 0.0 for k in ks for metric in ('Recall', 'NDCG')}
    for start in range(0, len(user_ids), 256):
        ids = user_ids[start:start + 256]
        u = model.user_tower(torch.tensor(ids, device=device))
        ranks = (u @ catalog.T).topk(min(max(ks), n_items), dim=1).indices.cpu().tolist()
        for uid, ranked in zip(ids, ranks):
            relevant = truth[uid]
            for k in ks:
                hits = [i in relevant for i in ranked[:k]]
                sums[f'Recall@{k}'] += sum(hits) / len(relevant)
                dcg = sum(h / math.log2(j + 2) for j, h in enumerate(hits))
                ideal = sum(1 / math.log2(j + 2) for j in range(min(k, len(relevant))))
                sums[f'NDCG@{k}'] += dcg / ideal
    return {k: v / len(user_ids) for k, v in sums.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--logq', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    pairs, test, n_users, n_items = load_data(args.data_dir)
    print(f'{device}: {len(pairs)} training events, {n_users} users, {n_items} videos')
    loader = DataLoader(TensorDataset(pairs[:, 0], pairs[:, 1]),
                        batch_size=args.batch_size, shuffle=True)
    model = TwoTower(n_users, n_items).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    counts = torch.bincount(pairs[:, 1], minlength=n_items).float()
    log_q = (counts / counts.sum()).log().to(device) if args.logq else None
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for users, items in loader:
            users, items = users.to(device), items.to(device)
            u, v = model(users, items)
            loss = retrieval_loss(u, v, users, items, log_q)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(users)
        print(f'Epoch {epoch + 1}: loss={total / len(pairs):.4f}')
    # Evaluate once after training; reserve a separate validation split for tuning.
    print('Test:', evaluate(model, test, n_items, device))


if __name__ == '__main__':
    main()
