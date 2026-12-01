"""Minimal KuaiRand-Pure CTR: categorical embeddings + normalized dense features.

pip install torch pandas numpy scikit-learn
python kuairand_ctr.py --data-dir /path/to/KuaiRand-Pure/data
Uses all standard impressions (including non-clicks), without negative sampling.
is_click also denotes valid play in KuaiRand's single-column interface.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SPARSE = ['user_id', 'video_id', 'tab', 'author_id', 'video_type', 'music_id']
DENSE = ['duration_ms', 'server_width', 'server_height']


def load_frame(root, period):
    frame = pd.read_csv(root / f'log_standard_{period}_pure.csv',
                        usecols=['user_id', 'video_id', 'tab', 'duration_ms', 'is_click'])
    videos = pd.read_csv(root / 'video_features_basic_pure.csv',
                         usecols=['video_id', 'author_id', 'video_type', 'music_id',
                                  'server_width', 'server_height'])
    # Keep impressions whose video metadata is missing; impute during encoding.
    frame = frame.merge(videos, on='video_id', how='left', validate='many_to_one')
    if frame.empty or not frame.is_click.isin([0, 1]).all():
        raise ValueError('Expected nonempty logs with binary is_click labels')
    return frame


class Features:
    """Fit vocabularies and log1p/z-score statistics on training rows only."""

    @staticmethod
    def dense(frame):
        # Negative sentinels and nonfinite values are missing, not measurements.
        values = frame[DENSE].apply(pd.to_numeric, errors='coerce')
        values = values.where(np.isfinite(values) & (values >= 0))
        return np.log1p(values)

    def fit(self, frame):
        self.vocabs = {
            col: {value: i + 1 for i, value in enumerate(frame[col].dropna().unique())}
            for col in SPARSE
        }
        values = self.dense(frame)
        self.mean = values.mean().fillna(0)
        self.std = values.std(ddof=0).fillna(1).replace(0, 1)
        return self

    def transform(self, frame):
        # Index 0 is shared by missing and unseen categories; its embedding is zero.
        sparse = np.column_stack([
            frame[col].map(self.vocabs[col]).fillna(0).to_numpy(dtype=np.int64)
            for col in SPARSE
        ])
        dense = ((self.dense(frame).fillna(self.mean) - self.mean) / self.std)
        return TensorDataset(torch.from_numpy(sparse),
                             torch.tensor(dense.to_numpy(), dtype=torch.float32),
                             torch.tensor(frame.is_click.to_numpy(), dtype=torch.float32))


class CTR(nn.Module):
    def __init__(self, cardinalities, dim=16):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(size, dim, padding_idx=0) for size in cardinalities
        ])
        self.mlp = nn.Sequential(
            nn.Linear(len(cardinalities) * dim + len(DENSE), 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, sparse, dense):
        embeddings = [emb(sparse[:, i]) for i, emb in enumerate(self.embeddings)]
        return self.mlp(torch.cat(embeddings + [dense], dim=1)).squeeze(1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    labels, predictions = [], []
    for sparse, dense, target in loader:
        logits = model(sparse.to(device), dense.to(device))
        labels.append(target.numpy())
        predictions.append(logits.sigmoid().cpu().numpy())
    labels, predictions = np.concatenate(labels), np.concatenate(predictions)
    return {
        'AUC': float(roc_auc_score(labels, predictions)) if np.unique(labels).size == 2
        else float('nan'),  # AUC is undefined for a single-class evaluation set.
        'LogLoss': float(log_loss(labels, predictions, labels=[0, 1])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=0.001)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error('epochs, batch-size and lr must be positive')
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    train = load_frame(args.data_dir, '4_08_to_4_21')
    test = load_frame(args.data_dir, '4_22_to_5_08')
    features = Features().fit(train)
    train_loader = DataLoader(features.transform(train), args.batch_size, shuffle=True)
    test_loader = DataLoader(features.transform(test), args.batch_size)
    print(f'{device}: {len(train)} train / {len(test)} test impressions')
    model = CTR([len(features.vocabs[col]) + 1 for col in SPARSE]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for sparse, dense, target in train_loader:
            logits = model(sparse.to(device), dense.to(device))
            loss = loss_fn(logits, target.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(target)
        print(f'Epoch {epoch + 1}: loss={total / len(train):.4f}')
    # Evaluate once; use a separate chronological validation split for tuning.
    print('Test:', evaluate(model, test_loader, device))


if __name__ == '__main__':
    main()
