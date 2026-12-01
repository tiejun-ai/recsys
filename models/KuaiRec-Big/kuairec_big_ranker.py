"""Mean-pooled sequence ranking on KuaiRec 2.0's big matrix.

From models/:
  pip install numpy pandas torch
  python KuaiRec-Big/kuairec_big_ranker.py --data-dir /path/to/KuaiRec/data

Requires big_matrix.csv, user_features.csv, and item_categories.csv.
Schema: https://kuairec.com/#data-descriptions

Predicts play_duration in seconds, including zero watches and replays. Static
features are user activity, social counts and tenure, plus candidate duration
and multi-hot video tags. Released profile and tag tables are treated as static
side information, as they do not provide historical snapshots. Daily engagement
aggregates are excluded to avoid using information from after the impression.

The latest 20% of timestamps by impression count form the default holdout.
Evaluation rolls forward with prior logged video IDs, including earlier test
events. NDCG@10 ranks held-out impressions per user, with watch seconds as
linear gain. This measures ranking on logged exposures.
"""

import argparse
from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader


USER_DENSE = ['follow_user_num', 'fans_user_num', 'friend_user_num', 'register_days']
WATCH = 'play_duration'


def log_zscore(values, train_rows):
    """Log-scale nonnegative measurements and fit normalization on training data."""
    values = np.log1p(np.where(np.isfinite(values) & (values >= 0), values, np.nan))
    train = values[train_rows]
    count = np.maximum(np.isfinite(train).sum(axis=0), 1)
    mean = np.nansum(train, axis=0, dtype=np.float64) / count
    std = np.sqrt(np.nansum((train - mean) ** 2, axis=0) / count)
    scaled = (values - mean) / np.where(std > 0, std, 1)
    return np.where(np.isfinite(scaled), scaled, 0).astype(np.float32)


def training_ids(size, rows):
    """Index 0 is reserved for padding and identities unseen in training."""
    seen = np.unique(rows)
    ids = np.zeros(size, dtype=np.int32)
    ids[seen] = np.arange(1, len(seen) + 1)
    return ids


def item_tags(root, video_keys, train_videos):
    # The official CSV stores lists such as "[27,9]". Parse them as literals.
    source = pd.read_csv(root / 'item_categories.csv', usecols=['video_id', 'feat'])
    source = source.set_index('video_id')['feat'].reindex(video_keys).fillna('[]')
    tags = [literal_eval(value) for value in source]
    vocab = sorted({tag for i in train_videos for tag in tags[i] if tag >= 0})
    columns = {tag: col for col, tag in enumerate(vocab)}
    features = np.zeros((len(video_keys), len(vocab)), dtype=np.float32)
    for i, video_tags in enumerate(tags):
        for tag in video_tags:
            if tag in columns:
                features[i, columns[tag]] = 1
    return features


class Impressions:
    def __init__(self, root, history_size, test_fraction):
        self.offsets = np.arange(1, history_size + 1, dtype=np.int32)
        events = pd.read_csv(root / 'big_matrix.csv', dtype={
            'user_id': np.int32, 'video_id': np.int32, 'timestamp': np.float64,
            'video_duration': np.float32, WATCH: np.float32,
        }, usecols=['user_id', 'video_id', 'timestamp', 'video_duration', WATCH])
        valid = np.isfinite(events.timestamp) & np.isfinite(events[WATCH]) & (events[WATCH] >= 0)
        events = events.loc[valid].sort_values(['user_id', 'timestamp'])
        if len(events) < 2:
            raise ValueError('Need at least two valid interactions')

        time = events.timestamp.to_numpy()
        # A global time cutoff keeps tied timestamps on the same side of the split.
        cutoff_index = int(len(events) * (1 - test_fraction))
        cutoff = np.partition(time, cutoff_index)[cutoff_index]
        train = time < cutoff
        self.train_rows = np.flatnonzero(train).astype(np.int32)
        self.test_rows = np.flatnonzero(~train).astype(np.int32)
        if not len(self.train_rows) or not len(self.test_rows):
            raise ValueError('The chronological split is empty on one side. Adjust --test-fraction.')

        users, user_keys = pd.factorize(events.user_id)
        videos, video_keys = pd.factorize(events.video_id)
        self.users = users.astype(np.int32)
        self.videos = videos.astype(np.int32)
        self.watch_seconds = events[WATCH].to_numpy() / 1000
        self.video_duration = log_zscore(events.video_duration.to_numpy(), train)

        # For every row, keep only the bounds needed to build its history on demand.
        # The end is the first row with this timestamp, excluding same-time events.
        rows = np.arange(len(events), dtype=np.int32)
        new_user = np.r_[True, self.users[1:] != self.users[:-1]]
        new_time = np.r_[True, time[1:] != time[:-1]]
        self.user_start = np.maximum.accumulate(np.where(new_user, rows, 0))
        self.history_end = np.maximum.accumulate(np.where(new_user | new_time, rows, 0))

        self.user_ids = training_ids(len(user_keys), self.users[train])
        self.video_ids = training_ids(len(video_keys), self.videos[train])
        profile = pd.read_csv(root / 'user_features.csv', usecols=[
            'user_id', 'user_active_degree', *USER_DENSE,
        ]).set_index('user_id').reindex(user_keys)
        activity = profile.user_active_degree
        known = activity[self.user_ids > 0].dropna().unique()
        activity_vocab = {value: i for i, value in enumerate(known, start=1)}
        self.activity = activity.map(activity_vocab).fillna(0).to_numpy(dtype=np.int64)
        self.user_dense = log_zscore(profile[USER_DENSE].to_numpy(dtype=np.float32),
                                      self.user_ids > 0)
        self.tags = item_tags(root, video_keys, np.flatnonzero(self.video_ids))

    def batch(self, rows):
        rows = np.asarray(rows)
        users = self.users[rows]
        videos = self.videos[rows]
        history_rows = self.history_end[rows, None] - self.offsets
        has_event = history_rows >= self.user_start[rows, None]
        history = self.video_ids[self.videos[np.maximum(history_rows, 0)]]
        history = np.where(has_event, history, 0)
        ids = np.column_stack([self.user_ids[users], self.video_ids[videos],
                               self.activity[users]])
        dense = np.column_stack([self.user_dense[users], self.video_duration[rows],
                                 self.tags[videos]])
        return tuple(torch.from_numpy(a) for a in (ids, history, dense, self.watch_seconds[rows]))


# Earlier video IDs -> shared video embedding -> masked mean ----+
# Candidate video ID -> shared video embedding ------------------+
# User ID and activity -> separate embeddings -------------------+
# Normalized counts, tenure, duration and multi-hot tags --------+
#                                                                v
#                                                           concatenate
#                                                                |
#                                                                v
#                                             MLP (128 -> 64 -> 1) + softplus
#                                                                |
#                                                                v
#                                              predicted watch time (seconds)
#
# History uses the most recent strictly earlier impressions (up to 50 by
# default). Mean pooling weights known videos equally and returns zero for
# an empty history. Training compares the score with logged watch seconds
# using Smooth L1 loss.
class WatchTimeRanker(nn.Module):
    def __init__(self, data, dim=32):
        super().__init__()
        self.user = nn.Embedding(int(data.user_ids.max()) + 1, dim, padding_idx=0)
        self.video = nn.Embedding(int(data.video_ids.max()) + 1, dim, padding_idx=0)
        self.activity = nn.Embedding(int(data.activity.max()) + 1, 8, padding_idx=0)
        dense_dim = len(USER_DENSE) + 1 + data.tags.shape[1]
        self.mlp = nn.Sequential(
            nn.Linear(3 * dim + 8 + dense_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def forward(self, ids, history, dense):
        # Share video embeddings between history and candidate. Empty histories
        # pool to zero. Padding and unknown video IDs do not affect the mean.
        history_count = history.ne(0).sum(dim=1, keepdim=True).clamp_min(1)
        pooled = self.video(history).sum(dim=1) / history_count
        features = torch.cat([self.user(ids[:, 0]), self.video(ids[:, 1]),
                              self.activity(ids[:, 2]), pooled, dense], dim=1)
        return F.softplus(self.mlp(features).squeeze(1))


def ndcg_at_10(users, scores, watch_seconds):
    """Macro NDCG over contiguous user groups with at least two impressions."""
    boundaries = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1, len(users)]
    discounts = 1 / np.log2(np.arange(2, 12))
    values = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if end - start < 2:
            continue
        gains = watch_seconds[start:end]
        weights = discounts[:len(gains)]
        ideal = np.sort(gains)[::-1][:10] @ weights
        if ideal > 0:
            ranked = np.argsort(-scores[start:end], kind='stable')[:10]
            values.append(float((gains[ranked] @ weights) / ideal))
    return (float(np.mean(values)) if values else float('nan')), len(values)


@torch.no_grad()
def evaluate(model, loader, data, device):
    model.eval()
    scores = []
    for ids, history, dense, _ in loader:
        scores.append(model(ids.to(device), history.to(device), dense.to(device)).cpu().numpy())
    scores = np.concatenate(scores)
    labels = data.watch_seconds[data.test_rows]
    error = scores.astype(np.float64) - labels
    ndcg, count = ndcg_at_10(data.users[data.test_rows], scores, labels)
    return {
        'MAE_seconds': float(np.abs(error).mean()),
        'RMSE_seconds': float(np.sqrt(np.square(error).mean())),
        'NDCG@10': ndcg,
        'ranking_users': count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--history-size', type=int, default=50)
    parser.add_argument('--test-fraction', type=float, default=0.2)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=0.001)
    args = parser.parse_args()
    if min(args.history_size, args.batch_size, args.epochs) < 1 or not args.lr > 0:
        parser.error('history-size, batch-size, epochs, and lr must be positive')
    if not 0 < args.test_fraction < 1:
        parser.error('test-fraction must be between 0 and 1')

    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    data = Impressions(args.data_dir, args.history_size, args.test_fraction)
    train = DataLoader(data.train_rows, args.batch_size, shuffle=True, collate_fn=data.batch)
    test = DataLoader(data.test_rows, args.batch_size, collate_fn=data.batch)
    model = WatchTimeRanker(data).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f'{device}: {len(data.train_rows):,} train / {len(data.test_rows):,} test impressions')
    for epoch in range(args.epochs):
        model.train()
        total = torch.zeros((), device=device)
        for ids, history, dense, watch in train:
            score = model(ids.to(device), history.to(device), dense.to(device))
            loss = F.smooth_l1_loss(score, watch.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(watch)
        print(f'Epoch {epoch + 1}: SmoothL1={total.item() / len(data.train_rows):.4f}')
    print('Test:', evaluate(model, test, data, device))


if __name__ == '__main__':
    main()
