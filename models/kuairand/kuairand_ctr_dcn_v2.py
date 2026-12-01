"""KuaiRand-Pure CTR with the parallel DCN-V2 architecture.

python kuairand/kuairand_ctr_dcn_v2.py --data-dir /path/to/KuaiRand-Pure/data
See README.md for dependencies, features, and evaluation details.
Architecture reference: https://arxiv.org/abs/2008.13535
"""

import torch
from torch import nn

if __package__:
    from .kuairand_ctr import DENSE, main as train_ctr
else:
    from kuairand_ctr import DENSE, main as train_ctr


class DCNv2(nn.Module):
    """Two full-matrix cross layers alongside a two-layer ReLU MLP."""

    def __init__(self, cardinalities, dim=16):
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(size, dim, padding_idx=0) for size in cardinalities
        )
        input_dim = len(cardinalities) * dim + len(DENSE)
        self.cross_layers = nn.ModuleList([
            nn.Linear(input_dim, input_dim),
            nn.Linear(input_dim, input_dim),
        ])
        self.deep = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
        )
        self.output = nn.Linear(input_dim + 64, 1)

    def forward(self, sparse, dense):
        embeddings = [emb(sparse[:, i]) for i, emb in enumerate(self.embeddings)]
        x0 = torch.cat(embeddings + [dense], dim=1)

        # Each layer crosses the current features with the original input.
        # The residual keeps lower-order terms as the layers add higher-order ones.
        crossed = x0
        for layer in self.cross_layers:
            crossed = crossed + x0 * layer(crossed)

        # The deep branch learns implicit interactions from the same input.
        deep = self.deep(x0)
        return self.output(torch.cat([crossed, deep], dim=1)).squeeze(1)


if __name__ == '__main__':
    train_ctr(DCNv2, description=__doc__)
