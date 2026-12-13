import torch
from torch import nn


class DeepFM(nn.Module):
    def __init__(self, cardinalities, embedding_dim=32):
        super().__init__()

        self.embeddings = nn.ModuleList(
            nn.Embedding(size, embedding_dim, sparse=True)
            for size in cardinalities
        )
        self.linear_embeddings = nn.ModuleList(
            nn.Embedding(size, 1, sparse=True)
            for size in cardinalities
        )
        self.linear_dense = nn.Linear(13, 1)
        self.dense_embeddings = nn.Parameter(torch.empty(13, embedding_dim))
        for table in self.embeddings:
            nn.init.normal_(table.weight, std=0.01)

        for table in self.linear_embeddings:
            nn.init.zeros_(table.weight)

        nn.init.normal_(self.dense_embeddings, std=0.01)

        self.deep = nn.Sequential(
            nn.Linear((13 + len(cardinalities)) * embedding_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, dense, categories):
        categories = categories.long()

        linear = self.linear_dense(dense).squeeze(1)
        for index, table in enumerate(self.linear_embeddings):
            linear = linear + table(categories[:, index]).squeeze(1)

        category_vectors = torch.stack(
            [table(categories[:, index]) for index, table in enumerate(self.embeddings)],
            dim=1,
        )
        dense_vectors = dense.unsqueeze(-1) * self.dense_embeddings
        features = torch.cat([dense_vectors, category_vectors], dim=1)

        fm = 0.5 * (
            features.sum(dim=1).square() - features.square().sum(dim=1)
        ).sum(dim=1)

        deep = self.deep(features.flatten(start_dim=1)).squeeze(1)
        return linear + fm + deep
