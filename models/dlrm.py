import torch
from torch import nn


class DLRM(nn.Module):
    def __init__(self, cardinalities, embedding_dim=32):
        super().__init__()

        self.embeddings = nn.ModuleList(
            nn.Embedding(size, embedding_dim, sparse=True)
            for size in cardinalities
        )
        for table in self.embeddings:
            nn.init.normal_(table.weight, std=0.01)

        self.bottom = nn.Sequential(
            nn.Linear(13, 128),
            nn.ReLU(),
            nn.Linear(128, embedding_dim),
        )

        fields = 1 + len(cardinalities)
        pairs = torch.tril_indices(fields, fields, offset=-1)
        self.register_buffer("pairs", pairs)

        self.top = nn.Sequential(
            nn.Linear(embedding_dim + pairs.shape[1], 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, dense, categories):
        categories = categories.long()
        dense_vector = self.bottom(dense)

        category_vectors = torch.stack(
            [table(categories[:, i]) for i, table in enumerate(self.embeddings)],
            dim=1,
        )
        features = torch.cat([dense_vector.unsqueeze(1), category_vectors], dim=1)

        dot_products = torch.bmm(features, features.transpose(1, 2))
        interactions = dot_products[:, self.pairs[0], self.pairs[1]]

        top_input = torch.cat([dense_vector, interactions], dim=1)
        return self.top(top_input).squeeze(1)
