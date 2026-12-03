import torch
from torch import nn
from torch.nn import functional as F


class MatrixFactorization(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=64):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)

    def bpr_loss(self, users, positives, negatives):
        user = self.user_embedding(users)
        positive = self.item_embedding(positives)
        negative = self.item_embedding(negatives)
        margin = (user * (positive - negative)).sum(dim=-1)
        return F.softplus(-margin).mean()


class CompatibilityGCN(nn.Module):
    def __init__(self, num_items, hidden_dim, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(num_items, hidden_dim)
        self.layers = nn.ModuleList(
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)
        )
        nn.init.normal_(self.embedding.weight, std=0.1)

    def forward(self, graph):
        features = self.embedding.weight
        for layer in self.layers:
            neighbors = torch.sparse.mm(graph, features)
            features = F.relu(layer(features + neighbors))
        return features


class BundleNAT(nn.Module):
    def __init__(self, preference, graph, num_heads=4, num_layers=2,
                 gcn_layers=2, dropout=0.1):
        super().__init__()
        self.preference = preference
        self.preference.requires_grad_(False)
        self.register_buffer("graph", graph)
        num_items, embedding_dim = preference.item_embedding.weight.shape
        hidden_dim = 2 * embedding_dim

        self.compatibility = CompatibilityGCN(num_items, hidden_dim, gcn_layers)
        encoder_layer = nn.TransformerEncoderLayer(
            hidden_dim, num_heads, dim_feedforward=4 * hidden_dim,
            dropout=dropout, batch_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            hidden_dim, num_heads, dim_feedforward=4 * hidden_dim,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, num_items),
        )

    def forward(self, users, candidates, compatibility=None):
        if compatibility is None:
            compatibility = self.compatibility(self.graph)
        item = self.preference.item_embedding(candidates)
        user = self.preference.user_embedding(users)
        user = user.unsqueeze(1).expand(-1, candidates.size(1), -1)
        preference = torch.cat([item, user], dim=-1)

        # No sequence positions: candidates are an unordered set.
        memory = self.encoder(preference + compatibility[candidates])
        copied = memory.mean(dim=1, keepdim=True)
        decoded = self.decoder(tgt=copied, memory=memory).squeeze(1)
        return self.output(decoded)  # [batch, all items], before sigmoid
