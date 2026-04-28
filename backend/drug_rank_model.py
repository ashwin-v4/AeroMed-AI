import torch
import torch.nn as nn


class DrugRankModel(nn.Module):
    def __init__(self, num_numeric_features, disease_vocab_size,
                 gender_vocab_size, drug_vocab_size,
                 emb_dim=32, hidden_dim=256):
        super().__init__()

        self.disease_emb = nn.Embedding(disease_vocab_size, emb_dim)
        self.gender_emb = nn.Embedding(gender_vocab_size, emb_dim)
        self.drug_emb = nn.Embedding(drug_vocab_size, emb_dim)

        in_dim = num_numeric_features + emb_dim * 3

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x_num, disease_idx, gender_idx, drug_idx):
        d = self.disease_emb(disease_idx)
        g = self.gender_emb(gender_idx)
        dr = self.drug_emb(drug_idx)

        x = torch.cat([x_num, d, g, dr], dim=1)
        return self.net(x).squeeze(1)