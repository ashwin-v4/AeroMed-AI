import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from backend.config import (
    DDI_MODEL_PATH,
    DDI_NODE_FEATURES_PATH,
    DDI_EDGE_INDEX_PATH,
)


class DrugGCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 128):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x


class EdgeMLPPredictor(nn.Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(emb_dim * 2, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 1)

    def forward(self, z, edge_pairs):
        src = z[edge_pairs[:, 0]]
        dst = z[edge_pairs[:, 1]]
        h = torch.cat([src, dst], dim=1)
        h = F.relu(self.fc1(h))
        h = F.relu(self.fc2(h))
        return self.fc3(h).squeeze(1)


class DDIPredictor:
    def __init__(self, device: str | None = None):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        checkpoint = torch.load(DDI_MODEL_PATH, map_location=self.device)

        self.drug_to_idx = checkpoint["drug_to_idx"]
        self.idx_to_drug = checkpoint["idx_to_drug"]

        self.in_dim = int(checkpoint["in_dim"])
        self.hidden_dim = int(checkpoint["hidden_dim"])
        self.out_dim = int(checkpoint["out_dim"])

        self.gcn = DrugGCN(
            in_dim=self.in_dim,
            hidden_dim=self.hidden_dim,
            out_dim=self.out_dim
        ).to(self.device)

        self.predictor = EdgeMLPPredictor(emb_dim=self.out_dim).to(self.device)

        self.gcn.load_state_dict(checkpoint["gcn_state_dict"])
        self.predictor.load_state_dict(checkpoint["predictor_state_dict"])

        self.gcn.eval()
        self.predictor.eval()

        # Load graph artifacts
        x_np = np.load(DDI_NODE_FEATURES_PATH)
        self.x = torch.tensor(x_np, dtype=torch.float32, device=self.device)

        self.edge_index = torch.load(DDI_EDGE_INDEX_PATH, map_location=self.device)
        self.edge_index = self.edge_index.to(self.device)

        # Precompute node embeddings (fast inference later)
        with torch.no_grad():
            self.z = self.gcn(self.x, self.edge_index)

    def predict(self, drug_a_id: str, drug_b_id: str, threshold: float = 0.5):
        drug_a_id = str(drug_a_id).strip()
        drug_b_id = str(drug_b_id).strip()

        if drug_a_id not in self.drug_to_idx:
            return {
                "error": f"drug_a_id '{drug_a_id}' not found in DDI graph",
                "interaction_probability": None,
                "predicted_interaction": None,
            }

        if drug_b_id not in self.drug_to_idx:
            return {
                "error": f"drug_b_id '{drug_b_id}' not found in DDI graph",
                "interaction_probability": None,
                "predicted_interaction": None,
            }

        a = self.drug_to_idx[drug_a_id]
        b = self.drug_to_idx[drug_b_id]

        pair = torch.tensor([[a, b]], dtype=torch.long, device=self.device)

        with torch.no_grad():
            logit = self.predictor(self.z, pair)
            prob = torch.sigmoid(logit).item()

        return {
            "drug_a_id": drug_a_id,
            "drug_b_id": drug_b_id,
            "interaction_probability": float(prob),
            "predicted_interaction": bool(prob >= threshold),
            "threshold": float(threshold),
        }