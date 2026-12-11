import os
import argparse
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

class CapsuleLayer(nn.Module):
    def __init__(self, in_caps=10, in_dim=16, out_caps=10, out_dim=16, routings=3):
        super().__init__()
        self.out_caps, self.out_dim, self.routings = out_caps, out_dim, routings
        self.W = nn.Parameter(torch.randn(1, in_caps, out_caps, out_dim, in_dim) * 0.05)
    @staticmethod
    def squash(s, dim=-1):
        norm_sq = (s * s).sum(dim=dim, keepdim=True)
        scale = norm_sq / (1.0 + norm_sq) / torch.sqrt(norm_sq + 1e-8)
        return scale * s
    def forward(self, x):
        u_hat = torch.einsum("b i d, i o h d -> b i o h", x, self.W.squeeze(0))
        b = torch.zeros(x.size(0), x.size(1), self.out_caps, device=x.device)
        for r in range(self.routings):
            c = torch.softmax(b, dim=2)
            s = (c.unsqueeze(-1) * u_hat).sum(dim=1)
            v = self.squash(s)
            if r < self.routings - 1:
                b = b + (u_hat * v.unsqueeze(1)).sum(dim=-1)
        return v

class FeatureAttention(nn.Module):
    def __init__(self, features=160):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(features, features), nn.Tanh(), nn.Linear(features, features))
    def forward(self, x):
        weights = torch.softmax(self.attention(x), dim=1) * x.size(1)
        return x * weights

class DeepCLGAttention(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 64, kernel_size=5, padding=2)
        self.pool = nn.MaxPool1d(2)
        self.conv_drop = nn.Dropout(0.2)
        self.conv2 = nn.Conv1d(64, 32, kernel_size=3, padding=1)
        self.lstm1 = nn.LSTM(nf, 64, batch_first=True)
        self.lstm_drop = nn.Dropout(0.3)
        self.lstm2 = nn.LSTM(64, 32, batch_first=True)
        self.gru1 = nn.GRU(nf, 32, batch_first=True)
        self.gru_drop = nn.Dropout(0.2)
        self.gru2 = nn.GRU(32, 64, batch_first=True)
        self.merge_dense = nn.Linear(32 * (nf // 2) + 32 + 64, 160)
        self.feature_attention = FeatureAttention(160)
        self.capsules = CapsuleLayer(10, 16, 10, 16, 3)
        self.fc1 = nn.Linear(160, 128)
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(128, 1)
    def forward(self, x):
        c = x.unsqueeze(1)
        c = torch.relu(self.conv1(c))
        c = self.pool(c)
        c = self.conv_drop(c)
        c = torch.relu(self.conv2(c)).flatten(1)
        seq = x.unsqueeze(1)
        l, _ = self.lstm1(seq)
        l = self.lstm_drop(l)
        _, (l_hidden, _) = self.lstm2(l)
        g, _ = self.gru1(seq)
        g = self.gru_drop(g)
        _, h = self.gru2(g)
        fused = torch.cat([c, l_hidden[-1], h[-1]], dim=1)
        z = torch.relu(self.merge_dense(fused))
        z = self.feature_attention(z).reshape(-1, 10, 16)
        z = self.capsules(z).flatten(1)
        z = self.drop(torch.relu(self.fc1(z)))
        return self.out(z).squeeze(1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="CSV containing UNSW-NB15 feature columns")
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    prep = joblib.load(os.path.join(root, "preprocessing.joblib"))
    df = pd.read_csv(args.csv)
    X = df[prep["feature_cols"]].copy()
    for c in prep["num_cols"]:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X_num = prep["num_imputer"].transform(X[prep["num_cols"]])
    X_cat = prep["cat_encoder"].transform(X[prep["cat_cols"]].astype(str))
    X_all = prep["scaler"].transform(np.concatenate([X_num, X_cat], axis=1)).astype("float32")
    checkpoint = torch.load(os.path.join(root, "deepclg_attention.pt"), map_location="cpu", weights_only=False)
    model = DeepCLGAttention(checkpoint["n_features"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    prob_parts = []
    with torch.no_grad():
        for start in range(0, len(X_all), 1024):
            batch = torch.from_numpy(X_all[start:start + 1024])
            prob_parts.append(torch.sigmoid(model(batch)).numpy())
    probs = np.concatenate(prob_parts)
    result = pd.DataFrame({"attack_probability": probs, "prediction": np.where(probs >= 0.5, "Attack", "Normal")})
    result.to_csv(args.output, index=False)
    print(result.head(10).to_string(index=False))
    print(f"Saved {len(result)} predictions to {args.output}")

if __name__ == "__main__":
    main()
