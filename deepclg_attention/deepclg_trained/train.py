import argparse, json, os, time, random
import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

SEED = 42
DROP_COLS = ['id', 'attack_cat']
CAT_COLS = ['proto', 'service', 'state']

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
        u_hat = torch.einsum('b i d, i o h d -> b i o h', x, self.W.squeeze(0))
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
        self.attention = nn.Sequential(
            nn.Linear(features, features),
            nn.Tanh(),
            nn.Linear(features, features)
        )

    def forward(self, x):
        weights = torch.softmax(self.attention(x), dim=1)
        weights = weights * x.size(1)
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
    parser.add_argument('--train', default='UNSW_NB15_training-set.csv')
    parser.add_argument('--test', default='UNSW_NB15_testing-set.csv')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--output-dir', default='.')
    args = parser.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    start_time = time.time()

    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    y_train_all = train_df['label'].astype('float32').to_numpy()
    y_test = test_df['label'].astype('int64').to_numpy()
    feature_cols = [c for c in train_df.columns if c not in DROP_COLS + ['label']]
    X_train_all = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()
    num_cols = [c for c in feature_cols if c not in CAT_COLS]
    cat_cols = [c for c in CAT_COLS if c in feature_cols]
    for c in num_cols:
        X_train_all[c] = pd.to_numeric(X_train_all[c], errors='coerce')
        X_test[c] = pd.to_numeric(X_test[c], errors='coerce')

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train_all, y_train_all, test_size=0.1, random_state=SEED, stratify=y_train_all
    )
    imputer = SimpleImputer(strategy='median')
    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    scaler = StandardScaler()
    fit_num = imputer.fit_transform(X_fit[num_cols])
    val_num = imputer.transform(X_val[num_cols])
    test_num = imputer.transform(X_test[num_cols])
    fit_cat = encoder.fit_transform(X_fit[cat_cols].astype(str))
    val_cat = encoder.transform(X_val[cat_cols].astype(str))
    test_cat = encoder.transform(X_test[cat_cols].astype(str))
    X_fit_all = scaler.fit_transform(np.concatenate([fit_num, fit_cat], axis=1)).astype('float32')
    X_val_all = scaler.transform(np.concatenate([val_num, val_cat], axis=1)).astype('float32')
    X_test_all = scaler.transform(np.concatenate([test_num, test_cat], axis=1)).astype('float32')

    prep = {'feature_cols': feature_cols, 'num_cols': num_cols, 'cat_cols': cat_cols,
            'num_imputer': imputer, 'cat_encoder': encoder, 'scaler': scaler}
    joblib.dump(prep, os.path.join(args.output_dir, 'preprocessing.joblib'))

    train_ds = TensorDataset(torch.from_numpy(X_fit_all), torch.from_numpy(y_fit))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    model = DeepCLGAttention(X_fit_all.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()
    history = []
    best_val_loss = float('inf')
    best_state = None
    patience, wait = 3, 0

    print(f'Device: {device} | Training records: {len(X_fit_all)} | Validation records: {len(X_val_all)} | Features: {X_fit_all.shape[1]}')
    for epoch in range(1, args.epochs + 1):
        model.train(); losses=[]
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            val_logits = model(torch.from_numpy(X_val_all).to(device))
            val_loss = criterion(val_logits, torch.from_numpy(y_val).to(device)).item()
            val_pred = (torch.sigmoid(val_logits).cpu().numpy() >= 0.5).astype(int)
        val_acc = accuracy_score(y_val, val_pred)
        row = {'epoch': epoch, 'train_loss': float(np.mean(losses)), 'val_loss': val_loss, 'val_accuracy': float(val_acc)}
        history.append(row)
        print(f"Epoch {epoch}/{args.epochs} - loss: {row['train_loss']:.4f} - val_loss: {val_loss:.4f} - val_accuracy: {val_acc:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss; best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; wait = 0
        else:
            wait += 1
            if wait >= patience:
                print('Early stopping: validation loss did not improve.')
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_test_all).to(device)).cpu().numpy()
        probs = 1 / (1 + np.exp(-logits))
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(y_test, preds).tolist()
    metrics = {
        'accuracy': float(accuracy_score(y_test, preds)),
        'precision_attack': float(precision_score(y_test, preds, zero_division=0)),
        'recall_attack': float(recall_score(y_test, preds, zero_division=0)),
        'f1_attack': float(f1_score(y_test, preds, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_test, probs)),
        'confusion_matrix': cm,
        'test_records': int(len(y_test)),
        'feature_count': int(X_fit_all.shape[1]),
        'training_seconds': round(time.time()-start_time, 2),
        'device': str(device)
    }
    torch.save({'model_state_dict': model.state_dict(), 'n_features': X_fit_all.shape[1]}, os.path.join(args.output_dir, 'deepclg_attention.pt'))
    with open(os.path.join(args.output_dir, 'attention_training_results.json'), 'w') as f:
        json.dump({'history': history, 'test_metrics': metrics}, f, indent=2)
    pd.DataFrame({'actual': y_test, 'attack_probability': probs, 'prediction': np.where(preds == 1, 'Attack', 'Normal')}).to_csv(os.path.join(args.output_dir, 'attention_test_predictions.csv'), index=False)
    print('\nTEST RESULTS')
    print(classification_report(y_test, preds, target_names=['Normal', 'Attack'], zero_division=0))
    print('Confusion matrix:', cm)
    print('ROC-AUC:', round(metrics['roc_auc'], 4))
    print('Saved attention model, preprocessing and results to:', args.output_dir)

if __name__ == '__main__':
    main()
