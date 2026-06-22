import sys
import gc
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from safetensors.torch import load_file, save_file
import joblib
import os
import glob

DATA_PATH = "/content/drive/MyDrive/Lympha/Training_data/NF-CSE-CIC-IDS2018-v2.parquet"
BASE_MODEL_PATH = "/content/drive/MyDrive/Lympha/model.safetensors"
OUTPUT_DIR = "/content/drive/MyDrive/Lympha"
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 1e-4
SEED = 42
CHECKPOINT_DIR = "/content/drive/MyDrive/Lympha/checkpoints_ft"
CHECKPOINT_INTERVAL = 5
SCALER_SAMPLE = 100_000

torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

COLS_TO_DROP = ["Attack"]


class TrafficClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 2),
        )
    def forward(self, x): return self.net(x)


class ParquetDataset(Dataset):
    def __init__(self, parquet_path, scaler, feature_cols, shuffle=False):
        import pyarrow.parquet as pq
        import tempfile
        pf = pq.ParquetFile(parquet_path)
        total = pf.metadata.num_rows
        n_features = len(feature_cols)

        self._tmp = tempfile.NamedTemporaryFile(delete=False)
        self._tmp_path = self._tmp.name
        X = np.memmap(self._tmp_path, dtype=np.float32, mode='w+', shape=(total, n_features))
        labels = np.empty(total, dtype=np.int64)

        offset = 0
        F32_MAX = np.finfo(np.float32).max
        for batch in pf.iter_batches(batch_size=300_000, columns=feature_cols + ["Label"]):
            df_chunk = batch.to_pandas()
            size = len(df_chunk)
            labels[offset:offset + size] = df_chunk["Label"].values
            x = df_chunk[feature_cols].values.astype(np.float64)
            x = np.clip(x, -F32_MAX, F32_MAX).astype(np.float32)
            X[offset:offset + size] = scaler.transform(x)
            offset += size
            del df_chunk, x

        self._order = np.random.permutation(total) if shuffle else np.arange(total)
        self.X = X
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        i = self._order[idx]
        return torch.from_numpy(self.X[i].copy()), torch.tensor(self.labels[i], dtype=torch.long)

    def __del__(self):
        import os
        if hasattr(self, '_tmp_path') and os.path.exists(self._tmp_path):
            os.unlink(self._tmp_path)


def save_checkpoint(model, optimizer, epoch, loss, best_val_loss, is_best=False):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}.pt")
    torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "loss": loss,
                "best_val_loss": best_val_loss}, ckpt_path)
    if is_best:
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(), "loss": loss,
                    "best_val_loss": best_val_loss},
                   os.path.join(CHECKPOINT_DIR, "checkpoint_best.pt"))
    print(f"  [Checkpoint] Saved checkpoint_epoch_{epoch}.pt", flush=True)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train_path = os.path.join(OUTPUT_DIR, "train_set_ft.parquet")
    test_path = os.path.join(OUTPUT_DIR, "test_set_ft.parquet")
    ds_marker = os.path.join(OUTPUT_DIR, ".dataset_ft_path")

    # Check if cached splits exist and match current dataset
    cached_ds = None
    if os.path.exists(ds_marker):
        with open(ds_marker) as f:
            cached_ds = f.read().strip()

    if cached_ds != DATA_PATH:
        for p in [train_path, test_path, ds_marker]:
            if os.path.exists(p): os.remove(p)

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"Dataset: {DATA_PATH}", flush=True)
        print("Loading dataset (this may take a moment)...", flush=True)
        df = pd.read_parquet(DATA_PATH, memory_map=True)
        df.drop(columns=COLS_TO_DROP, errors="ignore", inplace=True)
        print(f"Shape: {df.shape}", flush=True)
        print(f"Labels:\n{df['Label'].value_counts()}", flush=True)

        train_df, test_df = train_test_split(
            df, test_size=0.2, random_state=SEED, stratify=df["Label"])
        del df; gc.collect()

        train_df.to_parquet(train_path, index=False)
        test_df.to_parquet(test_path, index=False)
        with open(ds_marker, "w") as f: f.write(DATA_PATH)
        print(f"Train: {len(train_df):,}  Test: {len(test_df):,}  (cached)", flush=True)
        del train_df, test_df; gc.collect()
    else:
        print("Loading cached train/test splits...", flush=True)
        # just read column count to print
        t = pd.read_parquet(train_path, columns=["Label"])
        e = pd.read_parquet(test_path, columns=["Label"])
        print(f"Train: {len(t):,}  Test: {len(e):,}", flush=True)
        del t, e; gc.collect()

    print("Fitting scaler on a sample...", flush=True)
    train_sample = pd.read_parquet(train_path, memory_map=True)
    feature_cols = [c for c in train_sample.columns if c != "Label"]
    # sample for scaler fitting
    if len(train_sample) > SCALER_SAMPLE:
        sample_rows = train_sample.sample(n=SCALER_SAMPLE, random_state=SEED)
    else:
        sample_rows = train_sample
    X_sample = np.clip(sample_rows[feature_cols].values.astype(np.float64),
                       -np.finfo(np.float32).max, np.finfo(np.float32).max).astype(np.float32)
    scaler = StandardScaler()
    scaler.fit(X_sample)
    del train_sample, sample_rows, X_sample; gc.collect()

    scaler_path = os.path.join(OUTPUT_DIR, "scaler_ft.pkl")
    joblib.dump(scaler, scaler_path)
    print("Scaler saved", flush=True)

    train_dataset = ParquetDataset(train_path, scaler, feature_cols, shuffle=True)
    test_dataset = ParquetDataset(test_path, scaler, feature_cols)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=False)

    print(f"Loading base model...", flush=True)
    model = TrafficClassifier(input_dim=len(feature_cols)).to(device)
    state_dict = load_file(BASE_MODEL_PATH, device=str(device))
    model.load_state_dict(state_dict)
    print("Base model loaded.", flush=True)

    class_weights = torch.tensor([1.0, 25.0], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    start_epoch = 1
    best_val_loss = float("inf")

    print(f"Fine-tuning {EPOCHS} epochs (LR={LEARNING_RATE})...\n", flush=True)

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_X.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        correct = total = 0
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)
                _, pred = torch.max(outputs, 1)
                total += batch_y.size(0)
                correct += (pred == batch_y).sum().item()
        val_loss /= len(test_loader.dataset)
        acc = correct / total * 100
        scheduler.step(val_loss)

        print(f"Epoch {epoch:2d}/{EPOCHS}  Train Loss: {train_loss:.4f}  "
              f"Val Loss: {val_loss:.4f}  Val Acc: {acc:.2f}%", flush=True)

        is_best = val_loss < best_val_loss
        if is_best: best_val_loss = val_loss
        if epoch % CHECKPOINT_INTERVAL == 0 or is_best:
            save_checkpoint(model, optimizer, epoch, val_loss, best_val_loss, is_best=is_best)

    ft_path = os.path.join(OUTPUT_DIR, "model_ft.safetensors")
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, ft_path)
    print(f"\nFine-tuned model saved to {ft_path}", flush=True)

    with open(os.path.join(OUTPUT_DIR, "model_info_ft.txt"), "w") as f:
        f.write(f"input_dim={len(feature_cols)}\n")

    print("Done!", flush=True)


if __name__ == "__main__":
    main()
