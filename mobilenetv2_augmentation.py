# scripts/train_mobilenetv2_lstm_end2end.py
import os
import random
import csv
import argparse
import json
import time
import datetime
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split

import psutil
import GPUtil

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.tensorboard import SummaryWriter
import torchvision.models as models
import torchvision.transforms as T
import cv2

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import time

# -------------------------
# Reproducibility
# -------------------------
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

LABEL2IDX = {"Normal": 0, "Fighting": 1, "Robbery": 2, "Shooting": 3}
IDX2LABEL = {v: k for k, v in LABEL2IDX.items()}

# -------------------------
# Balanced sampler with oversampling
# -------------------------
class BalancedBatchSampler(Sampler):
    """
    Balanced batch sampler with oversampling-with-replacement.
    Yields batches as lists of indices. Each batch contains an equal number
    of samples from each class.
    Requirements:
      - labels: list of integers (class indices)
      - batch_size must be divisible by number of unique classes
    Oversampling: minority classes are sampled with replacement so that each
    class has the same number of elements (the size of the largest class).
    """
    def __init__(self, labels, batch_size, shuffle=True):
        self.labels = list(labels)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle

        # map class -> list of indices
        self.class_to_indices = defaultdict(list)
        for idx, lbl in enumerate(self.labels):
            self.class_to_indices[int(lbl)].append(idx)

        self.classes = sorted(list(self.class_to_indices.keys()))
        self.num_classes = len(self.classes)
        assert self.batch_size % self.num_classes == 0, "batch_size must be divisible by number of classes."
        self.per_class = self.batch_size // self.num_classes

        # compute max class size for oversampling target
        self.max_class_size = max(len(v) for v in self.class_to_indices.values())

    def __iter__(self):
        # For each epoch, create oversampled lists per class
        oversampled = {}
        for c in self.classes:
            inds = self.class_to_indices[c].copy()
            if self.shuffle:
                random.shuffle(inds)
            if len(inds) == 0:
                raise ValueError(f"No samples for class {c} when creating BalancedBatchSampler.")
            if len(inds) < self.max_class_size:
                # oversample with replacement to reach max_class_size
                needed = self.max_class_size - len(inds)
                extra = random.choices(inds, k=needed)
                oversampled[c] = inds + extra
            else:
                oversampled[c] = inds.copy()

        # pointers per class
        pointers = {c: 0 for c in self.classes}
        num_batches = self.max_class_size // self.per_class

        for _ in range(num_batches):
            batch = []
            for c in self.classes:
                start = pointers[c]
                end = start + self.per_class
                batch.extend(oversampled[c][start:end])
                pointers[c] = end
            # shuffle inside batch for mixing classes
            random.shuffle(batch)
            yield batch

    def __len__(self):
        return (self.max_class_size // self.per_class)

# -------------------------
# Dataset (with temporal jitter)
# -------------------------
class VideoDataset(Dataset):
    def __init__(self, annotations, seq_len=30, augment=False, jitter_strength=2):
        """
        annotations: list of (video_path, label_str)
        jitter_strength: maximum +/- frames to jitter each sampled index (only used when augment=True)
        """
        self.annotations = annotations
        self.seq_len = seq_len
        self.augment = augment
        self.jitter_strength = int(jitter_strength)
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.annotations)

    def read_frame_at_index(self, cap, idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            return None
        return frame[:, :, ::-1]  # BGR->RGB

    def sample_indices(self, total_frames):
        # If video fails to read or has zero frames
        if total_frames is None or total_frames <= 0:
            return np.zeros(self.seq_len, dtype=int)

        # If video shorter than required seq_len -> stretch using interpolation
        if total_frames < self.seq_len:
            idxs = np.round(np.linspace(0, total_frames - 1, self.seq_len)).astype(int)
        else:
            # uniform sampling over range
            idxs = np.linspace(0, total_frames - 1, self.seq_len).astype(int)

        # apply temporal jitter if augmenting and jitter_strength > 0
        if self.augment and self.jitter_strength > 0:
            # jitter per frame index independently
            jitters = np.random.randint(-self.jitter_strength, self.jitter_strength + 1, size=idxs.shape)
            idxs = idxs + jitters
            # clip to valid range
            idxs = np.clip(idxs, 0, max(0, total_frames - 1)).astype(int)

        return idxs

    def __getitem__(self, idx):
        video_path, label = self.annotations[idx]
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap is not None else 0
        indices = self.sample_indices(total)

        if indices is None:
            indices = np.zeros(self.seq_len, dtype=int)

        frames = []
        for i in indices:
            frame = self.read_frame_at_index(cap, i)
            if frame is None:
                continue
            try:
                frame = self.transform(frame)
                frames.append(frame)
            except Exception:
                continue
        if cap is not None:
            cap.release()

        if len(frames) == 0:
            # return zeros if nothing read
            frames = [torch.zeros(3, 224, 224, dtype=torch.float) for _ in range(self.seq_len)]
        elif len(frames) < self.seq_len:
            pad = [frames[-1]] * (self.seq_len - len(frames))
            frames += pad

        frames = torch.stack(frames)  # (seq_len, 3, 224, 224)
        return frames, LABEL2IDX[label]

def collate_fn(batch):
    xs = torch.stack([x for x, _ in batch])  # (B, T, C, H, W)
    ys = torch.tensor([y for _, y in batch], dtype=torch.long)
    return xs, ys

# -------------------------
# MobileNetV2 + LSTM model
# -------------------------
class MobileNetV2LSTM(nn.Module):
    def __init__(self, lstm_hidden=128, lstm_layers=1, num_classes=4,
                 dropout=0.4, freeze_mobilenet="full"):
        """
        freeze_mobilenet: "full" (all frozen), "partial" (freeze most, unfreeze last blocks), "none" (trainable)
        partial => unfreeze only the last two feature blocks (features[-2] and features[-1])
        """
        super().__init__()

        mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
        # feature vector size (classifier[1].in_features is usually 1280)
        self.feature_dim = mobilenet.classifier[1].in_features

        # keep convolutional feature extractor only
        self.mobilenet = mobilenet.features  # nn.Sequential of feature blocks

        # freezing policy
        if freeze_mobilenet == "full":
            for p in self.mobilenet.parameters():
                p.requires_grad = False
        elif freeze_mobilenet == "partial":
            # freeze all except last TWO feature blocks (allows last inverted residual + final conv block to adapt)
            total_blocks = len(self.mobilenet)
            unfreeze_start = max(0, total_blocks - 2)  # unfreeze last 2 blocks
            for i, block in enumerate(self.mobilenet):
                requires = True if i >= unfreeze_start else False
                for p in block.parameters():
                    p.requires_grad = requires
        # "none" -> do nothing, all parameters trainable

        self.lstm = nn.LSTM(input_size=self.feature_dim,
                            hidden_size=lstm_hidden,
                            num_layers=lstm_layers,
                            batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(lstm_hidden, 128)
        self.relu = nn.ReLU()
        self.out = nn.Linear(128, num_classes)

    def forward(self, x):
        # x shape: (B, T, 3, H, W)
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        feats = self.mobilenet(x)             # (B*T, 1280, Hf, Wf) typically (B*T,1280,7,7)
        feats = feats.mean([2, 3])            # global avg pool -> (B*T, 1280)
        feats = feats.view(B, T, -1)          # (B, T, feature_dim)

        out, _ = self.lstm(feats)             # (B, T, hidden)
        last = out[:, -1, :]
        x = self.dropout(last)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.out(x)
        return x

# -------------------------
# Training / Evaluation utils
# -------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, epoch=None, total_epochs=None, use_amp=False):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    scaler = torch.amp.GradScaler(device_type="cuda") if use_amp else None

    loop = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Train]", leave=False)
    for x, y in loop:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        if use_amp:
            with torch.cuda.amp.autocast(device_type="cuda"):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * x.size(0)
        preds = out.argmax(1)
        correct += (preds == y).sum().item()
        total += y.size(0)

        loop.set_postfix({
            "loss": f"{running_loss/total:.4f}",
            "acc": f"{correct/total:.4f}"
        })

    return running_loss / total, correct / total


def validate(model, loader, criterion, device, epoch=None, total_epochs=None, use_amp=False):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Val]", leave=False)
    with torch.no_grad():
        for x, y in loop:
            x, y = x.to(device), y.to(device)
            if use_amp:
                with torch.cuda.amp.autocast(device_type="cuda"):
                    out = model(x)
                    loss = criterion(out, y)
            else:
                out = model(x)
                loss = criterion(out, y)

            running_loss += loss.item() * x.size(0)
            preds = out.argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)

            loop.set_postfix({
                "loss": f"{running_loss/total:.4f}",
                "acc": f"{correct/total:.4f}"
            })

    return running_loss / total, correct / total


def save_confusion_matrix(y_true, y_pred, classes, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def test_per_class(model, loader, device, save_confmat_path=None):
    model.eval()
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            preds = out.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

            for t, p in zip(y, preds):
                class_correct[int(t)] += (p == t).item()
                class_total[int(t)] += 1

    per_class_acc = {k: class_correct[k]/class_total[k] if class_total[k]>0 else 0.0
                     for k in class_total}

    if save_confmat_path is not None:
        save_confusion_matrix(all_labels, all_preds, list(LABEL2IDX.keys()), save_confmat_path)

    overall_acc = sum(class_correct.values()) / sum(class_total.values()) if sum(class_total.values()) > 0 else 0.0
    return per_class_acc, overall_acc

# -------------------------
# Main orchestration
# -------------------------
def run_single_config(config_name, freeze_mode, args, annotations, device):
    """
    Train/eval single configuration and save results.
    Returns a summary dict for CSV.
    """
    # split data (repeat per config for determinism)
    train_val, test = train_test_split(
        annotations,
        test_size=0.2,
        stratify=[l for _, l in annotations],
        random_state=RANDOM_SEED
    )
    train, val = train_test_split(
        train_val,
        test_size=0.25,
        stratify=[l for _, l in train_val],
        random_state=RANDOM_SEED
    )

    # Print counts
    def counts_per_split(split_list):
        c = Counter([l for _, l in split_list])
        return {k: c.get(k, 0) for k in LABEL2IDX.keys()}

    print(f"\n=== Config: {config_name} (freeze_mode={freeze_mode}) ===")
    print("Counts per class -> Train:", counts_per_split(train))
    print("Counts per class -> Val:  ", counts_per_split(val))
    print("Counts per class -> Test: ", counts_per_split(test))

    # datasets
    train_ds = VideoDataset(train, seq_len=args.seq_len, augment=True, jitter_strength=args.jitter_strength)
    val_ds = VideoDataset(val, seq_len=args.seq_len, augment=False)
    test_ds = VideoDataset(test, seq_len=args.seq_len, augment=False)

    # -------------------------
    # Balanced sampler for training (oversampling)
    # -------------------------
    train_label_ints = [LABEL2IDX[lbl] for _, lbl in train]
    num_classes = len(LABEL2IDX)

    use_balanced_sampler = True
    if args.batch_size % num_classes != 0:
        print(f"Warning: args.batch_size ({args.batch_size}) is not divisible by number of classes ({num_classes}). Falling back to standard shuffled DataLoader for training.")
        use_balanced_sampler = False

    if use_balanced_sampler:
        train_sampler = BalancedBatchSampler(train_label_ints, batch_size=args.batch_size, shuffle=True)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=collate_fn
        )
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=True)

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=True)

    # model selection (only MobileNetV2 here)
    model = MobileNetV2LSTM(lstm_hidden=args.hidden_dim, lstm_layers=args.num_layers, dropout=args.dropout, freeze_mobilenet=freeze_mode)
    model.to(device)

    # print summary of trainable params
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}, Trainable parameters: {trainable_params:,}")

    # optimizer (only trainable params)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)

    # -------------------------
    # Compute class weights using ONLY the training split
    # -------------------------
    counts = Counter(train_label_ints)
    total = sum(counts.values())
    class_weights = []
    for cls_idx in range(num_classes):
        cnt = counts.get(cls_idx, 0)
        if cnt == 0:
            w = 0.0
        else:
            w = float(total) / float(cnt)
        class_weights.append(w)
    class_weights = torch.tensor(class_weights, dtype=torch.float, device=device)
    class_weights = class_weights / class_weights.mean()

    # criterion: use class weights + label smoothing
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    writer = SummaryWriter(log_dir=os.path.join(args.logdir, f"{config_name}_{freeze_mode}"))

    # logging files
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    per_epoch_csv = os.path.join(args.logdir, f"epoch_logs_{config_name}_{freeze_mode}_{timestamp}.csv")
    os.makedirs(args.logdir, exist_ok=True)
    pd.DataFrame(columns=["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "timestamp"]).to_csv(per_epoch_csv, index=False)

    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)
    # prepare save path for best model for this config
    base_save = os.path.join(save_dir, f"{config_name}_{freeze_mode}_best.pth")
    timestamped_save = os.path.join(save_dir, f"{config_name}_{freeze_mode}_{timestamp}.pth")

    # training loop
    best_val_acc = 0.0
    patience_counter = 0
    train_start_time = time.time()
    max_gpu_mem_used = 0.0
    for epoch in range(1, args.epochs + 1):
        # resource snapshot
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu = gpus[0]
                max_gpu_mem_used = max(max_gpu_mem_used, gpu.memoryUsed)
        except Exception:
            pass

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, args.epochs, use_amp=args.amp)
        val_loss, val_acc = validate(model, val_loader, criterion, device, epoch, args.epochs, use_amp=args.amp)


        print(f"[{config_name}|{freeze_mode}] Epoch {epoch}/{args.epochs}  Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}  Val Loss: {val_loss:.4f} Val Acc: {val_acc:.4f}")

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Acc/train", train_acc, epoch)
        writer.add_scalar("Acc/val", val_acc, epoch)

        # append epoch row
        epoch_row = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc, "timestamp": datetime.datetime.now().isoformat()}
        pd.DataFrame([epoch_row]).to_csv(per_epoch_csv, mode="a", header=False, index=False)

        # save best
        if val_acc > best_val_acc + 1e-6:
            best_val_acc = val_acc
            torch.save(model.state_dict(), base_save)          # stable path
            torch.save(model.state_dict(), timestamped_save)   # timestamped copy
            patience_counter = 0
            print(f"New best model saved to {base_save} and {timestamped_save}")
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            print("Early stopping triggered.")
            break

    train_end_time = time.time()
    training_time = train_end_time - train_start_time

    # final resource snapshot
    cpu_percent = psutil.cpu_percent(interval=1)
    ram_percent = psutil.virtual_memory().percent
    try:
        gpus = GPUtil.getGPUs()
        if gpus:
            gpu = gpus[0]
            gpu_percent = gpu.load * 100
            gpu_mem_used = gpu.memoryUsed
            gpu_mem_total = gpu.memoryTotal
        else:
            gpu_percent = None
            gpu_mem_used = None
            gpu_mem_total = None
    except Exception:
        gpu_percent = None
        gpu_mem_used = None
        gpu_mem_total = None

    # load best model for testing (prefer base_save)
    try:
        if os.path.exists(base_save):
            model.load_state_dict(torch.load(base_save, map_location=device))
        elif os.path.exists(timestamped_save):
            model.load_state_dict(torch.load(timestamped_save, map_location=device))
    except Exception as e:
        print("Warning: couldn't load saved best model for testing:", e)

    os.makedirs("results", exist_ok=True)
    confmat_path = os.path.join("results", f"confmat_{config_name}_{freeze_mode}.png")

    per_class_acc, overall_acc = test_per_class(model, test_loader, device, save_confmat_path=confmat_path)
    print(f"\nConfusion matrix saved to {confmat_path}\n")

    for k, v in per_class_acc.items():
        print(f"Class {k} accuracy: {v:.4f}")
    print(f"Overall test accuracy: {overall_acc:.4f}")


    # build summary dict
    summary = {
        "run_id": f"{config_name}_{freeze_mode}_{timestamp}",
        "timestamp": timestamp,
        "config_name": config_name,
        "freeze_mode": freeze_mode,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "epochs_requested": args.epochs,
        "epochs_ran": epoch,
        "best_val_acc": best_val_acc,
        "overall_test_acc": overall_acc,
        "per_class_test_acc_json": json.dumps(per_class_acc),
        "training_time_sec": training_time,
        "cpu_percent": cpu_percent,
        "ram_percent": ram_percent,
        "gpu_percent": gpu_percent,
        "gpu_mem_used_MB": gpu_mem_used,
        "gpu_mem_total_MB": gpu_mem_total,
        "best_model_path": base_save
    }

    writer.close()
    return summary



def main(args):
    # load annotations
    annotations = []
    with open(args.annotations, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            annotations.append((r["video_path"], r["label"]))

    print("Total videos:", len(annotations))
    print("Label counts (all):", dict(Counter([l for _, l in annotations])))

    # create summary CSV if not exists
    summary_csv = args.summary_csv
    if not os.path.exists(summary_csv):
        cols = [
            "run_id", "timestamp", "config_name", "freeze_mode", "hidden_dim", "num_layers", "dropout",
            "lr", "weight_decay", "batch_size", "seq_len", "epochs_requested", "epochs_ran",
            "best_val_acc", "overall_test_acc", "per_class_test_acc_json",
            "training_time_sec", "cpu_percent", "ram_percent", "gpu_percent", "gpu_mem_used_MB", "gpu_mem_total_MB", "best_model_path"
        ]
        pd.DataFrame(columns=cols).to_csv(summary_csv, index=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # which configs to run (only mobilenetv2)
    configs = [
        ("mobilenetv2_lstm", "full"),
        ("mobilenetv2_lstm", "partial")
    ]

    all_summaries = []
    for config_name, freeze_mode in configs:
        summary = run_single_config(config_name, freeze_mode, args, annotations, device)
        # append to CSV
        pd.DataFrame([summary]).to_csv(summary_csv, mode="a", header=False, index=False)
        all_summaries.append(summary)

    print("\nAll configurations finished. Summaries appended to", summary_csv)
    for s in all_summaries:
        print(s["run_id"], "-> overall_test_acc:", s["overall_test_acc"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=str, default="annotations.csv", help="CSV with columns: video_path,label")
    parser.add_argument("--seq_len", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--save_dir", type=str, default="saved_models", help="directory to save best models")
    parser.add_argument("--logdir", type=str, default="runs/end2end", help="log directory for tensorboard + epoch csvs")
    parser.add_argument("--summary_csv", type=str, default="training_results.csv", help="summary CSV path")
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--jitter_strength", type=int, default=2, help="temporal jitter strength in frames (applied when augment=True)")

    parser.add_argument("--amp", action="store_true", help="Use automatic mixed precision (FP16) training")
    args = parser.parse_args()
    main(args)
