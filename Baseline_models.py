#!/usr/bin/env python3
"""
train_video_all_models.py

Single-file training pipeline that implements three model families described in the paper:
 - Frame-level CNN (ResNet backbone, per-frame features + temporal pooling)
 - 3D-CNN (small 3D convolutional network)
 - ConvLSTM (Conv encoder + ConvLSTM cell over frames)

Usage example:
    python train_video_all_models.py --annotations data/annotations.csv --seq_len 16 --batch_size 4 --epochs 20 --amp

Paper reference (uploaded): /mnt/data/4.pdf
"""
import os
import random
import csv
import argparse
from collections import defaultdict

import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.models as models

import cv2
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


# -------------------------
# Constants & reproducibility
# -------------------------
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# Use the uploaded paper path for reference
PAPER_PATH = "/mnt/data/4.pdf"

# Change these label names to match your annotations CSV
LABEL2IDX = {"Normal": 0, "Fighting": 1, "Robbery": 2, "Shooting": 3}
IDX2LABEL = {v: k for k, v in LABEL2IDX.items()}


# -------------------------
# Dataset
# -------------------------
class VideoDataset(Dataset):
    """
    Expects annotations as list of tuples: (video_path, label_name)
    Returns frames tensor shape: (T, C, H, W) and integer label
    """
    def __init__(self, annotations, seq_len=30, augment=False):
        self.annotations = annotations
        self.seq_len = seq_len
        self.augment = augment

        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.annotations)

    def read_frame(self, cap, idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            return None
        # BGR -> RGB
        return frame[:, :, ::-1]

    def sample_indices(self, total_frames):
        if total_frames is None or total_frames <= 0:
            return np.zeros(self.seq_len, dtype=int)
        if total_frames < self.seq_len:
            # sample with repetition
            return np.round(np.linspace(0, total_frames - 1, self.seq_len)).astype(int)
        return np.linspace(0, total_frames - 1, self.seq_len).astype(int)

    def __getitem__(self, idx):
        path, label_name = self.annotations[idx]
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        idxs = self.sample_indices(total)
        frames = []
        for i in idxs:
            f = self.read_frame(cap, i)
            if f is None:
                continue
            try:
                f = self.transform(f)
                frames.append(f)
            except Exception:
                # any unexpected transform error -> skip
                continue
        cap.release()

        if len(frames) == 0:
            frames = [torch.zeros(3, 224, 224) for _ in range(self.seq_len)]
        elif len(frames) < self.seq_len:
            frames += [frames[-1]] * (self.seq_len - len(frames))

        # Return (T, C, H, W) to match earlier code, training loop stacks to (B, T, C, H, W)
        return torch.stack(frames), LABEL2IDX[label_name]


def collate_fn(batch):
    xs = torch.stack([x for x, _ in batch])  # (B, T, C, H, W)
    ys = torch.tensor([y for _, y in batch], dtype=torch.long)
    return xs, ys


# -------------------------
# Models
# -------------------------
# 1) Frame-level CNN (ResNet backbone)
class FrameCNN(nn.Module):
    """
    Per-frame ResNet backbone. Extract frame features, temporal average, MLP classifier.
    Input: (B, T, C, H, W)
    """
    def __init__(self, backbone="resnet18", pretrained=True, num_classes=4, dropout=0.5, freeze_mode="partial"):
        super().__init__()
        self.backbone_name = backbone.lower()
        if self.backbone_name == "resnet18":
            m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            feat_dim = m.fc.in_features
            backbone_layers = list(m.children())[:-1]
            self.backbone_raw = m
            self.backbone = nn.Sequential(*backbone_layers)
        elif self.backbone_name == "resnet50":
            m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            feat_dim = m.fc.in_features
            backbone_layers = list(m.children())[:-1]
            self.backbone_raw = m
            self.backbone = nn.Sequential(*backbone_layers)
        else:
            raise ValueError("Backbone not supported for FrameCNN")

        self.feat_dim = feat_dim

        # Freeze options
        if freeze_mode == "full":
            for p in self.backbone.parameters():
                p.requires_grad = False
        elif freeze_mode == "partial":
            # freeze most then unfreeze last block
            for p in self.backbone.parameters():
                p.requires_grad = False
            for name, p in m.named_parameters():
                if ("layer4" in name) or ("18." in name) or ("19." in name):
                    p.requires_grad = True
        else:
            for p in self.backbone.parameters():
                p.requires_grad = True

        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(self.feat_dim, 128)
        self.relu = nn.ReLU()
        self.out = nn.Linear(128, num_classes)

    def forward(self, x):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        feats = self.backbone(x)               # (B*T, feat_dim, 1, 1)
        feats = feats.view(B, T, -1)           # (B, T, feat_dim)
        feats = feats.mean(dim=1)              # (B, feat_dim)
        x = self.dropout(feats)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        return self.out(x)


# 2) 3D-CNN
class Video3DCNN(nn.Module):
    """
    Small 3D-CNN for clip-level classification.
    Input: (B, T, C, H, W) -> permute to (B, C, T, H, W) for Conv3d.
    """
    def __init__(self, in_channels=3, num_classes=4, base_channels=32, dropout=0.5):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, base_channels, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.bn1 = nn.BatchNorm3d(base_channels)
        self.conv2 = nn.Conv3d(base_channels, base_channels * 2, kernel_size=(3, 3, 3),
                               padding=(1, 1, 1), stride=(1, 2, 2))
        self.bn2 = nn.BatchNorm3d(base_channels * 2)
        self.conv3 = nn.Conv3d(base_channels * 2, base_channels * 4, kernel_size=(3, 3, 3),
                               padding=(1, 1, 1), stride=(1, 2, 2))
        self.bn3 = nn.BatchNorm3d(base_channels * 4)

        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(base_channels * 4, 128)
        self.relu = nn.ReLU()
        self.out = nn.Linear(128, num_classes)

    def forward(self, x):
        # x: (B, T, C, H, W) -> (B, C, T, H, W)
        x = x.permute(0, 2, 1, 3, 4)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        return self.out(x)


# 3) ConvLSTM (Conv encoder + ConvLSTM cell)
class ConvLSTMCell(nn.Module):
    """
    Single ConvLSTM cell.
    """
    def __init__(self, input_dim, hidden_dim, kernel_size, bias=True):
        super().__init__()
        padding = kernel_size // 2
        self.hidden_dim = hidden_dim
        self.conv = nn.Conv2d(in_channels=input_dim + hidden_dim,
                              out_channels=4 * hidden_dim,
                              kernel_size=kernel_size,
                              padding=padding,
                              bias=bias)

    def forward(self, x, h_cur, c_cur):
        # x: (B, C, H, W); h_cur/c_cur: (B, hidden_dim, H, W)
        combined = torch.cat([x, h_cur], dim=1)
        conv_output = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(conv_output, self.hidden_dim, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class ConvLSTMNet(nn.Module):
    """
    Conv encoder per frame -> ConvLSTM cell over frames -> global pool -> MLP
    Input: (B, T, C, H, W)
    """
    def __init__(self, input_channels=3, hidden_dim=64, kernel_size=3, num_classes=4, dropout=0.5):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),               # reduce spatial dims
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.hidden_dim = hidden_dim
        self.proj = nn.Conv2d(32, hidden_dim, kernel_size=1)
        self.cell = ConvLSTMCell(input_dim=hidden_dim, hidden_dim=hidden_dim, kernel_size=kernel_size)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 128)
        self.relu = nn.ReLU()
        self.out = nn.Linear(128, num_classes)

    def forward(self, x):
        B, T, C, H, W = x.shape
        h_spatial = H // 2
        w_spatial = W // 2
        h_cur = torch.zeros(B, self.hidden_dim, h_spatial, w_spatial, device=x.device)
        c_cur = torch.zeros(B, self.hidden_dim, h_spatial, w_spatial, device=x.device)
        for t in range(T):
            frame = x[:, t]  # (B, C, H, W)
            enc = self.encoder(frame)  # (B, 32, H/2, W/2)
            enc = self.proj(enc)       # (B, hidden_dim, H/2, W/2)
            h_cur, c_cur = self.cell(enc, h_cur, c_cur)
        feat = self.pool(h_cur).view(B, -1)
        feat = self.dropout(feat)
        feat = self.fc1(feat)
        feat = self.relu(feat)
        feat = self.dropout(feat)
        return self.out(feat)


# -------------------------
# Training utilities
# -------------------------
def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, epoch, total_epochs, use_amp=False, args=None):
    # Warmup for first 3 epochs
    if epoch < 3 and args is not None:
        warmup_lr = args.lr * (epoch + 1) / 3.0
        for g in optimizer.param_groups:
            g['lr'] = warmup_lr
    else:
        if scheduler is not None:
            scheduler.step()

    model.train()
    scaler = torch.cuda.amp.GradScaler()

    total_loss, correct, total = 0.0, 0, 0
    loop = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Train]", leave=False)
    for x, y in loop:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        if use_amp:
            with torch.cuda.amp.autocast():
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

        total_loss += loss.item() * x.size(0)
        preds = out.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

        loop.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{correct/total:.4f}")

    return total_loss / total, correct / total


def validate(model, loader, criterion, device, epoch, total_epochs, use_amp=False):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    loop = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Val]", leave=False)
    with torch.no_grad():
        for x, y in loop:
            x, y = x.to(device), y.to(device)
            if use_amp:
                with torch.cuda.amp.autocast():
                    out = model(x)
                    loss = criterion(out, y)
            else:
                out = model(x)
                loss = criterion(out, y)

            total_loss += loss.item() * x.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

            loop.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{correct/total:.4f}")

    return total_loss / total, correct / total


# -------------------------
# Confusion matrix & per-class test
# -------------------------
def save_confusion_matrix(y_true, y_pred, classes, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def test_per_class(model, loader, device, save_confmat_path=None):
    model.eval()
    correct = defaultdict(int)
    total = defaultdict(int)
    preds_all, labels_all = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            preds = out.argmax(dim=1)

            preds_all.extend(preds.cpu().numpy())
            labels_all.extend(y.cpu().numpy())

            for t, p in zip(y, preds):
                total[int(t)] += 1
                correct[int(t)] += int(p == t)

    if save_confmat_path:
        save_confusion_matrix(labels_all, preds_all, list(LABEL2IDX.keys()), save_confmat_path)

    acc = {c: (correct[c] / total[c]) if total[c] > 0 else 0.0 for c in total}
    overall = sum(correct.values()) / sum(total.values()) if sum(total.values()) > 0 else 0.0
    return acc, overall


# -------------------------
# Run a single config
# -------------------------
def run_single_config(model_type, freeze_mode, args, annotations, device):
    # Split dataset
    train_val, test = train_test_split(
        annotations, test_size=0.2,
        stratify=[l for _, l in annotations],
        random_state=RANDOM_SEED
    )
    train, val = train_test_split(
        train_val, test_size=0.25,
        stratify=[l for _, l in train_val],
        random_state=RANDOM_SEED
    )

    train_ds = VideoDataset(train, seq_len=args.seq_len, augment=True)
    val_ds = VideoDataset(val, seq_len=args.seq_len, augment=False)
    test_ds = VideoDataset(test, seq_len=args.seq_len, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate_fn, num_workers=args.num_workers)

    # initialize model
    if model_type == "frame_cnn":
        model = FrameCNN(backbone=args.backbone if hasattr(args, "backbone") else "resnet18",
                         pretrained=True,
                         num_classes=len(LABEL2IDX),
                         dropout=args.dropout,
                         freeze_mode=freeze_mode).to(device)
    elif model_type == "3d_cnn":
        model = Video3DCNN(in_channels=3, num_classes=len(LABEL2IDX),
                           base_channels=args.base_channels, dropout=args.dropout).to(device)
    elif model_type == "convlstm":
        model = ConvLSTMNet(input_channels=3, hidden_dim=args.hidden_dim,
                            kernel_size=3, num_classes=len(LABEL2IDX),
                            dropout=args.dropout).to(device)
    else:
        raise ValueError("Unknown model_type")

    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model={model_type} Params: total={total_params:,}, trainable={train_params:,}")

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best_val_acc = 0.0
    patience = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer,
                                                scheduler, device, epoch, args.epochs,
                                                use_amp=args.amp, args=args)
        val_loss, val_acc = validate(model, val_loader, criterion, device, epoch, args.epochs,
                                     use_amp=args.amp)

        print(f"[{model_type}|{freeze_mode}] Epoch {epoch}: "
              f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
              f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

        # Save best
        if val_acc > best_val_acc + 1e-6:
            best_val_acc = val_acc
            os.makedirs(args.save_dir, exist_ok=True)
            torch.save(model.state_dict(), f"{args.save_dir}/{model_type}_{freeze_mode}.pth")
            patience = 0
        else:
            patience += 1

        if patience >= args.patience:
            print("Early stopping triggered.")
            break

    # Load best and evaluate on test set
    best_path = f"{args.save_dir}/{model_type}_{freeze_mode}.pth"
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
    else:
        print("Warning: best model file not found; using current weights.")

    confmat_path = f"results/confmat_{model_type}_{freeze_mode}.png"
    class_acc, overall_acc = test_per_class(model, test_loader, device, confmat_path)
    print(f"Test Overall Accuracy: {overall_acc:.4f}")
    for cls, acc in class_acc.items():
        print(f"Class {IDX2LABEL[cls]} Accuracy: {acc:.4f}")
    print(f"Confusion matrix saved to {confmat_path}")

    return overall_acc


# -------------------------
# Main
# -------------------------
def main(args):
    # Read annotations CSV, expects columns: video_path,label
    with open(args.annotations) as f:
        reader = csv.DictReader(f)
        annotations = [(r["video_path"], r["label"]) for r in reader]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    configs = [
        ("frame_cnn", "partial"),
        ("3d_cnn", "none"),
        ("convlstm", "none"),
    ]

    for model_type, freeze_mode in configs:
        print(f"\n=== Running {model_type} | freeze={freeze_mode} ===")
        overall_acc = run_single_config(model_type, freeze_mode, args, annotations, device)
        print(f"Overall accuracy for {model_type}|{freeze_mode}: {overall_acc:.4f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train video classification models (FrameCNN, 3D-CNN, ConvLSTM)")
    parser.add_argument("--annotations", type=str, required=True, help="CSV file with columns: video_path,label")
    parser.add_argument("--seq_len", type=int, default=16, help="Number of frames sampled per video")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=64, help="ConvLSTM hidden dim")
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_dir", type=str, default="saved_models")
    parser.add_argument("--logdir", type=str, default="runs")
    parser.add_argument("--amp", action="store_true", help="Use mixed precision")
    parser.add_argument("--grad_ckpt", action="store_true", help="Not used in this single-file version, kept for compatibility")
    parser.add_argument("--backbone", type=str, default="resnet18", help="Backbone for FrameCNN: resnet18 or resnet50")
    parser.add_argument("--base_channels", type=int, default=32, help="Base channel width for 3D-CNN")
    args = parser.parse_args()

    main(args)
