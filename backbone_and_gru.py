# scripts/train_resnet_lstm_end2end.py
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
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision.models as models
import torchvision.transforms as T
import torch.utils.checkpoint as checkpoint

import cv2
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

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
# Dataset
# -------------------------
class VideoDataset(Dataset):
    def __init__(self, annotations, seq_len=30, augment=False):
        self.annotations = annotations
        self.seq_len = seq_len
        self.augment = augment

        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224,224)),
            T.ToTensor(),
            T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

    def __len__(self):
        return len(self.annotations)

    def read_frame(self, cap, idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            return None
        return frame[:, :, ::-1]  # BGR→RGB

    def sample_indices(self, total_frames):
        if total_frames is None or total_frames <= 0:
            return np.zeros(self.seq_len, dtype=int)
        if total_frames < self.seq_len:
            return np.round(np.linspace(0, total_frames-1, self.seq_len)).astype(int)
        return np.linspace(0, total_frames - 1, self.seq_len).astype(int)

    def __getitem__(self, idx):
        path, label = self.annotations[idx]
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
            except:
                continue
        cap.release()

        if len(frames) == 0:
            frames = [torch.zeros(3,224,224) for _ in range(self.seq_len)]
        elif len(frames) < self.seq_len:
            frames += [frames[-1]] * (self.seq_len - len(frames))

        return torch.stack(frames), LABEL2IDX[label]


def collate_fn(batch):
    xs = torch.stack([x for x,_ in batch])
    ys = torch.tensor([y for _,y in batch], dtype=torch.long)
    return xs, ys


# -------------------------
# Backbone + GRU (with GRADIENT CHECKPOINTING)
# -------------------------
class BackboneGRU(nn.Module):
    def __init__(self, backbone="resnet18", hidden_dim=256, num_layers=1,
                 num_classes=4, dropout=0.5, freeze_mode="partial",
                 grad_ckpt=False, unfreeze_at=5):
        super().__init__()
        self.backbone_name = backbone.lower()
        self.grad_ckpt = grad_ckpt
        self.unfreeze_at = unfreeze_at
        self.unfrozen = False

        # ------ LOAD BACKBONE ------
        if self.backbone_name == "resnet18":
            m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            self.feature_dim = m.fc.in_features
            backbone_layers = list(m.children())[:-1]

        elif self.backbone_name == "resnet50":
            m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            self.feature_dim = m.fc.in_features
            backbone_layers = list(m.children())[:-1]

        elif self.backbone_name == "mobilenet_v2":
            m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
            # MobileNet features end in a 1280-dim vector
            self.feature_dim = m.classifier[1].in_features
            backbone_layers = list(m.features)  # feature extractor only

        else:
            raise ValueError("Backbone not supported")

        self.backbone_raw = m
        self.backbone = nn.Sequential(*backbone_layers)

        # ------ FREEZE (PARTIAL BEST FOR SMALL DATASETS) ------

        if freeze_mode == "full":
            for p in m.parameters():
                p.requires_grad = False

        elif freeze_mode == "partial":
            for p in m.parameters():
                p.requires_grad = False
            # unfreeze last block
            for name, p in m.named_parameters():
                if ("layer4" in name) or ("18." in name) or ("19." in name):
                    p.requires_grad = True
        else:
            # no freezing
            for p in m.parameters():
                p.requires_grad = True

        
        #for name, p in m.named_parameters():
            #if "layer4" in name:
                #p.requires_grad = True
            #else:
                #p.requires_grad = False

        # ------ GRU HEAD ------
        self.gru = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 128)
        self.relu = nn.ReLU()
        self.out = nn.Linear(128, num_classes)

    # Call this at start of each epoch
    def maybe_unfreeze(self, epoch):
        if not self.unfrozen and epoch >= self.unfreeze_at:
            print(f">>>> Unfreezing all backbone layers at epoch {epoch}")
            for p in self.backbone_raw.parameters():
                p.requires_grad = True
            self.unfrozen = True

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B*T, C, H, W)

        feats = self.backbone(x)
        feats = feats.mean([2, 3])  # global avg pool
        feats = feats.view(B, T, -1)

        out, h = self.gru(feats)
        last = h[-1]

        x = self.dropout(last)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        return self.out(x)




# -------------------------
# Training utils
# -------------------------
def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, epoch, total_epochs, use_amp=False):

    if epoch < 3:   # warmup 3 epochs
        warmup_lr = args.lr * (epoch + 1) / 3
        for g in optimizer.param_groups:
            g['lr'] = warmup_lr
    else:
        scheduler.step()

    
    model.train()
    scaler = torch.amp.GradScaler(device_type="cuda") if use_amp else None

    total_loss, correct, total = 0, 0, 0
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

        total_loss += loss.item() * x.size(0)
        preds = out.argmax(1)
        correct += (preds == y).sum().item()
        total += y.size(0)

        loop.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{correct/total:.4f}")

    return total_loss/total, correct/total



def validate(model, loader, criterion, device, epoch, total_epochs, use_amp=False):
    model.eval()
    total_loss, correct, total = 0, 0, 0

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
                loss = criterion(out,y)

            total_loss += loss.item() * x.size(0)
            preds = out.argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)

            loop.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{correct/total:.4f}")

    return total_loss/total, correct/total



# -------------------------
# Confusion Matrix
# -------------------------
def save_confusion_matrix(y_true, y_pred, classes, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# -------------------------
# Test per class
# -------------------------
def test_per_class(model, loader, device, save_confmat_path=None):
    model.eval()
    correct = defaultdict(int)
    total = defaultdict(int)
    preds_all, labels_all = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            preds = out.argmax(1)

            preds_all.extend(preds.cpu().numpy())
            labels_all.extend(y.cpu().numpy())

            for t,p in zip(y, preds):
                total[int(t)] += 1
                correct[int(t)] += int(p==t)

    if save_confmat_path:
        save_confusion_matrix(labels_all, preds_all, list(LABEL2IDX.keys()), save_confmat_path)

    acc = {c: correct[c]/total[c] if total[c]>0 else 0 for c in total}
    overall = sum(correct.values())/sum(total.values())
    return acc, overall


# -------------------------
# Run a single config
# -------------------------
# -------------------------
# run_single_config: updated to print losses and accuracies
# -------------------------
def run_single_config(backbone, freeze_mode, args, annotations, device):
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

    # Initialize model
    model = BackboneGRU(
        backbone=backbone,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        freeze_mode=freeze_mode
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: total={total_params:,}, trainable={train_params:,}")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best_val_acc = 0
    patience = 0

    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion,
                                                optimizer, scheduler, device,
                                                epoch, args.epochs, use_amp=args.amp)
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device,
                                     epoch, args.epochs, use_amp=args.amp)

        print(f"[{backbone}|{freeze_mode}] Epoch {epoch}: "
              f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
              f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

        # Save best model
        if val_acc > best_val_acc + 1e-6:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f"{args.save_dir}/{backbone}_{freeze_mode}.pth")
            patience = 0
        else:
            patience += 1

        if patience >= args.patience:
            print("Early stopping triggered.")
            break

    # Load best model
    model.load_state_dict(torch.load(f"{args.save_dir}/{backbone}_{freeze_mode}.pth"))

    # Test evaluation
    confmat_path = f"results/confmat_{backbone}_{freeze_mode}.png"
    class_acc, overall_acc = test_per_class(model, test_loader, device, confmat_path)
    print(f"Test Overall Accuracy: {overall_acc:.4f}")
    for cls, acc in class_acc.items():
        print(f"Class {IDX2LABEL[cls]} Accuracy: {acc:.4f}")
    print(f"Confusion matrix saved to {confmat_path}")

    return overall_acc



# -------------------------
# main
# -------------------------
def main(args):
    # Read annotations
    with open(args.annotations) as f:
        reader = csv.DictReader(f)
        annotations = [(r["video_path"], r["label"]) for r in reader]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Configurations: backbone + freeze mode
    configs = [
       # ("resnet18", "full"), ("resnet18", "partial"),
        #("resnet50", "full"), 
        #("resnet50", "partial"),
        ("mobilenet_v2", "full"), ("mobilenet_v2", "partial")
    ]

    for backbone, freeze_mode in configs:
        print(f"\n=== Running {backbone} | freeze={freeze_mode} ===")
        overall_acc = run_single_config(backbone, freeze_mode, args, annotations, device)
        print(f"Overall accuracy for {backbone}|{freeze_mode}: {overall_acc:.4f}\n")





if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--annotations", type=str, required=True)
    parser.add_argument("--seq_len", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.4)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6)

    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_dir", type=str, default="saved_models")
    parser.add_argument("--logdir", type=str, default="runs")

    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--grad_ckpt", action="store_true",
                        help="Enable GRADIENT CHECKPOINTING for CNN backbone")

    args = parser.parse_args()
    main(args)
