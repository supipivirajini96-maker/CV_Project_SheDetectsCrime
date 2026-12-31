# scripts/extract_and_cache_features.py (SAFE VERSION)
import os
import csv
import argparse
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import cv2
from utils import sample_frame_indices, get_spatial_transforms, LABEL2IDX

CACHE_DIR = "features_cache"

def load_annotations(csv_path="annotations.csv"):
    out = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            out.append((r["video_path"], r["label"]))
    return out


def build_resnet50_feature_extractor(device):
    resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    modules = list(resnet.children())[:-1]  # remove FC
    extractor = nn.Sequential(*modules).eval().to(device)
    return extractor


def read_frame_at_index(cap, idx):
    """Reads only 1 frame at a specific index without loading entire video."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, frame = cap.read()
    return frame if ret else None


def extract_features(video_path, extractor, transform, num_frames, batch_size, device):
    # open video
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # sample frame positions
    idxs = sample_frame_indices(total, num_frames, strategy="uniform")

    # we will accumulate features here
    all_feats = []

    # process frames in small batches
    for i in range(0, len(idxs), batch_size):
        batch_idxs = idxs[i:i+batch_size]
        imgs = []

        # read only required frames
        for idx in batch_idxs:
            frame = read_frame_at_index(cap, idx)
            if frame is None:
                continue
            frame = frame[:, :, ::-1]   # BGR->RGB
            imgs.append(transform(frame))  # tensor C,H,W

        if len(imgs) == 0:
            continue

        x = torch.stack(imgs).to(device)  # (B,3,224,224)
        with torch.no_grad():
            f = extractor(x)  # (B,2048,1,1)
        f = f.view(f.size(0), -1).cpu().numpy()  # (B,2048)
        all_feats.append(f)

    cap.release()

    # concatenate all batches
    if len(all_feats) == 0:
        return None
    return np.concatenate(all_feats, axis=0)  # (T,2048)


def main(args):
    os.makedirs(CACHE_DIR, exist_ok=True)
    annotations = load_annotations(args.annotations)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = build_resnet50_feature_extractor(device)
    transform = get_spatial_transforms(train=False)

    for video_path, label in tqdm(annotations):
        base = os.path.basename(video_path)
        name = os.path.splitext(base)[0]
        out_path = os.path.join(CACHE_DIR, name + ".npz")

        if os.path.exists(out_path) and not args.overwrite:
            continue

        feats = extract_features(video_path, extractor, transform,
                                 num_frames=args.num_frames,
                                 batch_size=args.batch_size,
                                 device=device)

        if feats is None:
            print("Warning: failed to extract features:", video_path)
            continue

        np.savez_compressed(out_path,
                            features=feats.astype(np.float32),
                            label=int(LABEL2IDX[label]),
                            video_path=video_path)

    print("Done caching features in", CACHE_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="annotations.csv")
    parser.add_argument("--num_frames", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)   # SAFE
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    main(args)
