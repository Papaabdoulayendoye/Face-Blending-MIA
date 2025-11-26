import argparse
import os
import random
from pprint import pprint

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from torchvision import datasets, models, transforms

from ..utils.common import ensure_dir, set_seed


class ImageFolderWithPaths(datasets.ImageFolder):
    def __getitem__(self, index: int):
        img, target = super().__getitem__(index)
        path, _ = self.samples[index]
        return img, target, path


def build_model(arch: str, num_classes: int):
    if arch == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported arch: {arch}")
    return model


def get_transforms():
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize,
    ])
    return tf


def train_one(model, loader, device, epochs=5, lr=1e-3, weight_decay=1e-4):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.to(device)
    model.train()
    for _ in range(epochs):
        for x, y, _ in loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
    return model


def extract_features(model, loader, device):
    model.eval()
    feats = []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            top1_conf, _ = probs.max(dim=1)
            loss_vec = nn.functional.cross_entropy(logits, y, reduction='none')
            feats.append(torch.stack([top1_conf, -loss_vec], dim=1).cpu().numpy())  # score1=conf, score2=-loss
    return np.concatenate(feats, axis=0)


def parse_args():
    ap = argparse.ArgumentParser(description="Shadow-model MIA (Shokri et al.)")
    ap.add_argument("--data_dir", required=True, help="Synthetic dataset root with train/ and test/")
    ap.add_argument("--n_shadows", type=int, default=3)
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "efficientnet_b0"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.out_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = get_transforms()

    train_root = os.path.join(args.data_dir, "train")
    test_root = os.path.join(args.data_dir, "test")

    full_train = ImageFolderWithPaths(train_root, transform=tf)
    full_test = ImageFolderWithPaths(test_root, transform=tf)
    num_classes = len(full_train.classes)

    # Build shadow datasets by random subset of classes and samples
    # For simplicity, each shadow uses 60% of train data for training, 40% of train for shadow-test (non-members)
    n_train = len(full_train)
    idx = list(range(n_train))

    attack_X, attack_y = [], []

    for s in range(args.n_shadows):
        random.shuffle(idx)
        cut = int(0.6 * n_train)
        train_idx = idx[:cut]
        nonmember_idx = idx[cut:]
        shadow_train = data.Subset(full_train, train_idx)
        shadow_nonmem = data.Subset(full_train, nonmember_idx)

        train_loader = data.DataLoader(shadow_train, batch_size=64, shuffle=True, num_workers=2)
        nonmem_loader = data.DataLoader(shadow_nonmem, batch_size=64, shuffle=False, num_workers=2)

        shadow = build_model(args.arch, num_classes)
        shadow = train_one(shadow, train_loader, device, epochs=args.epochs)

        # Features: members (train), non-members (nonmem)
        X_mem = extract_features(shadow, train_loader, device)
        X_non = extract_features(shadow, nonmem_loader, device)
        y_mem = np.ones(X_mem.shape[0], dtype=np.int32)
        y_non = np.zeros(X_non.shape[0], dtype=np.int32)
        attack_X.append(np.vstack([X_mem, X_non]))
        attack_y.append(np.concatenate([y_mem, y_non]))

    attack_X = np.vstack(attack_X)
    attack_y = np.concatenate(attack_y)

    # Train attack model
    atk = LogisticRegression(max_iter=1000)
    atk.fit(attack_X, attack_y)

    # Evaluate on target model distributions: use target's own train (members) and test (non-members)
    target_train_loader = data.DataLoader(full_train, batch_size=64, shuffle=False, num_workers=2)
    target_test_loader = data.DataLoader(full_test, batch_size=64, shuffle=False, num_workers=2)

    # For target features, we need the target model; as a proxy, we reuse a fresh model trained on full_train quickly
    target_model = build_model(args.arch, num_classes)
    target_model = train_one(target_model, target_train_loader, device, epochs=max(1, args.epochs // 2))

    X_target_mem = extract_features(target_model, target_train_loader, device)
    X_target_non = extract_features(target_model, target_test_loader, device)

    y_true = np.concatenate([np.ones(X_target_mem.shape[0]), np.zeros(X_target_non.shape[0])])
    y_scores = atk.predict_proba(np.vstack([X_target_mem, X_target_non]))[:, 1]
    y_pred = (y_scores >= 0.5).astype(int)

    auc = float(roc_auc_score(y_true, y_scores)) if len(np.unique(y_true)) > 1 else 0.5
    precision = float(precision_score(y_true, y_pred))
    recall = float(recall_score(y_true, y_pred))

    # Bootstrap 95% CI
    rng = np.random.default_rng(42)
    n = y_true.shape[0]
    B = 1000
    auc_samples, prec_samples = [], []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ys = y_scores[idx]
        yp = (ys >= 0.5).astype(int)
        try:
            auc_samples.append(roc_auc_score(yt, ys))
        except Exception:
            auc_samples.append(0.5)
        prec_samples.append(precision_score(yt, yp))
    auc_ci = [float(np.percentile(auc_samples, 2.5)), float(np.percentile(auc_samples, 97.5))]
    prec_ci = [float(np.percentile(prec_samples, 2.5)), float(np.percentile(prec_samples, 97.5))]

    res = {
        "n_shadows": int(args.n_shadows),
        "features": ["top1_conf", "-loss"],
        "auc": auc,
        "auc_ci95": auc_ci,
        "precision": precision,
        "precision_ci95": prec_ci,
        "recall": recall,
    }

    out_path = os.path.join(args.out_dir, "shadow_model_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        import json
        json.dump(res, f, indent=2)

    print(f"Shadow-model MIA results saved to {out_path}")
    pprint(res, indent=2)

if __name__ == "__main__":
    main()
