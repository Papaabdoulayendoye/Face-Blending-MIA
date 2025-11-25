import argparse
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from torchvision import datasets, models, transforms

from ..utils.common import ensure_dir, set_seed


def parse_args():
    ap = argparse.ArgumentParser(description="Train CNN on synthetic identities")
    ap.add_argument("--data_dir", required=True, help="Root of synthetic dataset (with train/ and test/")
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "efficientnet_b0"], help="Backbone")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.0, help="Dropout prob before final layer (0 = none)")
    ap.add_argument("--val_split", type=float, default=0.1, help="Fraction of training data used as validation")
    ap.add_argument("--early_stop_patience", type=int, default=0, help="Epochs without val loss improvement before early stopping (0 = no early stop)")
    ap.add_argument("--label_smoothing", type=float, default=0.0, help="Label smoothing for cross-entropy")
    ap.add_argument("--amp", action="store_true", help="Use mixed precision")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def build_model(arch: str, num_classes: int, dropout: float = 0.0):
    if arch == "resnet18":
        model = models.resnet18(weights=None)
        if dropout > 0.0:
            model.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(model.fc.in_features, num_classes),
            )
        else:
            model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        if dropout > 0.0:
            model.classifier[1] = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(model.classifier[1].in_features, num_classes),
            )
        else:
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported arch: {arch}")
    return model


def get_transforms():
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize,
    ])
    return train_tf, test_tf


def save_losses(split: str, out_dir: str, paths: list, labels: list, losses: list, confs: list):
    ensure_dir(out_dir)
    f = os.path.join(out_dir, f"target_{split}_losses.csv")
    with open(f, "w", encoding="utf-8") as fh:
        fh.write("path,label,loss,top1_conf\n")
        for p, y, l, c in zip(paths, labels, losses, confs):
            fh.write(f"{p},{y},{l:.6f},{c:.6f}\n")


def eval_split(model, loader, device, criterion):
    model.eval()
    paths, labels, losses, confs = [], [], [], []
    with torch.no_grad():
        for inputs, targets, paths_batch in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            probs = torch.softmax(logits, dim=1)
            top1_conf, _ = probs.max(dim=1)
            loss = criterion(logits, targets)
            losses.extend(loss.detach().cpu().tolist())
            confs.extend(top1_conf.detach().cpu().tolist())
            labels.extend(targets.detach().cpu().tolist())
            paths.extend(paths_batch)
    return paths, labels, losses, confs


class ImageFolderWithPaths(datasets.ImageFolder):
    def __getitem__(self, index: int):
        img, target = super().__getitem__(index)
        path, _ = self.samples[index]
        return img, target, path


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tf, test_tf = get_transforms()

    train_root = os.path.join(args.data_dir, "train")
    test_root = os.path.join(args.data_dir, "test")

    train_ds = ImageFolderWithPaths(train_root, transform=train_tf)
    test_ds = ImageFolderWithPaths(test_root, transform=test_tf)
    num_classes = len(train_ds.classes)

    # Train/val split
    num_train = len(train_ds)
    indices = list(range(num_train))
    np.random.shuffle(indices)
    val_size = int(num_train * args.val_split)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_subset = data.Subset(train_ds, train_indices)
    val_subset = data.Subset(train_ds, val_indices) if val_size > 0 else None

    train_loader = data.DataLoader(train_subset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = data.DataLoader(val_subset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True) if val_subset is not None else None
    test_loader = data.DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = build_model(args.arch, num_classes, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(reduction='none', label_smoothing=args.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    #scaler = torch.amp.GradScaler('cuda',args.amp)
    # Train with optional early stopping
    best_val_loss = float('inf')
    best_state = None
    epochs_no_improve = 0

    for epoch in range(args.epochs):
        model.train()
        for inputs, targets, _ in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                logits = model(inputs)
                loss_vec = criterion(logits, targets)
                loss = loss_vec.mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        # Validation loss
        if val_loader is not None:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for inputs, targets, _ in val_loader:
                    inputs = inputs.to(device)
                    targets = targets.to(device)
                    logits = model(inputs)
                    loss_vec = criterion(logits, targets)
                    val_losses.extend(loss_vec.detach().cpu().tolist())
            val_loss = float(np.mean(val_losses)) if val_losses else float('inf')

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
                break

    # Load best model if early stopping used
    if best_state is not None:
        model.load_state_dict(best_state)

    # Save model
    out_model_dir = os.path.join("outputs", "models")
    ensure_dir(out_model_dir)
    ckpt_path = os.path.join(out_model_dir, "target_model.pth")
    torch.save({
        "arch": args.arch,
        "state_dict": model.state_dict(),
        "num_classes": num_classes,
        "class_to_idx": train_ds.class_to_idx,
    }, ckpt_path)

    # Log per-example losses and top1 conf
    out_metrics_dir = os.path.join("outputs", "metrics")
    train_paths, train_labels, train_losses, train_confs = eval_split(model, train_loader, device, criterion)
    save_losses("train", out_metrics_dir, train_paths, train_labels, train_losses, train_confs)

    test_paths, test_labels, test_losses, test_confs = eval_split(model, test_loader, device, criterion)
    save_losses("test", out_metrics_dir, test_paths, test_labels, test_losses, test_confs)

    # Report simple accuracy on test
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets, _ in test_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    acc = correct / max(1, total)
    print(f"Done. Model saved to {ckpt_path}. Test Top-1: {acc:.4f}")


if __name__ == "__main__":
    main()
