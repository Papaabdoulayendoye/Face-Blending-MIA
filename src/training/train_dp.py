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
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator

from ..utils.common import ensure_dir, set_seed


def parse_args():
    ap = argparse.ArgumentParser(description="Train CNN with DP-SGD on synthetic identities")
    ap.add_argument("--data_dir", required=True, help="Root of synthetic dataset (with train/ and test/")
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "efficientnet_b0", "dp_cnn"], help="Backbone")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    
    # DP-SGD parameters
    ap.add_argument("--epsilon", type=float, default=3.0, help="Target epsilon for DP")
    ap.add_argument("--delta", type=float, default=1e-5, help="Target delta for DP")
    ap.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm for clipping")
    
    # Other
    ap.add_argument("--val_split", type=float, default=0.1, help="Fraction of training data used as validation")
    ap.add_argument("--early_stop_patience", type=int, default=0, help="Epochs without val loss improvement (0 = no early stop)")
    ap.add_argument("--amp", action="store_true", help="Use mixed precision (not recommended with DP)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_suffix", type=str, default="", help="Suffix for output model name")
    return ap.parse_args()


def build_model_dp_compatible(arch: str, num_classes: int):
    """Build model compatible with Opacus (no BatchNorm, no in-place ops)."""
    if arch == "resnet18":
        model = models.resnet18(weights=None)
        # Replace BatchNorm with GroupNorm and other unsupported modules
        model = ModuleValidator.fix(model)
        # Ensure all ReLU are non-inplace to avoid autograd/view issues with Opacus
        for m in model.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model = ModuleValidator.fix(model)
        for m in model.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = False
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch == "dp_cnn":
        # DP-friendly CNN plus léger (réduction forte de la taille spatiale avant le Linear)
        layers = [
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),  # 112x112
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),  # 56x56
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),  # 28x28
            nn.Flatten(),
            nn.Linear(64 * 28 * 28, 128),
            nn.ReLU(inplace=False),
            nn.Linear(128, num_classes),
        ]
        model = nn.Sequential(*layers)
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
            # Per-example loss
            loss_vec = criterion(logits, targets)
            losses.extend(loss_vec.detach().cpu().tolist())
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

    # DataLoaders (no pin_memory for DP - can cause issues)
    train_loader = data.DataLoader(train_subset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = data.DataLoader(val_subset, batch_size=args.batch_size, shuffle=False, num_workers=0) if val_subset is not None else None
    test_loader = data.DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Build DP-compatible model
    model = build_model_dp_compatible(args.arch, num_classes).to(device)
    
    # Per-example loss (required for DP)
    criterion = nn.CrossEntropyLoss(reduction='none')
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Attach DP-SGD with Opacus
    privacy_engine = PrivacyEngine()
    
    model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        epochs=args.epochs,
        target_epsilon=args.epsilon,
        target_delta=args.delta,
        max_grad_norm=args.max_grad_norm,
    )
    
    print(f"DP-SGD enabled: ε={args.epsilon}, δ={args.delta}, max_grad_norm={args.max_grad_norm}")
    print(f"Using noise multiplier: {optimizer.noise_multiplier}")

    # Training loop
    best_val_loss = float('inf')
    best_state = None
    epochs_no_improve = 0

    for epoch in range(args.epochs):
        model.train()
        for inputs, targets, _ in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            
            logits = model(inputs)
            loss_vec = criterion(logits, targets)
            loss = loss_vec.mean()
            
            loss.backward()
            optimizer.step()

        # Privacy budget consumed
        epsilon_spent = privacy_engine.get_epsilon(args.delta)
        print(f"Epoch {epoch+1}/{args.epochs} - ε spent: {epsilon_spent:.2f}")

        # Validation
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
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Final epsilon
    final_epsilon = privacy_engine.get_epsilon(args.delta)
    print(f"Final privacy: (ε={final_epsilon:.2f}, δ={args.delta})")

    # Load best model if available
    if best_state is not None:
        model.load_state_dict(best_state)

    # Save model
    out_model_dir = os.path.join("outputs", "models")
    ensure_dir(out_model_dir)
    suffix = f"_dp_eps{int(args.epsilon)}{args.output_suffix}"
    ckpt_path = os.path.join(out_model_dir, f"target_model{suffix}.pth")
    torch.save({
        "arch": args.arch,
        "state_dict": model.state_dict(),
        "num_classes": num_classes,
        "class_to_idx": train_ds.class_to_idx,
        "dp_epsilon": final_epsilon,
        "dp_delta": args.delta,
        "max_grad_norm": args.max_grad_norm,
    }, ckpt_path)

    # Save per-example losses in a DP-specific subdirectory so that
    # src.mia.loss_attack can read standard filenames via --metrics_csv_dir
    base_metrics_dir = os.path.join("outputs", "metrics")
    ensure_dir(base_metrics_dir)
    dp_metrics_dir = os.path.join(base_metrics_dir, f"dp_eps{int(args.epsilon)}")
    ensure_dir(dp_metrics_dir)

    # Re-wrap loader without DP for evaluation
    train_eval_loader = data.DataLoader(train_subset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    train_paths, train_labels, train_losses, train_confs = eval_split(model, train_eval_loader, device, criterion)
    save_losses("train", dp_metrics_dir, train_paths, train_labels, train_losses, train_confs)

    test_paths, test_labels, test_losses, test_confs = eval_split(model, test_loader, device, criterion)
    save_losses("test", dp_metrics_dir, test_paths, test_labels, test_losses, test_confs)

    # Test accuracy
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
