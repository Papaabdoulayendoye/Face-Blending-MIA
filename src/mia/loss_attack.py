import argparse
import json
import os
from pprint import pprint

import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score


def parse_args():
    ap = argparse.ArgumentParser(description="Loss-based MIA evaluation (Yeom et al.)")
    ap.add_argument("--model", required=False, help="(Unused) Path to model checkpoint (not needed for CSV-based evaluation)")
    ap.add_argument("--data_dir", required=True, help="Synthetic dataset root (for context only)")
    ap.add_argument("--metrics_csv_dir", default="outputs/metrics", help="Directory containing target_{train,test}_losses.csv")
    ap.add_argument("--out_dir", required=True, help="Output directory for MIA results")
    ap.add_argument("--balanced", action="store_true", help="Also compute metrics on a balanced subset (same #members/non-members)")
    ap.add_argument("--balanced_seed", type=int, default=42, help="Seed for balanced subsampling")
    return ap.parse_args()


def load_losses(csv_path: str):
    paths, labels, losses, confs = [], [], [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            p, y, l, c = line.strip().split(",")
            paths.append(p)
            labels.append(int(y))
            losses.append(float(l))
            confs.append(float(c))
    return np.array(paths), np.array(labels), np.array(losses), np.array(confs)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train_csv = os.path.join(args.metrics_csv_dir, "target_train_losses.csv")
    test_csv = os.path.join(args.metrics_csv_dir, "target_test_losses.csv")

    _, _, train_losses, _ = load_losses(train_csv)
    _, _, test_losses, _ = load_losses(test_csv)

    # Yeom threshold: tau = E_train[loss]
    tau = float(np.mean(train_losses))

    # Scores for ROC: use negative loss (higher -> more likely member)
    y_scores = np.concatenate([-test_losses, -train_losses])
    y_true = np.concatenate([np.zeros_like(test_losses), np.ones_like(train_losses)])  # 0=non-member, 1=member

    # Binary decision via threshold
    all_losses = np.concatenate([test_losses, train_losses])
    y_pred = (all_losses <= tau).astype(int)  # <= tau => member

    # Metrics (global, déséquilibré)
    auc = float(roc_auc_score(y_true, y_scores)) if len(np.unique(y_true)) > 1 else 0.5
    precision = float(precision_score(y_true, y_pred))
    recall = float(recall_score(y_true, y_pred))

    # Bootstrap 95% CI pour précision et AUC (global)
    rng = np.random.default_rng(42)
    n = y_true.shape[0]
    B = 1000
    auc_samples, prec_samples = [], []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ys = y_scores[idx]
        yp = (all_losses[idx] <= tau).astype(int)
        try:
            auc_samples.append(roc_auc_score(yt, ys))
        except Exception:
            auc_samples.append(0.5)
        prec_samples.append(precision_score(yt, yp))
    auc_ci = [float(np.percentile(auc_samples, 2.5)), float(np.percentile(auc_samples, 97.5))]
    prec_ci = [float(np.percentile(prec_samples, 2.5)), float(np.percentile(prec_samples, 97.5))]

    # Advantage = 2*(AUC-0.5)
    advantage = 2.0 * (auc - 0.5)

    res = {
        "tau": tau,
        "auc": auc,
        "auc_ci95": auc_ci,
        "precision": precision,
        "precision_ci95": prec_ci,
        "recall": recall,
        "advantage": advantage,
        "n_members": int(train_losses.shape[0]),
        "n_nonmembers": int(test_losses.shape[0]),
    }

    # Optionnel : métriques sur un subset balanced (même nombre de membres et non-membres)
    if args.balanced:
        rng_bal = np.random.default_rng(args.balanced_seed)
        idx_members = np.where(y_true == 1)[0]
        idx_non = np.where(y_true == 0)[0]
        m = min(len(idx_members), len(idx_non))
        if m > 0:
            sel_m = rng_bal.choice(idx_members, size=m, replace=False)
            sel_n = rng_bal.choice(idx_non, size=m, replace=False)
            sel = np.concatenate([sel_m, sel_n])
            yt_b = y_true[sel]
            ys_b = y_scores[sel]
            yp_b = (all_losses[sel] <= tau).astype(int)
            try:
                auc_b = float(roc_auc_score(yt_b, ys_b))
            except Exception:
                auc_b = 0.5
            prec_b = float(precision_score(yt_b, yp_b))
            rec_b = float(recall_score(yt_b, yp_b))
            res.update({
                "balanced_auc": auc_b,
                "balanced_precision": prec_b,
                "balanced_recall": rec_b,
                "balanced_n_per_class": int(m),
            })

    out_path = os.path.join(args.out_dir, "loss_based_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print(f"Loss-based MIA results saved to {out_path}")
    pprint(res, indent=2)

if __name__ == "__main__":
    main()
