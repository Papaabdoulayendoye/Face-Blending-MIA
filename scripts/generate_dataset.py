import argparse
import glob
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml
import torch

from src.blending.blend import blend_k_images, sample_weights
from src.blending.landmarks import LandmarkDetector
from src.utils.common import ensure_dir, load_image_rgb, save_image_rgb, set_seed


def parse_args():
    ap = argparse.ArgumentParser(description="Generate synthetic identities by face blending (k>=2)")
    ap.add_argument("--input_dir", required=True, help="Directory with real face images (jpg/png)")
    ap.add_argument("--output_dir", required=True, help="Output directory for synthetic dataset")
    ap.add_argument("--config", default=None, help="YAML config file (overrides defaults)")
    ap.add_argument("--k", type=int, default=None, help="Number of donors to blend (overrides config)")
    ap.add_argument("--num_ids", type=int, default=None, help="Number of synthetic identities (overrides config)")
    ap.add_argument("--imgs_per_id", type=int, default=None, help="Images per synthetic identity (overrides config)")
    return ap.parse_args()


def load_config(path: str):
    # defaults
    cfg = {
        "dataset": {
            "image_size": 224,
            "k": 2,
            "weights": "uniform",
            "num_identities": 100,
            "images_per_identity": 20,
            "train_split": 0.8,
            "seed": 42,
            "method": "multiband",
            "multiband_levels": 4,
            "color_correction": True,
        }
    }
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            user = yaml.safe_load(f)
        cfg = {**cfg, **user}
    return cfg


def main():
    args = parse_args()
    cfg = load_config(args.config)

    k = args.k or cfg["dataset"]["k"]
    num_ids = args.num_ids or cfg["dataset"]["num_identities"]
    imgs_per_id = args.imgs_per_id or cfg["dataset"]["images_per_identity"]
    image_size = int(cfg["dataset"]["image_size"])
    weight_mode = cfg["dataset"].get("weights", "uniform")
    train_split = float(cfg["dataset"].get("train_split", 0.8))
    seed = int(cfg["dataset"].get("seed", 42))
    method = cfg["dataset"].get("method", "multiband")
    multiband_levels = int(cfg["dataset"].get("multiband_levels", 4))
    color_correction = bool(cfg["dataset"].get("color_correction", True))

    set_seed(seed)

    input_dir = args.input_dir
    output_dir = args.output_dir
    ensure_dir(output_dir)

    # Image list
    exts = ("*.jpg", "*.jpeg", "*.png")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(input_dir, "**", e), recursive=True))
    files = [f for f in files if os.path.isfile(f)]
    if len(files) < k:
        raise RuntimeError("Not enough source images to sample k donors.")

    # Detector (use GPU if available to speed up landmark extraction)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = LandmarkDetector(device=device)

    # Metadata
    meta_path = os.path.join(output_dir, "metadata.jsonl")
    with open(meta_path, "w", encoding="utf-8") as meta_f:
        synthetic_ids = [f"synthetic_id_{i:05d}" for i in range(num_ids)]
        for sid in synthetic_ids:
            # ensure we can have both train and test samples for this identity
            if imgs_per_id < 2:
                raise ValueError("images_per_identity / imgs_per_id must be >= 2 to have train and test samples per identity.")

            # decide per-image split indices for this identity
            indices = list(range(imgs_per_id))
            random.shuffle(indices)
            n_train = int(round(train_split * imgs_per_id))
            # guarantee at least 1 train and 1 test image
            n_train = max(1, min(n_train, imgs_per_id - 1))
            train_indices = set(indices[:n_train])

            for j in range(imgs_per_id):
                split = "train" if j in train_indices else "test"
                cls_dir = os.path.join(output_dir, split, sid)
                ensure_dir(cls_dir)

                donors = random.sample(files, k)
                w = sample_weights(k, mode=weight_mode)
                try:
                    img, meta = blend_k_images(
                        donors,
                        detector,
                        image_size=image_size,
                        weights=w,
                        method=method,
                        multiband_levels=multiband_levels,
                        color_correction=color_correction,
                    )
                except Exception:
                    # retry once with new donors if landmarks fail
                    donors = random.sample(files, k)
                    img, meta = blend_k_images(
                        donors,
                        detector,
                        image_size=image_size,
                        weights=w,
                        method=method,
                        multiband_levels=multiband_levels,
                        color_correction=color_correction,
                    )
                out_path = os.path.join(cls_dir, f"img_{j:04d}.png")
                save_image_rgb(out_path, img)
                record = {
                    "synthetic_id": sid,
                    "split": split,
                    "path": str(Path(out_path).as_posix()),
                    **meta,
                }
                meta_f.write(json.dumps(record) + "\n")

    print(f"Done. Output: {output_dir}")


if __name__ == "__main__":
    main()
