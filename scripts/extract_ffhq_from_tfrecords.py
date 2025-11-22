import os
import argparse

import numpy as np
from PIL import Image
from tfrecord import tfrecord_loader


# FFHQ-style TFRecord: each Example has
#  - 'shape': int list, e.g. [3, 1024, 1024]
#  - 'data': raw bytes for uint8 array with given shape

def to_image_array(example):
    shape = example["shape"]
    data = example["data"]
    arr = np.frombuffer(data, dtype=np.uint8)
    if np.prod(shape) != arr.size:
        raise ValueError(f"Shape/product mismatch: shape={shape}, size={arr.size}")
    arr = arr.reshape(shape)
    # Assume CHW (3, H, W) -> HWC
    if len(shape) == 3 and shape[0] in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfrecord", default="data/real_faces/ffhq-r07.tfrecords")
    ap.add_argument("--out_dir", default="data/real_faces/extracted")
    ap.add_argument("--max_images", type=int, default=50)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    description = {"shape": "int", "data": "byte"}
    loader = tfrecord_loader(args.tfrecord, None, description)

    count = 0
    for i, ex in enumerate(loader):
        try:
            img_arr = to_image_array(ex)
        except Exception as e:
            print(f"[WARN] Skip record {i}: {e}")
            continue
        # Convert to RGB if needed
        if img_arr.shape[2] == 1:
            img_arr = np.repeat(img_arr, 3, axis=2)
        img = Image.fromarray(img_arr, mode="RGB")
        out_path = os.path.join(args.out_dir, f"ffhq_{count:04d}.png")
        img.save(out_path)
        count += 1
        if count >= args.max_images:
            break

    print(f"Extracted {count} images to {args.out_dir}")


if __name__ == "__main__":
    main()
