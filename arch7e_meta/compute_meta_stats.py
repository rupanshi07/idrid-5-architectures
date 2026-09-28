"""
Run ONCE before training. Computes mean/std of raw META features across
the TRAINING set only (never validation/test), so normalization never
leaks information from held-out data.
"""
import argparse
import numpy as np
from dataset import IDRiDJointDataset
from meta_features import META_DIM, META_FEATURE_NAMES


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seg_img_dir", required=True)
    p.add_argument("--seg_mask_dir", required=True)
    p.add_argument("--cls_img_dir", required=True)
    p.add_argument("--cls_csv", required=True)
    p.add_argument("--image_size", type=int, default=512)
    p.add_argument("--val_fraction", type=float, default=0.15)
    p.add_argument("--out", default="meta_stats.npz")
    return p.parse_args()


def main():
    args = get_args()
    full_dataset = IDRiDJointDataset(
        seg_img_dir=args.seg_img_dir, seg_mask_dir=args.seg_mask_dir,
        cls_img_dir=args.cls_img_dir, cls_csv=args.cls_csv,
        image_size=args.image_size, augment=False, preprocess_preset="P7",
        meta_mean=None, meta_std=None,  # raw, unnormalized
    )
    train_set, _ = full_dataset.split_train_val(val_fraction=args.val_fraction)

    all_meta = np.zeros((len(train_set), META_DIM), dtype=np.float32)
    for i in range(len(train_set)):
        sample = train_set[i]
        all_meta[i] = sample["meta"].numpy()

    meta_mean = all_meta.mean(axis=0)
    meta_std = all_meta.std(axis=0)

    print("META feature statistics (from TRAINING set only):")
    for name, m, s in zip(META_FEATURE_NAMES, meta_mean, meta_std):
        print(f"  {name:25s}: mean={m:.4f}  std={s:.4f}")

    np.savez(args.out, mean=meta_mean, std=meta_std)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
