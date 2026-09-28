"""
META feature extraction. Computes 12 numeric statistics DIRECTLY from
the preprocessed input image -- never from segmentation ground truth
or DR grade labels (that would be leakage). These are meant to give
the classifier global image-level context that spatial features alone
may not emphasize (per faculty's feedback).
"""
import numpy as np

META_DIM = 12
META_FEATURE_NAMES = [
    "R_mean", "R_std", "G_mean", "G_std", "B_mean", "B_std",
    "G_median", "G_contrast", "global_brightness", "global_contrast",
    "illumination_variation", "roi_ratio",
]


def compute_meta_features(image_pil, roi_threshold=7):
    """image_pil: the DETERMINISTICALLY preprocessed PIL image (after
    ROI crop / illumination correction / CLAHE, BEFORE random
    augmentation) -- same for train and eval, so features are
    reproducible and comparable."""
    img = np.array(image_pil).astype(np.float32)
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    gray = np.array(image_pil.convert("L")).astype(np.float32)

    r_mean, r_std = r.mean(), r.std()
    g_mean, g_std = g.mean(), g.std()
    b_mean, b_std = b.mean(), b.std()
    g_median = np.median(g)
    g_contrast = np.percentile(g, 90) - np.percentile(g, 10)

    global_brightness = gray.mean()
    global_contrast = gray.std()

    # Illumination variation: std of a heavily downsampled version of
    # the image approximates large-scale lighting non-uniformity
    small = np.array(image_pil.convert("L").resize((16, 16))).astype(np.float32)
    illumination_variation = small.std()

    # ROI ratio: fraction of pixels that are actual retinal tissue
    # (not black border) -- computed the same way as ROI cropping,
    # but as a ratio, not a crop
    roi_mask = gray > roi_threshold
    roi_ratio = roi_mask.sum() / roi_mask.size

    features = np.array([
        r_mean, r_std, g_mean, g_std, b_mean, b_std,
        g_median, g_contrast, global_brightness, global_contrast,
        illumination_variation, roi_ratio,
    ], dtype=np.float32)
    return features
